import os,json,threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from src.models.psi.trait import TraitNormalizer
from src.pattern.psi_avatar import PsiAvatar
from src.prompts.display_rules import DisplayRuleCalculator
from src.logger_singleton import logger
from collections import defaultdict
from src.pattern.lore_factory import DynamicLoreFactory
from datetime import datetime
from src.utils.util_json import get_now_time_iso, SHANGHAI_TZ


class MessageDebouncer:
    """
    Phase 3 消息防抖聚合器：
    将同一 (avatar_key, speaker_id) 在短时间窗口内连发的多条碎片消息聚合为单次完整输入，
    避免用户刷屏 3 句短消息误触发 3 次心理时钟衰减。
    """

    def __init__(self, window_seconds: float = 3.0):
        self.window_seconds = max(0.0, float(window_seconds))
        self._buffers: dict[tuple[str, str], list[str]] = {}
        self._last_ts: dict[tuple[str, str], datetime] = {}

    def push(self, avatar_key: str, speaker_id: str, text: str, now: datetime | None = None) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        k = (avatar_key, speaker_id or "unknown_stranger")
        self._buffers.setdefault(k, []).append(clean)
        self._last_ts[k] = now or datetime.now(SHANGHAI_TZ)

    def flush_if_ready(
        self,
        avatar_key: str,
        speaker_id: str,
        now: datetime | None = None,
        force: bool = False,
    ) -> str | None:
        k = (avatar_key, speaker_id or "unknown_stranger")
        msgs = self._buffers.get(k)
        if not msgs:
            return None
        ref_now = now or datetime.now(SHANGHAI_TZ)
        last_dt = self._last_ts.get(k, ref_now)
        elapsed = max(0.0, (ref_now - last_dt).total_seconds())
        if force or elapsed >= self.window_seconds:
            combined = "\n".join(msgs)
            self._buffers.pop(k, None)
            self._last_ts.pop(k, None)
            return combined
        return None

class DateTimeEncoder(json.JSONEncoder):
    """
    自定义的 JSON 编码器，专门拦截并自动序列化 datetime 对象。
    如果遭遇常规数据则正常移交系统底层处理。
    """
    def default(self, obj):
        if isinstance(obj, datetime):
            # 序列化为 ISO 格式字符串，例如: "2026-10-18T06:52:09+08:00"
            return obj.isoformat()
        return super().default(obj)

class AvatarOrchestrator:
    """管理多个数字生命，统一驱动流水线与异步特质/记忆巩固"""
    def __init__(
        self,
        llm_client,
        model_name="google/gemma-4-31b-it",
        storage_dir="data/psyche_storage",
        enable_async_consolidation: bool = True,
        debounce_window_seconds: float = 3.0,
        serialize_llm_calls: bool = True,
    ):
        self.llm_client = llm_client
        self.model_name = model_name
        self.avatars = {}
        self.trait_normalizer = TraitNormalizer(llm_client, model_name=model_name)
        self.enable_async_consolidation = enable_async_consolidation
        self.serialize_llm_calls = serialize_llm_calls
        self._llm_lock = threading.Lock()
        self.debouncer = MessageDebouncer(window_seconds=debounce_window_seconds)
        self._consolidation_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="psi-consolidate")
        self._pending_futures: list[Future] = []
        # 获取当前 avatar_orchestrator.py 所在的绝对目录 (即 src/pattern/)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 向上跳两层：src/pattern/ -> src/ -> 项目根目录
        project_root = os.path.abspath(os.path.join(current_dir, "../.."))
        # 尊重传入的 storage_dir：绝对路径直接使用，相对路径锚定到项目根目录
        self.storage_dir = (
            storage_dir if os.path.isabs(storage_dir) else os.path.join(project_root, storage_dir)
        )
        # 确保目录被自动创建
        os.makedirs(self.storage_dir, exist_ok=True)
        self._persona_locks: dict[str, threading.RLock] = defaultdict(threading.RLock)
        self.lore_factory = DynamicLoreFactory()
        logger.info(f"Strict path hydration complete: {self.storage_dir}")

    def register_avatar(self, key: str, avatar: PsiAvatar):
        self.avatars[key] = avatar
        avatar.trait_factory = self.trait_normalizer
        avatar.attach_llm_client(self.llm_client, model_name=self.model_name)

    def get_avatar(self, key: str) -> PsiAvatar:
        if key and key in self.avatars:
            return self.avatars[key]
        return PsiAvatar("default", "INTP-T", "default", None, None, llm_client=self.llm_client, model_name=self.model_name)

    def process_pipeline(
        self,
        user_message: str,
        message_hist: str,
        speaker_id: str = "unknown_stranger",
        temperature: float = 0.15,
        user_plans: list | None = None,
    ) -> dict:
        """核心批处理流：一键让所有注册的智能体通过统一单点评估感知外部世界并推进状态"""
        results = {}
        for key, avatar in self.avatars.items():
            logger.info(f"Processing {key} character_name {avatar.get_character_name()} profession {avatar.get_profession()}")
            try:
                results[key] = avatar.appraise_and_update(
                    user_input=user_message,
                    context=message_hist,
                    speaker_id=speaker_id,
                    user_plans=user_plans,
                    temperature=temperature,
                )
            except Exception as e:
                logger.error(f"Error processing emotional reflection for {key}: {e}")
        return results

    def generate_responses(self, context: str, user_message: str, speaker_id: str = "unknown_stranger", temperature: float = 0.4) -> dict:
        """批量生成所有角色的文本回复"""
        responses = {}
        for key, avatar in self.avatars.items():
            logger.info(f"Processing {key} character_name {avatar.get_character_name()} profession {avatar.get_profession()}  speaker_id {speaker_id}")
            try:
                messages = avatar.get_common_chat_payload(context, user_message, speaker_id=speaker_id)
                response = self.llm_client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                )
                responses[key] = response.choices[0].message.content.strip()
            except Exception as e:
                responses[key] = f"Generation Error: {e}"
        return responses

    def chat_turn(
        self,
        key: str,
        context: str,
        user_message: str,
        speaker_id: str = "unknown_stranger",
        reflect_tempe: float = 0.15,
        system_tempe: float = 0.75,
        user_plans: list | None = None,
    ) -> str:
        clean_msg = (user_message or "").strip()
        if not clean_msg:
            logger.info(f"Empty user_message ignored for avatar [{key}].")
            return ""

        avatar = self.avatars[key]
        lock_ctx = self._llm_lock if self.serialize_llm_calls else nullcontext()

        with lock_ctx:
            # 1. 统一单点认知评估 + 状态内化 + 物理时钟推进
            avatar.appraise_and_update(
                user_input=clean_msg,
                context=context,
                speaker_id=speaker_id,
                user_plans=user_plans,
                temperature=reflect_tempe,
            )

            # 1.5 在主线程立刻拍下本轮情绪快照（防下一轮覆盖造成异步巩固串轮）
            emotion_ctx_snapshot = avatar.capture_turn_emotion_context(speaker_id=speaker_id)

            # 2. 基于最新心理状态生成文本回复
            chat_payload = avatar.get_common_chat_payload(context, clean_msg, speaker_id=speaker_id)
            chat_response = self.llm_client.chat.completions.create(
                model=self.model_name, messages=chat_payload, temperature=system_tempe
            )
        reply_text = chat_response.choices[0].message.content.strip()
        avatar.record_chat_turn(clean_msg, reply_text, speaker_id=speaker_id)

        # 3. 异步双轨特质与情感记忆巩固（传入主线程拍好的不可变快照）
        if (
            self.enable_async_consolidation
            and self.llm_client is not None
            and avatar.should_consolidate_turn(clean_msg, speaker_id=speaker_id)
        ):
            self._submit_async_consolidation(
                avatar, clean_msg, reply_text, speaker_id, emotion_context=emotion_ctx_snapshot
            )

        return reply_text

    def chat_turn_with_rhythm(
        self,
        key: str,
        context: str,
        user_message: str,
        speaker_id: str = "unknown_stranger",
        reflect_tempe: float = 0.15,
        system_tempe: float = 0.75,
        user_plans: list | None = None,
    ) -> dict:
        """带拟真节律与表里分离元数据的对话入口，供前端/聊天网关还原打字延迟与气泡节奏"""
        reply_text = self.chat_turn(
            key=key,
            context=context,
            user_message=user_message,
            speaker_id=speaker_id,
            reflect_tempe=reflect_tempe,
            system_tempe=system_tempe,
            user_plans=user_plans,
        )
        avatar = self.avatars[key]
        state = avatar.engine.get_current_avatar_state(speaker_id=speaker_id)
        strategy = DisplayRuleCalculator.compute(state)
        return {
            "reply": reply_text,
            "masking_level": strategy.masking_level,
            "strategy_code": strategy.strategy_code,
            "suggested_delay_seconds": strategy.suggested_delay_seconds,
            "bubble_mode": strategy.bubble_mode,
        }

    def tick_idle_all(
        self,
        elapsed_minutes: float | None = None,
        now: datetime | None = None,
    ) -> dict:
        """批量推进所有注册虚拟人的静默物理时钟，返回各自的主动发起对话提案"""
        proposals = {}
        for key, avatar in self.avatars.items():
            proposals[key] = avatar.tick_idle(elapsed_minutes=elapsed_minutes, now=now)
        return proposals

    def proactive_chat_if_needed(
        self,
        key: str,
        target_speaker_id: str = "unknown_stranger",
        elapsed_minutes: float | None = None,
        now: datetime | None = None,
        system_tempe: float = 0.75,
    ) -> dict:
        """
        Phase 3 静默心跳主动搭话闭环：
        1. 推进物理时钟与内生动机槽；
        2. 若触发主动开口冲动 (should_initiate_chat=True) 且配置了 llm_client，
           自动基于 proactive_opening_hint 生成自然开场消息并写入历史。
        """
        avatar = self.avatars[key]
        proposal = avatar.tick_idle(elapsed_minutes=elapsed_minutes, now=now)
        if not proposal.get("should_initiate_chat"):
            return {"initiated": False, "proposal": proposal, "message": None}

        opening_hint = proposal.get("proactive_opening_hint") or "自然地找对方打个招呼聊聊天。"
        if self.llm_client is None:
            return {"initiated": True, "proposal": proposal, "message": opening_hint}

        proactive_trigger = (
            f"[PROACTIVE INITIATION TRIGGER - DO NOT MENTION THIS SYSTEM NOTE]: "
            f"You have been idle for {proposal.get('elapsed_minutes', 0)} minutes and feel an inner impulse to reach out. "
            f"Opening direction: {opening_hint}. Initiate a natural, brief message to the interlocutor."
        )
        payload = avatar.get_common_chat_payload(
            context="", user_input=proactive_trigger, speaker_id=target_speaker_id
        )
        resp = self.llm_client.chat.completions.create(
            model=self.model_name, messages=payload, temperature=system_tempe
        )
        opening_msg = resp.choices[0].message.content.strip()
        avatar.message_history.add_assistant_message(opening_msg, speaker=avatar.character_name)
        return {"initiated": True, "proposal": proposal, "message": opening_msg}

    def _submit_async_consolidation(
        self,
        avatar: PsiAvatar,
        user_message: str,
        reply_text: str,
        speaker_id: str,
        emotion_context: dict | None = None,
    ) -> Future:
        """向后台线程池提交双轨抽取与情感记忆巩固任务，并清理已完成句柄"""
        self._pending_futures = [f for f in self._pending_futures if not f.done()]

        def _worker():
            try:
                lock_ctx = self._llm_lock if self.serialize_llm_calls else nullcontext()
                with lock_ctx:
                    return avatar.consolidate_turn(
                        user_input=user_message,
                        assistant_reply=reply_text,
                        speaker_id=speaker_id,
                        emotion_context=emotion_context,
                    )
            except Exception as exc:
                logger.error(f"Async consolidation failed for {avatar.character_name}: {exc}")
                return "error"

        fut = self._consolidation_executor.submit(_worker)
        self._pending_futures.append(fut)
        return fut

    def wait_for_consolidation(self, timeout: float | None = 30.0) -> None:
        """等待所有在途异步巩固任务完成（供单元测试或优雅停机调用）"""
        for fut in list(self._pending_futures):
            try:
                fut.result(timeout=timeout)
            except Exception as exc:
                logger.error(f"Consolidation future error: {exc}")
        self._pending_futures.clear()

    def shutdown(self, wait: bool = True) -> None:
        """关闭后台巩固线程池"""
        if wait:
            self.wait_for_consolidation()
        self._consolidation_executor.shutdown(wait=wait)

    def append_trait(self, key: str, trait_text: str,trait_temp=0.15) -> dict:
        """添加特质"""
        logger.debug(f"Appending {key} to trait text: {trait_text}...begin")
        if key not in self.avatars:
            logger.info(f"No avatar found for {key}")
            return {}

        if self.avatars[key]:
            self.avatars[key].append_new_trait(trait_text,temperature=trait_temp)
        logger.debug(f"Successfully appended {key} to trait text: {trait_text}")
        return {}

    def submit_async_trait_extraction(
            self,
            key: str,
            raw_text: str,
            trait_temp: float = 0.15,
    ) -> Future | None:
        """将前端配置的纯文本背景/记忆丢进后台线程池，异步执行双轨 Traits + Memories 抽取"""
        clean_text = (raw_text or "").strip()
        if not clean_text or key not in self.avatars or self.llm_client is None:
            return None

        avatar = self.avatars[key]
        self._pending_futures = [f for f in self._pending_futures if not f.done()]

        def _worker():
            try:
                lock_ctx = self._llm_lock if self.serialize_llm_calls else nullcontext()
                with lock_ctx:
                    return avatar.append_new_trait(clean_text, temperature=trait_temp)
            except Exception as exc:
                logger.error(f"Async trait extraction failed for [{key}]: {exc}")
                return "error"

        fut = self._consolidation_executor.submit(_worker)
        self._pending_futures.append(fut)
        return fut

    def save_all_avatars(self, wait_consolidation: bool = True):
        """批量将所有注册的虚拟人状态持久化到本地磁盘"""
        if wait_consolidation and self._pending_futures:
            logger.info(f"Waiting for {len(self._pending_futures)} pending consolidation tasks before saving...")
            self.wait_for_consolidation()

        for key, avatar in list(self.avatars.items()):
            try:
                archive_data = avatar.export_avatar_state()
                file_path = os.path.join(self.storage_dir, f"{key}_psyche.json")
                tmp_path = f"{file_path}.tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(archive_data, f, ensure_ascii=False, indent=2, cls=DateTimeEncoder)
                os.replace(tmp_path, file_path)  # 原子替换，即使崩溃也不会留下半截损坏文件

                logger.info(f"Successfully saved persistence file for avatar key: {key}")
            except Exception as e:
                logger.error(f"Failed to save archive for {key}: {e}")

    def load_avatar_from_storage(self, key: str, lore_factory) -> bool:
        """从本地磁盘读取数据，动态重建或恢复某个特定的虚拟人（包含冷启动实例化与深层状态恢复）"""
        file_path = os.path.join(self.storage_dir, f"{key}_psyche.json")
        if not os.path.exists(file_path):
            logger.warning(f"No persistence file found for key: {key} at {file_path}")
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                archive_data = json.load(f)

            metadata = archive_data.get("metadata", {})

            # 1. 如果运行时实例不存在，利用元数据执行“冷启动”实例化
            if key not in self.avatars:
                logger.info(f"Cold starting avatar instance for key: {key} ...")
                new_avatar = PsiAvatar(
                    character_name=metadata.get("character_name", key),
                    mbti=metadata.get("mbti", "INTP-T"),
                    profession=metadata.get("profession", "unknown"),
                    gender=metadata.get("gender", "male"),
                    lore_factory=lore_factory,
                    trait_factory=self.trait_normalizer
                )
                self.register_avatar(key, new_avatar)

            # 2. 调用 PsiAvatar 自身的反序列化方法，将深层状态、社交关系图谱与带时间戳的对话历史灌入内存
            self.avatars[key].load_avatar_state(archive_data)
            logger.info(f"Successfully hydrated avatar [{key}] from storage: {file_path}")
            return True

        except Exception as e:
            logger.error(f"Critical error during loading avatar [{key}] from storage: {e}")
            return False

    def get_persona_lock(self, persona_id: str) -> threading.RLock:
        """按 persona_id 隔离的并发锁，确保家人/同事/朋友同时发消息时串行演化同一个灵魂"""
        return self._persona_locks[persona_id]

    def upsert_persona_avatar(
        self,
        persona_id: str,
        character_name: str,
        gender: str,
        mbti: str,
        profession: str,
        traits: list[dict] | None = None,
        memories: list[dict] | None = None,
    ) -> PsiAvatar:
        """创建或热更新共享 PsiAvatar 实例（保留已有心境/情绪/关系演化，仅同步人设配置）"""
        safe_memories = memories or []
        now_iso = get_now_time_iso()

        with self.get_persona_lock(persona_id):
            avatar = self.avatars.get(persona_id)
            if avatar is None:
                avatar = PsiAvatar(
                    character_name=character_name,
                    mbti=mbti,
                    profession=profession,
                    lore_factory=self.lore_factory,
                    trait_factory=self.trait_normalizer,
                    llm_client=self.llm_client,
                    model_name=self.model_name,
                    gender=gender,
                )
                self.register_avatar(persona_id, avatar)
            else:
                avatar.character_name = character_name
                avatar.profession = profession
                avatar.gender = gender
                avatar.engine.profession = profession
                avatar.renderer.character_name = character_name
                avatar.renderer.profession = profession
                avatar.renderer.gender = gender

            if traits:
                avatar.update_trait(traits, update_time=now_iso)

            if safe_memories:
                structured_mems = [m for m in safe_memories if m.get("involved_entities")]
                if structured_mems:
                    avatar.update_memory(structured_mems, update_time=now_iso)

                raw_text = "\n".join(
                    text
                    for m in safe_memories
                    if not m.get("involved_entities")
                    and (text := (m.get("fact_summary") or m.get("content") or m.get("text") or "").strip())
                )
                if raw_text:
                    self.submit_async_trait_extraction(persona_id, raw_text)

            with avatar._state_lock:
                avatar.epistemic_graph.sync_from_traits_and_memories(
                    avatar.trait_list, avatar.core_memories
                )
            return avatar

    def prepare_pending_turn(
        self,
        persona_id: str,
        user_message: str,
        speaker_id: str = "unknown_stranger",
        context_hint: str = "",
        recent_history: list[dict[str, str]] | None = None,
        user_plans: list | None = None,
        reflect_tempe: float = 0.15,
        system_tempe: float = 0.75,
    ) -> dict:
        """
        两阶段提交 - 阶段 1 (Prepare)：
        在共享 PsiAvatar 上执行认知评估、心境/情绪结算与草稿生成，但不写入对话历史、不触发记忆巩固。
        """
        logger.debug(f"prepare_pending_turn begin......[person_id={persona_id}  user_message={user_message}  speaker_id={speaker_id}  context_hint={context_hint}  recent_history={recent_history} reflect_tempe={reflect_tempe} system_tempe={system_tempe}]")
        avatar = self.avatars[persona_id]
        clean_msg = (user_message or "").strip()
        llm_lock = self._llm_lock if self.serialize_llm_calls else nullcontext()

        with self.get_persona_lock(persona_id):
            with llm_lock:
                if clean_msg:
                    avatar.appraise_and_update(
                        user_input=clean_msg,
                        context=context_hint,
                        speaker_id=speaker_id,
                        user_plans=user_plans,
                        temperature=reflect_tempe,
                    )
                emotion_ctx_snapshot = avatar.capture_turn_emotion_context(speaker_id=speaker_id)
                state_snapshot = avatar.engine.get_current_avatar_state(speaker_id=speaker_id)
                strategy = DisplayRuleCalculator.compute(state_snapshot)

                if self.llm_client is not None:
                    chat_payload = avatar.get_common_chat_payload(
                        context=context_hint,
                        user_input=clean_msg or "在吗",
                        speaker_id=speaker_id,
                        override_history=recent_history,
                    )
                    chat_response = self.llm_client.chat.completions.create(
                        model=self.model_name,
                        messages=chat_payload,
                        temperature=system_tempe,
                    )
                    reply_text = (chat_response.choices[0].message.content or "").strip()
                else:
                    reply_text = f"[{avatar.character_name}] 收到：{clean_msg}" if clean_msg else "在。"

        return {
            "reply_text": reply_text,
            "state_snapshot": state_snapshot,
            "display_strategy": {
                "masking_level": strategy.masking_level,
                "strategy_code": strategy.strategy_code,
                "suggested_delay_seconds": strategy.suggested_delay_seconds,
                "bubble_mode": strategy.bubble_mode,
            },
            "frozen_emo_ctx": emotion_ctx_snapshot,
        }

    def commit_pending_turn(
        self,
        persona_id: str,
        user_message: str,
        final_reply: str,
        speaker_id: str = "unknown_stranger",
        frozen_emo_ctx: dict | None = None,
    ) -> None:
        """
        两阶段提交 - 阶段 2 (Commit)：
        上游审核落库后确认提交：推进内生议程与伴侣耳濡目染，并按门控提交后台异步记忆巩固。
        """
        logger.debug(f"commit_pending_turn begin.....person_id={persona_id} user_message={user_message} final_reply={final_reply} speaker_id={speaker_id}")
        avatar = self.avatars.get(persona_id)
        if avatar is None:
            return
        clean_msg = (user_message or "").strip()
        with self.get_persona_lock(persona_id):
            avatar.record_chat_turn(clean_msg, final_reply, speaker_id=speaker_id)
            if (
                self.enable_async_consolidation
                and self.llm_client is not None
                and avatar.should_consolidate_turn(clean_msg, speaker_id=speaker_id)
            ):
                avatar._turns_since_consolidation = 0
                self._submit_async_consolidation(
                    avatar, clean_msg, final_reply, speaker_id, emotion_context=frozen_emo_ctx
                )
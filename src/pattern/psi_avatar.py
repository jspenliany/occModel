from src.models.psi.bridge import PSI3DGlassBridge
from src.logger_singleton import logger
from src.models.psi.trait import NodeDict
from src.prompts.prompt_renderer import LLMPromptRenderer
from openai.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam
)
from datetime import datetime
from zoneinfo import ZoneInfo
from dataclasses import asdict
from src.message.message_hist import AvatarChatHistory
from src.models.memory.memory_node import CoreMemoryNode
from src.models.psi.appraiser import CognitiveAppraiser
import copy


class PsiAvatar:
    """封装 PSI 引擎与 Prompt 渲染器，对外暴露统一的生命周期接口"""

    def __init__(
        self,
        character_name: str,
        mbti: str,
        profession: str,
        lore_factory,
        trait_factory,
        llm_client=None,
        model_name: str = "google/gemma-4-31b-it",
    ):
        self.character_name = character_name
        self.profession = profession

        # 1. 内部组合 PSI 核心与渲染器
        self.engine = PSI3DGlassBridge(mbti, profession)
        self.renderer = LLMPromptRenderer(
            character_name=character_name,
            profession=profession,
            lore_factory=lore_factory,
        )
        self.trait_factory = trait_factory
        self.trait_list = []
        self.core_memories: list[CoreMemoryNode] = []
        self.message_history = AvatarChatHistory()
        self.appraiser = CognitiveAppraiser(
            model_name=model_name,
            ocean=self.engine.p_layer.ocean,
            llm_client=llm_client,
            enable_llm=(llm_client is not None),
        )

    def attach_llm_client(self, llm_client, model_name: str | None = None) -> None:
        """为内置统一认知评估器挂载 LLM 客户端，避免降级为纯关键词规则或双脑分裂"""
        if llm_client is not None:
            self.appraiser.llm_client = llm_client
            self.appraiser.enable_llm = True
        if model_name:
            self.appraiser.model_name = model_name

    def _build_appraisal_character_context(self, speaker_id: str) -> str:
        """构建注入统一认知评估器的角色背景与关系契约锚点"""
        current_state = self.engine.get_current_avatar_state(speaker_id=speaker_id)
        mbti = current_state.get("mbti", "UNKNOWN")
        ocean_dna = current_state.get("ocean_dna", {})
        core_lore = (
            self.renderer.lore_factory.create_core_lore(self.profession, mbti, ocean_dna)
            if self.renderer.lore_factory is not None
            else f"A professional {self.profession}."
        )
        rel_str = self.renderer._format_relationship_context(current_state)
        return (
            f"- 角色名: {self.character_name} ({self.profession}, {mbti})\n"
            f"- 核心背景: {core_lore}\n"
            f"- 当前说话人关系契约:\n{rel_str}"
        )

    def appraise_and_update(
        self,
        user_input: str,
        context: str = "",
        speaker_id: str = "unknown_stranger",
        user_plans: list | None = None,
        elapsed_minutes: float | None = None,
        now: datetime | None = None,
        temperature: float = 0.15,
    ) -> dict:
        """
        Phase 1 统一单点评估与状态内化主入口（彻底消灭双脑评估撕裂）：
        1. 单次调用 CognitiveAppraiser.appraise() 同步产出 OCC 刺激 + 语用潜台词 + 动机/目标树更新；
        2. 将同一份调制后的 OCC 字典直接写入 PSI3DGlassBridge 并按真实物理时间推进时钟。
        """
        character_context = self._build_appraisal_character_context(speaker_id=speaker_id)
        occ_appraisal = self.appraiser.appraise(
            user_input=user_input,
            user_plans=user_plans,
            elapsed_minutes=elapsed_minutes,
            include_autonomous_meta=True,
            context=context,
            character_context=character_context,
            now=now,
            temperature=temperature,
        )
        logger.debug(f"统一单点 OCC 评估结果: {occ_appraisal}")
        self.apply_appraisal_and_tick(
            occ_appraisal,
            speaker_id=speaker_id,
            elapsed_minutes=elapsed_minutes,
            now=now,
        )
        return occ_appraisal

    def get_reflect_payload(self, context: str, user_input: str, speaker_id: str = "unknown_stranger",user_plans: list | None = None) -> list:
        """兼容旧调用方的 Payload 生成接口（推荐使用 appraise_and_update 统一单点评估）"""
        current_state = self.engine.get_current_avatar_state(speaker_id=speaker_id)
        agenda_prompt_block = self.appraiser.render_autonomous_agenda_prompt()
        reflect_prompt = self.renderer.render_reflect_prompt(current_state, agenda_prompt_block)
        logger.debug(f"get_reflect_payload reflect_prompt: {reflect_prompt}")
        return [
            ChatCompletionSystemMessageParam(role="system", content=reflect_prompt),
            ChatCompletionUserMessageParam(
                role="user",
                content=f"<context>{context}</context>\n<user_input>{user_input}</user_input>"
            ),
        ]

    def get_trait_payload(self, context: str, user_input: str) -> list:
        """生成用于让大模型评估虚拟人特质的请求 Payload"""
        trait_prompt = self.renderer.render_trait_prompt()
        logger.debug(f"get_reflect_payload  reflect_prompt: {trait_prompt}")
        return [
            ChatCompletionSystemMessageParam(role="system", content=trait_prompt),
            ChatCompletionUserMessageParam(
                role="user",
                content=f"<context>{context}</context>\n<user_input>{user_input}</user_input>"
            ),
        ]

    def apply_appraisal_and_tick(
        self,
        appraisal_data: dict,
        speaker_id: str = "unknown_stranger",
        elapsed_minutes: float | None = None,
        now: datetime | None = None,
    ):
        """内化刺激并按真实物理时间推进心理时钟；若人格发生微调，同步重校准动机槽"""
        # 先按真实物理时间衰减旧情绪与心境，再叠加本轮新刺激（避免刚产生的新情绪立刻被扣减）
        self.engine.update_system_clock(elapsed_minutes=elapsed_minutes, now=now)

        old_ocean = dict(self.engine.p_layer.ocean)
        self.engine.receive_user_stimulus(appraisal_data, speaker_id=speaker_id)

        # 若本轮触发了人格微调，同步刷新 PSI 动机槽的人格敏感度权重
        if self.engine.p_layer.ocean != old_ocean:
            self.appraiser.motive_tank.calibrate_by_ocean(self.engine.p_layer.ocean)

    def tick_idle(self, elapsed_minutes: float | None = None, now: datetime | None = None) -> dict:
        """供外部定时心跳调用的静默期推进接口：同步推进情绪/心境物理衰减与内生动机漂移"""
        self.engine.update_system_clock(elapsed_minutes=elapsed_minutes, now=now)
        return self.appraiser.tick_idle_and_propose(elapsed_minutes=elapsed_minutes, now=now)

    def record_chat_turn(self, user_input: str, assistant_reply: str, speaker_id: str = "unknown_stranger") -> None:
        """在对话生成成功后，成对写入用户与 AI 的对话历史"""
        self.message_history.add_user_message(user_input, speaker=speaker_id)
        if hasattr(self.message_history, "add_assistant_message"):
            self.message_history.add_assistant_message(assistant_reply)
        elif hasattr(self.message_history, "add_ai_message"):
            self.message_history.add_ai_message(assistant_reply)
        else:
            logger.warning("AvatarChatHistory 缺少 add_assistant_message/add_ai_message 方法，AI 回复未写入历史")

    def get_common_chat_payload(self, context: str, user_input: str, speaker_id: str = "unknown_stranger") -> list:
        """基于内化后的新状态，生成用于最终对话回复的 Prompt Payload（统一收口注入内生动机与自我目标议程）"""
        logger.debug(f"get_common_chat_payload  context: {context}  user_input: {user_input} speaker_id: {speaker_id}")
        current_state = self.engine.get_current_avatar_state(speaker_id=speaker_id)
        agenda_block = (
            self.appraiser.render_autonomous_agenda_prompt()
            if hasattr(self, "appraiser") and self.appraiser is not None
            else ""
        )
        system_prompt = self.renderer.render_system_prompt(
            current_state,
            self.trait_list,
            self.core_memories,
            agenda_prompt_block=agenda_block,
        )
        logger.debug(f"get_response_payload system_prompt: {system_prompt}")

        # 把 speaker_id 同步记录进对话历史
        # self.message_history.add_user_message(user_input, speaker=speaker_id)
        logger.debug(f"[{self.character_name} ({self.engine.p_layer.mbti})] Before: {current_state}")
        return [
            ChatCompletionSystemMessageParam(
                role="system",
                content=f"{system_prompt}\n\n⚠️ CRITICAL OUTPUT CONSTRAINT:\n- Keep your response extremely brief, casual, and punchy.\n- Do NOT exceed 200 words under any circumstances"
            ),
            ChatCompletionUserMessageParam(
                role="user",
                content=f"<context>{context}</context>\n<user_input>{user_input}</user_input>"
            ),
        ]

    def render_autonomous_agenda_prompt(self) -> str:
        """代理暴露内生动机与自我目标议程片段，兼容外部按需读取"""
        if hasattr(self, "appraiser") and self.appraiser is not None:
            return self.appraiser.render_autonomous_agenda_prompt()
        return ""

    def get_charactor_name(self) -> str:
        return self.character_name
    def get_profession(self) -> str:
        return self.profession

    # 🌟 新增：方便外部直接为该虚拟人注册亲友关系
    def register_relationship(self, profile):
        """注册人际关系契约（如伴侣、父母、同事）"""
        self.engine.p_layer.config.social_graph.register_relation(profile)

    def update_trait(self, trait_data: list, update_time: str) -> str:

        if not trait_data:
            return "no_trait_found"

        # 1：统一将输入转化为列表，支持单节点和多节点的遍历
        chunks_to_process = trait_data if isinstance(trait_data, list) else [trait_data]
        # 2. 建立现有特质的复合主键索引
        trait_map = {}
        for t in self.trait_list:
            t_domain = t.get("domain")
            t_tags = t.get("topic_tags") or ["general"]
            t_entities = t.get("linked_entities") or ["unspecified"]
            for tag in t_tags:
                for entity in t_entities:
                    trait_map[f"{t_domain}:{tag}:{entity}"] = t

        # 2. 按 chunk 粒度去重合并（每个 chunk 至多克隆 1 次、已有对象至多计数 +1 次）
        for target_chunk in chunks_to_process:
            if not isinstance(target_chunk, dict):
                continue
            domain = target_chunk.get("domain")
            tags = target_chunk.get("topic_tags") or ["general"]
            entities = target_chunk.get("linked_entities") or ["unspecified"]
            composite_keys = [f"{domain}:{tag}:{entity}" for tag in tags for entity in entities]

            # 查找是否已命中历史特质对象（按对象内存 id 去重）
            matched_objects = {}
            for k in composite_keys:
                if k in trait_map:
                    obj = trait_map[k]
                    matched_objects[id(obj)] = obj

            if matched_objects:
                for existing_trait in matched_objects.values():
                    logger.info(f"🔄 重复特质触发合并结算. Domain: {domain}, Entities: {entities}")
                    old_mode = existing_trait.get("action_mode", "neutral")
                    old_weight = float(existing_trait.get("emotional_weight", 0.1))
                    new_mode = target_chunk.get("action_mode", "neutral")
                    new_weight = float(target_chunk.get("emotional_weight", 0.1))

                    # 初始化或还原双极态度权重账本（兼容旧存档）
                    sw = existing_trait.setdefault(
                        "stance_weights",
                        {"approach": 0.0, "avoid": 0.0, "neutral": 0.0},
                    )
                    sw[old_mode] = max(float(sw.get(old_mode, 0.0)), old_weight)

                    if new_mode == old_mode:
                        # 同向强化：主态度巩固，若存在反向执念仅极其缓慢地消磨 (-0.05)，保留人性余波
                        sw[new_mode] = round(max(float(sw.get(new_mode, 0.0)), new_weight), 3)
                        opp_pole = "avoid" if new_mode == "approach" else ("approach" if new_mode == "avoid" else None)
                        if opp_pole and sw.get(opp_pole, 0.0) > 0.0:
                            sw[opp_pole] = round(max(0.0, float(sw[opp_pole]) - 0.05), 3)
                    else:
                        # 反向态度碰撞：拒绝失忆式直接抹除，记录双极拉扯（Ambivalence）
                        sw[new_mode] = round(max(float(sw.get(new_mode, 0.0)), new_weight), 3)
                        w_app = float(sw.get("approach", 0.0))
                        w_avo = float(sw.get("avoid", 0.0))

                        if w_app >= 0.40 and w_avo >= 0.40:
                            # 双方均具备显著情感分量 -> 激活同域矛盾共存态（口嫌体正直/爱恨交织）
                            primary_mode = new_mode if new_weight >= old_weight else old_mode
                            secondary_mode = "avoid" if primary_mode == "approach" else "approach"
                            existing_trait["action_mode"] = primary_mode
                            existing_trait["opposing_mode"] = secondary_mode
                            existing_trait["opposing_weight"] = round(sw[secondary_mode], 3)
                            existing_trait["is_ambivalent"] = True
                            existing_trait["dissonance_score"] = round(
                                (min(w_app, w_avo) / max(w_app, w_avo, 1e-6)) * ((w_app + w_avo) / 2.0), 3
                            )
                            logger.warning(
                                f"⚡ [内心矛盾共存激活] 虚拟人对 {entities} 陷入态度拉扯! "
                                f"Primary={primary_mode}({sw[primary_mode]:.2f}) vs Shadow={secondary_mode}({sw[secondary_mode]:.2f})"
                            )
                        else:
                            # 旧态度原本较浅 (<0.40)，完成正常观念演进迭代
                            logger.warning(
                                f"⚠️ [特质异变激活] 虚拟人对 {entities} 的态度发生实质性演进! "
                                f"Before: {old_mode} -> After: {new_mode}"
                            )
                            existing_trait["action_mode"] = new_mode
                            existing_trait["is_ambivalent"] = False
                            existing_trait.pop("opposing_mode", None)
                            existing_trait.pop("opposing_weight", None)

                    # 重新校验同向衰减后是否仍处于矛盾共存态
                    w_app_now = float(sw.get("approach", 0.0))
                    w_avo_now = float(sw.get("avoid", 0.0))
                    if w_app_now < 0.35 or w_avo_now < 0.35:
                        existing_trait["is_ambivalent"] = False
                        existing_trait.pop("opposing_mode", None)
                        existing_trait.pop("opposing_weight", None)

                    existing_trait["emotional_weight"] = max(old_weight, new_weight)
                    existing_trait["mention_count"] = existing_trait.get("mention_count", 1) + 1
                    existing_trait["last_updated"] = update_time

                # 将未覆盖的新组合键关联到首个命中的已有对象
                primary_obj = next(iter(matched_objects.values()))
                for k in composite_keys:
                    trait_map.setdefault(k, primary_obj)
            else:
                logger.info(f"✨ 发现全新独立特质资产. Keys: {composite_keys}")
                chunk_copy = copy.deepcopy(target_chunk)
                init_mode = chunk_copy.get("action_mode", "neutral")
                init_weight = float(chunk_copy.get("emotional_weight", 0.1))
                chunk_copy["stance_weights"] = {
                    "approach": init_weight if init_mode == "approach" else 0.0,
                    "avoid": init_weight if init_mode == "avoid" else 0.0,
                    "neutral": init_weight if init_mode == "neutral" else 0.0,
                }
                chunk_copy["is_ambivalent"] = False
                chunk_copy["mention_count"] = 1
                chunk_copy["last_updated"] = update_time
                for k in composite_keys:
                    trait_map[k] = chunk_copy

        # 3. 按对象唯一性（id）重组回 self.trait_list
        seen_ids = set()
        unique_traits = []
        for trait in trait_map.values():
            if id(trait) not in seen_ids:
                seen_ids.add(id(trait))
                unique_traits.append(trait)

        self.trait_list = unique_traits
        logger.info(f"{self.character_name} 当前特质库总数(已重组): {len(self.trait_list)}")
        return "new_trait_found"

    def get_cognitive_dissonances(self) -> list[dict]:
        """
        扫描当前特质库中的两类深层人性矛盾（Cognitive Dissonance & Ambivalence）：
        1. 跨领域知行失调（例如 ideology: avoid 理智上鄙视排斥，但 habit/preference: approach 生理习惯上戒不掉）；
        2. 同领域态度拉扯（同一特质内部 is_ambivalent=True，爱恨交织）。
        """
        return LLMPromptRenderer.extract_cognitive_dissonances(self.trait_list)

    def update_memory(self, memory_data: list, update_time: str) -> str:
        """
        将双轨提取出的精细化记忆节点进行去重合并、可信度升级（如传闻被亲历证实）并存入 self.core_memories
        """
        if not memory_data:
            return "no_memory_found"

        chunks_to_process = memory_data if isinstance(memory_data, list) else [memory_data]
        has_new = False

        for chunk in chunks_to_process:
            if not isinstance(chunk, dict):
                continue

            fact = chunk.get("fact_summary", "").strip()
            if not fact:
                continue

            mem_type = chunk.get("memory_type", "episodic_experiential")
            credibility = float(chunk.get("credibility", 0.8))
            perspective = chunk.get("perspective_focus", "first_person")
            entities = [str(e).lower() for e in chunk.get("involved_entities", [])]
            time_ind = chunk.get("time_indicator", "past")

            # 🌟 1. 基于【记忆本体类型 + 核心实体集合 + 事实文本】构建去重检索
            matched_mem = None
            new_entity_set = set(entities)

            for existing in self.core_memories:
                # 兼容 existing 为 dataclass 实例或纯 dict
                ex_dict = asdict(existing) if hasattr(existing, "__dataclass_fields__") else existing
                ex_fact = ex_dict.get("fact_summary", "")
                ex_entities = set(ex_dict.get("involved_entities", []))

                # 判定同一件事：事实文本完全相同，或核心实体高度重合且描述高度相似
                is_same_fact = (ex_fact == fact) or (
                        new_entity_set and new_entity_set == ex_entities and (fact in ex_fact or ex_fact in fact)
                )
                if is_same_fact:
                    matched_mem = existing
                    break

            if matched_mem is not None:
                # 记忆强化与可信度升级（如梦境/传闻被亲历证实）
                if credibility > matched_mem.credibility:
                    logger.info(
                        f"📈 [记忆可信度升级] '{fact}' 可信度从 {matched_mem.credibility} 提升至 {credibility} ({mem_type})")
                    matched_mem.credibility = credibility
                    matched_mem.memory_type = mem_type
                    matched_mem.fact_summary = fact
                matched_mem.mention_count += 1
                matched_mem.last_updated = update_time
            else:
                new_node = CoreMemoryNode(
                    fact_summary=fact,
                    memory_type=mem_type,
                    credibility=credibility,
                    perspective_focus=perspective,
                    involved_entities=entities,
                    time_indicator=time_ind,
                    mention_count=1,
                    created_at=update_time,
                    last_updated=update_time
                )
                self.core_memories.append(new_node)
                has_new = True
                logger.info(f"📖 新增精细化记忆节点 [{mem_type} | 可信度:{credibility}]: {fact}")

        # 同步调整 export_avatar_state 中的序列化兼容（兼容 dict 与 dataclass）
        return "new_memory_found" if has_new else "memory_reinforced"

    def append_new_trait(self, trait_text: str, temperature: float=0.15) -> str:
        logger.debug(f"append_new_trait trait_text: {trait_text}...begin")
        message_list = self.get_trait_payload("", trait_text)
        if self.trait_factory is None:
            logger.error(f"append_new_trait message: {trait_text} no trait factory")
            return trait_text

        # 1. 通过大模型获取规范化的特质节点列表
        trait_node, memory_node = self.trait_factory.normalize_new_chunk(message_list, temperature=temperature)
        # 安全提取大模型吐出的元数据参数
        new_trait_list = trait_node.get("normalized_params")
        trait_time = trait_node.get("timestamp")
        new_memory_list = memory_node.get("normalized_params")
        memory_time = memory_node.get("timestamp")
        self.update_trait(new_trait_list,trait_time)
        self.update_memory(new_memory_list,memory_time)
        return "success"

    def export_avatar_state(self) -> dict:
        """将当前智能体的所有运行时状态导出为可持久化的字典"""
        # 1. 获取 PSI 核心引擎的实时扁平状态
        engine_snapshot = self.engine.to_dict()

        # 2. 组装完整的持久化结构
        archive_data = {
            "metadata": {
                "character_name": self.character_name,
                "profession": self.profession,
                "mbti": self.engine.p_layer.mbti,
                "ocean_dna": self.engine.p_layer.ocean
            },
            "psi_live_state": engine_snapshot,
            "trait_memory_bank": self.trait_list,  # 持久化特质库
            "core_memory_bank": [asdict(m) if hasattr(m, "__dataclass_fields__") else m for m in self.core_memories],   # 核心记忆库
            "autonomous_appraiser": self.appraiser.to_dict(),
            "chat_history": self.message_history.export_history() if hasattr(self.message_history,
                                                                             'export_history') else []
        }
        logger.info(f"Avatar [{self.character_name}] state successfully serialized.")
        return archive_data

    def load_avatar_state(self, archive_data: dict):
        """
        从持久化字典中反序列化，完美恢复元数据、深层 PSI 心理状态、特质库、核心记忆与会话历史
        """
        try:
            # 1. 恢复元数据层身份属性（防止冷启动实例化后属性未同步）
            metadata = archive_data.get("metadata", {})
            self.character_name = metadata.get("character_name", self.character_name)
            self.profession = metadata.get("profession", self.profession)

            mbti = metadata.get("mbti", "UNKNOWN")
            ocean_dna = metadata.get("ocean_dna", {})

            # 2. 强行灌入来自 engine.to_dict() 的全量运行时图谱变量
            live_state = archive_data.get("psi_live_state", {})

            if hasattr(self.engine, "force_sync_state"):
                full_sync_payload = {
                    "mbti": mbti,
                    "ocean_dna": ocean_dna,
                    **live_state
                }
                self.engine.force_sync_state(full_sync_payload)
            else:
                logger.warning(
                    "PSI Engine lacks direct force_sync_state method. Attempting regular property hydration.")
                if hasattr(self.engine, 'p_layer'):
                    self.engine.p_layer.mbti = mbti
                    self.engine.p_layer.ocean = ocean_dna
                if "anger_habit_counter" in live_state:
                    self.engine.anger_habit_counter = live_state["anger_habit_counter"]
                if "in_hardship_flag" in live_state:
                    self.engine.in_hardship_flag = live_state["in_hardship_flag"]

            if "autonomous_appraiser" in archive_data and archive_data["autonomous_appraiser"]:
                self.appraiser = CognitiveAppraiser.from_dict(
                    archive_data["autonomous_appraiser"],
                    llm_client=self.appraiser.llm_client,
                    enable_llm=self.appraiser.enable_llm,
                )
            else:
                self.appraiser.motive_tank.calibrate_by_ocean(self.engine.p_layer.ocean)

            # 3. 恢复静态特质知识库
            self.trait_list = archive_data.get("trait_memory_bank", [])

            # 4. 恢复强类型核心记忆库
            raw_core_mems = archive_data.get("core_memory_bank", [])
            self.core_memories = [CoreMemoryNode.from_dict(m) for m in raw_core_mems]

            # 5. 🌟 融合第二个方法的亮点：防御性清洗对话历史时间戳后再交由 message_history 加载
            if hasattr(self.message_history, 'load_history') and "chat_history" in archive_data:
                hydrated_history = []
                for turn in archive_data["chat_history"]:
                    clean_turn = dict(turn)
                    ts_raw = clean_turn.get("timestamp")
                    if isinstance(ts_raw, str):
                        try:
                            clean_turn["timestamp"] = datetime.fromisoformat(ts_raw)
                        except ValueError:
                            try:
                                dt = datetime.strptime(ts_raw, "%Y-%m-%d %H:%M:%S")
                                clean_turn["timestamp"] = dt.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
                            except Exception:
                                clean_turn["timestamp"] = datetime.now(ZoneInfo("Asia/Shanghai"))
                    elif not isinstance(ts_raw, datetime):
                        clean_turn["timestamp"] = datetime.now(ZoneInfo("Asia/Shanghai"))
                    hydrated_history.append(clean_turn)

                self.message_history.load_history(hydrated_history)

            logger.info(f"Avatar [{self.character_name}] state and personality metadata successfully reloaded.")
        except Exception as e:
            logger.error(f"Critical error while loading avatar state for {self.character_name}: {e}")
            raise e
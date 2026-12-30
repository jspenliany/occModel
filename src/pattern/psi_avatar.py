from src.models.psi.bridge import PSI3DGlassBridge
from src.logger_singleton import logger
from src.models.psi.trait import NodeDict, build_default_occ_sensitivity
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
from src.models.memory.retriever import MemoryRetriever
from src.models.psi.appraiser import CognitiveAppraiser
from src.models.psi.epistemic_boundary import EpistemicDomainEvaluator, PersonalEpistemicGraph
from src.models.psi.occ_modulator import DynamicOCCModulator
from src.utils.util_json import get_now_time_iso
import copy
import threading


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
        gender: str = "",
    ):
        self.character_name = character_name
        self.profession = profession
        self.gender = gender
        # 1. 内部组合 PSI 核心与渲染器
        self.engine = PSI3DGlassBridge(mbti, profession)
        self.renderer = LLMPromptRenderer(
            character_name=character_name,
            profession=profession,
            gender=self.gender,
            lore_factory=lore_factory,
        )
        self.trait_factory = trait_factory
        self.trait_list = []
        self.core_memories: list[CoreMemoryNode] = []
        self.message_history = AvatarChatHistory(max_turns=26)
        self.appraiser = CognitiveAppraiser(
            model_name=model_name,
            ocean=self.engine.p_layer.ocean,
            llm_client=llm_client,
            enable_llm=(llm_client is not None),
        )
        # Phase 2/3: 心境一致性检索器 + 动态 OCC 参数调制器 + L0~L3 个人认知本体树(含耳濡目染与轶事卡片)
        self.retriever = MemoryRetriever()
        self.occ_modulator = DynamicOCCModulator()
        self.epistemic_graph = PersonalEpistemicGraph(profession=profession)
        self.last_retrieved_traits: list[dict] = []
        self.last_retrieved_memories: list[CoreMemoryNode] = []
        self.last_modulation_trace: dict = {}
        self.last_appraisal_result: dict = {}
        self._last_turn_cache: dict | None = None  #缓存本轮 (query, speaker_id) 的检索与知识边界结果，消除重复计算
        self._turns_since_consolidation: int = 0
        self.max_core_memories: int = 200
        self._state_lock = threading.RLock()  #保护 trait_list / core_memories / epistemic_graph 并发读写

    def attach_llm_client(self, llm_client, model_name: str | None = None) -> None:
        """为内置统一认知评估器挂载 LLM 客户端，避免降级为纯关键词规则或双脑分裂"""
        if llm_client is not None:
            self.appraiser.llm_client = llm_client
            self.appraiser.enable_llm = True
        if model_name:
            self.appraiser.model_name = model_name

    def _build_appraisal_character_context(
        self,
        speaker_id: str,
        hit_traits: list[dict] | None = None,
        hit_memories: list[dict] | None = None,
    ) -> str:
        """构建注入统一认知评估器的角色背景、关系契约以及本轮召回的相关特质与情感记忆"""
        current_state = self.engine.get_current_avatar_state(speaker_id=speaker_id)
        mbti = current_state.get("mbti", "UNKNOWN")
        ocean_dna = current_state.get("ocean_dna", {})
        core_lore = (
            self.renderer.lore_factory.create_core_lore(self.profession, mbti, ocean_dna)
            if self.renderer.lore_factory is not None
            else f"A professional {self.profession}."
        )
        rel_str = self.renderer._format_relationship_context(current_state)
        #
        gender_suffix = f", {self.gender}" if self.gender else ""

        sections = [
            f"- 角色名: {self.character_name} ({self.profession}, {mbti}{gender_suffix})",
            f"- 核心背景: {core_lore}",
            f"- 当前说话人关系契约:\n{rel_str}",
        ]

        if hit_traits:
            trait_lines = []
            for item in hit_traits[:5]:
                t = item.get("trait", item)
                trait_lines.append(
                    f"  * [{t.get('domain')}] mode={t.get('action_mode')} weight={t.get('emotional_weight')} "
                    f"entities={t.get('linked_entities')} (count={t.get('mention_count', 1)})"
                )
            sections.append("- 与当前话题相关的个人特质与禁忌:\n" + "\n".join(trait_lines))

        if hit_memories:
            mem_lines = []
            for item in hit_memories[:4]:
                m = item.get("memory", item)
                mem_lines.append(
                    f"  * [{m.memory_type} | cred={m.credibility:.2f} | valence={m.emotional_valence:+.2f}] {m.fact_summary}"
                )
            sections.append("- 被当前话题唤起的相关情感记忆:\n" + "\n".join(mem_lines))

        return "\n".join(sections)

    def _format_recent_history_context(self, max_turns: int = 4) -> str:
        """从 AvatarChatHistory 提取最近 N 轮结构化对话摘要，供 L4 统一认知评估器识别指代与反复纠缠"""
        if not self.message_history.history:
            return ""
        recent_nodes = self.message_history.history[-(max_turns * 2):]
        lines = []
        for node in recent_nodes:
            who = self.character_name if node.role == "assistant" else (node.speaker or "user")
            lines.append(f"{who}: {node.content}")
        return "\n".join(lines)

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
        Phase 2 完整闭环认知评估与状态内化主入口：
        1. Mood-Congruent 检索：按话题相关性与当前心境召回 Top-K 特质与情感记忆；
        2. 统一单点评估 (L4)：将召回的特质/记忆与关系契约注入评估器，产出 OCC 刺激 + 动机/目标树更新；
        3. 动态 OCC 调制 (L3)：使用 DynamicOCCModulator 叠加特质敏感度与情感记忆唤起偏置；
        4. 内化结算：写入 PSI3DGlassBridge 并按真实物理时间推进时钟。
        """
        # 1. 心境一致性相关性检索（同步服务于 L4 评估、L3 数学调制与 L2 回复生成）
        current_valence = self.engine.m_layer.valence
        hit_traits = self.retriever.retrieve_traits(query=user_input, traits=self.trait_list, top_k=8)
        hit_memories = self.retriever.retrieve_memories(
            query=user_input,
            memories=self.core_memories,
            current_valence=current_valence,
            speaker_id=speaker_id,
            top_k=5,
            now=now,
        )

        # 刷新被命中记忆的最近访问时间戳（抗遗忘巩固）
        access_ts = now.isoformat() if now else get_now_time_iso()
        for item in hit_memories:
            if item["relevance"] >= self.occ_modulator.MEMORY_RELEVANCE_THRESHOLD:
                item["memory"].last_accessed_at = access_ts

        self.last_retrieved_traits = [item["trait"] for item in hit_traits]
        self.last_retrieved_memories = [item["memory"] for item in hit_memories]

        # 2. 判定当前话题相对角色【L0~L3 个人认知本体树】的知识圈边界
        epistemic_report = EpistemicDomainEvaluator.evaluate(
            user_input=user_input,
            profession=self.profession,
            traits=self.trait_list,
            memories=self.core_memories,
            epistemic_graph=self.epistemic_graph,
        )
        self._last_turn_cache = {
            "query": user_input,
            "speaker_id": speaker_id,
            "traits": list(self.last_retrieved_traits),
            "memories": list(self.last_retrieved_memories),
            "epistemic_report": epistemic_report,
        }
        rel_intimacy = float(
            self.engine.p_layer.config.social_graph.get_relation(speaker_id, auto_create=False).effective_intimacy
        )

        # 3. 统一单点认知评估（含 Level 3 PSI 内生动机调制）
        character_context = self._build_appraisal_character_context(
            speaker_id=speaker_id,
            hit_traits=hit_traits,
            hit_memories=hit_memories,
        )
        if epistemic_report.mastery_level == 0:
            character_context += (
                f"\n- 认知知识边界提示: 当前话题涉及 {epistemic_report.unfamiliar_hit_domains}，"
                f"属于该 {self.profession} 角色的专业盲区（不懂行话 {epistemic_report.detected_foreign_terms}）。"
            )
        elif epistemic_report.mastery_level == 1:
            character_context += (
                f"\n- 认知知识边界提示: 角色作为 {self.profession} 此前听亲友提过 `{epistemic_report.detected_foreign_terms}` 的名字(L1耳濡目染)，但仍不懂底层专业细节。"
            )
        effective_context = (
            context.strip()
            if (context and context.strip())
            else self._format_recent_history_context(max_turns=4)
        )
        logger.debug(
            f"appraise_and_update [{self.character_name}] history_turns={len(self.message_history.history) // 2}, "
            f"effective_context_len={len(effective_context)}"
        )
        raw_occ_appraisal = self.appraiser.appraise(
            user_input=user_input,
            user_plans=user_plans,
            elapsed_minutes=elapsed_minutes,
            include_autonomous_meta=True,
            context=effective_context,
            character_context=character_context,
            now=now,
            temperature=temperature,
        )

        # 4. 动态 OCC 调制管线（Level 1 特质敏感度 + Level 2 情感记忆唤起 + Level 2.5 跨界知识边界/亲密崇拜联动）
        modulated_occ, mod_trace = self.occ_modulator.modulate(
            raw_appraisal=raw_occ_appraisal,
            hit_traits=hit_traits,
            hit_memories=hit_memories,
            epistemic_report=epistemic_report,
            relationship_intimacy=rel_intimacy,
        )
        self.last_modulation_trace = mod_trace
        self._last_turn_cache = {
            "query": user_input,
            "speaker_id": speaker_id,
            "traits": list(self.last_retrieved_traits),
            "memories": list(self.last_retrieved_memories),
            "epistemic_report": epistemic_report,
        }
        modulated_occ["_modulation_trace"] = mod_trace
        self.last_appraisal_result = dict(modulated_occ)
        logger.debug(f"统一单点动态调制 OCC 结果: {modulated_occ}")

        # 4. 内化结算（含 Level 4 归一化认知滤网、22 情绪-心境联动与物理时钟推进）
        self.apply_appraisal_and_tick(
            modulated_occ,
            speaker_id=speaker_id,
            elapsed_minutes=elapsed_minutes,
            now=now,
        )
        return modulated_occ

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

    def get_trait_payload(self, context: str, user_input: str, source_mode: str = "self_lore") -> list:
        """
        生成用于让大模型双轨抽取特质与事实记忆的请求 Payload：
        - source_mode == "self_lore"：封装在 <character_lore character="{self.character_name}"> 标签中，杜绝误认为“用户”；
        - source_mode == "dialogue"：封装在 <dialogue_transcript> 标签中，按显式说话人区分归属。
        """
        trait_prompt = self.renderer.render_trait_prompt(source_mode=source_mode)
        logger.debug(f"get_trait_payload ({source_mode}) trait_prompt: {trait_prompt}")
        if source_mode == "dialogue":
            body = (
                f"<context>{context}</context>\n<dialogue_transcript>\n{user_input}\n</dialogue_transcript>"
                if context
                else f"<dialogue_transcript>\n{user_input}\n</dialogue_transcript>"
            )
        else:
            body = (
                f"<character_lore character=\"{self.character_name}\">\n"
                f"以下内容全部是虚拟人 {self.character_name} 本人的个人设定与经历：\n{user_input}\n"
                f"</character_lore>"
            )
        return [
            ChatCompletionSystemMessageParam(role="system", content=trait_prompt),
            ChatCompletionUserMessageParam(role="user", content=body),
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
        """在对话生成成功后，成对写入对话历史（附带真实角色名与情绪快照），并推进已表达的内生议程"""
        if not (user_input or "").strip():
            return
        speaker_emos = self.engine.e_layer.get_emotions_for_speaker(speaker_id)
        emo_snap = {
            k: round(float(v), 3)
            for k, v in sorted(speaker_emos.items(), key=lambda x: x[1], reverse=True)[:3]
            if round(float(v), 2) > 0.0
        }
        self.message_history.add_user_message(user_input, speaker=speaker_id, emotion_snapshot=emo_snap)
        if hasattr(self.message_history, "add_assistant_message"):
            self.message_history.add_assistant_message(
                assistant_reply, speaker=self.character_name, emotion_snapshot=emo_snap
            )
        elif hasattr(self.message_history, "add_ai_message"):
            self.message_history.add_ai_message(assistant_reply)
        else:
            logger.warning("AvatarChatHistory 缺少 add_assistant_message/add_ai_message 方法，AI 回复未写入历史")

        # 若本轮存在活跃的内生主导意图（如争取离线休整），表达后推进 50% 进度并适度泄放张力，满 2 轮自动达成闭环不再复读
        if hasattr(self, "appraiser") and self.appraiser is not None:
            self.appraiser.mark_dominant_plan_expressed(progress_step=0.50)

        # 【伴侣/亲友耳濡目染晋升 (Partner Osmosis)】：本轮回复生成后记录跨界词汇曝光，累计满阈值自动晋升为 L1 节点供后续轮次识别
        rel_intimacy = float(
            self.engine.p_layer.config.social_graph.get_relation(speaker_id, auto_create=False).effective_intimacy
        )
        with self._state_lock:
            promoted_nodes = self.epistemic_graph.record_partner_exposure(
                user_input=user_input,
                speaker_id=speaker_id,
                intimacy=rel_intimacy,
                traits=list(self.trait_list),
                memories=list(self.core_memories),
            )
        for pnode in promoted_nodes:
            logger.info(f"🌱 [认知耳濡目染晋升] {self.character_name} 从亲友 {speaker_id} 处习得 L1 概念节点: {pnode.title}")
        self._last_turn_cache = None

    def get_common_chat_payload(
        self,
        context: str,
        user_input: str,
        speaker_id: str = "unknown_stranger",
        use_multi_turn: bool = True,
        override_history: list[dict[str, str]] | None = None,
    ) -> list:
        """
        基于内化后的新状态，生成用于最终对话回复的 Prompt Payload：
        1. 注入实时生理疲劳水位，彻底消除“极度疲劳却要求长篇激情演讲”的指令撞车；
        2. 优先使用本轮 Mood-Congruent 召回的 Top-K 特质与记忆（防 Prompt 膨胀）；
        3. 默认组装标准 OpenAI multi-turn messages 列表（无历史时平滑兼容旧版 <context> 注入）。
        """
        logger.debug(
            f"get_common_chat_payload [{self.character_name}] history_turns={len(self.message_history.history) // 2} "
            f"context_len={len(context or '')} user_input: {user_input} speaker_id: {speaker_id}"
        )
        current_state = self.engine.get_current_avatar_state(speaker_id=speaker_id)
        if hasattr(self, "appraiser") and self.appraiser is not None:
            current_state["physiological_fatigue"] = round(
                self.appraiser.motive_tank.slots["physiological_fatigue"].tension, 3
            )
            agenda_block = self.appraiser.render_autonomous_agenda_prompt()
        else:
            agenda_block = ""

        # 严格按当前 user_input 动态检索【直接相关(关键词/实体) + 间接相关(语义簇/向量)】的特质与记忆（拒绝无条件硬塞前8条）
        with self._state_lock:
            cache = self._last_turn_cache
            if cache and cache.get("query") == user_input and cache.get("speaker_id") == speaker_id:
                active_traits = cache["traits"][:6]
                active_memories = cache["memories"][:5]
                epistemic_report = cache["epistemic_report"]
            else:
                traits_snapshot = list(self.trait_list)
                memories_snapshot = list(self.core_memories)
                active_traits = (
                    [item["trait"] for item in self.retriever.retrieve_traits(query=user_input, traits=traits_snapshot, top_k=6)]
                    if traits_snapshot
                    else []
                )
                active_memories = (
                    [
                        item["memory"]
                        for item in self.retriever.retrieve_memories(
                            query=user_input,
                            memories=memories_snapshot,
                            current_valence=self.engine.m_layer.valence,
                            speaker_id=speaker_id,
                            top_k=5,
                        )
                    ]
                    if memories_snapshot
                    else []
                )
                epistemic_report = EpistemicDomainEvaluator.evaluate(
                    user_input=user_input,
                    profession=self.profession,
                    traits=traits_snapshot,
                    memories=memories_snapshot,
                    epistemic_graph=self.epistemic_graph,
                )
                self.last_retrieved_traits = active_traits
                self.last_retrieved_memories = active_memories
        epistemic_directive = EpistemicDomainEvaluator.render_prompt_directive(
            report=epistemic_report,
            profession=self.profession,
            avatar_state=current_state,
        )

        system_prompt = self.renderer.render_system_prompt(
            current_state,
            active_traits,
            active_memories,
            agenda_prompt_block=agenda_block,
            epistemic_directive_block=epistemic_directive,
        )
        logger.debug(f"get_response_payload system_prompt: {system_prompt}")
        logger.debug(f"[{self.character_name} ({self.engine.p_layer.mbti})] Before: {current_state}")

        messages: list = [
            ChatCompletionSystemMessageParam(
                role="system",
                content=f"{system_prompt}\n\n⚠️ CRITICAL OUTPUT CONSTRAINT:\n- Keep your response extremely brief, casual, and punchy.\n- Do NOT exceed 200 words under any circumstances"
            )
        ]

        # 标准多轮 messages 组装：优先使用外部会话层传入的独立短期历史 (override_history)
        if use_multi_turn and override_history is not None:
            for turn in override_history[-16:]:
                if turn["role"] == "assistant":
                    messages.append(ChatCompletionAssistantMessageParam(role="assistant", content=turn["content"]))
                else:
                    messages.append(ChatCompletionUserMessageParam(role="user", content=turn["content"]))
            messages.append(ChatCompletionUserMessageParam(role="user", content=user_input))
        elif use_multi_turn and self.message_history.history:
            for turn in self.message_history.to_openai_messages(max_turns=8):
                if turn["role"] == "assistant":
                    messages.append(ChatCompletionAssistantMessageParam(role="assistant", content=turn["content"]))
                else:
                    messages.append(ChatCompletionUserMessageParam(role="user", content=turn["content"]))
            messages.append(ChatCompletionUserMessageParam(role="user", content=user_input))
        else:
            user_content = f"<context>{context}</context>\n<user_input>{user_input}</user_input>" if context else user_input
            messages.append(ChatCompletionUserMessageParam(role="user", content=user_content))

        return messages

    def render_autonomous_agenda_prompt(self) -> str:
        """代理暴露内生动机与自我目标议程片段，兼容外部按需读取"""
        if hasattr(self, "appraiser") and self.appraiser is not None:
            return self.appraiser.render_autonomous_agenda_prompt()
        return ""

    def get_character_name(self) -> str:
        return self.character_name
    def get_profession(self) -> str:
        return self.profession

    # 🌟 新增：方便外部直接为该虚拟人注册亲友关系
    def register_relationship(self, profile):
        """注册人际关系契约（如伴侣、父母、同事）"""
        self.engine.p_layer.config.social_graph.register_relation(profile)

    def update_trait(self, trait_data: list, update_time: str) -> str:
        with self._state_lock:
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
                        existing_trait["occ_sensitivity"] = build_default_occ_sensitivity(
                            existing_trait.get("domain", domain),
                            existing_trait.get("action_mode", "neutral"),
                        )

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
                    chunk_copy.setdefault(
                        "occ_sensitivity",
                        build_default_occ_sensitivity(chunk_copy.get("domain", "preference"), init_mode),
                    )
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
        self._last_turn_cache = None
        logger.info(f"{self.character_name} 当前特质库总数(已重组): {len(self.trait_list)}")
        return "new_trait_found"

    def get_cognitive_dissonances(self) -> list[dict]:
        """
        扫描当前特质库中的两类深层人性矛盾（Cognitive Dissonance & Ambivalence）：
        1. 跨领域知行失调（例如 ideology: avoid 理智上鄙视排斥，但 habit/preference: approach 生理习惯上戒不掉）；
        2. 同领域态度拉扯（同一特质内部 is_ambivalent=True，爱恨交织）。
        """
        return LLMPromptRenderer.extract_cognitive_dissonances(self.trait_list)

    def update_memory(
        self,
        memory_data: list,
        update_time: str,
        emotion_context: dict | None = None,
    ) -> str:
        """
        将双轨提取出的精细化记忆节点进行去重合并、可信度升级（如传闻被亲历证实）、
        自动锚定当前情绪快照与说话人，并在超限时按遗忘曲线修剪低显著度琐事。
        """
        with self._state_lock:
            if not memory_data:
                return "no_memory_found"

            chunks_to_process = memory_data if isinstance(memory_data, list) else [memory_data]
            has_new = False

            ctx = emotion_context or {}
            ctx_valence = float(ctx.get("emotional_valence", self.engine.m_layer.valence))
            ctx_arousal = max(0.0, min(1.0, abs(float(ctx.get("emotional_arousal", self.engine.m_layer.arousal)))))
            ctx_dom_emos = dict(ctx.get("dominant_emotions") or {})
            ctx_speaker = str(ctx.get("speaker_id") or "").strip()
            max_emo = max((float(v) for v in ctx_dom_emos.values()), default=0.0)
            init_salience = round(max(0.4, min(1.0, 0.4 + 0.5 * max_emo)), 3)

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
                speakers = [str(s) for s in (chunk.get("involved_speakers") or []) if str(s).strip()]
                if ctx_speaker and ctx_speaker != "unknown_stranger" and ctx_speaker not in speakers:
                    speakers.append(ctx_speaker)

                # 🌟 1. 基于【记忆本体类型 + 核心实体集合 + 事实文本】构建去重检索
                matched_mem = None
                new_entity_set = set(entities)

                for existing in self.core_memories:
                    ex_dict = asdict(existing) if hasattr(existing, "__dataclass_fields__") else existing
                    ex_fact = ex_dict.get("fact_summary", "")
                    ex_entities = set(ex_dict.get("involved_entities", []))

                    is_same_fact = (ex_fact == fact) or (
                        new_entity_set and new_entity_set == ex_entities and (fact in ex_fact or ex_fact in fact)
                    )
                    if is_same_fact:
                        matched_mem = existing
                        break

                if matched_mem is not None:
                    if credibility > matched_mem.credibility:
                        logger.info(
                            f"📈 [记忆可信度升级] '{fact}' 可信度从 {matched_mem.credibility} 提升至 {credibility} ({mem_type})"
                        )
                        matched_mem.credibility = credibility
                        matched_mem.memory_type = mem_type
                        matched_mem.fact_summary = fact
                    matched_mem.mention_count += 1
                    matched_mem.salience = round(min(1.0, matched_mem.salience + 0.08), 3)
                    matched_mem.last_updated = update_time
                    matched_mem.last_accessed_at = update_time
                    for sp in speakers:
                        if sp not in matched_mem.involved_speakers:
                            matched_mem.involved_speakers.append(sp)
                    # 若本次情绪冲击更强烈，刷新情感锚点
                    if max_emo > max((float(v) for v in (matched_mem.dominant_emotions or {}).values()), default=0.0):
                        matched_mem.emotional_valence = round(ctx_valence, 3)
                        matched_mem.emotional_arousal = round(ctx_arousal, 3)
                        matched_mem.dominant_emotions = {k: round(float(v), 3) for k, v in ctx_dom_emos.items()}
                else:
                    node_valence = float(chunk.get("emotional_valence", ctx_valence))
                    node_arousal = float(chunk.get("emotional_arousal", ctx_arousal))
                    node_dom_emos = chunk.get("dominant_emotions") or {
                        k: round(float(v), 3) for k, v in ctx_dom_emos.items()
                    }
                    new_node = CoreMemoryNode(
                        fact_summary=fact,
                        memory_type=mem_type,
                        credibility=credibility,
                        perspective_focus=perspective,
                        involved_entities=entities,
                        involved_speakers=speakers,
                        time_indicator=time_ind,
                        emotional_valence=round(max(-1.0, min(1.0, node_valence)), 3),
                        emotional_arousal=round(max(0.0, min(1.0, node_arousal)), 3),
                        dominant_emotions=node_dom_emos,
                        salience=float(chunk.get("salience", init_salience)),
                        mention_count=1,
                        created_at=update_time,
                        last_updated=update_time,
                        last_accessed_at=update_time,
                    )
                    self.core_memories.append(new_node)
                    has_new = True
                    logger.info(
                        f"📖 新增情感锚定记忆节点 [{mem_type} | cred:{credibility} | v:{new_node.emotional_valence:+.2f}]: {fact}"
                    )

            self._prune_memories_if_needed()
        self._last_turn_cache = None
        return "new_memory_found" if has_new else "memory_reinforced"

    def _prune_memories_if_needed(self) -> None:
        """记忆超限时按艾宾浩斯留存权重淘汰低显著度琐事，保护高频亲历核心记忆"""
        if len(self.core_memories) <= self.max_core_memories:
            return
        now_dt = datetime.now(ZoneInfo("Asia/Shanghai")).replace(microsecond=0)

        def _retention_score(node: CoreMemoryNode) -> float:
            # 高可信度且高频提及的核心记忆获得额外保护权重
            core_shield = 1.0 if (node.credibility >= 0.95 and node.mention_count >= 3) else 0.0
            recency = self.retriever.compute_recency(
                node.last_accessed_at or node.last_updated or node.created_at,
                node.salience,
                now_dt,
            )
            return core_shield + 0.6 * node.salience + 0.4 * recency

        self.core_memories.sort(key=_retention_score, reverse=True)
        self.core_memories = self.core_memories[: self.max_core_memories]

    def should_consolidate_turn(self, user_input: str, speaker_id: str = "unknown_stranger") -> bool:
        """
        异步双轨巩固触发门控（拦截空白输入，避免普通寒暄浪费 Token）：
        满足以下任一条件即触发：
        1. 本轮实际新激发的即时情绪火花峰值 (>= 0.35)；
        2. 用户有效输入长度 >= 15 字符；
        3. 距离上次巩固已累计满 3 轮有效对话。
        """
        clean_input = (user_input or "").strip()
        if not clean_input:
            return False
        self._turns_since_consolidation += 1
        turn_sparks = getattr(self.engine.e_layer, "last_turn_sparks", {}) or {}
        max_spark = max((float(v) for v in turn_sparks.values()), default=0.0)
        if max_spark >= 0.35 or len(clean_input) >= 15 or self._turns_since_consolidation >= 3:
            return True
        return False

    def capture_turn_emotion_context(self, speaker_id: str = "unknown_stranger") -> dict:
        """
        在主线程同步拍下本轮事件的纯净情绪快照，供异步巩固线程只读使用，
        彻底杜绝下一轮对话覆盖 last_turn_sparks / last_appraisal_result 导致的“串轮” Bug。
        """
        with self._state_lock:
            turn_sparks = dict(getattr(self.engine.e_layer, "last_turn_sparks", {}) or {})
            top_emos = dict(
                sorted(
                    ((k, round(float(v), 3)) for k, v in turn_sparks.items() if float(v) >= 0.12),
                    key=lambda x: x[1],
                    reverse=True,
                )[:2]
            )

            last_occ = dict(self.last_appraisal_result or {})
            turn_des = float(last_occ.get("desirability", 0.0))
            turn_blame = float(last_occ.get("blameworthiness", 0.0))
            turn_app = float(last_occ.get("appealingness", 0.0))
            turn_dv = float(getattr(self.engine.e_layer, "last_turn_valence_delta", 0.0))
            turn_da = abs(float(getattr(self.engine.e_layer, "last_turn_arousal_delta", 0.0)))

            raw_event_valence = 0.55 * turn_des + 0.25 * turn_blame + 0.20 * turn_app
            if abs(raw_event_valence) < 0.05 and abs(turn_dv) >= 0.05:
                raw_event_valence = max(-1.0, min(1.0, turn_dv * 2.5))
            event_valence = round(max(-1.0, min(1.0, raw_event_valence)), 3)

            return {
                "emotional_valence": event_valence,
                "emotional_arousal": round(max(0.0, min(1.0, turn_da * 2.5)), 3),
                "dominant_emotions": top_emos,
                "speaker_id": speaker_id,
            }
    def consolidate_turn(
        self,
        user_input: str,
        assistant_reply: str = "",
        speaker_id: str = "unknown_stranger",
        temperature: float = 0.15,
        emotion_context: dict | None = None,  # 新增：接收主线程预拍快照
    ) -> str:
        """
        执行单轮双轨特质与情感记忆巩固（可由 AvatarOrchestrator 异步线程调用）：
        优先使用主线程传入的 emotion_context 不可变快照，兼容同步直接调用。
        """
        if self.trait_factory is None:
            return "no_trait_factory"
        if not (user_input or "").strip():
            return "empty_input_skipped"

        with self._state_lock:
            self._turns_since_consolidation = 0

        ctx_snapshot = (
            copy.deepcopy(emotion_context)
            if emotion_context is not None
            else self.capture_turn_emotion_context(speaker_id=speaker_id)
        )

        combined_text = (
            f"说话人({speaker_id}): {user_input}\n{self.character_name}回复: {assistant_reply}"
            if assistant_reply
            else f"说话人({speaker_id}): {user_input}"
        )
        return self.append_new_trait(
            combined_text,
            temperature=temperature,
            emotion_context=ctx_snapshot,
            source_mode="dialogue",
        )

    @staticmethod
    def _split_long_lore_segments(text: str, max_segment_chars: int = 120) -> list[str]:
        """
        将超长人设传记按中英文句号/分号安全切分为 <= max_segment_chars 的语义短段，
        彻底防止 300+ 字长传记单次吐出 20+ 个 JSON 节点撞上本地 llama.cpp 输出 token 上限导致截断全丢。
        """
        clean = (text or "").strip()
        if len(clean) <= max_segment_chars:
            return [clean] if clean else []

        import re as _re
        raw_sentences = [s.strip() for s in _re.split(r"(?<=[。！？；.!?;])", clean) if s.strip()]
        if len(raw_sentences) <= 1:
            return [clean]

        segments: list[str] = []
        current_buf = ""
        for sent in raw_sentences:
            if current_buf and len(current_buf) + len(sent) > max_segment_chars:
                segments.append(current_buf.strip())
                current_buf = sent
            else:
                current_buf += sent
        if current_buf.strip():
            segments.append(current_buf.strip())
        return segments

    def append_new_trait(
        self,
        trait_text: str,
        temperature: float = 0.15,
        emotion_context: dict | None = None,
        source_mode: str = "self_lore",
    ) -> str:
        logger.debug(f"append_new_trait ({source_mode}) trait_text: {trait_text}...begin")
        if self.trait_factory is None:
            logger.error(f"append_new_trait message: {trait_text} no trait factory")
            return trait_text

        # 在 self_lore 模式下对超长人设自动分块逐段抽取合并（<=85字/段，彻底避免单次 JSON 输出超长截断）
        segments = (
            self._split_long_lore_segments(trait_text, max_segment_chars=85)
            if source_mode == "self_lore"
            else [trait_text]
        )

        for seg in segments:
            if not seg.strip():
                continue
            message_list = self.get_trait_payload("", seg, source_mode=source_mode)
            trait_node, memory_node = self.trait_factory.normalize_new_chunk(message_list, temperature=temperature)
            new_trait_list = trait_node.get("normalized_params")
            trait_time = trait_node.get("timestamp")
            new_memory_list = memory_node.get("normalized_params") or []
            memory_time = memory_node.get("timestamp")

            # 防御性主语纠偏：在 self_lore（角色自身设定注入）模式下，若模型惯性残留了“用户”主语前缀，自动纠正为角色真名
            if source_mode == "self_lore" and isinstance(new_memory_list, list):
                for mem_item in new_memory_list:
                    if isinstance(mem_item, dict):
                        fact_raw = str(mem_item.get("fact_summary") or "").strip()
                        if fact_raw.startswith("用户"):
                            mem_item["fact_summary"] = f"{self.character_name} {fact_raw[2:].lstrip()}".strip()
                        mem_item["perspective_focus"] = "first_person"

            self.update_trait(new_trait_list, trait_time)
            self.update_memory(new_memory_list, memory_time, emotion_context=emotion_context)

        return "success"

    def export_avatar_state(self) -> dict:
        """将当前智能体的所有运行时状态导出为可持久化的字典"""
        with self._state_lock:
            # 1. 获取 PSI 核心引擎的实时扁平状态
            engine_snapshot = self.engine.to_dict()

            # 2. 组装完整的持久化结构
            archive_data = {
                "metadata": {
                    "character_name": self.character_name,
                    "profession": self.profession,
                    "gender": self.gender,
                    "mbti": self.engine.p_layer.mbti,
                    "ocean_dna": self.engine.p_layer.ocean
                },
                "psi_live_state": engine_snapshot,
                "trait_memory_bank": self.trait_list,  # 持久化特质库
                "core_memory_bank": [asdict(m) if hasattr(m, "__dataclass_fields__") else m for m in self.core_memories],   # 核心记忆库
                "epistemic_graph": self.epistemic_graph.to_dict(),  # L0~L3 个人认知本体树与职业轶事卡片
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
        with self._state_lock:
            try:
                # 1. 恢复元数据层身份属性（防止冷启动实例化后属性未同步）
                metadata = archive_data.get("metadata", {})
                self.character_name = metadata.get("character_name", self.character_name)
                self.profession = metadata.get("profession", self.profession)
                self.gender = metadata.get("gender", self.gender)
                self.renderer.character_name = self.character_name
                self.renderer.profession = self.profession
                self.renderer.gender = self.gender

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

                # 4. 恢复强类型核心记忆库与个人认知本体树（兼容无 epistemic_graph 的旧存档）
                raw_core_mems = archive_data.get("core_memory_bank", [])
                self.core_memories = [CoreMemoryNode.from_dict(m) for m in raw_core_mems]

                if "epistemic_graph" in archive_data and archive_data["epistemic_graph"]:
                    self.epistemic_graph = PersonalEpistemicGraph.from_dict(
                        archive_data["epistemic_graph"],
                        fallback_profession=self.profession,
                        embedding_fn=self.retriever.embedding_fn,
                    )
                else:
                    self.epistemic_graph = PersonalEpistemicGraph(
                        profession=self.profession,
                        embedding_fn=self.retriever.embedding_fn,
                    )
                    self.epistemic_graph.sync_from_traits_and_memories(self.trait_list, self.core_memories)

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

                logger.info(f"Avatar [{self.character_name}] state and personality metadata successfully reloaded. okay")
            except Exception as e:
                logger.error(f"Critical error while loading avatar state for {self.character_name}: {e}")
                raise e
        self._last_turn_cache = None
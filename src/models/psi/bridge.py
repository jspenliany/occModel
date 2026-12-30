# filename: psi_bridge.py
from datetime import datetime
from typing import Optional
from src.models.psi.mood import MoodLayer
from src.models.psi.personality import PersonalityLayer
from src.models.psi.emotion_all import OCCEmotionLayer
from src.logger_singleton import logger


class PSI3DGlassBridge:
    def __init__(self, mbti_type: str, profession: str):
        self.p_layer = PersonalityLayer(mbti_type)
        raw_v = (self.p_layer.get_trait("E") * 0.5 + self.p_layer.get_trait("A") * 0.3 - self.p_layer.get_trait("N") * 0.35) * 1.2
        raw_a = self.p_layer.get_trait("E") * 0.8 + self.p_layer.get_trait("O") * 0.2 - 0.45
        init_v = max(-1.0, min(1.0, raw_v))
        init_a = max(-1.0, min(1.0, raw_a))
        self.m_layer = MoodLayer(self.p_layer.config,base_valence=init_v, base_arousal=init_a)
        self.e_layer = OCCEmotionLayer()

        # 习惯闭环累积器（Phase 3：双向人格可塑性——负向磨损 + 正向疗愈）
        self.anger_habit_counter = 0
        self.positive_healing_counter = 0
        self.plasticity_speed = 0.015

        # 标志当前环境是否属于极端困境
        self.in_hardship_flag = False

        self.profession = profession

    def set_environmental_hardship(self, flag: bool):
        """控制环境是否属于困境"""
        self.in_hardship_flag = flag

    def receive_user_stimulus(self, appraisal_data: dict, speaker_id: str = "unknown_stranger"):
        """外部事件输入触发"""
        logger.debug("receive_user_stimulus......begin")
        # 第一步：计算即时爆发（内部已挂载观念强化滤网）
        self.e_layer.calculate_occ_spikes(appraisal_data, self.p_layer, self.m_layer, speaker_id=speaker_id)

        # 第二步：【行为->习惯->观念的双向自循环（负向磨损 + 正向疗愈）】
        speaker_emotions = self.e_layer.get_emotions_for_speaker(speaker_id)
        active_anger = speaker_emotions.get("Anger", 0.0)
        active_distress = speaker_emotions.get("Distress", 0.0)
        active_gratitude = speaker_emotions.get("Gratitude", 0.0)
        active_joy = speaker_emotions.get("Joy", 0.0)

        if active_anger > 0.5 or active_distress > 0.5:
            self.anger_habit_counter += 1
            self.positive_healing_counter = 0
            if self.anger_habit_counter >= 3:
                logger.info(
                    f"[双向自循环-负向磨损] 持续承受高强度负面冲击 (Distress={active_distress:.2f}, Anger={active_anger:.2f})，触发防御性人格微调"
                )
                self.p_layer.dynamic_reshape_trait("A", -0.02)
                self.p_layer.dynamic_reshape_trait("N", 0.02)
                self.anger_habit_counter = 0
                self._recalculate_mood_baseline()
        elif (active_gratitude > 0.5 or active_joy > 0.5) and active_anger < 0.2 and active_distress < 0.2:
            self.positive_healing_counter += 1
            if self.positive_healing_counter >= 4:
                logger.info(
                    f"[双向自循环-正向疗愈] 持续获得稳定正向共鸣 (Gratitude={active_gratitude:.2f}, Joy={active_joy:.2f})，触发安全感修复微调"
                )
                self.p_layer.dynamic_reshape_trait("A", 0.015)
                self.p_layer.dynamic_reshape_trait("N", -0.015)
                self.positive_healing_counter = 0
                self.anger_habit_counter = 0
                self._recalculate_mood_baseline()
        # 第三步：【人际关系动态升温与磨损演化】
        self.p_layer.config.social_graph.evolve_relation_after_turn(
            user_id=speaker_id,
            speaker_emotions=speaker_emotions,
            trait_A=self.p_layer.get_trait("A"),
            trait_N=self.p_layer.get_trait("N"),
        )
        logger.debug("receive_user_stimulus...end")

    def update_system_clock(
        self,
        elapsed_minutes: Optional[float] = None,
        now: Optional[datetime] = None,
    ):
        """系统主时钟：基于真实物理时间 Δt 推进心境回归、差异化情绪指数衰减、信念转化以及困境结算"""
        active_hope = self.e_layer.active_emotions.get("Hope", 0.0)
        trait_N = self.p_layer.get_trait("N")
        trait_E = self.p_layer.get_trait("E")

        # 将当前的短期希望、困境状态与物理时间压入心情层，计算是否触发放弃
        self.m_layer.update_decay(
            current_hope=active_hope,
            in_hardship=self.in_hardship_flag,
            elapsed_minutes=elapsed_minutes,
            now=now,
        )
        self.e_layer.update_decay(
            elapsed_minutes=elapsed_minutes,
            now=now,
            trait_N=trait_N,
            trait_E=trait_E,
        )

    # === 🌟 核心新增需求：外界降维打击/权威权威书籍直击灵魂重塑接口 ===
    def trigger_paradigm_shift_event(self, target_trait: str, text: str, target_absolute_value: float):
        """
        供外部业务调用的特殊终极接口：
        当AI见到了崇拜的人或读到一本书，直接绕过习惯累积，瞬间颠覆反转底层核心观念。
        """
        logger.debug("trigger_paradigm_shift_event...begin")
        self.p_layer.paradigm_shift_by_external_source(
            target_trait=target_trait,
            trigger_text=text,
            force_value=target_absolute_value
        )
        # 颠覆后，由于内心的猛烈顿悟，重置中期心情层的基准与状态
        self.m_layer.valence = 0.5 if target_absolute_value >= 0.5 else -0.5
        self.m_layer.giving_up_rate = 0.0  # 顿悟瞬间清除一切放弃和摆烂心态
        self._recalculate_mood_baseline()
        logger.debug("trigger_paradigm_shift_event...end")

    def get_current_avatar_state(self, speaker_id: str = "unknown_stranger") -> dict:
        active_rel = self.p_layer.config.social_graph.get_relation(speaker_id)
        speaker_emotions = self.e_layer.get_emotions_for_speaker(speaker_id)
        ambivalent_emotions = self.e_layer.get_ambivalent_emotions(
            speaker_id=speaker_id,
            inh_cfg=getattr(self.p_layer.config, "mutual_inhibition", None),
        )
        external_lingering = self.e_layer.get_external_lingering_emotions(exclude_speaker_id=speaker_id)
        return {
            "profession": self.profession,
            "mbti": self.p_layer.mbti,
            "ocean_dna": {k: round(v, 3) for k, v in self.p_layer.ocean.items()},
            "mood_valence": round(self.m_layer.valence, 2),
            "mood_arousal": round(self.m_layer.arousal, 2),
            "competence": round(self.m_layer.competence, 2),
            "giving_up_rate": round(self.m_layer.giving_up_rate, 2),
            "faith_shield": round(self.m_layer.faith_shield, 2),
            "active_emotions": {k: round(v, 2) for k, v in speaker_emotions.items() if v > 0.0},
            "ambivalent_emotions": ambivalent_emotions,
            "external_lingering_emotions": external_lingering,
            "active_relationship": {
                "target_user_id": active_rel.target_user_id,
                "relation_type": active_rel.relation_type,
                "intimacy": round(active_rel.effective_intimacy, 3),
                "intimacy_baseline": round(active_rel.intimacy_baseline, 3),
                "relationship_stage": active_rel.relationship_stage,
                "trust_buffer": round(active_rel.trust_buffer or 0.0, 3),
                "resentment_scar": round(active_rel.resentment_scar, 3),
                "interaction_count": active_rel.interaction_count,
                "power_dynamic": active_rel.power_dynamic,
                "social_contract_lore": active_rel.social_contract_lore,
                "generation": getattr(active_rel, "generation", "peer"),
                "closeness": getattr(active_rel, "closeness", "normal"),
                "gender": getattr(active_rel, "gender", ""),
                "custom_label": getattr(active_rel, "custom_label", ""),
            }
        }

    def _recalculate_mood_baseline(self) -> None:
        """根据当前最新 OCEAN 基因重新计算心境层的长期回归基线"""
        raw_v = (
                        self.p_layer.get_trait("E") * 0.5
                        + self.p_layer.get_trait("A") * 0.3
                        - self.p_layer.get_trait("N") * 0.35
                ) * 1.2
        raw_a = self.p_layer.get_trait("E") * 0.8 + self.p_layer.get_trait("O") * 0.2 - 0.45
        self.m_layer.baseline_valence = max(-1.0, min(1.0, raw_v))
        self.m_layer.baseline_arousal = max(-1.0, min(1.0, raw_a))

    # 追加入 PSI3DGlassBridge中，实现全状态序列化
    def to_dict(self) -> dict:
        return {
            "profession": self.profession,
            "personality": self.p_layer.to_dict(),
            "mood": self.m_layer.to_dict(),
            "emotion": self.e_layer.to_dict(),
            "anger_habit_counter": self.anger_habit_counter,
            "positive_healing_counter": self.positive_healing_counter,
            "in_hardship_flag": self.in_hardship_flag
        }

    def force_sync_state(self, payload: dict):
        """
        🌟 核心补齐：将全量序列化字典/强同步Payload动态灌入现有引擎实例中
        实现深层网络的递归恢复，确保浮点数精度、计数器与标志位不丢失
        """
        try:
            # 1. 恢复宏观职业信息
            self.profession = payload.get("profession", self.profession)

            # 2. 恢复标志位与习惯演进计数器
            self.anger_habit_counter = payload.get("anger_habit_counter", self.anger_habit_counter)
            self.positive_healing_counter = payload.get("positive_healing_counter", self.positive_healing_counter)
            self.in_hardship_flag = payload.get("in_hardship_flag", self.in_hardship_flag)

            # 3. 递归驱动子层级的反序列化重载
            # 优先调用子层级类自带的 from_dict 进行重建挂载
            if "personality" in payload and hasattr(PersonalityLayer, "from_dict"):
                self.p_layer = PersonalityLayer.from_dict(payload["personality"])
            elif "ocean_dna" in payload and hasattr(self.p_layer, "ocean"):
                # 兜底扁平数据容错：如果外部只传了扁平的元数据，则直接强灌基因字典
                self.p_layer.ocean = payload["ocean_dna"]
                if "mbti" in payload:
                    self.p_layer.mbti = payload["mbti"]

            if "mood" in payload and hasattr(MoodLayer, "from_dict"):
                self.m_layer = MoodLayer.from_dict(payload["mood"], config=self.p_layer.config)

            if "emotion" in payload and hasattr(OCCEmotionLayer, "from_dict"):
                self.e_layer = OCCEmotionLayer.from_dict(payload["emotion"])

            logger.info("PSI3DGlassBridge successfully executed recursive force_sync_state.")
        except Exception as e:
            logger.error(f"Failed to force sync PSI3DGlassBridge state graph: {e}")
            raise e
    @classmethod
    def load_bridge(cls, state_dict: dict) -> 'PSI3DGlassBridge':
        bridge = cls.__new__(cls)
        bridge.profession = state_dict["profession"]
        bridge.p_layer = PersonalityLayer.from_dict(state_dict["personality"])
        bridge.m_layer = MoodLayer.from_dict(state_dict["mood"], config=bridge.p_layer.config)
        bridge.e_layer = OCCEmotionLayer.from_dict(state_dict["emotion"])
        bridge.anger_habit_counter = state_dict.get("anger_habit_counter", 0)
        bridge.positive_healing_counter = state_dict.get("positive_healing_counter", 0)
        bridge.in_hardship_flag = state_dict.get("in_hardship_flag", False)
        bridge.plasticity_speed = 0.015
        return bridge

from typing import Tuple, Dict, List,Optional, Any
from pydantic import BaseModel, Field

class TraitRangeConfig(BaseModel):
    # 🌟 核心重构：将基础 4 轴 8 种 MBTI 倾向全部改用显式语义属性名，彻底剥离与 OCEAN 键名的缩写冲突
    mbti_E: Tuple[float, float] = Field(default=(0.7, 0.9), description="外倾型 (Extraversion) 区间")
    mbti_I: Tuple[float, float] = Field(default=(0.1, 0.3), description="内倾型 (Introversion) 区间")

    mbti_N: Tuple[float, float] = Field(default=(0.7, 0.9), description="直觉型 (Openness) 区间 - 💡 绝不再与神经质 Neuroticism 撞车")
    mbti_S: Tuple[float, float] = Field(default=(0.1, 0.3), description="感觉型 (Closedness) 区间")

    mbti_F: Tuple[float, float] = Field(default=(0.7, 0.9), description="情感型 (Agreeableness) 区间")
    mbti_T: Tuple[float, float] = Field(default=(0.1, 0.3), description="思考型 (Disagreeableness) 区间")

    mbti_J: Tuple[float, float] = Field(default=(0.7, 0.9), description="独立型 (Conscientiousness) 区间")
    mbti_P: Tuple[float, float] = Field(default=(0.1, 0.3), description="感知型 (Unconscientiousness) 区间")

    # 身份尾缀区间
    mbti_A: Tuple[float, float] = Field(default=(0.05, 0.25), description="自我肯定型 (Low Neuroticism) 区间")
    mbti_T_suffix: Tuple[float, float] = Field(default=(0.7, 0.95), description="动荡型 (High Neuroticism) 区间")

    # 缺省兜底区间
    DEFAULT: Tuple[float, float] = Field(default=(0.4, 0.6), description="当MBTI字符非法时的中庸兜底区间")

class ThresholdConfig(BaseModel):
    """Configuration for baseline emotional thresholds"""
    base_multiplier: float = Field(..., description="基础阈值系数")
    ocean_trait: str = Field(..., description="关联的 OCEAN 人格特质键名 (O/C/E/A/N)")
    invert_trait: bool = Field(default=False, description="是否对人格特质执行反转计算 (1.0 - trait)")

class CompoundConfig(BaseModel):
    """Configuration for compound emotion coefficients"""
    base_offset: float = Field(default=1.0, description="基础偏移常数")
    ocean_trait: str = Field(..., description="关联的 OCEAN 人格特质键名")
    invert_trait: bool = Field(default=False, description="是否对人格特质执行反转计算")

class EmotionFormulaConfig(BaseModel):
    """Declarative setup for an OCC emotion's math pipeline"""
    threshold: ThresholdConfig = Field(..., description="阈值配置")
    personality_multipliers: list[CompoundConfig] = Field(
        default_factory=list,
        description="应用于原始刺激强度的所有人格加权系数列表"
    )

class OccEngineConfig(BaseModel):
    """Global configuration data for the OCC formula parser"""
    emotions: Dict[str, EmotionFormulaConfig] = Field(
        default_factory=lambda: {
            "Joy": EmotionFormulaConfig(
                threshold=ThresholdConfig(base_multiplier=0.18, ocean_trait="E", invert_trait=True),
                personality_multipliers=[CompoundConfig(base_offset=1.0, ocean_trait="E", invert_trait=False)]
            ),
            "Distress": EmotionFormulaConfig(
                threshold=ThresholdConfig(base_multiplier=0.21, ocean_trait="N", invert_trait=True),
                personality_multipliers=[CompoundConfig(base_offset=1.0, ocean_trait="N", invert_trait=False)]
            ),
            "Anger": EmotionFormulaConfig(
                threshold=ThresholdConfig(base_multiplier=0.27, ocean_trait="A", invert_trait=False),
                personality_multipliers=[
                    CompoundConfig(base_offset=1.5, ocean_trait="A", invert_trait=True),
                    CompoundConfig(base_offset=1.0, ocean_trait="N", invert_trait=False)
                ]
            ),
            "Remorse": EmotionFormulaConfig(
                threshold=ThresholdConfig(base_multiplier=0.22, ocean_trait="C", invert_trait=True),
                personality_multipliers=[
                    CompoundConfig(base_offset=1.0, ocean_trait="C", invert_trait=False),
                    CompoundConfig(base_offset=1.0, ocean_trait="N", invert_trait=False)
                ]
            )
        }
    )

class HopePrecipitationConfig(BaseModel):
    """Configuration governing how positive hope impacts internal resilience"""
    trigger_threshold: float = Field(default=0.4, description="高希望度沉淀门槛")
    competence_gain: float = Field(default=0.03, description="信念核心增长步长")
    faith_shield_multiplier: float = Field(default=0.5, description="希望转化为护盾的物理系数")
    max_faith_shield: float = Field(default=0.8, description="动态护盾充电上限")
    faith_shield_decay: float = Field(default=0.04, description="失去希望时护盾自然流失步长")

class HardshipResilienceConfig(BaseModel):
    """Settings managing state protection lines while navigating stressors"""
    min_faith_shield_active: float = Field(default=0.1, description="护盾抗性生效的最低残存阈值")
    min_competence_active: float = Field(default=0.6, description="即便无护盾，维持高抗压的底线信念")
    min_valence_active: float = Field(default=-0.1, description="维持高抗压的最低心情边界值")
    giving_up_suppression: float = Field(default=0.1, description="有信念时困境放弃意愿被压制的压制步长")
    valence_floor_protected: float = Field(default=-0.2, description="有护盾时保护的心情谷底低限")
    valence_absolute_bounds: Tuple[float, float] = Field(
        default=(-1.0, 1.0), description="愉悦度 (Valence) 的全系统绝对物理区间"
    )
    arousal_absolute_bounds: Tuple[float, float] = Field(
        default=(-1.0, 1.0), description="激活度 (Arousal) 的全系统绝对物理区间"
    )
    competence_absolute_bounds: Tuple[float, float] = Field(
        default=(0.0, 1.0), description="信念核心 (Competence) 的全系统绝对物理区间"
    )
    competence_wear_step: float = Field(
        default=0.005, description="护盾拦截伤害时，轻微磨损信心的步长"
    )
    mood_valence_impact_factor: float = Field(
        default=0.5, description="愉悦度 (Valence) 转化为基础过滤器系数的物理权重（原 0.5）"
    )
    mood_competence_offset: float = Field(
        default=1.2, description="信心核心 (Competence) 对负面感受缩减计算的基准偏移量（原 1.2）"
    )
    mood_giving_up_base_offset: float = Field(
        default=1.0, description="放弃意愿 (Giving-up Rate) 对负面感受二次暴击放大的基准偏移量（原 1.0）"
    )

class DespairCollapseConfig(BaseModel):
    """System degradation metrics for broken, unshielded agents during hardship"""
    giving_up_avalanche: float = Field(default=0.25, description="绝望后放弃意愿狂飙步长")
    competence_drain: float = Field(default=0.1, description="信心雪崩崩塌速度步长")
    valence_drain: float = Field(default=0.2, description="心情疯狂下坠的速度步长")
    valence_floor_unprotected: float = Field(default=-1.0, description="无护盾未受保护的心情极限谷底")

class RecoveryConfig(BaseModel):
    """Calm state calibration after leaving hostile environmental factors"""
    giving_up_recovery: float = Field(default=0.1, description="脱离困境后放弃意愿自然冷却复原速率")

class PsychologicalStateConfig(BaseModel):
    """Configuration data governing emotional baseline decay and internal belief vectors"""
    default_base_valence: float = Field(default=0.0, description="默认初始/基线愉悦度 (Valence)")
    default_base_arousal: float = Field(default=0.0, description="默认初始/基线激活度 (Arousal)")
    decay_rate: float = Field(default=0.05, description="[已弃用/仅兼容旧存档] 旧版步长衰减率")

    # 新增：接入 MoodLayer 的物理时间半衰期配置
    valence_half_life_minutes: float = Field(default=240.0, description="愉悦度 (Valence) 物理半衰期（分钟）")
    arousal_half_life_minutes: float = Field(default=90.0, description="激活度 (Arousal) 物理半衰期（分钟）")
    belief_step_minutes: float = Field(default=30.0, description="信念沉淀/困境结算的标准物理时间步长（分钟）")

    # 信念与放弃系统
    default_competence: float = Field(default=0.7, description="初始必胜信念核心（内在成就感满足度基准值）")
    initial_faith_shield: float = Field(default=0.0, description="初次启动时的动态坚韧护盾值")
    initial_giving_up_rate: float = Field(default=0.0, description="初次启动时的困境放弃意愿/摆烂度起点")
    hope_precipitation: HopePrecipitationConfig = Field(default_factory=HopePrecipitationConfig)
    hardship_resilience: HardshipResilienceConfig = Field(default_factory=HardshipResilienceConfig)
    despair_collapse: DespairCollapseConfig = Field(default_factory=DespairCollapseConfig)
    recovery: RecoveryConfig = Field(default_factory=RecoveryConfig)

class FactionWeightConfig(BaseModel):
    """【派系引力强度矩阵配置】"""
    trait_formula: List[Tuple[str, bool]] = Field(
        ...,
        description="格式: (大五人格标准特质名 'O'/'C'/'E'/'A'/'N', 是否执行 1.0 - trait 的反转计算)。"
    )

class DistortionEffectConfig(BaseModel):
    """【事件认知扭曲/暴击系数配置】"""
    pessimist: float = Field(..., description="多疑悲观派（Pessimist）的扭曲系数。")
    optimist: float = Field(..., description="盲目乐天派（Optimist）的扭曲系数。")
    detachment: float = Field(..., description="冷漠孤僻派（Detachment）的扭曲系数。")

class AttributionBiasConfig(BaseModel):
    """【归因偏误与责任内化配置】"""
    victim_blame_multiplier: float = Field(default=1.5, description="外部责备乘数")
    narcissist_self_shame_multiplier: float = Field(default=1.2, description="自我羞耻内化乘数")
    narcissist_external_blame_multiplier: float = Field(default=0.8, description="本能反向防御他人乘数")

class CognitiveFilterConfig(BaseModel):
    """【全局认知滤网声明式配置中心】"""
    factions: Dict[str, FactionWeightConfig] = Field(
        default_factory=lambda: {
            # 🌟 这里的 "N" 已经完全回归心理学正统：代表大五人格的 Neuroticism (神经质/焦虑不稳定性)
            "pessimist": FactionWeightConfig(trait_formula=[("N", False), ("A", True), ("E", True)]),
            "optimist": FactionWeightConfig(trait_formula=[("E", False), ("A", False), ("N", True)]),
            "victim": FactionWeightConfig(trait_formula=[("N", False), ("A", True), ("O", True)]),
            "detachment": FactionWeightConfig(trait_formula=[("E", True), ("N", True), ("A", True)]),
            "narcissist": FactionWeightConfig(trait_formula=[("C", False), ("A", True), ("N", False)]),
        },
        description="系统内置的五大核心精神派系特征连乘链公式配置。"
    )

    good_event_distortion: DistortionEffectConfig = Field(
        default_factory=lambda: DistortionEffectConfig(pessimist=0.4, optimist=1.5, detachment=0.1)
    )
    bad_event_distortion: DistortionEffectConfig = Field(
        default_factory=lambda: DistortionEffectConfig(pessimist=2.0, optimist=0.2, detachment=0.1)
    )
    attribution_bias: AttributionBiasConfig = Field(default_factory=AttributionBiasConfig)
    criticism_pessimist_multiplier: float = Field(default=2.0)
    criticism_detachment_multiplier: float = Field(default=0.1)


class RelationalProfile(BaseModel):
    """独立且可动态演化的人际关系契约配置（支持升温晋升、缓冲抗震与心寒决裂）"""
    target_user_id: str = Field(..., description="对话者ID")
    relation_type: str = Field(
        ...,
        description="关系类型: 'spouse'/'parent'/'child'/'colleague' (结构身份) 或 'stranger'/'acquaintance'/'friend'/'confidant'/'hostile' (动态社交身份)"
    )
    intimacy_baseline: float = Field(default=0.8, description="初始亲密度锚点 [-1.0, 1.0]")
    current_intimacy: Optional[float] = Field(
        default=None, description="实时动态亲密度 [-1.0, 1.0]；缺省时自动对齐 intimacy_baseline"
    )
    trust_buffer: Optional[float] = Field(
        default=None, description="情感存款缓冲垫 [0.0, 1.0]：吸收日常轻微摩擦，耗尽后直接磨损亲密度"
    )
    resentment_scar: float = Field(
        default=0.0, ge=0.0, le=1.0, description="累积心寒裂痕 [0.0, 1.0]：重度背叛留下的伤疤，封锁恢复上限"
    )
    interaction_count: int = Field(default=0, ge=0, description="与该用户的累计交互回合数")
    relationship_stage: str = Field(
        default="",
        description="关系阶段: 'bonded' | 'warming' | 'neutral' | 'strained' | 'estranged' | 'ruptured'"
    )
    emotional_vulnerability: float = Field(default=1.5, description="情感易伤乘数")
    power_dynamic: str = Field(default="equal", description="权力结构: 'equal' | 'superior' | 'subordinate'")
    social_contract_lore: str = Field(..., description="这段关系的专属行为契约描述")

    def __init__(self, **data):
        super().__init__(**data)
        if self.current_intimacy is None:
            self.current_intimacy = max(-1.0, min(1.0, float(self.intimacy_baseline)))
        else:
            self.current_intimacy = max(-1.0, min(1.0, float(self.current_intimacy)))

        if self.trust_buffer is None:
            self.trust_buffer = round(max(0.05, min(0.65, max(0.0, self.current_intimacy) * 0.6)), 3)
        else:
            self.trust_buffer = max(0.0, min(1.0, float(self.trust_buffer)))

        if not self.relationship_stage:
            self.refresh_stage_and_role()

    @property
    def effective_intimacy(self) -> float:
        return self.current_intimacy if self.current_intimacy is not None else self.intimacy_baseline

    def refresh_stage_and_role(self) -> None:
        cur = self.effective_intimacy
        fixed_kinship_or_org = {
            "spouse", "parent", "child", "sibling", "family", "immediate_family",
            "relative", "colleague", "boss", "leader", "subordinate", "alumni", "comrade",
        }
        if self.relation_type in fixed_kinship_or_org:
            # 固定亲属/职场身份：身份不改名，情感阶段发生冷战 -> 心寒疏离 -> 彻底决裂相变
            if cur <= -0.30:
                self.relationship_stage = "ruptured"
            elif cur < 0.30 and self.intimacy_baseline >= 0.50:
                self.relationship_stage = "estranged"
            elif cur < 0.62 and self.intimacy_baseline >= 0.65:
                self.relationship_stage = "strained"
            elif cur >= 0.70:
                self.relationship_stage = "bonded"
            elif cur <= -0.15:
                self.relationship_stage = "estranged"
            else:
                self.relationship_stage = "neutral"
        else:
            # 动态社交身份：stranger <-> acquaintance <-> friend <-> confidant 或坠入 hostile
            if cur <= -0.45:
                self.relation_type, self.relationship_stage, self.emotional_vulnerability = "hostile", "ruptured", 1.0
            elif cur <= -0.15:
                self.relation_type, self.relationship_stage, self.emotional_vulnerability = "stranger", "estranged", 1.0
            elif cur < 0.22:
                self.relation_type, self.relationship_stage, self.emotional_vulnerability = "stranger", "neutral", 1.0
            elif cur < 0.50:
                self.relation_type, self.relationship_stage, self.emotional_vulnerability = "acquaintance", "warming", 1.15
            elif cur < 0.78:
                self.relation_type, self.relationship_stage, self.emotional_vulnerability = "friend", "warming", 1.35
            else:
                self.relation_type, self.relationship_stage, self.emotional_vulnerability = "confidant", "bonded", 1.65

RELATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "stranger": {
        "intimacy": 0.0, "vuln": 1.0, "power": "equal",
        "lore": "陌生路人。保持正常的社交边界、礼貌距离与默认防备。",
    },
    "colleague": {
        "intimacy": 0.25, "vuln": 1.1, "power": "equal",
        "lore": "职场同事。以工作协作为主，保持成年人职场分寸，不轻易交浅言深。",
    },
    "leader": {
        "intimacy": 0.15, "vuln": 1.2, "power": "superior",
        "lore": "职场领导/上级。保持职业尊重与情绪克制，避免当面顶撞。",
    },
    "friend": {
        "intimacy": 0.65, "vuln": 1.4, "power": "equal",
        "lore": "私交不错的朋友。说话轻松自然，可以适度调侃和分享真实想法。",
    },
    "alumni": {
        "intimacy": 0.40, "vuln": 1.2, "power": "equal",
        "lore": "同校校友。因共同的求学背景带有天然亲切感，交流比普通熟人更放松。",
    },
    "comrade": {
        "intimacy": 0.75, "vuln": 1.6, "power": "equal",
        "lore": "一起经历过历练的战友。信任基础深厚，说话直爽仗义、不绕弯子。",
    },
    "relative": {
        "intimacy": 0.35, "vuln": 1.15, "power": "equal",
        "lore": "普通亲戚。带有血缘/姻亲纽带，平时注重人情礼数与恰当分寸。",
    },
    "immediate_family": {
        "intimacy": 0.85, "vuln": 1.8, "power": "equal",
        "lore": "直属亲戚/至亲家人。血脉与生活深度绑定，说话无需客套，但彼此的冷漠或指责也最伤人。",
    },
}

GENERATION_POWER_MAP = {
    "elder": ("superior", "对方是你的长辈，称呼与语气需保持基本敬重与克制。"),
    "peer": ("equal", "双方为平辈，平等自然交流即可。"),
    "junior": ("subordinate", "对方是你的晚辈，语气可带一点长辈的关照、务实引导或包容。"),
}

CLOSENESS_OFFSET_MAP = {
    "distant": (-0.25,"平时联系不多或关系疏远，交流保持一定客气和分寸"),
    "normal": (0.0,""),
    "close": (0.2,"平时走动频繁，关系很热络，说话更随行放松"),
    "intimate": (0.35,"极度信任彼此，说话剋毫无顾忌，直来直去")
}

def build_relational_profile(
    user_id: str,
    relation_type: str = "stranger",
    generation: str = "peer",
    gender: str = "",
    custom_label: str = "",
    closeness: str = "normal",
    intimacy_baseline: Optional[float] = None,
    emotional_vulnerability: Optional[float] = None,
    power_dynamic: Optional[str] = None,
    social_contract_lore: Optional[str] = None,
) -> RelationalProfile:
    rel_key = (relation_type or "stranger").lower().strip()
    gen_key = (generation or "peer").lower().strip()
    closeness_key = (closeness or "normal").lower().strip()

    preset = RELATION_PRESETS.get(rel_key, RELATION_PRESETS["stranger"])
    gen_power, gen_hint = GENERATION_POWER_MAP.get(gen_key, GENERATION_POWER_MAP["peer"])
    c_offset, c_hint = CLOSENESS_OFFSET_MAP.get(closeness_key, (0.0, ""))

    # 权力结构优先级：显式传入 > leader/boss 强制上位 > 辈分推导 > 预设默认
    if power_dynamic:
        final_power = power_dynamic
    elif rel_key in ("leader", "boss"):
        final_power = "superior"
    else:
        final_power = gen_power if gen_key in ("elder", "junior") else preset["power"]

    #亲密度优先级 显示传入数值 > 关系预设 + 亲疏档位偏移（钳制在[-1.0, 1.0]）
    if intimacy_baseline is not None:
        final_intimacy = intimacy_baseline
    else:
        final_intimacy = round(max(-1.0, min(1.0, preset["intimacy"] + c_offset)), 3)

    # 拼装包含称呼、性别、辈分的完整契约描述
    meta_tags = []
    if custom_label:
        meta_tags.append(f"具体称呼/身份: {custom_label}")
    if gender:
        meta_tags.append(f"对方性别: {gender}")
    meta_prefix = f"（{'，'.join(meta_tags)}）" if meta_tags else ""

    final_lore = social_contract_lore or f"{preset['lore']}{meta_prefix} {gen_hint}{c_hint}".strip()

    return RelationalProfile(
        target_user_id=user_id,
        relation_type=rel_key,
        intimacy_baseline=final_intimacy,
        emotional_vulnerability=(
            emotional_vulnerability if emotional_vulnerability is not None else preset["vuln"]
        ),
        power_dynamic=final_power,
        social_contract_lore=final_lore,
    )

class SocialGraphConfig(BaseModel):
    """全局社交关系图谱管理中心（支持具体陌生人自动建档与关系动态演化）"""
    ANONYMOUS_SPEAKER_IDS: Tuple[str, ...] = ("", "unknown_stranger", "anonymous", "none")

    relationships: Dict[str, RelationalProfile] = Field(default_factory=dict)
    default_stranger_profile: RelationalProfile = Field(
        default_factory=lambda: RelationalProfile(
            target_user_id="unknown_stranger",
            relation_type="stranger",
            intimacy_baseline=0.0,
            current_intimacy=0.0,
            trust_buffer=0.05,
            resentment_scar=0.0,
            relationship_stage="neutral",
            emotional_vulnerability=1.0,
            power_dynamic="equal",
            social_contract_lore="普通社交关系或陌生人。保持正常的社交边界、礼貌距离或默认防备。"
        )
    )

    def _is_anonymous(self, user_id: str) -> bool:
        uid = (user_id or "").strip()
        return uid.lower() in self.ANONYMOUS_SPEAKER_IDS

    def get_relation(self, user_id: str, auto_create: bool = True) -> RelationalProfile:
        """
        🌟 核心升级：
        - 匿名 'unknown_stranger' 返回只读默认兜底（不污染 relationships）；
        - 传入具体外部 speaker_id 且未登记时，自动派生一份独立 stranger 档案写入 relationships！
        """
        uid = (user_id or "").strip()
        if self._is_anonymous(uid):
            return self.default_stranger_profile

        if uid in self.relationships:
            return self.relationships[uid]

        if not auto_create:
            return self.default_stranger_profile

        spawned_profile = RelationalProfile(
            target_user_id=uid,
            relation_type="stranger",
            intimacy_baseline=self.default_stranger_profile.intimacy_baseline,
            current_intimacy=self.default_stranger_profile.intimacy_baseline,
            trust_buffer=0.05,
            resentment_scar=0.0,
            interaction_count=0,
            relationship_stage="neutral",
            emotional_vulnerability=self.default_stranger_profile.emotional_vulnerability,
            power_dynamic=self.default_stranger_profile.power_dynamic,
            social_contract_lore=(
                f"初识交互对象 ({uid})。初始保持正常的陌生人社交边界与礼貌距离；"
                f"随着持续互动共鸣可自然熟络升温，若遭遇冒犯背叛则会疏远防备。"
            ),
        )
        self.relationships[uid] = spawned_profile
        return spawned_profile

    def register_relation(self, profile: RelationalProfile) -> None:
        self.relationships[profile.target_user_id] = profile

    def evolve_relation_after_turn(
        self,
        user_id: str,
        speaker_emotions: Dict[str, float],
        trait_A: float = 0.5,
        trait_N: float = 0.5,
    ) -> Optional[RelationalProfile]:
        uid = (user_id or "").strip()
        if self._is_anonymous(uid):
            return None

        profile = self.get_relation(uid, auto_create=True)
        profile.interaction_count += 1

        pos_signal = max(
            speaker_emotions.get("Gratitude", 0.0),
            speaker_emotions.get("Admiration", 0.0) * 0.85,
            speaker_emotions.get("Liking", 0.0) * 0.80,
            speaker_emotions.get("Happy_For", 0.0) * 0.65,
            speaker_emotions.get("Joy", 0.0) * 0.50,
        )
        neg_signal = max(
            speaker_emotions.get("Anger", 0.0),
            speaker_emotions.get("Reproach", 0.0) * 0.90,
            speaker_emotions.get("Disliking", 0.0) * 0.85,
            speaker_emotions.get("Resentment", 0.0) * 0.80,
        )

        cur_intimacy = profile.effective_intimacy
        buffer_val = profile.trust_buffer if profile.trust_buffer is not None else 0.05

        if neg_signal >= 0.20 and neg_signal >= pos_signal:
            neg_sensitivity = (0.85 + 0.50 * trait_N) * (1.20 - 0.40 * trait_A)
            if neg_signal < 0.45:
                # 轻度摩擦优先由 trust_buffer 吸收
                buffer_cost = neg_signal * 0.18
                if buffer_val >= buffer_cost:
                    profile.trust_buffer = round(buffer_val - buffer_cost, 4)
                    intimacy_loss = neg_signal * 0.02 * neg_sensitivity
                else:
                    overflow = buffer_cost - buffer_val
                    profile.trust_buffer = 0.0
                    intimacy_loss = (neg_signal * 0.02 + overflow * 0.60) * neg_sensitivity
            else:
                # 重度伤害击穿缓冲，结合 emotional_vulnerability 大幅扣减亲密度并沉淀伤疤
                profile.trust_buffer = round(max(0.0, buffer_val - neg_signal * 0.35), 4)
                vuln_factor = profile.emotional_vulnerability if cur_intimacy >= 0.40 else 1.0
                intimacy_loss = (
                    neg_signal * 0.12 * neg_sensitivity * vuln_factor * (1.0 - 0.30 * profile.trust_buffer)
                )
                scar_gain = (neg_signal - 0.40) * 0.08 * neg_sensitivity * (
                    1.25 if profile.intimacy_baseline >= 0.60 else 0.75
                )
                profile.resentment_scar = round(min(1.0, profile.resentment_scar + scar_gain), 4)

            max_ceiling = max(-1.0, 1.0 - 0.85 * profile.resentment_scar)
            profile.current_intimacy = round(max(-1.0, min(max_ceiling, cur_intimacy - intimacy_loss)), 4)

        elif pos_signal >= 0.20 and neg_signal < 0.20:
            pos_warmth = max(0.35, 0.65 + 0.60 * trait_A - 0.20 * trait_N)
            profile.trust_buffer = round(min(0.80, buffer_val + pos_signal * 0.08 * pos_warmth), 4)
            if pos_signal >= 0.70 and profile.resentment_scar > 0.0:
                profile.resentment_scar = round(max(0.0, profile.resentment_scar - 0.008), 4)

            max_ceiling = max(-1.0, 1.0 - 0.85 * profile.resentment_scar)
            headroom = max(0.08, max_ceiling - cur_intimacy) if cur_intimacy >= 0.0 else 1.0
            intimacy_gain = pos_signal * 0.07 * pos_warmth * headroom
            profile.current_intimacy = round(max(-1.0, min(max_ceiling, cur_intimacy + intimacy_gain)), 4)

        profile.refresh_stage_and_role()
        return profile

class MutualInhibitionConfig(BaseModel):
    """【拮抗情绪相互抑制与混合矛盾态配置】"""
    incoming_spark_suppression: float = Field(
        default=0.45,
        description="新爆发情绪对其反向拮抗旧情绪的即时冲抵系数"
    )
    dominant_drag_ratio: float = Field(
        default=0.25,
        description="占优情绪受到残余反向情绪拖累的衰减系数"
    )
    subordinate_inhibition_ratio: float = Field(
        default=0.65,
        description="弱势反向情绪被占优情绪侧向抑制的压制系数"
    )
    ambivalence_gap_threshold: float = Field(
        default=0.20,
        description="判定正反拮抗情绪旗鼓相当（触发爱恨交织/悲喜交加矛盾态）的最大分差阈值"
    )
    ambivalence_min_intensity: float = Field(
        default=0.22,
        description="触发混合矛盾情绪态的最低单边强度门槛"
    )
    ambivalence_mutual_damping: float = Field(
        default=0.20,
        description="处于势均力敌矛盾拉扯态时，正反双方的相互内耗阻尼系数"
    )


class EngineConfig(BaseModel):
    """全局数字人情感引擎声明式配置中心"""
    mbti_ranges: TraitRangeConfig = Field(default_factory=TraitRangeConfig)
    occ_engine: OccEngineConfig = Field(default_factory=OccEngineConfig)
    psychological_state: PsychologicalStateConfig = Field(default_factory=PsychologicalStateConfig)
    cognitive_filter: CognitiveFilterConfig = Field(default_factory=CognitiveFilterConfig)
    mutual_inhibition: MutualInhibitionConfig = Field(default_factory=MutualInhibitionConfig)
    # 将社交关系图谱接入全局配置中心
    social_graph: SocialGraphConfig = Field(default_factory=SocialGraphConfig)

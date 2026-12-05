# filename: mood.py
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo
from src.models.psi.engine_config import EngineConfig

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _now_shanghai() -> datetime:
    return datetime.now(SHANGHAI_TZ).replace(microsecond=0)


class MoodLayer:
    """
    动态心境层（Phase 1 升级版）：
    1. 维护中期心境平衡 (Valence, Arousal)，基于真实物理时间按指数衰减向基线回归。
    2. 融合 PSI 必胜信念与“困境放弃意愿”控制。
    3. 提供双极有界心境乘数 (get_negative_mood_multiplier / get_positive_mood_multiplier)，
       彻底消除极端低谷态下正向情绪符号反转的风险。
    """

    def __init__(
        self,
        config: EngineConfig,
        base_valence: float = None,
        base_arousal: float = None,
        initial_time: Optional[datetime] = None,
    ):
        self.config = config
        state_cfg = config.psychological_state
        # 计算基线与当前情感维度（优先使用显式传递的入参，无入参时动态读取配置项）
        self.baseline_valence = base_valence if base_valence is not None else state_cfg.default_base_valence
        self.baseline_arousal = base_arousal if base_arousal is not None else state_cfg.default_base_arousal
        self.valence = self.baseline_valence
        self.arousal = self.baseline_arousal
        # 保留配置衰减率（作为无物理时间推进时的兜底参数）与物理时间半衰期（分钟）
        self.decay_rate = state_cfg.decay_rate
        self.valence_half_life_minutes: float = 240.0
        self.arousal_half_life_minutes: float = 90.0
        self.last_updated_at: datetime = initial_time or _now_shanghai()

        # === 🌟 核心升级：信念与放弃系统 ===
        self.competence = state_cfg.default_competence  # 必胜信念核心（内在成就感满足度）
        self.faith_shield = state_cfg.initial_faith_shield  # 动态坚韧护盾
        self.giving_up_rate = state_cfg.initial_giving_up_rate  # 困境放弃意愿/崩溃度 [0.0, 1.0]，1.0 代表彻底放弃、摆烂

    def update_decay(
        self,
        current_hope: float,
        in_hardship: bool,
        elapsed_minutes: Optional[float] = None,
        now: Optional[datetime] = None,
    ):
        """
        主时钟 Tick：
        1. 基于真实物理时间差 Δt 执行指数向基线回归（若未显式传入 Δt，则按 now - last_updated_at 计算）；
        2. 计算中期信念的沉淀/消耗，以及无信念者在困境中的放弃速度。
        """
        current_dt = now or _now_shanghai()
        if elapsed_minutes is not None:
            minutes = max(0.0, float(elapsed_minutes))
            current_dt = self.last_updated_at + timedelta(minutes=minutes)
        else:
            minutes = max(0.0, (current_dt - self.last_updated_at).total_seconds() / 60.0)
        self.last_updated_at = current_dt

        if minutes > 0.0:
            v_factor = 0.5 ** (minutes / max(1.0, self.valence_half_life_minutes))
            a_factor = 0.5 ** (minutes / max(1.0, self.arousal_half_life_minutes))
            self.valence = self.baseline_valence + (self.valence - self.baseline_valence) * v_factor
            self.arousal = self.baseline_arousal + (self.arousal - self.baseline_arousal) * a_factor

        state_cfg = self.config.psychological_state
        hope_cfg = state_cfg.hope_precipitation
        res_cfg = state_cfg.hardship_resilience
        col_cfg = state_cfg.despair_collapse
        rec_cfg = state_cfg.recovery

        # 信念沉淀机制
        if current_hope > hope_cfg.trigger_threshold:
            self.competence = min(1.0, self.competence + hope_cfg.competence_gain)
            self.faith_shield = min(hope_cfg.max_faith_shield, self.faith_shield + current_hope * hope_cfg.faith_shield_multiplier)
        else:
            self.faith_shield = max(0.0, self.faith_shield - hope_cfg.faith_shield_decay)

        # 🌟 核心机制：有信念 vs 无信念在困境中的分化
        if in_hardship:
            has_active_shield = self.faith_shield > res_cfg.min_faith_shield_active
            has_inner_confidence = self.competence > res_cfg.min_competence_active and self.valence > res_cfg.min_valence_active
            # 只有当坚韧护盾尚存(>0.1)，或者内心极度自信且目前心情还没彻底绝望时，才能坚持
            if has_active_shield or has_inner_confidence:
                # 【有信念/有护盾】：在困境中，放弃意愿被强力压制
                self.giving_up_rate = max(0.0, self.giving_up_rate - res_cfg.giving_up_suppression)
                self.valence = max(res_cfg.valence_floor_protected, self.valence)  # 锁住心情低谷
            else:
                # 【没有信念/护盾耗尽且心情绝望】：放弃意愿开始狂飙，信心也随之雪崩
                self.giving_up_rate = min(1.0, self.giving_up_rate + col_cfg.giving_up_avalanche)
                self.competence = max(0.0, self.competence - col_cfg.competence_drain)  # 信心发生雪崩
                self.valence = max(col_cfg.valence_floor_unprotected, self.valence - col_cfg.valence_drain)  # 心情疯狂下坠
        else:
            # 退出困境后，放弃意愿缓慢平复
            self.giving_up_rate = max(0.0, self.giving_up_rate - rec_cfg.giving_up_recovery)

    def apply_physiological_impact(self, delta_v: float, delta_a: float):
        """外部直接打击：由于信念护盾的存在，可以拦截伤害"""
        hardship_cfg = self.config.psychological_state.hardship_resilience

        # 🌟 从持有的 config 中动态解构 Tuple 绝对边界
        v_min, v_max = hardship_cfg.valence_absolute_bounds
        a_min, a_max = hardship_cfg.arousal_absolute_bounds
        c_min, _ = hardship_cfg.competence_absolute_bounds

        if delta_v < 0:
            if self.faith_shield > 0:
                # 护盾按百分比吸收、冲抵痛苦
                mitigated_loss = delta_v * (1.0 - self.faith_shield)
                self.valence = max(v_min, min(v_max, self.valence + mitigated_loss))
                self.competence = max(c_min, self.competence - hardship_cfg.competence_wear_step)
            else:
                # 毫无防护，肉身接下打击，并受到放弃率的二次暴击放大
                amplified_loss = delta_v * (1.0 + self.giving_up_rate)
                self.valence = max(v_min, min(v_max, self.valence + amplified_loss))
        elif delta_v > 0:
            # 正向刺激：绝望摆烂时（giving_up_rate 越高）对好事越麻木，最多钝化 50%
            dampened_gain = delta_v * (1.0 - 0.5 * self.giving_up_rate)
            self.valence = max(v_min, min(v_max, self.valence + dampened_gain))

        self.arousal = max(a_min, min(a_max, self.arousal + delta_a))

    def get_negative_mood_multiplier(self) -> float:
        """
        有界负向情绪放大乘数 ∈ [0.40, 2.20]：
        心情越差、信心越低、放弃意愿越高，负面刺激越容易破防。
        """
        raw = (
            (1.0 - 0.35 * self.valence)
            * (1.15 - 0.40 * self.competence)
            * (1.0 + 0.50 * self.giving_up_rate)
        )
        return max(0.40, min(2.20, raw))

    def get_positive_mood_multiplier(self) -> float:
        """
        有界正向情绪增益乘数 ∈ [0.25, 1.60]：
        心情越好、信心越足，正向情绪越容易放大；绝望摆烂时对好事钝化但绝不翻负。
        """
        raw = (
            (1.0 + 0.30 * self.valence)
            * (0.70 + 0.40 * self.competence)
            * (1.0 - 0.50 * self.giving_up_rate)
        )
        return max(0.25, min(1.60, raw))

    def get_mood_multiplier(self) -> float:
        """向后兼容接口：返回有界负向情绪放大乘数"""
        return self.get_negative_mood_multiplier()

    # 追加入 mood.py 的 MoodLayer 类中
    def to_dict(self) -> dict:
        return {
            "baseline_valence": self.baseline_valence,
            "baseline_arousal": self.baseline_arousal,
            "valence": self.valence,
            "arousal": self.arousal,
            "decay_rate": self.decay_rate,
            "valence_half_life_minutes": self.valence_half_life_minutes,
            "arousal_half_life_minutes": self.arousal_half_life_minutes,
            "last_updated_at": self.last_updated_at.isoformat(),
            "competence": self.competence,
            "faith_shield": self.faith_shield,
            "giving_up_rate": self.giving_up_rate,
        }

    @classmethod
    def from_dict(cls, data: dict, config: EngineConfig = None) -> 'MoodLayer':
        instance = cls.__new__(cls)

        # 1. 优先挂载外部传入的共享 config 实例；其次从序列化快照还原；最后兜底默认配置
        if config is not None:
            instance.config = config
        elif "config" in data and data["config"]:
            instance.config = (
                EngineConfig.model_validate(data["config"])
                if hasattr(EngineConfig, "model_validate")
                else EngineConfig(**data["config"])
            )
        else:
            instance.config = EngineConfig()

        # 2. 初始化时间衰减默认字段（兼容旧存档）
        instance.valence_half_life_minutes = 240.0
        instance.arousal_half_life_minutes = 90.0
        instance.last_updated_at = _now_shanghai()

        # 3. 还原心境数值状态（跳过已单独处理的 config 键，避免被覆盖为原始 dict）
        for key, value in data.items():
            if key == "config":
                continue
            if key == "last_updated_at":
                if isinstance(value, str):
                    try:
                        parsed = datetime.fromisoformat(value)
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=SHANGHAI_TZ)
                        instance.last_updated_at = parsed
                    except ValueError:
                        instance.last_updated_at = _now_shanghai()
                elif isinstance(value, datetime):
                    instance.last_updated_at = value
                continue
            setattr(instance, key, value)

        return instance
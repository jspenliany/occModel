from dataclasses import dataclass
from typing import Any, Dict


def _clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(val)))


@dataclass
class DisplayStrategy:
    """表里分离外显表达策略与拟真回复节律建议"""
    masking_level: float             # 社交掩饰度 [0.0, 0.95]
    strategy_code: str               # POLITE_RESTRAINT | GUARDED_CANDOR | UNGUARDED_AUTHENTIC
    outer_directive: str             # 注入回复 System Prompt 的外显行为指令
    suggested_delay_seconds: float   # 建议模拟回复延迟（秒），供前端/聊天机器人还原打字节律
    bubble_mode: str                 # single_short | multi_bubble | dense_paragraph


class DisplayRuleCalculator:
    """
    Phase 3 表里分离表达引擎 (Social Display Rules)：
    根据当前说话人亲密度、权力结构、关系阶段、OCEAN 基因、心境唤醒度与情绪峰值，
    将“内心真实感受 (Inner Feeling)”映射为“外显社交面具与说话策略 (Outer Expression)”。
    """

    POWER_BONUS_MAP = {
        "superior": 0.30,      # 面对上级/长辈：显著增强社交掩饰与克制
        "equal": 0.0,
        "subordinate": -0.10,  # 面对下属/晚辈：掩饰度略低
    }

    @classmethod
    def compute(cls, avatar_state: Dict[str, Any]) -> DisplayStrategy:
        rel = avatar_state.get("active_relationship") or {}
        intimacy = float(rel.get("intimacy", 0.0))
        power = str(rel.get("power_dynamic", "equal")).lower()
        stage = str(rel.get("relationship_stage", "neutral")).lower()

        ocean = avatar_state.get("ocean_dna") or {}
        trait_A = float(ocean.get("A", 0.5))
        trait_E = float(ocean.get("E", 0.5))
        arousal = float(avatar_state.get("mood_arousal", 0.0))
        valence = float(avatar_state.get("mood_valence", 0.0))
        active_emos = avatar_state.get("active_emotions") or {}

        max_emo = max((float(v) for v in active_emos.values()), default=0.0)

        # 1. 计算社交掩饰度 masking_level ∈ [0.0, 0.95]
        # 亲密度越低、对方权力越高、自身宜人性越高 -> 越懂得克制掩饰；高唤醒/极端情绪会冲破面具
        intimacy_factor = (1.0 - max(-0.2, intimacy)) * 0.40
        power_bonus = cls.POWER_BONUS_MAP.get(power, 0.0)
        agreeable_bonus = trait_A * 0.20
        arousal_breakthrough = max(0.0, arousal) * 0.25 + max(0.0, max_emo - 0.75) * 0.40

        masking_level = round(
            _clamp(intimacy_factor + power_bonus + agreeable_bonus - arousal_breakthrough, 0.0, 0.95),
            3,
        )

        # 2. 路由外显表达策略
        if masking_level >= 0.65:
            strategy_code = "POLITE_RESTRAINT"
            if power == "superior":
                outer_directive = (
                    f"[HIGH SOCIAL MASKING ({masking_level:.2f}) - POLITE RESTRAINT]: "
                    "Keep your inner frustration, annoyance, or vulnerability strictly concealed behind professional "
                    "or respectful composure. NEVER lash out or argue rudely with a superior/elder; instead, leak your "
                    "true state only through slightly shorter replies, cooler formality, or pragmatic deflection."
                )
            else:
                outer_directive = (
                    f"[HIGH SOCIAL MASKING ({masking_level:.2f}) - POLITE RESTRAINT]: "
                    "Maintain clear social boundaries and surface composure. Do NOT dump raw inner emotions onto a "
                    "distant interlocutor; signal discomfort or distance subtly through brief, reserved, or polite phrasing."
                )
        elif masking_level >= 0.30:
            strategy_code = "GUARDED_CANDOR"
            outer_directive = (
                f"[MODERATE MASKING ({masking_level:.2f}) - GUARDED CANDOR]: "
                "You may let your genuine mood and mild friction show naturally, using dry humor, measured honesty, "
                "or restrained pushback—while still preserving adult composure and avoiding theatrical meltdowns."
            )
        else:
            strategy_code = "UNGUARDED_AUTHENTIC"
            if intimacy >= 0.65 and stage not in ("estranged", "ruptured"):
                outer_directive = (
                    f"[LOW MASKING ({masking_level:.2f}) - UNGUARDED INTIMACY]: "
                    "Drop your social armor with this close person. Express your real feelings directly—whether "
                    "affectionate teasing, blunt grumbling, quiet vulnerability, or openly venting about external stress."
                )
            else:
                outer_directive = (
                    f"[LOW MASKING ({masking_level:.2f}) - UNFILTERED BREAKTHROUGH]: "
                    "Your emotional arousal has breached your usual composure. Speak bluntly and unfiltered, letting "
                    "your genuine frustration, sharp refutation, or raw enthusiasm come straight through."
                )

        # 3. 拟真回复节律与延迟估算（高疲劳/低唤醒/冷战时回复更慢，兴奋/争执时更快）
        base_delay = 2.8 - 0.8 * trait_E - 1.2 * arousal
        if stage in ("strained", "estranged", "ruptured") or valence <= -0.5:
            base_delay += 1.5
        suggested_delay = round(_clamp(base_delay, 0.8, 8.0), 2)

        if max_emo > 0.65 and masking_level < 0.45:
            bubble_mode = "dense_paragraph"
        elif masking_level >= 0.65 and valence < 0:
            bubble_mode = "single_short"
        else:
            bubble_mode = "multi_bubble"

        return DisplayStrategy(
            masking_level=masking_level,
            strategy_code=strategy_code,
            outer_directive=outer_directive,
            suggested_delay_seconds=suggested_delay,
            bubble_mode=bubble_mode,
        )

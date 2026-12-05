from typing import Any, Dict, List, Sequence, Tuple

from src.models.memory.memory_node import CoreMemoryNode
from src.models.psi.trait import build_default_occ_sensitivity


def _clamp(val: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, float(val)))


class DynamicOCCModulator:
    """
    Phase 2 动态 OCC 参数调制管线（Level 1 特质敏感度 + Level 2 情感记忆唤起）：
    与 CognitiveAppraiser 的 Level 3 (PSI 内生动机调制) 和 OCCEmotionLayer 的 Level 4 (归一化认知滤网)
    共同构成完整的四级动态 OCC 调制架构。

    纯数学计算、零额外 LLM 开销、严格有界且附带完整可观测 Trace。
    """

    TRAIT_MATCH_THRESHOLD: float = 0.25
    MEMORY_RELEVANCE_THRESHOLD: float = 0.20

    def modulate(
        self,
        raw_appraisal: Dict[str, Any],
        hit_traits: Sequence[Dict[str, Any]] = (),
        hit_memories: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        对原始 OCC 评估字典施加特质偏置与记忆唤起调制。
        返回: (modulated_appraisal, modulation_trace)
        """
        modulated = dict(raw_appraisal)
        des = float(modulated.get("desirability", 0.0))
        blame = float(modulated.get("blameworthiness", 0.0))
        fut_des = float(modulated.get("future_desirability", 0.0))
        appealing = float(modulated.get("appealingness", 0.0))

        applied_traits: List[Dict[str, Any]] = []
        applied_memories: List[Dict[str, Any]] = []
        ambivalent_pulses: List[Dict[str, Any]] = []

        # ======================================================================
        # Level 1：个人特质敏感度调制 (Trait Modulation)
        # ======================================================================
        for item in hit_traits or ():
            match_score = float(item.get("match_score", 0.0))
            if match_score < self.TRAIT_MATCH_THRESHOLD:
                continue

            trait = item.get("trait", item)
            if not isinstance(trait, dict):
                continue

            domain = str(trait.get("domain", "preference")).lower()
            mode = str(trait.get("action_mode", "neutral")).lower()
            emo_w = max(0.0, min(1.0, float(trait.get("emotional_weight", 0.5))))
            mention_count = max(1, int(trait.get("mention_count", 1)))
            entrench = min(1.5, 0.70 + 0.15 * mention_count)

            # 同域矛盾共存特质：不单边抹平，记录双向脉冲供情绪层注入爱恨拉扯
            if trait.get("is_ambivalent"):
                opp_w = max(0.0, min(1.0, float(trait.get("opposing_weight", 0.4))))
                pulse_strength = round(min(0.45, ((emo_w + opp_w) / 2.0) * match_score * 0.55), 3)
                ambivalent_pulses.append({
                    "pair": ("Liking", "Disliking"),
                    "strength": pulse_strength,
                    "entities": trait.get("linked_entities", []),
                })
                applied_traits.append({
                    "domain": domain,
                    "entities": trait.get("linked_entities", []),
                    "mode": "ambivalent",
                    "match_score": match_score,
                    "pulse_strength": pulse_strength,
                })
                continue

            if mode == "neutral":
                continue

            sensitivity = trait.get("occ_sensitivity") or build_default_occ_sensitivity(domain, mode)
            des_scale = float(sensitivity.get("desirability_scale", 1.1))
            blame_bias = float(sensitivity.get("blame_bias", 0.0))
            app_bias = float(sensitivity.get("appealing_bias", 0.0))

            sign = 1.0 if mode == "approach" else -1.0
            eff_w = min(1.2, emo_w * entrench * match_score)

            des_delta = des * (0.35 * eff_w * max(0.0, des_scale - 1.0)) + 0.22 * sign * eff_w
            app_delta = app_bias * eff_w if app_bias != 0.0 else 0.15 * sign * eff_w
            blame_delta = 0.0
            # 当触犯 avoid / taboo / physiological_limit / ideology 禁忌时，拉低对他人的行为评价
            if sign < 0 and blame_bias < 0:
                blame_delta = blame_bias * eff_w

            des += des_delta
            appealing += app_delta
            blame += blame_delta

            applied_traits.append({
                "domain": domain,
                "entities": trait.get("linked_entities", []),
                "mode": mode,
                "match_score": match_score,
                "des_delta": round(des_delta, 3),
                "blame_delta": round(blame_delta, 3),
                "app_delta": round(app_delta, 3),
            })

        # ======================================================================
        # Level 2：情感记忆唤起调制 (Memory Priming)
        # ======================================================================
        weighted_valence_num = 0.0
        weighted_valence_den = 0.0
        max_trauma_sim = 0.0

        for item in hit_memories or ():
            relevance = float(item.get("relevance", 0.0))
            if relevance < self.MEMORY_RELEVANCE_THRESHOLD:
                continue

            mem_obj = item.get("memory", item)
            node = mem_obj if isinstance(mem_obj, CoreMemoryNode) else CoreMemoryNode.from_dict(mem_obj)
            cred = max(0.0, min(1.0, float(node.credibility)))
            mem_v = _clamp(node.emotional_valence, -1.0, 1.0)

            w = relevance * cred
            if w > 0.0:
                weighted_valence_num += w * mem_v
                weighted_valence_den += w

            # 检测高可信度创伤记忆（Fear > 0.6 或 Distress > 0.7）触发远期警惕
            dom_emos = node.dominant_emotions or {}
            if cred >= 0.80 and (
                float(dom_emos.get("Fear", 0.0)) > 0.60
                or float(dom_emos.get("Distress", 0.0)) > 0.70
                or float(dom_emos.get("Anger", 0.0)) > 0.75
            ):
                max_trauma_sim = max(max_trauma_sim, relevance)

            applied_memories.append({
                "fact_summary": node.fact_summary[:40],
                "relevance": relevance,
                "credibility": cred,
                "emotional_valence": mem_v,
            })

        mem_des_delta = 0.0
        mem_fut_delta = 0.0
        if weighted_valence_den > 1e-6:
            avg_mem_valence = weighted_valence_num / weighted_valence_den
            mem_des_delta = 0.25 * avg_mem_valence
            des += mem_des_delta

        if max_trauma_sim > 0.0:
            mem_fut_delta = -0.25 * max_trauma_sim
            fut_des += mem_fut_delta

        modulated["desirability"] = round(_clamp(des, -1.0, 1.0), 3)
        modulated["blameworthiness"] = round(_clamp(blame, -1.0, 1.0), 3)
        modulated["future_desirability"] = round(_clamp(fut_des, -1.0, 1.0), 3)
        modulated["appealingness"] = round(_clamp(appealing, -1.0, 1.0), 3)
        if ambivalent_pulses:
            modulated["_ambivalent_pulses"] = ambivalent_pulses

        trace = {
            "applied_traits": applied_traits,
            "applied_memories": applied_memories,
            "memory_des_delta": round(mem_des_delta, 3),
            "memory_fut_delta": round(mem_fut_delta, 3),
            "ambivalent_pulses": ambivalent_pulses,
        }
        return modulated, trace

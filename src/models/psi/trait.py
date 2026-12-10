import json
import uuid
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, TypedDict
from src.logger_singleton import logger
from src.utils.util_json import extract_and_parse_json, extract_and_parse_json_list, get_now_time_iso


# 按特质领域映射默认 OCC 敏感度系数（支持动态调制 OCC 评估参数）
DOMAIN_DEFAULT_OCC_SENSITIVITY: Dict[str, Dict[str, float]] = {
    "taboo":               {"desirability_scale": 1.40, "blame_bias": -0.25, "appealing_bias": -0.35},
    "physiological_limit": {"desirability_scale": 1.30, "blame_bias": -0.10, "appealing_bias": -0.30},
    "ideology":            {"desirability_scale": 1.20, "blame_bias": -0.20, "appealing_bias": -0.15},
    "preference":          {"desirability_scale": 1.10, "blame_bias":  0.00, "appealing_bias":  0.25},
    "habit":               {"desirability_scale": 1.15, "blame_bias": -0.05, "appealing_bias":  0.15},
    "social_style":        {"desirability_scale": 1.05, "blame_bias":  0.10, "appealing_bias":  0.10},
    "cognitive_pattern":   {"desirability_scale": 1.10, "blame_bias":  0.15, "appealing_bias":  0.00},
}


def build_default_occ_sensitivity(domain: str, action_mode: str = "neutral") -> Dict[str, float]:
    """根据特质 domain 与 action_mode 生成标准化的 OCC 敏感度调制系数"""
    dom = str(domain or "preference").lower()
    mode = str(action_mode or "neutral").lower()
    base = dict(DOMAIN_DEFAULT_OCC_SENSITIVITY.get(dom, DOMAIN_DEFAULT_OCC_SENSITIVITY["preference"]))

    # 对于双极领域（含 ideology），approach 为正偏置、avoid 为负偏置、neutral 归零
    if dom in ("preference", "habit", "social_style", "cognitive_pattern", "ideology"):
        sign = -1.0 if mode == "avoid" else (1.0 if mode == "approach" else 0.0)
        base["appealing_bias"] = round(abs(base["appealing_bias"]) * sign, 3)
        if dom in ("social_style", "cognitive_pattern", "ideology"):
            base["blame_bias"] = round(abs(base["blame_bias"]) * sign, 3)
    return base


@dataclass
class TraitNode:
    """强类型个人特质节点（Phase 2：承载 OCC 动态敏感度与双极矛盾账本）"""
    domain: str = "preference"
    topic_tags: List[str] = field(default_factory=lambda: ["general"])
    linked_entities: List[str] = field(default_factory=lambda: ["unspecified"])
    action_mode: str = "neutral"
    emotional_weight: float = 0.5
    stance_weights: Dict[str, float] = field(
        default_factory=lambda: {"approach": 0.0, "avoid": 0.0, "neutral": 0.0}
    )
    is_ambivalent: bool = False
    opposing_mode: Optional[str] = None
    opposing_weight: float = 0.0
    dissonance_score: float = 0.0
    occ_sensitivity: Dict[str, float] = field(default_factory=dict)
    mention_count: int = 1
    trait_id: str = field(default_factory=lambda: f"trait_{uuid.uuid4().hex[:10]}")
    last_updated: str = ""

    def __post_init__(self):
        if not self.occ_sensitivity:
            self.occ_sensitivity = build_default_occ_sensitivity(self.domain, self.action_mode)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraitNode":
        if isinstance(data, cls):
            return data
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        node = cls(**filtered)
        if not node.occ_sensitivity:
            node.occ_sensitivity = build_default_occ_sensitivity(node.domain, node.action_mode)
        return node

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


class NodeDict(TypedDict):
    avatar_id: str
    raw_text: str
    normalized_params: list
    node_type: str
    timestamp: str

def empty_node() -> NodeDict:
    return {
        "avatar_id": "",
        "raw_text": "",
        "normalized_params": [],
        "node_type": "",
        "timestamp": ""
    }

class TraitNormalizer:
    def __init__(self, llm_client, model_name="google/gemma-4-31b-it"):
        self.llm_client = llm_client
        self.model_name = model_name

    def normalize_new_chunk(
        self,
        messages: list,
        temperature: float = 0.15,
        max_tokens: int = 4096,
    ) -> tuple[NodeDict, NodeDict]:
        """
        接收散落特质碎片，通过 LLM 降维标准化，最终返回用于混合存储的完整对象
        """
        logger.debug("trait normalization ...begin")
        raw_text = ""
        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            raw_text = (response.choices[0].message.content or "").strip()
            trait_and_memory = extract_and_parse_json(
                raw_text,
                required_keys=("extracted_traits", "extracted_memories", "has_trait", "has_memory"),
            )
            if trait_and_memory:
                trait_list = trait_and_memory.get("extracted_traits") or []
                memory_list = trait_and_memory.get("extracted_memories") or []
                logger.info(f"Trait normalization parsed successfully (traits={len(trait_list)}, memories={len(memory_list)}).")
                logger.debug(f"Raw JSON:\n{raw_text}\nParsed: {trait_list}....{memory_list}")
                now_iso = get_now_time_iso()
                trait_node: NodeDict = {
                    "avatar_id": "not_init",
                    "raw_text": raw_text,
                    "normalized_params": trait_list,
                    "node_type": "trait_node",
                    "timestamp": now_iso,
                }
                memory_node: NodeDict = {
                    "avatar_id": "not_init",
                    "raw_text": raw_text,
                    "normalized_params": memory_list,
                    "node_type": "memory_node",
                    "timestamp": now_iso,
                }
                return trait_node, memory_node
            else:
                logger.warning(f"Trait normalization returned empty JSON dict. Preview: {raw_text[:200]!r}")
                now_iso = get_now_time_iso()
                trait_node = empty_node()
                trait_node["raw_text"] = raw_text
                trait_node["node_type"] = "trait_node"
                trait_node["timestamp"] = now_iso

                memory_node = empty_node()
                memory_node["raw_text"] = raw_text
                memory_node["node_type"] = "memory_node"
                memory_node["timestamp"] = now_iso
                return trait_node, memory_node

        except Exception as e:
            logger.error(
                f"Ti-Engine Guard Triggered! Normalization output invalid/truncated: {e} | Tail preview: {raw_text[-180:]!r}"
            )
            now_iso = get_now_time_iso()
            trait_node = empty_node()
            trait_node["raw_text"] = "error"
            trait_node["node_type"] = "trait_node"
            trait_node["timestamp"] = now_iso
            memory_node = empty_node()
            memory_node["raw_text"] = "error"
            memory_node["node_type"] = "memory_node"
            memory_node["timestamp"] = now_iso
            return trait_node, memory_node

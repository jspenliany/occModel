import uuid
from typing import Literal, List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field, fields


@dataclass
class ChatTurnNode:
    role: Literal["user", "assistant"]
    content: str
    timestamp: str                                      # 刚性 ISO-8601 时间戳字符串
    speaker: str                                        # 说话人标识
    credibility: float = 1.0                            # 本次回话内容的初始可信度
    emotion_snapshot: Dict[str, float] = field(default_factory=dict)  # 本轮主导情绪快照


@dataclass
class CoreMemoryNode:
    """
    数字生命精细化核心记忆节点（Phase 2 情感锚定升级版）：
    承载带本体类型（经历/目击/传闻/梦境）、可信度权重、视角标签、
    情感效价/情绪快照与显著度遗忘权重的客观事实。
    """
    fact_summary: str
    memory_type: str = "episodic_experiential"  # episodic_experiential | episodic_observed | semantic_hearsay | subconscious_dream
    credibility: float = 1.0                    # 可信度 [0.0, 1.0]: 亲历/目击 1.0, 传闻 0.4~0.7, 梦境 0.1
    perspective_focus: str = "first_person"     # first_person | user_centric | third_party
    involved_entities: List[str] = field(default_factory=list)
    involved_speakers: List[str] = field(default_factory=list)
    time_indicator: str = "past"                # past | implied_current | future_planned
    # === Phase 2 新增：情感锚定字段 ===
    emotional_valence: float = 0.0              # 记忆形成时的心境/情绪效价 [-1.0, 1.0]
    emotional_arousal: float = 0.0              # 记忆形成时的唤醒度 [0.0, 1.0]
    dominant_emotions: Dict[str, float] = field(default_factory=dict)
    # === Phase 2 新增：显著度、唯一标识与遗忘/语义检索字段 ===
    salience: float = 0.5                       # 显著度 [0.0, 1.0]，受情绪强度与提及频次驱动
    mention_count: int = 1
    memory_id: str = field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:10]}")
    created_at: str = ""
    last_updated: str = ""
    last_accessed_at: str = ""
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CoreMemoryNode':
        """安全反序列化：自动过滤未定义的旧版冗余字段，缺失字段使用默认值兜底"""
        if isinstance(data, cls):
            return data
        valid_keys = {f.name for f in fields(cls)}
        filtered_data = {k: v for k, v in data.items() if k in valid_keys}
        # 兼容旧存档可能使用的 'content' 或 'summary' 字段名
        if "fact_summary" not in filtered_data:
            filtered_data["fact_summary"] = data.get("content") or data.get("summary", "")
        if not filtered_data.get("last_accessed_at"):
            filtered_data["last_accessed_at"] = (
                filtered_data.get("last_updated") or filtered_data.get("created_at") or ""
            )
        return cls(**filtered_data)

    def get(self, key: str, default: Any = None) -> Any:
        """提供字典风格的 .get() 兼容访问，防止调用方误当 dict 处理时报错"""
        return getattr(self, key, default)
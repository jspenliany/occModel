import math
import re
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from src.models.memory.memory_node import CoreMemoryNode

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _now_shanghai() -> datetime:
    return datetime.now(SHANGHAI_TZ).replace(microsecond=0)


def _clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(val)))


def _extract_tokens(text: str) -> set[str]:
    """
    零外部依赖的中英文混合分词与字符 Bigram 提取器：
    - 英文/数字按单词切分（小写化）；
    - 中文按连续汉字块提取单字 + 2-gram，保证实体与短语召回灵敏度。
    """
    if not text:
        return set()
    lower = text.lower()
    tokens: set[str] = set()

    # 1. 英文单词与下划线标识符（同时拆分下划线词根）
    for word in re.findall(r"[a-z0-9_]+", lower):
        if len(word) >= 2:
            tokens.add(word)
            if "_" in word:
                for sub in word.split("_"):
                    if len(sub) >= 2:
                        tokens.add(sub)

    # 2. 中文字符 2-gram（对短词保留完整词块）
    for zh_chunk in re.findall(r"[\u4e00-\u9fff]+", lower):
        if len(zh_chunk) <= 2:
            tokens.add(zh_chunk)
        else:
            for i in range(len(zh_chunk) - 1):
                tokens.add(zh_chunk[i : i + 2])
    return tokens


def _cosine_similarity(v1: Sequence[float], v2: Sequence[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 <= 1e-9 or n2 <= 1e-9:
        return 0.0
    return _clamp((dot / (n1 * n2) + 1.0) / 2.0, 0.0, 1.0)


def _parse_iso_dt(raw: Any, fallback: datetime) -> datetime:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=SHANGHAI_TZ)
    if isinstance(raw, str) and raw.strip():
        try:
            dt = datetime.fromisoformat(raw.strip())
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI_TZ)
        except ValueError:
            pass
    return fallback


class MemoryRetriever:
    """
    Phase 2 心境一致性相关性检索器 (Mood-Congruent Retriever)：
    1. 记忆检索综合考量：话题相关性(0.45) + 可信度(0.20) + 时间近因(0.15) + 心境一致性(0.20) + 说话人关联加成；
    2. 特质检索综合考量：实体精确/子串命中 + 标签命中 + 执念深度(mention_count)；
    3. 零外部向量库依赖即可工作，同时预留可选 embedding_fn 接口无缝升级语义检索。  重要
    """

    def __init__(self, embedding_fn: Optional[Callable[[str], List[float]]] = None):
        self.embedding_fn = embedding_fn

    @staticmethod
    def compute_mood_congruence(current_valence: float, memory_valence: float) -> float:
        """
        心境一致性公式：MoodCongruence = (1 + V_now * v_mem) / 2 ∈ [0, 1]
        心情低落(V_now < 0)时，负效价记忆(v_mem < 0)得分更高；心情愉悦时正向记忆得分更高。
        """
        v_now = _clamp(current_valence, -1.0, 1.0)
        v_mem = _clamp(memory_valence, -1.0, 1.0)
        return _clamp((1.0 + v_now * v_mem) / 2.0, 0.0, 1.0)

    @staticmethod
    def compute_recency(last_time: Any, salience: float, now: datetime) -> float:
        """基于艾宾浩斯遗忘曲线的时间近因权重：显著度越高的记忆遗忘越慢"""
        dt = _parse_iso_dt(last_time, now)
        delta_days = max(0.0, (now - dt).total_seconds() / 86400.0)
        half_span = 7.0 * (1.0 + _clamp(salience, 0.0, 1.0))
        return math.exp(-delta_days / max(1.0, half_span))

    def compute_text_relevance(
        self,
        query: str,
        target_text: str,
        entities: Sequence[str],
        query_embedding: Optional[List[float]] = None,
        target_embedding: Optional[List[float]] = None,
    ) -> float:
        """计算查询文本与记忆/特质节点的话题相关性 [0.0, 1.0]"""
        q_lower = (query or "").lower().strip()
        if not q_lower:
            return 0.0

        # 1. 实体直接子串命中（权重最高）
        entity_hits = 0
        valid_entities = [
            str(e).strip().lower()
            for e in (entities or [])
            if str(e).strip() and str(e).strip().lower() not in ("unspecified", "general")
        ]
        for ent in valid_entities:
            ent_space = ent.replace("_", " ")
            if ent in q_lower or ent_space in q_lower:
                entity_hits += 1
        entity_score = min(1.0, entity_hits * 0.65) if valid_entities else 0.0

        # 2. Token / Bigram 重叠度
        q_tokens = _extract_tokens(q_lower)
        t_tokens = _extract_tokens(f"{target_text} {' '.join(valid_entities)}")
        if q_tokens and t_tokens:
            overlap = len(q_tokens & t_tokens)
            lexical_score = overlap / math.sqrt(len(q_tokens) * len(t_tokens))
        else:
            lexical_score = 0.0

        # 3. 可选语义向量余弦相似度
        if query_embedding and target_embedding:
            sem_score = _cosine_similarity(query_embedding, target_embedding)
            return _clamp(max(entity_score, 0.45 * lexical_score + 0.55 * sem_score), 0.0, 1.0)

        return _clamp(max(entity_score, lexical_score), 0.0, 1.0)

    def retrieve_memories(
        self,
        query: str,
        memories: Sequence[CoreMemoryNode],
        current_valence: float = 0.0,
        speaker_id: str = "",
        top_k: int = 5,
        now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        检索最相关的 Top-K 情感记忆节点，返回包含节点与各分项得分的列表：
        [{"memory": CoreMemoryNode, "score": float, "relevance": float, "mood_congruence": float}, ...]
        """
        if not memories:
            return []

        ref_now = now or _now_shanghai()
        q_emb = self.embedding_fn(query) if (self.embedding_fn and query) else None
        uid_lower = (speaker_id or "").strip().lower()

        scored: List[Dict[str, Any]] = []
        for mem in memories:
            node = mem if isinstance(mem, CoreMemoryNode) else CoreMemoryNode.from_dict(mem)
            relevance = self.compute_text_relevance(
                query=query,
                target_text=node.fact_summary,
                entities=node.involved_entities,
                query_embedding=q_emb,
                target_embedding=node.embedding,
            )
            credibility = _clamp(node.credibility, 0.0, 1.0)
            recency = self.compute_recency(
                node.last_accessed_at or node.last_updated or node.created_at,
                node.salience,
                ref_now,
            )
            mood_cong = self.compute_mood_congruence(current_valence, node.emotional_valence)

            # 若该记忆明确关联当前说话人，额外给予人际关联加成
            speaker_bonus = (
                0.10
                if uid_lower
                and uid_lower != "unknown_stranger"
                and any(str(s).strip().lower() == uid_lower for s in (node.involved_speakers or []))
                else 0.0
            )

            total_score = (
                0.45 * relevance
                + 0.20 * credibility
                + 0.15 * recency
                + 0.20 * mood_cong
                + speaker_bonus
            )
            scored.append({
                "memory": node,
                "score": round(total_score, 4),
                "relevance": round(relevance, 4),
                "mood_congruence": round(mood_cong, 4),
            })

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[: max(1, top_k)]

    def retrieve_traits(
        self,
        query: str,
        traits: Sequence[Dict[str, Any]],
        top_k: int = 8,
    ) -> List[Dict[str, Any]]:
        """
        检索与当前对话最相关的 Top-K 个人特质：
        优先召回实体/标签命中的特质，同时保留高执念(mention_count)核心死穴特质。
        返回: [{"trait": dict, "match_score": float, "rank_score": float}, ...]
        """
        if not traits:
            return []

        scored: List[Dict[str, Any]] = []
        for t in traits:
            t_dict = t.to_dict() if hasattr(t, "to_dict") else (dict(t) if isinstance(t, dict) else None)
            if not t_dict:
                continue
            entities = t_dict.get("linked_entities") or []
            tags = t_dict.get("topic_tags") or []
            domain = str(t_dict.get("domain", ""))
            match_score = self.compute_text_relevance(
                query=query,
                target_text=f"{domain} {' '.join(str(x) for x in tags)}",
                entities=entities,
            )
            entrench = min(1.0, float(t_dict.get("mention_count", 1)) / 5.0)
            emo_w = _clamp(float(t_dict.get("emotional_weight", 0.5)), 0.0, 1.0)
            # 排序分兼顾当前话题命中与核心执念兜底，但 OCC 调制严格使用 match_score 防止无关特质误触
            rank_score = 0.70 * match_score + 0.15 * entrench + 0.15 * emo_w
            scored.append({
                "trait": t_dict,
                "match_score": round(match_score, 4),
                "rank_score": round(rank_score, 4),
            })

        scored.sort(key=lambda item: item["rank_score"], reverse=True)
        return scored[: max(1, top_k)]

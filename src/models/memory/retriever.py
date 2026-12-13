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
    - 中文按连续汉字块提取单字(短词) + 2-gram，保证实体与短语直接命中灵敏度。
    """
    if not text:
        return set()
    lower = text.lower()
    tokens: set[str] = set()

    for word in re.findall(r"[a-z0-9_]+", lower):
        if len(word) >= 2:
            tokens.add(word)
            if "_" in word:
                for sub in word.split("_"):
                    if len(sub) >= 2:
                        tokens.add(sub)

    for zh_chunk in re.findall(r"[\u4e00-\u9fff]+", lower):
        if len(zh_chunk) <= 2:
            tokens.add(zh_chunk)
        else:
            for i in range(len(zh_chunk) - 1):
                tokens.add(zh_chunk[i : i + 2])
    return tokens


# 轻量级内置语义概念簇（零外部模型依赖实现跨词面“间接相关 / 联想语义”匹配；若挂载 embedding_fn 则叠加向量余弦）
SEMANTIC_CONCEPT_CLUSTERS: Dict[str, Tuple[str, ...]] = {
    "diet_food": (
        "吃饭", "吃午饭", "吃晚饭", "午饭", "晚饭", "早饭", "早餐", "午餐", "晚餐", "夜宵", "餐厅", "食堂", "点餐", "点什么菜", "做菜", "外卖",
        "火锅", "烧烤", "味道", "口味", "忌口", "肚子饿", "葱花", "小葱", "香菜", "芫荽",
        "生姜", "不吃姜", "大蒜", "薄荷", "素食", "diet", "food", "meal", "scallion", "cilantro", "coriander", "ginger", "mint",
    ),
    "tech_digital": (
        "手机", "换手机", "换机", "数码", "芯片", "跑分", "新品发布会", "发布会", "苹果手机", "华为", "鸿蒙", "安卓",
        "iphone", "ios", "apple_event", "huawei", "harmony", "android",
    ),
    "coding_software": (
        "代码", "写代码", "编程", "程序开发", "框架", "借阅模块", "解约模块", "模块开发", "接口", "数据库", "上线", "部署",
        "单测", "单元测试", "报错", "死锁", "重构", "系统架构", "算法", "编译", "微服务", "后端", "前端",
        "spring", "springboot", "jdk", "java", "python", "bug", "review", "coding", "software", "engineer",
    ),
    "aerospace_scifi": (
        "火箭", "可回收火箭", "星舰", "星链", "卫星", "太空", "航天", "发射", "轨道", "火星", "宇宙", "科幻",
        "三体", "飞船", "天文", "凯斯勒", "rocket", "starship", "starlink", "space", "mars", "sci_fi", "scifi",
    ),
    "medical_pharma": (
        "医院", "科室", "医生", "护士", "药房", "药师", "药剂", "处方", "配伍", "临床", "病人", "患者",
        "医保", "集采", "头孢", "医疗", "资格考试", "medical", "pharmacist", "pharmacy", "hospital", "nurse", "doctor",
    ),
    "music_stage": (
        "唱歌", "歌手", "音乐", "编曲", "混音", "录音棚", "演唱会", "舞台", "声乐", "高音", "旋律", "专辑",
        "singer", "music", "vocal", "concert", "melody", "stage",
    ),
    "finance_legal": (
        "合同", "法条", "诉讼", "仲裁", "期权", "量化", "财报", "审计", "风控", "做空", "杠杆",
        "lawyer", "legal", "trader", "finance", "audit",
    ),
    "workplace_hierarchy": (
        "老板", "领导", "上下级", "下属", "职场", "加班", "开会", "汇报", "绩效", "考核",
        "等级森严", "等级制度", "官僚", "辞职", "离职", "跳槽", "hierarchy", "boss", "workplace",
    ),
    "academic_books": (
        "读书", "看书", "阅读", "买书", "藏书", "冷僻的书籍", "书籍", "文献", "论文", "博士", "硕士", "研究生", "退学", "毕业",
        "哲学", "史料", "历史", "周易", "传统文化", "rare_books", "obscure_books", "phd", "academic",
    ),
    "pets_animals": (
        "小狗", "养狗", "遛狗", "小猫", "养猫", "宠物", "遛宠物", "小动物", "企鹅", "毛孩子",
        "dog", "puppy", "cat", "pet", "animal", "penguin",
    ),
    "intimacy_social": (
        "宝贝", "亲爱的", "老公", "老婆", "伴侣", "恋爱", "想你", "陪我",
        "亲昵称呼", "越界", "社交边界", "baby", "affection", "spouse", "social_boundary",
    ),
    "rest_fatigue": (
        "好累", "太累", "犯困", "想睡", "睡觉", "休息", "熬夜", "疲惫", "宕机", "没电", "离线", "早点睡",
        "sleep", "tired", "rest", "fatigue", "exhausted",
    ),
    "country_macro": (
        "祖国", "爱国", "国产", "国外产品", "外国产品", "外国", "国外", "日本", "核废水", "核污染", "核电站",
        "排海", "公海", "外交", "外交部", "侵略", "侵华", "抗日", "欧美", "西方", "俄乌", "战场", "军事",
        "patriotism", "homeland", "foreign_products", "japan", "nuclear_wastewater",
    ),
}

# 反向索引：词项 -> 所属语义簇集合
_TERM_TO_CLUSTERS: Dict[str, set[str]] = {}
for _cluster_id, _terms in SEMANTIC_CONCEPT_CLUSTERS.items():
    for _t in _terms:
        _TERM_TO_CLUSTERS.setdefault(_t.lower(), set()).add(_cluster_id)


def _detect_concept_clusters(text: str) -> set[str]:
    if not text:
        return set()
    lower = text.lower()
    matched: set[str] = set()
    for term, clusters in _TERM_TO_CLUSTERS.items():
        if term in lower:
            matched.update(clusters)
    return matched


def _cosine_similarity(v1: Sequence[float], v2: Sequence[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 <= 1e-9 or n2 <= 1e-9:
        return 0.0
    # 仅保留正向语义夹角相似度 max(0, cos)，彻底消除旧版 (cos+1)/2 让正交无关向量白拿 0.5 分的失真
    return _clamp(max(0.0, dot / (n1 * n2)), 0.0, 1.0)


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
    双通道按需动态相关性检索器 (Direct Lexical + Indirect Semantic + Mood-Congruent Gating)：
    - 彻底废弃“无条件硬塞 Top-8 特质 / Top-5 记忆”的填充模式！
    - 通道 1（直接相关 Direct Score）：关键词 / 实体精确命中 + Bigram 词面重叠；
    - 通道 2（间接相关 Semantic Score）：向量余弦相似度（若挂载 embedding_fn）+ 领域概念簇联想（如聊“吃午饭”自动联想召回“不吃葱花/芫荽”饮食特质；聊“星舰”联想召回“科幻/可回收火箭”）；
    - 相关性硬门控：与当前 user_input 既无直接相关也无间接相关的特质/记忆【一律不注入 System Prompt】（完全无关闲聊返回空列表 `[]`，Prompt 渲染为 `None`）。
    """

    DEFAULT_MIN_TRAIT_RELEVANCE: float = 0.15
    DEFAULT_MIN_MEMORY_RELEVANCE: float = 0.15

    def __init__(self, embedding_fn: Optional[Callable[[str], List[float]]] = None):
        self.embedding_fn = embedding_fn

    @staticmethod
    def compute_mood_congruence(current_valence: float, memory_valence: float) -> float:
        v_now = _clamp(current_valence, -1.0, 1.0)
        v_mem = _clamp(memory_valence, -1.0, 1.0)
        return _clamp((1.0 + v_now * v_mem) / 2.0, 0.0, 1.0)

    @staticmethod
    def compute_recency(last_time: Any, salience: float, now: datetime) -> float:
        dt = _parse_iso_dt(last_time, now)
        delta_days = max(0.0, (now - dt).total_seconds() / 86400.0)
        half_span = 7.0 * (1.0 + _clamp(salience, 0.0, 1.0))
        return math.exp(-delta_days / max(1.0, half_span))

    def compute_relevance_breakdown(
        self,
        query: str,
        target_text: str,
        entities: Sequence[str],
        query_embedding: Optional[List[float]] = None,
        target_embedding: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """
        返回双通道相关性拆解：
        - direct_score: 直接关键词/实体/词面命中分 [0, 1]
        - semantic_score: 间接语义联想/向量相似度分 [0, 1]
        - combined_score: 综合相关性分 [0, 1]
        """
        q_lower = (query or "").lower().strip()
        if not q_lower:
            return {"direct_score": 0.0, "semantic_score": 0.0, "combined_score": 0.0}

        valid_entities = [
            str(e).strip().lower()
            for e in (entities or [])
            if str(e).strip() and str(e).strip().lower() not in ("unspecified", "general")
        ]
        full_target = f"{target_text} {' '.join(valid_entities)}".strip()

        # --- 通道 1：直接相关（实体精确命中 + Token/Bigram 词面重叠）---
        entity_hits = 0
        for ent in valid_entities:
            ent_space = ent.replace("_", " ")
            if ent in q_lower or ent_space in q_lower:
                entity_hits += 1
        entity_score = min(1.0, entity_hits * 0.70) if valid_entities else 0.0

        q_tokens = _extract_tokens(q_lower)
        t_tokens = _extract_tokens(full_target)
        if q_tokens and t_tokens:
            overlap = len(q_tokens & t_tokens)
            lexical_score = overlap / math.sqrt(len(q_tokens) * len(t_tokens))
        else:
            lexical_score = 0.0

        direct_score = _clamp(max(entity_score, lexical_score), 0.0, 1.0)

        # --- 通道 2：间接相关（概念簇跨词面联想 + 可选向量 Embedding 余弦相似度）---
        q_clusters = _detect_concept_clusters(q_lower)
        t_clusters = _detect_concept_clusters(full_target)
        shared_clusters = q_clusters & t_clusters
        if shared_clusters:
            # 命中同一语义概念簇赋予 0.35~0.55 的间接语义关联分（例如“去吃午饭”关联到“葱花/芫荽”）
            cluster_sim = min(0.55, 0.35 + 0.10 * (len(shared_clusters) - 1))
        else:
            cluster_sim = 0.0

        emb_sim = _cosine_similarity(query_embedding, target_embedding) if (query_embedding and target_embedding) else 0.0
        semantic_score = _clamp(max(cluster_sim, emb_sim), 0.0, 1.0)

        combined_score = _clamp(max(direct_score, 0.35 * direct_score + 0.85 * semantic_score), 0.0, 1.0)
        return {
            "direct_score": round(direct_score, 4),
            "semantic_score": round(semantic_score, 4),
            "combined_score": round(combined_score, 4),
        }

    def compute_text_relevance(
        self,
        query: str,
        target_text: str,
        entities: Sequence[str],
        query_embedding: Optional[List[float]] = None,
        target_embedding: Optional[List[float]] = None,
    ) -> float:
        """兼容接口：返回双通道综合相关性分"""
        return self.compute_relevance_breakdown(
            query=query,
            target_text=target_text,
            entities=entities,
            query_embedding=query_embedding,
            target_embedding=target_embedding,
        )["combined_score"]

    def retrieve_memories(
        self,
        query: str,
        memories: Sequence[CoreMemoryNode],
        current_valence: float = 0.0,
        speaker_id: str = "",
        top_k: int = 5,
        min_relevance: Optional[float] = None,
        allow_mood_rumination: bool = True,
        now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        按需检索直接/间接相关的情感记忆节点（严格相关性门控，拒绝无关填充）：
        - 常规态：仅返回 combined_relevance >= min_relevance 的相关记忆；
        - 极端心境反刍态（|current_valence| >= 0.65 且 allow_mood_rumination=True）：
          允许最多 1 条与当前极端悲伤/狂喜高度同频(mood_congruence >= 0.82)的强显著旧账浮现（触景翻旧账）。
        """
        if not memories or not (query or "").strip():
            return []

        rel_floor = self.DEFAULT_MIN_MEMORY_RELEVANCE if min_relevance is None else float(min_relevance)
        ref_now = now or _now_shanghai()
        q_emb = self.embedding_fn(query) if self.embedding_fn else None
        uid_lower = (speaker_id or "").strip().lower()

        relevant_hits: List[Dict[str, Any]] = []
        rumination_candidates: List[Dict[str, Any]] = []

        for mem in memories:
            node = mem if isinstance(mem, CoreMemoryNode) else CoreMemoryNode.from_dict(mem)
            target_emb = node.embedding
            if target_emb is None and self.embedding_fn:
                target_emb = self.embedding_fn(f"{node.fact_summary} {' '.join(node.involved_entities)}")

            rel_info = self.compute_relevance_breakdown(
                query=query,
                target_text=node.fact_summary,
                entities=node.involved_entities,
                query_embedding=q_emb,
                target_embedding=target_emb,
            )
            relevance = rel_info["combined_score"]
            credibility = _clamp(node.credibility, 0.0, 1.0)
            recency = self.compute_recency(
                node.last_accessed_at or node.last_updated or node.created_at,
                node.salience,
                ref_now,
            )
            mood_cong = self.compute_mood_congruence(current_valence, node.emotional_valence)
            speaker_bonus = (
                0.08
                if uid_lower
                and uid_lower not in ("unknown", "unknown_stranger")
                and any(str(s).strip().lower() == uid_lower for s in (node.involved_speakers or []))
                else 0.0
            )

            total_score = (
                0.55 * relevance
                + 0.15 * credibility
                + 0.10 * recency
                + 0.20 * mood_cong
                + speaker_bonus
            )
            entry = {
                "memory": node,
                "score": round(total_score, 4),
                "relevance": round(relevance, 4),
                "direct_score": rel_info["direct_score"],
                "semantic_score": rel_info["semantic_score"],
                "mood_congruence": round(mood_cong, 4),
            }

            if relevance >= rel_floor:
                relevant_hits.append(entry)
            elif (
                allow_mood_rumination
                and abs(current_valence) >= 0.65
                and abs(node.emotional_valence) >= 0.50
                and mood_cong >= 0.82
            ):
                rumination_candidates.append(entry)

        relevant_hits.sort(key=lambda item: item["score"], reverse=True)
        results = relevant_hits[: max(1, top_k)]

        # 仅在极端悲伤/狂喜且名额未满时，允许最多 1 条高共鸣心境旧账浮现
        if len(results) < top_k and rumination_candidates:
            rumination_candidates.sort(key=lambda item: item["mood_congruence"] * item["memory"].salience, reverse=True)
            results.append(rumination_candidates[0])

        return results

    def retrieve_traits(
        self,
        query: str,
        traits: Sequence[Dict[str, Any]],
        top_k: int = 8,
        min_relevance: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        按需检索与当前 user_input 直接相关（关键词/实体）或间接相关（语义概念簇/向量）的个人特质：
        - 严格过滤 combined_score < min_relevance 的无关特质！
        - 例如聊“资格考试”或“天气”时，绝不再把无关的“不吃葱花 / 喜欢华为”硬塞进 System Prompt；
        - 聊“中午去吃什么”时，通过间接语义簇自动召回“不吃葱花 / 喜欢芫荽”。
        """
        if not traits or not (query or "").strip():
            return []

        rel_floor = self.DEFAULT_MIN_TRAIT_RELEVANCE if min_relevance is None else float(min_relevance)
        q_emb = self.embedding_fn(query) if self.embedding_fn else None

        scored: List[Dict[str, Any]] = []
        for t in traits:
            t_dict = t.to_dict() if hasattr(t, "to_dict") else (dict(t) if isinstance(t, dict) else None)
            if not t_dict:
                continue
            entities = t_dict.get("linked_entities") or []
            tags = t_dict.get("topic_tags") or []
            domain = str(t_dict.get("domain", ""))
            trait_desc = f"{domain} {' '.join(str(x) for x in tags)} {' '.join(str(e) for e in entities)}"
            t_emb = self.embedding_fn(trait_desc) if self.embedding_fn else None

            rel_info = self.compute_relevance_breakdown(
                query=query,
                target_text=f"{domain} {' '.join(str(x) for x in tags)}",
                entities=entities,
                query_embedding=q_emb,
                target_embedding=t_emb,
            )
            match_score = rel_info["combined_score"]
            if match_score < rel_floor:
                continue

            entrench = min(1.0, float(t_dict.get("mention_count", 1)) / 5.0)
            emo_w = _clamp(float(t_dict.get("emotional_weight", 0.5)), 0.0, 1.0)
            # 在已通过相关性门槛的前提下，直接命中优先、高执念/高权重次之
            rank_score = (
                0.55 * rel_info["direct_score"]
                + 0.25 * rel_info["semantic_score"]
                + 0.10 * entrench
                + 0.10 * emo_w
            )
            scored.append({
                "trait": t_dict,
                "match_score": round(match_score, 4),
                "direct_score": rel_info["direct_score"],
                "semantic_score": rel_info["semantic_score"],
                "rank_score": round(rank_score, 4),
            })

        scored.sort(key=lambda item: (item["rank_score"], item["match_score"]), reverse=True)
        return scored[: max(1, top_k)]

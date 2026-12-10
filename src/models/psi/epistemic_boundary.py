from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.models.memory.memory_node import CoreMemoryNode
from src.models.memory.retriever import (
    SEMANTIC_CONCEPT_CLUSTERS,
    _cosine_similarity,
    _detect_concept_clusters,
    _extract_tokens,
)


# ==============================================================================
# 0. 宏观专业壁垒域元数据（生活常识域 diet_food/rest_fatigue/pets_animals 等人人皆懂，不设壁垒）
# ==============================================================================

SPECIALIZED_DOMAIN_META: Dict[str, Dict[str, Any]] = {
    "coding_software": {
        "label_zh": "软件工程与代码开发",
        "forbidden_jargon_examples": "单元测试(unit test)、边界条件(edge case)、微服务、IOC容器、并发死锁、重构、架构解耦",
    },
    "medical_pharma": {
        "label_zh": "临床医学与药学药房",
        "forbidden_jargon_examples": "药物代谢动力学、配伍禁忌、处方审核规范、血药浓度、临床路径",
    },
    "aerospace_scifi": {
        "label_zh": "航空航天与轨道工程",
        "forbidden_jargon_examples": "凯斯勒现象(Kessler syndrome)、比冲、霍曼转移轨道、气动热力学、推重比",
    },
    "music_stage": {
        "label_zh": "声乐演唱与编曲舞台",
        "forbidden_jargon_examples": "混响压缩比、咽音共鸣腔、母带处理、和声进行、耳返监听调音",
    },
    "finance_legal": {
        "label_zh": "金融衍生品与法律实务",
        "forbidden_jargon_examples": "风险敞口对冲、留置权抗辩、久期凸性、破产隔离",
    },
}

PROFESSION_DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "coding_software": (
        "software", "engineer", "coder", "developer", "programmer", "architect", "backend", "frontend", "ios",
        "程序员", "软件", "开发", "工程师", "架构师", "算法", "前端", "后端",
    ),
    "medical_pharma": (
        "pharmacist", "pharmacy", "doctor", "nurse", "physician", "surgeon", "clinician", "medical",
        "药师", "药剂", "药房", "医生", "护士", "医师", "外科", "临床", "医疗",
    ),
    "music_stage": (
        "singer", "musician", "composer", "vocalist", "artist", "performer",
        "歌手", "音乐", "唱作", "乐手", "演员",
    ),
    "aerospace_scifi": (
        "aerospace", "astronaut", "astrophysicist", "rocket",
        "航天", "宇航", "天文", "火箭",
    ),
    "finance_legal": (
        "lawyer", "attorney", "trader", "auditor", "banker", "analyst", "accountant",
        "律师", "法务", "交易员", "审计", "金融", "会计",
    ),
}

ACHIEVEMENT_SHARING_HINTS: Tuple[str, ...] = (
    "开发了", "实现了", "写完了", "搞定了", "完成了", "做出来了", "上线了", "通过了", "发了论文", "拿下了",
    "built", "implemented", "finished", "shipped", "solved",
)

# 标识“角色不具备该领域经验 / 划清身份边界”的否定语义词（严禁将此类第一人称否定记忆误挂载为 L2 专业经验）
NEGATION_EXPERIENCE_MARKERS: Tuple[str, ...] = (
    "不了解", "不懂", "不熟悉", "不在", "不是", "并非", "没概念", "不认识", "无关", "外行", "盲区",
    "天书", "不会", "没接触", "不从事", "不属于", "不需要报名", "认错人",
    "没有", "没报", "未报", "没参加", "未参加", "没学过", "没做过", "不干",
)


# ==============================================================================
# 1. L0 ~ L3 四级个人认知本体节点与职业轶事微卡片数据结构
# ==============================================================================

@dataclass
class EpistemicNode:
    """
    个人认知本体树节点：
    - mastery_level:
      * 3 (L3 Core Specialty): 看家饭碗/硬核发烧专长，具备直觉与踩坑经验；
      * 2 (L2 Adjacent Peer): 同域相邻常识，懂大逻辑但非日常主攻技术栈；
      * 1 (L1 Heard-of / Osmosis): 耳濡目染/听亲友提过名字，仅知皮毛不懂底层原理；
      * 0 (L0 Blind Spot / Sub-Domain Exclusion): 显式盲区（含“同行不同岗”盲区，如药剂师对外科主刀、后端对3D美术）。
    """
    node_id: str
    domain: str
    title: str
    mastery_level: int  # 0 | 1 | 2 | 3
    keywords: List[str] = field(default_factory=list)
    source: str = "profession"  # "profession" | "passion_trait" | "partner_osmosis" | "experience"
    learned_from_speaker: str = ""
    exposure_count: int = 1
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EpistemicNode":
        if isinstance(data, cls):
            return data
        return cls(
            node_id=str(data.get("node_id", "")),
            domain=str(data.get("domain", "general")),
            title=str(data.get("title", "")),
            mastery_level=max(0, min(3, int(data.get("mastery_level", 0)))),
            keywords=[str(x) for x in (data.get("keywords") or [])],
            source=str(data.get("source", "profession")),
            learned_from_speaker=str(data.get("learned_from_speaker", "")),
            exposure_count=max(1, int(data.get("exposure_count", 1))),
            embedding=data.get("embedding"),
        )


@dataclass
class WorkAnecdoteCard:
    """
    微型个人职业轶事卡片（Episodic Work Lore Micro-RAG）：
    仅在角色命中 L3 深度本行专长时按需召回 1 条，赋予“随口聊起上周工作真实小插曲”的烟火气，告别教科书式背诵。
    """
    card_id: str
    domain: str
    trigger_keywords: List[str]
    anecdote_text: str
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkAnecdoteCard":
        if isinstance(data, cls):
            return data
        return cls(
            card_id=str(data.get("card_id", "")),
            domain=str(data.get("domain", "general")),
            trigger_keywords=[str(x) for x in (data.get("trigger_keywords") or [])],
            anecdote_text=str(data.get("anecdote_text", "")),
            embedding=data.get("embedding"),
        )


@dataclass
class EpistemicBoundaryReport:
    """角色对当前用户输入话题的细粒度 L0~L3 知识边界裁决报告"""
    status: str  # "in_domain" (L2/L3) | "heard_of_osmosis" (L1) | "peer_blind_spot" (同域隔行L0) | "out_of_domain" (跨行L0) | "general_common"
    mastery_level: int = -1  # -1=通用日常常识, 0=L0盲区, 1=L1耳濡目染, 2=L2同行相邻, 3=L3核心看家专长
    matched_node_title: str = ""
    learned_from_speaker: str = ""
    recalled_anecdote: str = ""
    known_specialized_domains: List[str] = field(default_factory=list)
    input_specialized_domains: List[str] = field(default_factory=list)
    familiar_hit_domains: List[str] = field(default_factory=list)
    unfamiliar_hit_domains: List[str] = field(default_factory=list)
    detected_foreign_terms: List[str] = field(default_factory=list)
    is_sharing_achievement: bool = False


# ==============================================================================
# 2. 细分岗位先天本体种子模板库（精确刻画“同行不同岗”的子体系差异）
# ==============================================================================

ROLE_ONTOLOGY_ARCHETYPES: List[Dict[str, Any]] = [
    {
        "match_keywords": ("pharmacist", "pharmacy", "药师", "药剂", "药房"),
        "primary_domain": "medical_pharma",
        "nodes": [
            EpistemicNode("pharma_rx", "medical_pharma", "门诊处方审核与配伍禁忌", 3,
                          ["处方", "配伍", "头孢", "抗生素", "剂量", "发药", "药房", "药师", "药剂", "用药", "不良反应", "双硫仑"]),
            EpistemicNode("pharma_policy", "medical_pharma", "药品集采目录与药事管理", 3,
                          ["集采", "医保", "原研药", "仿制药", "盘库", "效期", "麻醉药品", "药典"]),
            EpistemicNode("pharma_hosp", "medical_pharma", "医院科室协作与医护职称考", 2,
                          ["医院", "科室", "临床", "护士", "医生", "资格考试", "值班", "夜班", "门诊"]),
            EpistemicNode("pharma_blind_surg", "medical_pharma", "外科手术主刀与影像阅片（医内隔岗盲区）", 0,
                          ["开颅", "主刀", "手术入路", "缝合术", "胸腔镜", "核磁阅片", "导管介入", "外科手术"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard(
                "anec_pharma_1", "medical_pharma",
                ["处方", "配伍", "头孢", "药", "用药", "审核", "风险"],
                "前阵子窗口发药刚拦下一张头孢配藿香正气水的处方，差点引发双硫仑反应，病人一开始还嫌我啰嗦。"
            ),
            WorkAnecdoteCard(
                "anec_pharma_2", "medical_pharma",
                ["盘库", "核对", "资格考试", "夜班", "药房", "集采"],
                "月底药房盘点毒麻精放药品账物相符的时候，差半片都得全科翻底朝天核对，跟过筛子一样。"
            ),
        ],
    },
    {
        "match_keywords": ("frontend", "ui engineer", "前端"),
        "primary_domain": "coding_software",
        "nodes": [
            EpistemicNode("fe_core", "coding_software", "前端交互框架与组件状态渲染", 3,
                          ["react", "vue", "typescript", "css", "dom", "浏览器", "前端", "组件", "页面渲染", "动画"]),
            EpistemicNode("fe_adj", "coding_software", "前后端接口联调与HTTP协议", 2,
                          ["接口", "api", "联调", "json", "打包", "部署", "代码", "bug"]),
            EpistemicNode("fe_blind_be", "coding_software", "底层内核/Java后端事务与并发锁（同行隔栈盲区）", 0,
                          ["spring", "springboot", "jvm", "死锁", "内核驱动", "分布式事务", "ebpf", "cuda"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard(
                "anec_fe_1", "coding_software",
                ["前端", "页面", "样式", "浏览器", "联调", "bug"],
                "上次为了排查 Safari 下一个诡异的滚动穿透重绘问题，硬是跟设计稿逐像素对到半夜。"
            ),
        ],
    },
    {
        "match_keywords": ("software", "backend", "engineer", "coder", "developer", "programmer", "程序员", "软件", "后端", "开发"),
        "primary_domain": "coding_software",
        "nodes": [
            EpistemicNode("swe_core", "coding_software", "后端业务系统架构、并发状态机与模块开发", 3,
                          ["spring", "springboot", "jdk", "java", "python", "后端", "架构", "接口", "数据库",
                           "模块", "借阅模块", "解约模块", "死锁", "并发", "单元测试", "单测", "重构", "代码", "bug", "上线", "开发"]),
            EpistemicNode("swe_adj", "coding_software", "客户端开发流与基础设施部署", 2,
                          ["ios", "编译", "容器", "docker", "linux", "部署", "框架", "编程", "review"]),
            EpistemicNode("swe_blind_art", "coding_software", "3D美术次世代建模与着色器调优（同域隔岗盲区）", 0,
                          ["zbrush", "拓扑绑骨", "次世代贴图", "shader美术", "pbr材质球", "maya蒙皮"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard(
                "anec_swe_1", "coding_software",
                ["spring", "模块", "借阅模块", "解约模块", "状态", "单元测试", "单测", "bug", "上线"],
                "之前写状态流转模块时，以为逻辑闭环稳过，结果线上并发连点直接打出脏数据，最后还是靠补齐边界单测和幂等锁才兜住。"
            ),
            WorkAnecdoteCard(
                "anec_swe_2", "coding_software",
                ["jdk", "框架", "重构", "升级", "依赖", "部署"],
                "上次升底层 JDK 和框架大版本，光是反射兼容和旧三方包冲突就排了整整两天雷。"
            ),
        ],
    },
    {
        "match_keywords": ("singer", "musician", "vocalist", "composer", "歌手", "音乐", "唱作"),
        "primary_domain": "music_stage",
        "nodes": [
            EpistemicNode("music_core", "music_stage", "现场声乐演绎、气息控制与录音棚监棚", 3,
                          ["唱歌", "歌手", "声乐", "高音", "气息", "耳返", "录音棚", "舞台", "演唱会", "副歌", "开嗓"]),
            EpistemicNode("music_adj", "music_stage", "编曲审美与专辑宣发", 2,
                          ["编曲", "混音", "旋律", "和声", "专辑", "音乐", "demo"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard(
                "anec_music_1", "music_stage",
                ["唱歌", "录音棚", "耳返", "舞台", "高音", "开嗓"],
                "有次进棚录副歌最后一句真假音转换，制作人抠细节让我连唱了二十多遍，出棚时嗓子都快冒烟了。"
            ),
        ],
    },
]


# ==============================================================================
# 3. 个人认知本体图谱 (PersonalEpistemicGraph) —— 骨架 + 耳濡目染晋升 + 微卡片召回
# ==============================================================================

class PersonalEpistemicGraph:
    """
    轻量级个人认知本体图谱（Ontology Skeleton + Vector/Lexical Grounding）：
    1. 维护个体独有的 L0~L3 知识子树（精确区分“同行不同岗”）；
    2. 支持【伴侣/挚友耳濡目染动态晋升 (Partner Osmosis)】：亲密关系多次聊起跨行概念后，
       自动从 L0 盲区晋升为 L1 耳濡目染节点（“听你提过好几次 Spring 了，虽然我还是不懂代码细节”）；
    3. 维护微型职业轶事卡片库，仅在 L3 核心专长命中时按需召回 1 条增加真人烟火气。
    """

    OSMOSIS_PROMOTION_THRESHOLD: int = 2  # 亲密伴侣/挚友提及 >= 2 次即晋升为 L1 耳濡目染

    def __init__(
        self,
        profession: str = "",
        embedding_fn: Optional[Callable[[str], List[float]]] = None,
    ):
        self.profession: str = profession or ""
        self.embedding_fn = embedding_fn
        self.nodes: Dict[str, EpistemicNode] = {}
        self.anecdotes: Dict[str, WorkAnecdoteCard] = {}
        # 曝光计数缓冲账本: term_lower -> {"count": int, "domain": str, "speaker_id": str}
        self.exposure_ledger: Dict[str, Dict[str, Any]] = {}
        self._bootstrap_from_profession(self.profession)

    def _bootstrap_from_profession(self, profession: str) -> None:
        prof_lower = (profession or "").lower().strip()
        if not prof_lower:
            return

        matched_archetype = None
        for arch in ROLE_ONTOLOGY_ARCHETYPES:
            if any(kw in prof_lower for kw in arch["match_keywords"]):
                matched_archetype = arch
                break

        if matched_archetype is not None:
            for node in matched_archetype["nodes"]:
                cloned = EpistemicNode.from_dict(node.to_dict())
                self.nodes[cloned.node_id] = cloned
            for card in matched_archetype["anecdotes"]:
                cloned_c = WorkAnecdoteCard.from_dict(card.to_dict())
                self.anecdotes[cloned_c.card_id] = cloned_c
        else:
            # 通用职业兜底：映射到大域 L3
            for dom_key, kw_tuple in PROFESSION_DOMAIN_KEYWORDS.items():
                if any(kw in prof_lower for kw in kw_tuple):
                    nid = f"prof_{dom_key}"
                    self.nodes[nid] = EpistemicNode(
                        node_id=nid,
                        domain=dom_key,
                        title=f"{profession} 本职专业领域",
                        mastery_level=3,
                        keywords=list(SEMANTIC_CONCEPT_CLUSTERS.get(dom_key, ()))[:12],
                        source="profession",
                    )

    def sync_from_traits_and_memories(
        self,
        traits: Sequence[Dict[str, Any]] = (),
        memories: Sequence[Any] = (),
    ) -> None:
        """将角色的正向个人特质爱好 (approach traits) 与亲历记忆动态同步挂载为认知子树节点"""
        for t in traits or ():
            t_dict = t.to_dict() if hasattr(t, "to_dict") else (t if isinstance(t, dict) else None)
            if not t_dict or str(t_dict.get("action_mode", "")).lower() != "approach":
                continue
            raw_entities = [str(e).strip() for e in (t_dict.get("linked_entities") or []) if str(e).strip()]
            if not raw_entities:
                continue
            joined = " ".join(raw_entities)
            clusters = _detect_concept_clusters(joined)
            emo_w = float(t_dict.get("emotional_weight", 0.5))
            # 狂热爱好 (>=0.75) 解锁为 L3 业余发烧专长，普通喜好解锁为 L2 熟悉概念
            level = 3 if emo_w >= 0.75 else 2

            for c in clusters:
                if c in SPECIALIZED_DOMAIN_META:
                    nid = f"passion_{c}_{raw_entities[0].lower()}"
                    if nid not in self.nodes:
                        # 同步把该专业簇常见概念纳入发烧友认知词表（如可回收火箭发烧友懂星舰与凯斯勒现象）
                        kw_pool = list(dict.fromkeys(raw_entities + list(SEMANTIC_CONCEPT_CLUSTERS.get(c, ()))))
                        self.nodes[nid] = EpistemicNode(
                            node_id=nid,
                            domain=c,
                            title=f"个人兴趣专长: {', '.join(raw_entities[:2])}",
                            mastery_level=level,
                            keywords=kw_pool,
                            source="passion_trait",
                        )

        for m in memories or ():
            node = m if isinstance(m, CoreMemoryNode) else (
                CoreMemoryNode.from_dict(m) if isinstance(m, dict) else None
            )
            if not node or node.perspective_focus != "first_person" or node.credibility < 0.90:
                continue
            fact_text = str(node.fact_summary or "")
            # 拦截否定句与跨界免责声明记忆（如“并不在科室工作，也不熟悉医疗行业”、“表示自己不了解Spring框架”）
            if any(neg in fact_text for neg in NEGATION_EXPERIENCE_MARKERS):
                continue
            ents = [str(e).strip() for e in (node.involved_entities or []) if str(e).strip()]
            clusters = _detect_concept_clusters(f"{fact_text} {' '.join(ents)}")
            for c in clusters:
                if c in SPECIALIZED_DOMAIN_META:
                    nid = f"exp_{c}_{ents[0].lower() if ents else 'mem'}"
                    if nid not in self.nodes:
                        self.nodes[nid] = EpistemicNode(
                            node_id=nid,
                            domain=c,
                            title=f"亲历实践经验: {fact_text[:24]}",
                            mastery_level=2,
                            keywords=ents,
                            source="experience",
                        )

    def add_work_anecdote(self, card_id: str, domain: str, trigger_keywords: List[str], anecdote_text: str) -> None:
        self.anecdotes[card_id] = WorkAnecdoteCard(
            card_id=card_id,
            domain=domain,
            trigger_keywords=trigger_keywords,
            anecdote_text=anecdote_text,
        )

    def record_partner_exposure(
        self,
        user_input: str,
        speaker_id: str,
        intimacy: float,
        traits: Sequence[Dict[str, Any]] = (),
        memories: Sequence[Any] = (),
    ) -> List[EpistemicNode]:
        """
        【伴侣/亲友耳濡目染晋升机制 (Partner Osmosis)】：
        当高亲密对象 (intimacy >= 0.60) 聊起角色原本处于 L0 盲区的专业词汇（如程序员伴侣聊 'spring'）时，
        累计提及达到阈值 (默认 2 次) 后，自动在角色的个人认知树上生长出 L1 (Heard-of) 耳濡目染节点！
        """
        if intimacy < 0.60 or not (user_input or "").strip():
            return []

        report = self.evaluate_input(user_input, traits=traits, memories=memories)
        if report.mastery_level != 0 or not report.detected_foreign_terms:
            return []

        primary_unfam_dom = report.unfamiliar_hit_domains[0] if report.unfamiliar_hit_domains else "general"
        promoted: List[EpistemicNode] = []

        for term in report.detected_foreign_terms:
            t_key = term.lower().strip()
            # 跳过已存在 L1+ 节点的词
            if any(
                n.mastery_level >= 1 and any(k.lower() == t_key for k in n.keywords)
                for n in self.nodes.values()
            ):
                continue

            rec = self.exposure_ledger.setdefault(
                t_key, {"count": 0, "domain": primary_unfam_dom, "speaker_id": speaker_id}
            )
            rec["count"] += 1
            if speaker_id and speaker_id not in ("", "unknown", "unknown_stranger"):
                rec["speaker_id"] = speaker_id

            if rec["count"] >= self.OSMOSIS_PROMOTION_THRESHOLD:
                nid = f"osmosis_{primary_unfam_dom}_{t_key}"
                new_node = EpistemicNode(
                    node_id=nid,
                    domain=primary_unfam_dom,
                    title=f"耳濡目染听说过的概念 ({term})",
                    mastery_level=1,
                    keywords=[term, t_key],
                    source="partner_osmosis",
                    learned_from_speaker=rec["speaker_id"],
                    exposure_count=rec["count"],
                )
                self.nodes[nid] = new_node
                promoted.append(new_node)

        return promoted

    def _score_node_match(
        self,
        q_lower: str,
        q_tokens: Set[str],
        q_emb: Optional[List[float]],
        node: EpistemicNode,
    ) -> float:
        exact_hits = 0
        for kw in node.keywords:
            kw_l = kw.lower().strip()
            if kw_l and kw_l in q_lower:
                exact_hits += 1
        if exact_hits > 0:
            return min(1.0, 0.65 + 0.15 * (exact_hits - 1))

        # 向量触角对齐（仅用于定位最接近的个人本体节点，熟练度仍由 node.mastery_level 严格裁决）
        if q_emb is not None and self.embedding_fn is not None:
            if node.embedding is None:
                node.embedding = self.embedding_fn(f"{node.title} {' '.join(node.keywords[:10])}")
            sem = _cosine_similarity(q_emb, node.embedding)
            if sem >= 0.55:
                return sem * 0.85

        n_tokens = _extract_tokens(f"{node.title} {' '.join(node.keywords)}")
        if q_tokens and n_tokens:
            overlap = len(q_tokens & n_tokens)
            lex = overlap / ((len(q_tokens) * len(n_tokens)) ** 0.5)
            return lex if lex >= 0.30 else 0.0
        return 0.0

    def _recall_best_anecdote(
        self,
        q_lower: str,
        q_tokens: Set[str],
        domain_filter: Set[str],
    ) -> str:
        best_card: Optional[WorkAnecdoteCard] = None
        best_score = 0.0
        for card in self.anecdotes.values():
            if domain_filter and card.domain not in domain_filter:
                continue
            kw_hits = sum(1 for kw in card.trigger_keywords if kw.lower() in q_lower)
            score = kw_hits * 0.50
            if score == 0.0 and q_tokens:
                c_tokens = _extract_tokens(f"{' '.join(card.trigger_keywords)} {card.anecdote_text}")
                if c_tokens:
                    score = len(q_tokens & c_tokens) / ((len(q_tokens) * len(c_tokens)) ** 0.5)
            if score > best_score and score >= 0.20:
                best_score = score
                best_card = card
        return best_card.anecdote_text if best_card else ""

    def evaluate_input(
        self,
        user_input: str,
        traits: Sequence[Dict[str, Any]] = (),
        memories: Sequence[Any] = (),
    ) -> EpistemicBoundaryReport:
        """
        核心四级裁决流水线：
        1. 同步最新个人特质与亲历记忆到本体树；
        2. 优先匹配个人本体树中的细粒度节点（L0 同行盲区 / L1 耳濡目染 / L2 同行相邻 / L3 核心看家专长）；
        3. 若命中 L3 专长，从微型职业轶事卡片库按需召回 1 条鲜活工作经验；
        4. 若未命中任何已知个人节点但落在外部专业壁垒簇，裁决为跨行 L0 盲区 (out_of_domain)。
        """
        self.sync_from_traits_and_memories(traits=traits, memories=memories)
        known_domains = sorted({
            n.domain for n in self.nodes.values()
            if n.mastery_level >= 2 and n.domain in SPECIALIZED_DOMAIN_META
        })

        clean_q = (user_input or "").strip()
        if not clean_q:
            return EpistemicBoundaryReport(
                status="general_common",
                mastery_level=-1,
                known_specialized_domains=known_domains,
            )

        q_lower = clean_q.lower()
        q_tokens = _extract_tokens(q_lower)
        q_emb = self.embedding_fn(clean_q) if self.embedding_fn else None
        is_achievement = any(hint in q_lower for hint in ACHIEVEMENT_SHARING_HINTS)

        q_clusters = _detect_concept_clusters(q_lower)
        input_spec = {c for c in q_clusters if c in SPECIALIZED_DOMAIN_META}

        # 1. 在个人本体树上寻找最佳对齐节点（细粒度节点优先于宏观大域）
        scored_nodes: List[Tuple[float, EpistemicNode]] = []
        for node in self.nodes.values():
            s = self._score_node_match(q_lower, q_tokens, q_emb, node)
            if s >= 0.30:
                # 显式 L0 同行隔岗盲区节点在词面精确命中时享有高优先级拦截权，防止被宏观同域吞并
                priority_bonus = 0.08 if node.mastery_level == 0 else (0.04 if node.mastery_level == 1 else 0.0)
                scored_nodes.append((s + priority_bonus, node))

        scored_nodes.sort(key=lambda item: (item[0], item[1].mastery_level), reverse=True)

        if scored_nodes:
            _, top_node = scored_nodes[0]
            lvl = top_node.mastery_level
            dom = top_node.domain

            if lvl == 0:
                # 命中显式“同行不同岗”盲区（如药剂师遇开颅手术、前端遇Spring/JVM死锁）
                foreign = [kw for kw in top_node.keywords if kw.lower() in q_lower][:4]
                return EpistemicBoundaryReport(
                    status="peer_blind_spot",
                    mastery_level=0,
                    matched_node_title=top_node.title,
                    known_specialized_domains=known_domains,
                    input_specialized_domains=sorted(input_spec or {dom}),
                    familiar_hit_domains=[],
                    unfamiliar_hit_domains=[dom],
                    detected_foreign_terms=foreign,
                    is_sharing_achievement=is_achievement,
                )

            if lvl == 1:
                # 命中 L1 耳濡目染节点（如药剂师因程序员伴侣多次提及而听过 Spring）
                foreign = [kw for kw in top_node.keywords if kw.lower() in q_lower][:4]
                return EpistemicBoundaryReport(
                    status="heard_of_osmosis",
                    mastery_level=1,
                    matched_node_title=top_node.title,
                    learned_from_speaker=top_node.learned_from_speaker,
                    known_specialized_domains=known_domains,
                    input_specialized_domains=sorted(input_spec or {dom}),
                    familiar_hit_domains=[],
                    unfamiliar_hit_domains=[dom],
                    detected_foreign_terms=foreign,
                    is_sharing_achievement=is_achievement,
                )

            # L2 (相邻同行) 或 L3 (核心看家专长)
            anecdote = self._recall_best_anecdote(q_lower, q_tokens, {dom}) if lvl == 3 else ""
            return EpistemicBoundaryReport(
                status="in_domain",
                mastery_level=lvl,
                matched_node_title=top_node.title,
                recalled_anecdote=anecdote,
                known_specialized_domains=known_domains,
                input_specialized_domains=sorted(input_spec or {dom}),
                familiar_hit_domains=[dom],
                unfamiliar_hit_domains=[],
                is_sharing_achievement=is_achievement,
            )

        # 2. 未命中细粒度节点，回退宏观专业壁垒域裁决
        if not input_spec:
            return EpistemicBoundaryReport(
                status="general_common",
                mastery_level=-1,
                known_specialized_domains=known_domains,
            )

        known_set = set(known_domains)
        familiar = input_spec & known_set
        unfamiliar = input_spec - known_set

        foreign_terms: List[str] = []
        for dom in sorted(unfamiliar):
            for term in SEMANTIC_CONCEPT_CLUSTERS.get(dom, ()):
                if len(term) >= 2 and term.lower() in q_lower and term not in foreign_terms:
                    foreign_terms.append(term)

        if familiar and not unfamiliar:
            # 属于同一宏观大域但未命中 L3 核心词 -> 归为 L2 同域相邻常识
            return EpistemicBoundaryReport(
                status="in_domain",
                mastery_level=2,
                matched_node_title="同行业相邻常识",
                known_specialized_domains=known_domains,
                input_specialized_domains=sorted(input_spec),
                familiar_hit_domains=sorted(familiar),
                unfamiliar_hit_domains=[],
                is_sharing_achievement=is_achievement,
            )

        return EpistemicBoundaryReport(
            status="out_of_domain",
            mastery_level=0,
            known_specialized_domains=known_domains,
            input_specialized_domains=sorted(input_spec),
            familiar_hit_domains=sorted(familiar),
            unfamiliar_hit_domains=sorted(unfamiliar),
            detected_foreign_terms=foreign_terms[:4],
            is_sharing_achievement=is_achievement,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profession": self.profession,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "anecdotes": {cid: c.to_dict() for cid, c in self.anecdotes.items()},
            "exposure_ledger": dict(self.exposure_ledger),
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        fallback_profession: str = "",
        embedding_fn: Optional[Callable[[str], List[float]]] = None,
    ) -> "PersonalEpistemicGraph":
        prof = str(data.get("profession") or fallback_profession or "")
        graph = cls(profession=prof, embedding_fn=embedding_fn)
        raw_nodes = data.get("nodes")
        if isinstance(raw_nodes, dict) and raw_nodes:
            graph.nodes = {nid: EpistemicNode.from_dict(nd) for nid, nd in raw_nodes.items()}
        raw_anec = data.get("anecdotes")
        if isinstance(raw_anec, dict) and raw_anec:
            graph.anecdotes = {cid: WorkAnecdoteCard.from_dict(cd) for cid, cd in raw_anec.items()}
        raw_ledger = data.get("exposure_ledger")
        if isinstance(raw_ledger, dict):
            graph.exposure_ledger = dict(raw_ledger)
        return graph


# ==============================================================================
# 4. 统一对外评估与四级差异化 Prompt 渲染门面 (兼容原调用签名)
# ==============================================================================

class EpistemicDomainEvaluator:
    """对外门面：兼容无图谱快速静态调用与挂载 PersonalEpistemicGraph 的有状态调用"""

    @classmethod
    def infer_known_domains(
        cls,
        profession: str,
        traits: Sequence[Dict[str, Any]] = (),
        memories: Sequence[Any] = (),
        epistemic_graph: Optional[PersonalEpistemicGraph] = None,
    ) -> Set[str]:
        g = epistemic_graph or PersonalEpistemicGraph(profession=profession)
        g.sync_from_traits_and_memories(traits=traits, memories=memories)
        return {
            n.domain for n in g.nodes.values()
            if n.mastery_level >= 2 and n.domain in SPECIALIZED_DOMAIN_META
        }

    @classmethod
    def evaluate(
        cls,
        user_input: str,
        profession: str,
        traits: Sequence[Dict[str, Any]] = (),
        memories: Sequence[Any] = (),
        epistemic_graph: Optional[PersonalEpistemicGraph] = None,
    ) -> EpistemicBoundaryReport:
        g = epistemic_graph or PersonalEpistemicGraph(profession=profession)
        return g.evaluate_input(user_input=user_input, traits=traits, memories=memories)

    @classmethod
    def render_prompt_directive(
        cls,
        report: EpistemicBoundaryReport,
        profession: str,
        avatar_state: Dict[str, Any],
    ) -> str:
        """将 L0~L3 四级裁决 + 伴侣耳濡目染 + 职业轶事卡片渲染为精准的 System Prompt 行为边界"""
        if report.status == "general_common" or report.mastery_level < 0:
            return ""

        rel = avatar_state.get("active_relationship") or {}
        intimacy = float(rel.get("intimacy", 0.0))
        rel_type = str(rel.get("relation_type", "stranger")).lower()
        ocean = avatar_state.get("ocean_dna") or {}
        trait_A = float(ocean.get("A", 0.5))
        trait_E = float(ocean.get("E", 0.5))
        is_close = intimacy >= 0.50 or rel_type in ("spouse", "confidant", "friend", "parent", "child", "sibling")

        # --- L3: 核心看家专长 + 微型职业轶事卡片注入（严防逐字背诵被二次抽回记忆库）---
        if report.mastery_level == 3:
            anecdote_line = (
                f"- 💼 [PERSONAL WORK INTUITION SEED (绝对严禁照抄原文句式！)]: 背景参考——({report.recalled_anecdote})。"
                "扮演铁律：**绝对禁止**在回复中逐字复述括号里的故事或原句！仅提取其中的技术直觉（如并发锁/边界检查/配伍风险），用你自己不超 15 字的极简口语点拨对方即可。\n"
                if report.recalled_anecdote
                else ""
            )
            return (
                "### EPISTEMIC DOMAIN BOUNDARY (L3 核心看家专长 - 内行直觉激活)\n"
                f"- 🎯 [L3 CORE SPECIALTY ({report.matched_node_title})]: This hits the bullseye of your daily hands-on work "
                f"(or hardcore passion) as a `{profession}`. Speak with effortless insider intuition, practical judgment, "
                "and real-world experience—skip textbook definitions.\n"
                f"{anecdote_line}"
            )

        # --- L2: 同行业相邻常识（懂大逻辑，但不装全栈精通）---
        if report.mastery_level == 2:
            return (
                "### EPISTEMIC DOMAIN BOUNDARY (L2 同域相邻常识 - 懂通理不越界)\n"
                f"- 🔍 [L2 ADJACENT FAMILIARITY ({report.matched_node_title})]: As a `{profession}`, you understand the broad "
                "industry logic and workflow around this topic, though it's not your narrowest daily specialty. "
                "Engage naturally on the high-level principles without pretending to have memorized hyper-specific details.\n"
            )

        # --- L1: 伴侣/亲友耳濡目染（听说过名字，但不懂底层技术细节）---
        if report.mastery_level == 1:
            terms_str = ", ".join(report.detected_foreign_terms) or report.matched_node_title
            source_hint = (
                f"from `{report.learned_from_speaker}`" if report.learned_from_speaker else "from past chats"
            )
            unfam_labels = "、".join(
                SPECIALIZED_DOMAIN_META[d]["label_zh"] for d in report.unfamiliar_hit_domains if d in SPECIALIZED_DOMAIN_META
            ) or "该跨界专业"
            forbidden_jargon = "、".join(
                SPECIALIZED_DOMAIN_META[d]["forbidden_jargon_examples"] for d in report.unfamiliar_hit_domains if d in SPECIALIZED_DOMAIN_META
            )
            return (
                "### EPISTEMIC DOMAIN BOUNDARY (L1 耳濡目染皮毛 - 听过名字但不懂技术)\n"
                f"- 👂 [L1 HEARD-OF VIA OSMOSIS (`{terms_str}`)]: As a `{profession}`, you still do NOT understand the technical mechanics "
                f"of `{unfam_labels}`, BUT you recognize the name `{terms_str}` because you've heard it mentioned repeatedly {source_hint}!\n"
                f"- STRICT JARGON BAN: Still NEVER use deep insider jargon ({forbidden_jargon}).\n"
                f"- AUTHENTIC L1 EXPRESSION: Show warm recognition without faking expertise (e.g., \"又是你常提的那个 {terms_str} 呀，虽然我还是搞不懂里面怎么写的，但看你弄完替你高兴/别太累了\").\n"
            )

        # --- L0 (分支 A): 同行不同岗盲区 (peer_blind_spot，如前端遇Spring内核、药剂师遇外科开刀) ---
        if report.status == "peer_blind_spot":
            terms_str = ", ".join(report.detected_foreign_terms) or report.matched_node_title
            return (
                "### EPISTEMIC DOMAIN BOUNDARY (L0 同行隔岗盲区 - 严禁跨方向装懂)\n"
                f"- ⚠️ [L0 SUB-DOMAIN BLIND SPOT ({report.matched_node_title})]: Although this shares a broad industry with `{profession}`, "
                f"`{terms_str}` belongs to a DIFFERENT specialized track/role that you do NOT practice hands-on!\n"
                "- AUTHENTIC PEER HUMILITY: Explicitly draw your sub-specialty boundary like a real professional "
                "(e.g., \"我是做药房药剂的，外科手术台上的事可不敢乱说\" or \"我平时不写这一块栈，具体细节不太熟\"), then briefly respond to their general point.\n"
            )

        # --- L0 (分支 B): 完全跨行业盲区 (out_of_domain) ---
        unfam_labels = "、".join(
            SPECIALIZED_DOMAIN_META[d]["label_zh"] for d in report.unfamiliar_hit_domains if d in SPECIALIZED_DOMAIN_META
        )
        forbidden_jargon = "、".join(
            SPECIALIZED_DOMAIN_META[d]["forbidden_jargon_examples"] for d in report.unfamiliar_hit_domains if d in SPECIALIZED_DOMAIN_META
        )
        terms_hint = (
            f" (such as `{', '.join(report.detected_foreign_terms)}`)"
            if report.detected_foreign_terms
            else ""
        )

        if is_close:
            if trait_A >= 0.45 or trait_E >= 0.50:
                reaction_guide = (
                    "Because the speaker is close to you (friend/family/partner) and you have a warm/expressive side, "
                    f"openly and affectionately admit you don't know the technical details{terms_hint}, while offering "
                    "genuine admiration or supportive warmth (e.g., \"哇好厉害啊，虽然我都不知道那是什么，但听着就很厉害/很费脑子\")."
                )
            else:
                reaction_guide = (
                    "Because the speaker is very close to you (partner/friend) though your personality is cool/reserved, "
                    f"candidly admit that this field{terms_hint} is outside your `{profession}` wheelhouse without pretending to know it; "
                    "respond with understated care, light everyday analogy from your own work, or quiet encouragement."
                )
        else:
            reaction_guide = (
                "Because you are speaking with an acquaintance/stranger, express your unfamiliarity with understated, "
                f"tactful humility{terms_hint} (e.g., \"我对你们这行不太懂\", \"隔行如隔山，不太了解这个\") and pivot "
                "briefly to the everyday human feeling behind their words—NEVER lecture them on a field you don't work in."
            )

        return (
            "### EPISTEMIC DOMAIN BOUNDARY (L0 跨界专业盲区与防穿帮封印 - 绝对铁律)\n"
            f"- 🚫 [OUT-OF-DOMAIN BLIND SPOT ({unfam_labels})]: You are a `{profession}`, NOT an expert in `{unfam_labels}`!\n"
            f"- STRICT JARGON BAN: NEVER break character by using insider technical jargon from `{unfam_labels}` "
            f"(strictly FORBIDDEN examples: {forbidden_jargon}). Even if the underlying AI model knows these concepts, `{profession}` YOU does not!\n"
            f"- AUTHENTIC CROSS-DOMAIN RESPONSE: {reaction_guide}\n"
        )

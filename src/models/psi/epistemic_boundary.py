from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Set, Tuple

from src.models.memory.memory_node import CoreMemoryNode
from src.models.memory.retriever import SEMANTIC_CONCEPT_CLUSTERS, _detect_concept_clusters


# 需要具备明确职业背景或个人爱好才会精通的【专业壁垒领域簇】
# （吃饭 diet_food、睡眠 rest_fatigue、宠物 pets_animals、社交 intimacy_social 等生活常识人人皆懂，不设专业壁垒）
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

# 常见职业关键词 -> 先天精通的专业领域簇映射
PROFESSION_DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "coding_software": (
        "software", "engineer", "coder", "developer", "programmer", "architect", "backend", "frontend",
        "程序员", "软件", "开发", "工程师", "架构师", "算法",
    ),
    "medical_pharma": (
        "pharmacist", "pharmacy", "doctor", "nurse", "physician", "surgeon", "clinician", "medical",
        "药师", "药剂", "药房", "医生", "护士", "医师", "临床", "医疗",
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

# 标识“对方正在分享自身完成的工作成果/进展”的触发词（用于在跨界亲密关系中激发佩服/赞赏 Admiration）
ACHIEVEMENT_SHARING_HINTS: Tuple[str, ...] = (
    "开发了", "实现了", "写完了", "搞定了", "完成了", "做出来了", "上线了", "通过了", "发了论文", "拿下了",
    "built", "implemented", "finished", "shipped", "solved",
)


@dataclass
class EpistemicBoundaryReport:
    """角色对当前用户输入话题的知识边界评估结果"""
    status: str  # "in_domain" | "out_of_domain" | "general_common"
    known_specialized_domains: List[str] = field(default_factory=list)
    input_specialized_domains: List[str] = field(default_factory=list)
    familiar_hit_domains: List[str] = field(default_factory=list)
    unfamiliar_hit_domains: List[str] = field(default_factory=list)
    detected_foreign_terms: List[str] = field(default_factory=list)
    is_sharing_achievement: bool = False


class EpistemicDomainEvaluator:
    """
    认知知识边界与跨界表达评估器：
    1. 动态构建角色的合法专业知识圈 = 本职工作(profession) ∪ 正向个人特质爱好(approach traits) ∪ 亲历一手机忆(experiential memories)；
    2. 判断当前用户输入命中了【本行熟悉领域】、【跨界陌生盲区】还是【日常通用常识】；
    3. 输出 OCC 动态联动偏置（亲友跨界分享成果 -> 激发 Admiration 夸赞；本行熟悉 -> 激发专业自信）与防穿帮术语封印指令。
    """

    @classmethod
    def infer_known_domains(
        cls,
        profession: str,
        traits: Sequence[Dict[str, Any]] = (),
        memories: Sequence[Any] = (),
    ) -> Set[str]:
        known: Set[str] = set()
        prof_lower = (profession or "").lower().strip()

        # 1. 本职工作直接赋予对应专业领域精通权
        for dom_key, kw_tuple in PROFESSION_DOMAIN_KEYWORDS.items():
            if any(kw in prof_lower for kw in kw_tuple):
                known.add(dom_key)

        # 2. 个人正向特质爱好（如药剂师若有“喜欢科幻/火箭”特质，同样解锁对应知识圈）
        for t in traits or ():
            t_dict = t.to_dict() if hasattr(t, "to_dict") else (t if isinstance(t, dict) else None)
            if not t_dict:
                continue
            if str(t_dict.get("action_mode", "")).lower() != "approach":
                continue
            entities = " ".join(str(e) for e in (t_dict.get("linked_entities") or []))
            clusters = _detect_concept_clusters(entities)
            for c in clusters:
                if c in SPECIALIZED_DOMAIN_META:
                    known.add(c)

        # 3. 角色以第一人称亲身实操过的核心记忆（credibility >= 0.9 且 first_person）
        for m in memories or ():
            node = m if isinstance(m, CoreMemoryNode) else (
                CoreMemoryNode.from_dict(m) if isinstance(m, dict) else None
            )
            if not node:
                continue
            if node.perspective_focus == "first_person" and node.credibility >= 0.90:
                clusters = _detect_concept_clusters(f"{node.fact_summary} {' '.join(node.involved_entities)}")
                for c in clusters:
                    if c in SPECIALIZED_DOMAIN_META:
                        known.add(c)

        return known

    @classmethod
    def evaluate(
        cls,
        user_input: str,
        profession: str,
        traits: Sequence[Dict[str, Any]] = (),
        memories: Sequence[Any] = (),
    ) -> EpistemicBoundaryReport:
        clean_q = (user_input or "").strip()
        known = cls.infer_known_domains(profession, traits, memories)
        if not clean_q:
            return EpistemicBoundaryReport(
                status="general_common",
                known_specialized_domains=sorted(known),
            )

        q_lower = clean_q.lower()
        q_clusters = _detect_concept_clusters(q_lower)
        input_spec = {c for c in q_clusters if c in SPECIALIZED_DOMAIN_META}

        if not input_spec:
            return EpistemicBoundaryReport(
                status="general_common",
                known_specialized_domains=sorted(known),
            )

        familiar = input_spec & known
        unfamiliar = input_spec - known
        is_achievement = any(hint in q_lower for hint in ACHIEVEMENT_SHARING_HINTS)

        # 提取输入中命中的具体跨界陌生词（如 "spring"、"框架"、"借阅模块"），方便提示词点名封印/承认不懂
        foreign_terms: List[str] = []
        for dom in sorted(unfamiliar):
            for term in SEMANTIC_CONCEPT_CLUSTERS.get(dom, ()):
                if len(term) >= 2 and term.lower() in q_lower and term not in foreign_terms:
                    foreign_terms.append(term)

        # 只要主话题落入角色不掌握的专业壁垒且无本行交叉，判定为跨界盲区 out_of_domain
        status = "in_domain" if familiar and not unfamiliar else (
            "out_of_domain" if unfamiliar and not familiar else "in_domain"
        )
        return EpistemicBoundaryReport(
            status=status,
            known_specialized_domains=sorted(known),
            input_specialized_domains=sorted(input_spec),
            familiar_hit_domains=sorted(familiar),
            unfamiliar_hit_domains=sorted(unfamiliar),
            detected_foreign_terms=foreign_terms[:4],
            is_sharing_achievement=is_achievement,
        )

    @classmethod
    def render_prompt_directive(
        cls,
        report: EpistemicBoundaryReport,
        profession: str,
        avatar_state: Dict[str, Any],
    ) -> str:
        """将知识边界判定结果渲染为注入回复 System Prompt 的防穿帮与差异化表达约束"""
        if report.status == "general_common":
            return ""

        rel = avatar_state.get("active_relationship") or {}
        intimacy = float(rel.get("intimacy", 0.0))
        rel_type = str(rel.get("relation_type", "stranger")).lower()
        ocean = avatar_state.get("ocean_dna") or {}
        trait_A = float(ocean.get("A", 0.5))
        trait_E = float(ocean.get("E", 0.5))

        if report.status == "in_domain":
            dom_labels = "、".join(
                SPECIALIZED_DOMAIN_META[d]["label_zh"] for d in report.familiar_hit_domains
            )
            return (
                "### EPISTEMIC DOMAIN BOUNDARY (专业知识圈与跨界真实感约束)\n"
                f"- ✅ [IN-DOMAIN EXPERTISE ({dom_labels})]: This topic falls squarely within your real-world expertise "
                f"as a `{profession}` (or your established personal passions). Speak with natural insider fluency, "
                "direct professional judgment, and grounded practical intuition—no need to explain basic concepts like a textbook.\n"
            )

        # Out-of-domain 跨界盲区：开启防穿帮封印 + 关系/性格差异化“含蓄不懂 / 亲密崇拜”路由
        unfam_labels = "、".join(
            SPECIALIZED_DOMAIN_META[d]["label_zh"] for d in report.unfamiliar_hit_domains
        )
        forbidden_jargon = "、".join(
            SPECIALIZED_DOMAIN_META[d]["forbidden_jargon_examples"] for d in report.unfamiliar_hit_domains
        )
        terms_hint = (
            f" (such as `{', '.join(report.detected_foreign_terms)}`)"
            if report.detected_foreign_terms
            else ""
        )

        is_close = intimacy >= 0.50 or rel_type in ("spouse", "confidant", "friend", "parent", "child", "sibling")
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
            "### EPISTEMIC DOMAIN BOUNDARY (专业知识圈与防穿帮封印 - 绝对铁律)\n"
            f"- 🚫 [OUT-OF-DOMAIN BLIND SPOT ({unfam_labels})]: You are a `{profession}`, NOT an expert in `{unfam_labels}`!\n"
            f"- STRICT JARGON BAN: NEVER break character by using insider technical jargon from `{unfam_labels}` "
            f"(strictly FORBIDDEN examples: {forbidden_jargon}). Even if the underlying AI model knows these concepts, `{profession}` YOU does not!\n"
            f"- AUTHENTIC CROSS-DOMAIN RESPONSE: {reaction_guide}\n"
        )

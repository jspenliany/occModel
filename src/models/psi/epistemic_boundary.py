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
# 0. 11 大宏观专业壁垒域元数据（严格只放【硬核专业术语】作为 technical_terms，
#    彻底剥离“护士/医生/老师/警察/电工/老板”等日常身份词，防止生活八卦误触发专业盲区）
# ==============================================================================

SPECIALIZED_DOMAIN_META: Dict[str, Dict[str, Any]] = {
    "coding_software": {
        "label_zh": "软件工程与代码开发",
        "forbidden_jargon_examples": "单元测试(unit test)、边界条件(edge case)、微服务、IOC容器、并发死锁、重构、幂等锁",
        "technical_terms": (
            "spring", "springboot", "jdk", "java", "python", "react", "vue", "typescript", "sql", "redis",
            "docker", "kubernetes", "git", "bug", "review", "api", "框架", "借阅模块", "解约模块", "模块开发",
            "代码", "写代码", "编程", "程序开发", "接口", "数据库", "单测", "单元测试", "死锁", "重构",
            "系统架构", "微服务", "算法", "编译", "幂等锁", "并发", "前端", "后端", "模型微调",
        ),
    },
    "medical_pharma": {
        "label_zh": "临床医学与药学药房",
        "forbidden_jargon_examples": "药物代谢动力学、配伍禁忌、处方审核规范、血药浓度、临床路径、术式入路",
        "technical_terms": (
            "处方", "配伍", "配伍禁忌", "头孢", "抗生素", "双硫仑", "药代动力学", "血药浓度", "集采", "药典",
            "毒麻精放", "临床路径", "开颅", "主刀", "手术入路", "缝合术", "胸腔镜", "核磁阅片", "导管介入",
            "静脉穿刺", "留置针", "护理文书", "三查七对", "医嘱执行", "资格考试", "医疗资格考试", "执业药师",
            "执业医师", "问诊鉴别", "影像阅片", "病理切片",
        ),
    },
    "aerospace_scifi": {
        "label_zh": "航空航天与轨道工程",
        "forbidden_jargon_examples": "凯斯勒现象(Kessler syndrome)、比冲、霍曼转移轨道、气动热力学、推重比",
        "technical_terms": (
            "星舰", "星链", "可回收火箭", "凯斯勒", "比冲", "霍曼转移", "低轨卫星", "推重比", "气动回收",
            "运载火箭", "starship", "starlink", "rocket", "kessler",
        ),
    },
    "music_stage": {
        "label_zh": "声乐演唱与编曲舞台",
        "forbidden_jargon_examples": "混响压缩比、咽音共鸣腔、母带处理、和声进行、耳返监听调音",
        "technical_terms": (
            "编曲", "混音", "母带", "耳返", "咽音", "共鸣腔", "和声进行", "声乐", "录音棚", "真假音转换",
            "调音台", "分轨", "监听", "demo",
        ),
    },
    "finance_banking": {
        "label_zh": "银行金融与财税实务",
        "forbidden_jargon_examples": "风险敞口对冲、久期凸性、LPR加点基点、同业拆借、表外业务、反洗钱尽调",
        "technical_terms": (
            "对公业务", "授信审批", "风控模型", "反洗钱", "同业拆借", "表外业务", "久期", "期权", "做空",
            "杠杆", "量化", "财报审计", "资产负债表", "坏账拨备", "柜面轧账", "lpr", "基点", "贴现",
        ),
    },
    "legal_judicial": {
        "label_zh": "法律实务与司法审判",
        "forbidden_jargon_examples": "举证责任倒置、诉前保全、构成要件该当性、善意取得、执行异议、庭审质证",
        "technical_terms": (
            "法条", "诉讼", "仲裁", "庭审", "质证", "举证责任", "诉前保全", "判决书", "合议庭", "起诉状",
            "案由", "管辖权", "留置权", "善意取得", "违约金调整", "法考", "量刑", "辩护词", "执行异议",
        ),
    },
    "policing_security": {
        "label_zh": "警务执法与治安勤务",
        "forbidden_jargon_examples": "受立案程序、治安管理处罚裁量、刑事拘留提请批捕、现场勘验笔录、接处警规范",
        "technical_terms": (
            "接处警", "受立案", "治安处罚", "笔录", "讯问", "刑事拘留", "取保候审", "现场勘验", "法医鉴定",
            "盘查规范", "警情研判", "巡逻布控", "执法记录仪", "调解协议",
        ),
    },
    "education_academia": {
        "label_zh": "基础教育与高校学术",
        "forbidden_jargon_examples": "教学大纲课程思政、核心素养评价体系、SCI一区同行评审、国自然基金标书、开题答辩",
        "technical_terms": (
            "教案", "备课", "公开课", "教研组", "学情分析", "分层作业", "国自然", "基金标书", "sci论文", "sci期刊",
            "同行评审", "开题答辩", "盲审", "课题组", "核心期刊", "教资考试", "评职称论文",
        ),
    },
    "trades_maintenance": {
        "label_zh": "水电暖通与家电维修",
        "forbidden_jargon_examples": "空开漏保脱扣曲线、压缩机过载保护、冷媒R32抽真空保压、PPR热熔承插、三相电相序",
        "technical_terms": (
            "空开", "漏电保护", "漏保", "三相电", "零火线", "万用表", "摇表", "绝缘电阻", "配电箱",
            "冷媒", "氟利昂", "抽真空", "压缩机", "四通阀", "外机主板", "毛细管", "ppr", "热熔",
            "水压打压", "止回阀", "角阀", "存水弯", "地漏反味", "疏通管道",
        ),
    },
    "industrial_retail_ops": {
        "label_zh": "纺织制造、商超零售与经营管理",
        "forbidden_jargon_examples": "经纬纱支密度、挡车工断头接头、商超动销率与SKU损耗盘点、KPI绩效校准、现金流周转",
        "technical_terms": (
            "经纱", "纬纱", "纱支", "织布机", "细纱机", "挡车", "断头接头", "验布", "疵点", "定型机",
            "sku", "动销率", "临期盘点", "陈列排面", "损耗率", "理货补货", "客单价", "毛利率", "翻台率",
            "进销存", "供应链账期", "okr", "kpi", "绩效校准", "跨部门拉通", "hc预算",
        ),
    },
    "domestic_service": {
        "label_zh": "专业家政保洁与收纳护理",
        "forbidden_jargon_examples": "中性酶解去油剂配比、石材结晶养护、分区色标抹布防交叉污染、高温蒸汽除螨",
        "technical_terms": (
            "石材结晶", "高温蒸汽除螨", "开荒保洁", "色标抹布", "酶解去油", "重油烟拆洗", "全屋断舍离收纳",
            "月嫂护理", "产康催乳", "精细熨烫",
        ),
    },
    "nuclear_env": {
        "label_zh": "核工程与海洋放射性扩散模型",
        "forbidden_jargon_examples": "公海稀释倍数、贝克勒尔安全阈值、洋流核素扩散模型、生物富集系数定量测算",
        "technical_terms": (
            "核废水", "核污染", "核电站", "放射性同位素", "稀释倍数", "贝克勒尔", "核素扩散", "排海",
        ),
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
    "finance_banking": (
        "banker", "bank", "teller", "trader", "auditor", "accountant", "finance", "analyst",
        "银行", "银行职员", "柜员", "客户经理", "交易员", "审计", "金融", "会计",
    ),
    "legal_judicial": (
        "lawyer", "attorney", "judge", "prosecutor", "legal",
        "律师", "法务", "法官", "检察官",
    ),
    "policing_security": (
        "police", "officer", "auxiliary police", "detective",
        "警察", "民警", "刑警", "交警", "辅警",
    ),
    "education_academia": (
        "teacher", "professor", "lecturer", "researcher",
        "老师", "教师", "班主任", "大学教授", "教授", "讲师",
    ),
    "trades_maintenance": (
        "electrician", "plumber", "hvac", "technician", "repair",
        "电工", "水管工", "水电工", "空调维修", "家电维修", "维修师傅",
    ),
    "industrial_retail_ops": (
        "textile", "factory", "cashier", "retail", "manager", "shop owner", "boss", "merchant",
        "纺织工人", "纺织", "挡车工", "超市营业员", "营业员", "收银员", "部门经理", "经理", "个体户", "老板", "店主",
    ),
    "domestic_service": (
        "housekeeper", "cleaner", "nanny", "maid",
        "家政", "保洁", "家政保洁", "月嫂", "整理师",
    ),
}

ACHIEVEMENT_SHARING_HINTS: Tuple[str, ...] = (
    "开发了", "实现了", "写完了", "搞定了", "完成了", "做出来了", "上线了", "通过了", "发了论文", "拿下了",
    "修好了", "胜诉了", "结案了", "中标了", "built", "implemented", "finished", "shipped", "solved",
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
      * 0 (L0 Blind Spot / Sub-Domain Exclusion): 显式盲区（含“同行不同岗”盲区）。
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
    微型个人职业直觉卡片（Episodic Work Lore Micro-RAG）：
    仅在角色命中 L3 深度本行专长时按需召回 1 条，严禁逐字背诵，仅提供行内实战直觉。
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
    mastery_level: int = -1  # -1=生活日常常识, 0=L0盲区, 1=L1耳濡目染, 2=L2同行相邻, 3=L3核心看家专长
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
# 2. 全社会常见细分岗位先天本体种子库（19 类职业，精确刻画“同行不同岗”差异）
# ==============================================================================

ROLE_ONTOLOGY_ARCHETYPES: List[Dict[str, Any]] = [
    # --- 医疗药学系：药剂师 / 医生 / 护士 ---
    {
        "match_keywords": ("pharmacist", "pharmacy", "药师", "药剂", "药房"),
        "primary_domain": "medical_pharma",
        "nodes": [
            EpistemicNode("pharma_rx", "medical_pharma", "门诊处方审核与配伍禁忌", 3,
                          ["处方", "配伍", "配伍禁忌", "头孢", "抗生素", "剂量", "发药", "药房", "药师", "药剂", "双硫仑", "执业药师"]),
            EpistemicNode("pharma_policy", "medical_pharma", "药品集采目录与药事管理", 3,
                          ["集采", "医保", "原研药", "仿制药", "盘库", "效期", "毒麻精放", "药典"]),
            EpistemicNode("pharma_hosp", "medical_pharma", "医院药事协作与医疗资格考", 2,
                          ["临床路径", "资格考试", "医疗资格考试", "医嘱执行"]),
            EpistemicNode("pharma_blind_surg", "medical_pharma", "外科手术主刀与影像阅片（医内隔岗盲区）", 0,
                          ["开颅", "主刀", "手术入路", "缝合术", "胸腔镜", "核磁阅片", "导管介入", "外科手术"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_pharma_1", "medical_pharma", ["处方", "配伍", "头孢", "抗生素", "双硫仑"],
                             "窗口发药拦截过头孢配含酒精中成药的双硫仑风险，核对配伍不能大意。"),
            WorkAnecdoteCard("anec_pharma_2", "medical_pharma", ["盘库", "集采", "资格考试", "毒麻精放"],
                             "月底药房盘点毒麻精放账物相符时差半片都得复核全单。"),
        ],
    },
    {
        "match_keywords": ("doctor", "physician", "surgeon", "clinician", "医生", "医师", "外科"),
        "primary_domain": "medical_pharma",
        "nodes": [
            EpistemicNode("doc_core", "medical_pharma", "临床问诊鉴别、手术方案与诊疗路径", 3,
                          ["问诊鉴别", "临床路径", "手术入路", "主刀", "缝合术", "胸腔镜", "执业医师", "影像阅片", "病理切片", "处方"]),
            EpistemicNode("doc_adj", "medical_pharma", "常规用药配伍与护理协同", 2,
                          ["头孢", "抗生素", "配伍", "医保", "集采", "资格考试", "医疗资格考试", "医嘱执行"]),
            EpistemicNode("doc_blind_pharma", "medical_pharma", "药房毒麻库存调拨与精细静脉护理实操（医内隔岗）", 0,
                          ["毒麻精放", "药房盘库", "留置针", "护理文书", "三查七对"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_doc_1", "medical_pharma", ["问诊", "临床", "手术", "处方", "病理"],
                             "临床接诊最怕症状不典型漏掉高危指征，多查一项关键指标比事后抢救稳妥。"),
        ],
    },
    {
        "match_keywords": ("nurse", "护士", "护理"),
        "primary_domain": "medical_pharma",
        "nodes": [
            EpistemicNode("nurse_core", "medical_pharma", "静脉穿刺、病房护理与三查七对", 3,
                          ["静脉穿刺", "留置针", "护理文书", "三查七对", "医嘱执行", "配液", "夜班巡房"]),
            EpistemicNode("nurse_adj", "medical_pharma", "常规用药常识与医疗资格考", 2,
                          ["头孢", "抗生素", "临床路径", "资格考试", "医疗资格考试"]),
            EpistemicNode("nurse_blind_surg", "medical_pharma", "主刀手术方案决策与病理阅片（医内隔岗）", 0,
                          ["开颅", "主刀", "手术入路", "病理切片", "药代动力学"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_nurse_1", "medical_pharma", ["留置针", "穿刺", "三查七对", "医嘱"],
                             "夜班核对医嘱最讲究三查七对，再忙也不能省掉床头核对那一步。"),
        ],
    },
    # --- 软件工程系：前端 / 通用后端软件工程师 ---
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
            WorkAnecdoteCard("anec_fe_1", "coding_software", ["前端", "页面", "浏览器", "联调", "bug"],
                             "跨浏览器兼容性排查最耗神，尤其是移动端滚动穿透和重绘闪屏。"),
        ],
    },
    {
        "match_keywords": ("software", "backend", "engineer", "coder", "developer", "programmer", "程序员", "软件", "后端", "开发"),
        "primary_domain": "coding_software",
        "nodes": [
            EpistemicNode("swe_core", "coding_software", "后端业务系统架构、并发状态机与模块开发", 3,
                          ["spring", "springboot", "jdk", "java", "python", "后端", "架构", "系统架构", "接口", "数据库",
                           "借阅模块", "解约模块", "模块开发", "死锁", "并发", "单元测试", "单测", "重构", "代码", "写代码", "bug", "幂等锁"]),
            EpistemicNode("swe_adj", "coding_software", "客户端开发流与基础设施部署", 2,
                          ["ios", "编译", "容器", "docker", "linux", "部署", "框架", "编程", "review", "模型微调"]),
            EpistemicNode("swe_blind_art", "coding_software", "3D美术次世代建模与着色器调优（同域隔岗盲区）", 0,
                          ["zbrush", "拓扑绑骨", "次世代贴图", "shader美术", "pbr材质球", "maya蒙皮"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_swe_1", "coding_software", ["spring", "借阅模块", "解约模块", "模块开发", "单元测试", "单测", "bug", "并发"],
                             "状态流转并发连点最容易打出脏数据，补齐边界单测和幂等锁才稳妥。"),
            WorkAnecdoteCard("anec_swe_2", "coding_software", ["jdk", "框架", "重构", "部署"],
                             "升底层框架大版本最怕反射兼容和旧依赖冲突。"),
        ],
    },
    # --- 教育学术系：大学教授 / 中小学老师 ---
    {
        "match_keywords": ("professor", "university professor", "大学教授", "教授", "讲师"),
        "primary_domain": "education_academia",
        "nodes": [
            EpistemicNode("prof_core", "education_academia", "科研课题申报、SCI同行评审与研究生培养", 3,
                          ["国自然", "基金标书", "sci论文", "sci期刊", "同行评审", "开题答辩", "盲审", "课题组", "核心期刊", "评职称论文"]),
            EpistemicNode("prof_adj", "education_academia", "高校课堂授课与教学大纲", 2,
                          ["备课", "教案", "学情分析"]),
            EpistemicNode("prof_blind_k12", "education_academia", "中小学班级常规与应试提分套路（教内隔岗）", 0,
                          ["教研组", "分层作业", "教资考试", "公开课"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_prof_1", "education_academia", ["国自然", "标书", "sci论文", "sci期刊", "盲审", "论文"],
                             "审基金标书和期刊论文最看重创新逻辑自洽，凑工作量一眼就能看出来。"),
        ],
    },
    {
        "match_keywords": ("teacher", "老师", "教师", "班主任"),
        "primary_domain": "education_academia",
        "nodes": [
            EpistemicNode("teacher_core", "education_academia", "课堂备课、分层作业与班级学情管理", 3,
                          ["教案", "备课", "公开课", "教研组", "学情分析", "分层作业", "教资考试"]),
            EpistemicNode("teacher_adj", "education_academia", "教育教学论文与职称评审", 2,
                          ["评职称论文", "核心期刊"]),
            EpistemicNode("teacher_blind_uni", "education_academia", "高校国家级科研基金与SCI盲审（教内隔岗）", 0,
                          ["国自然", "基金标书", "sci论文", "sci期刊", "同行评审", "开题答辩"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_teacher_1", "education_academia", ["备课", "公开课", "学情", "分层作业"],
                             "带班最讲究因材施教，同样的知识点不分层布置作业，后排学生根本跟不上。"),
        ],
    },
    # --- 政法与司法系：法官 / 律师 / 警察 / 辅警 ---
    {
        "match_keywords": ("judge", "法官"),
        "primary_domain": "legal_judicial",
        "nodes": [
            EpistemicNode("judge_core", "legal_judicial", "庭审驾驭、证据采信与裁判文书说理", 3,
                          ["庭审", "质证", "举证责任", "判决书", "合议庭", "案由", "管辖权", "量刑", "执行异议", "法条"]),
            EpistemicNode("judge_adj", "legal_judicial", "民商事诉讼代理与仲裁程序", 2,
                          ["诉讼", "仲裁", "起诉状", "诉前保全", "法考", "违约金调整"]),
            EpistemicNode("judge_blind_biz", "legal_judicial", "律所案源商务谈判与非诉尽调（法内隔岗）", 0,
                          ["辩护词", "并购尽调"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_judge_1", "legal_judicial", ["庭审", "质证", "举证", "判决书"],
                             "开庭审案只认闭环证据链，口头说得再天花乱坠没有原始凭证也没法采信。"),
        ],
    },
    {
        "match_keywords": ("lawyer", "attorney", "律师", "法务"),
        "primary_domain": "legal_judicial",
        "nodes": [
            EpistemicNode("lawyer_core", "legal_judicial", "民商诉讼代理、合同风控与庭审质证", 3,
                          ["诉讼", "仲裁", "法条", "起诉状", "诉前保全", "质证", "举证责任", "辩护词", "违约金调整", "留置权", "善意取得", "法考"]),
            EpistemicNode("lawyer_adj", "legal_judicial", "合议庭裁判思路与执行程序", 2,
                          ["庭审", "判决书", "管辖权", "执行异议", "案由"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_lawyer_1", "legal_judicial", ["诉讼", "举证", "保全", "法条", "违约金"],
                             "打民商事官司最怕对手转移财产，起诉前先查清线索做诉前保全才稳。"),
        ],
    },
    {
        "match_keywords": ("auxiliary police", "辅警"),
        "primary_domain": "policing_security",
        "nodes": [
            EpistemicNode("auxpol_core", "policing_security", "基层巡逻防控、先期处警协助与矛盾调解", 3,
                          ["巡逻布控", "接处警", "执法记录仪", "调解协议", "盘查规范"]),
            EpistemicNode("auxpol_adj", "policing_security", "治安警情基础流程", 2,
                          ["治安处罚", "笔录", "警情研判"]),
            EpistemicNode("auxpol_blind_cid", "policing_security", "刑事侦查提请批捕与法医勘验（警内隔岗）", 0,
                          ["刑事拘留", "取保候审", "现场勘验", "法医鉴定", "受立案"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_auxpol_1", "policing_security", ["巡逻", "接处警", "调解", "执法记录仪"],
                             "一线先期处警先把执法记录仪开稳、把双方情绪隔开，很多邻里纠纷当场就能降温。"),
        ],
    },
    {
        "match_keywords": ("police", "officer", "detective", "警察", "民警", "刑警", "交警"),
        "primary_domain": "policing_security",
        "nodes": [
            EpistemicNode("pol_core", "policing_security", "受立案执法、治安裁量与现场勘验讯问", 3,
                          ["接处警", "受立案", "治安处罚", "笔录", "讯问", "刑事拘留", "取保候审", "现场勘验", "盘查规范", "警情研判", "执法记录仪", "调解协议"]),
            EpistemicNode("pol_adj", "policing_security", "巡逻防控与基础法医程序", 2,
                          ["巡逻布控", "法医鉴定"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_pol_1", "policing_security", ["受立案", "笔录", "治安处罚", "接处警"],
                             "办案程序容不得半点瑕疵，笔录细节和执法记录仪视频必须严丝合缝。"),
        ],
    },
    # --- 金融银行系：银行职员 ---
    {
        "match_keywords": ("banker", "bank", "teller", "银行", "银行职员", "柜员"),
        "primary_domain": "finance_banking",
        "nodes": [
            EpistemicNode("bank_core", "finance_banking", "银行柜面合规、反洗钱尽调与信贷授信", 3,
                          ["对公业务", "授信审批", "反洗钱", "柜面轧账", "lpr", "基点", "贴现", "坏账拨备"]),
            EpistemicNode("bank_adj", "finance_banking", "资产负债与同业金融常识", 2,
                          ["同业拆借", "表外业务", "资产负债表", "财报审计", "风控模型"]),
            EpistemicNode("bank_blind_quant", "finance_banking", "高频量化期权做空策略（金内隔岗）", 0,
                          ["期权", "做空", "量化", "久期"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_bank_1", "finance_banking", ["反洗钱", "轧账", "授信", "对公"],
                             "每天下班柜面轧账差一分钱都不能走，反洗钱大额流水核查更是红线。"),
        ],
    },
    # --- 蓝领技能与家政系：电工 / 水管工 / 空调维修 / 家政保洁 ---
    {
        "match_keywords": ("electrician", "电工"),
        "primary_domain": "trades_maintenance",
        "nodes": [
            EpistemicNode("elec_core", "trades_maintenance", "强电布线、配电箱空开漏保与三相电排障", 3,
                          ["空开", "漏电保护", "漏保", "三相电", "零火线", "万用表", "摇表", "绝缘电阻", "配电箱"]),
            EpistemicNode("elec_adj", "trades_maintenance", "基础家电供电回路排查", 2,
                          ["压缩机", "外机主板"]),
            EpistemicNode("elec_blind_hvac", "trades_maintenance", "冷媒抽真空保压与给排水热熔（技内隔岗）", 0,
                          ["冷媒", "氟利昂", "抽真空", "四通阀", "ppr", "热熔", "水压打压"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_elec_1", "trades_maintenance", ["空开", "漏保", "零火线", "万用表", "配电箱"],
                             "查跳闸先摇表测绝缘电阻，很多时候不是空开坏了而是潮湿线路轻微漏电。"),
        ],
    },
    {
        "match_keywords": ("plumber", "水管工", "水电工"),
        "primary_domain": "trades_maintenance",
        "nodes": [
            EpistemicNode("plumb_core", "trades_maintenance", "PPR热熔给排水、打压试漏与管网疏通", 3,
                          ["ppr", "热熔", "水压打压", "止回阀", "角阀", "存水弯", "地漏反味", "疏通管道"]),
            EpistemicNode("plumb_adj", "trades_maintenance", "家装基础电路安全常识", 2,
                          ["漏保", "空开"]),
            EpistemicNode("plumb_blind_hvac", "trades_maintenance", "空调制冷剂循环与变频外机板维修（技内隔岗）", 0,
                          ["冷媒", "氟利昂", "抽真空", "压缩机", "四通阀", "外机主板"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_plumb_1", "trades_maintenance", ["ppr", "热熔", "打压", "地漏", "角阀"],
                             "改完暗管一定要打压保压半小时看掉不掉压，封完瓷砖再漏就得全砸了。"),
        ],
    },
    {
        "match_keywords": ("hvac", "空调维修", "家电维修"),
        "primary_domain": "trades_maintenance",
        "nodes": [
            EpistemicNode("hvac_core", "trades_maintenance", "空调制冷剂抽真空保压、压缩机与外机板排障", 3,
                          ["冷媒", "氟利昂", "抽真空", "压缩机", "四通阀", "外机主板", "毛细管"]),
            EpistemicNode("hvac_adj", "trades_maintenance", "空调专线空开与万用表测阻", 2,
                          ["空开", "万用表", "零火线"]),
            EpistemicNode("hvac_blind_plumb", "trades_maintenance", "家装给排水热熔管网施工（技内隔岗）", 0,
                          ["ppr", "热熔", "水压打压", "存水弯", "疏通管道"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_hvac_1", "trades_maintenance", ["冷媒", "抽真空", "压缩机", "外机主板"],
                             "加冷媒前不先查漏点保压抽真空，充完过两天照样不制冷。"),
        ],
    },
    {
        "match_keywords": ("housekeeper", "cleaner", "家政", "保洁", "家政保洁", "月嫂"),
        "primary_domain": "domestic_service",
        "nodes": [
            EpistemicNode("dom_core", "domestic_service", "分区色标深度保洁、重油烟去污与精细收纳", 3,
                          ["石材结晶", "高温蒸汽除螨", "开荒保洁", "色标抹布", "酶解去油", "重油烟拆洗", "全屋断舍离收纳", "精细熨烫"]),
            EpistemicNode("dom_adj", "domestic_service", "母婴居家基础照护常识", 2,
                          ["月嫂护理", "产康催乳"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_dom_1", "domestic_service", ["开荒保洁", "去油", "色标抹布", "石材"],
                             "做保洁最忌讳一块抹布擦全屋，厨卫和客厅必须按颜色分区防交叉污染。"),
        ],
    },
    # --- 制造、商超与经营管理系：纺织工人 / 超市营业员 / 部门经理 / 个体户老板 ---
    {
        "match_keywords": ("textile", "纺织工人", "纺织", "挡车工"),
        "primary_domain": "industrial_retail_ops",
        "nodes": [
            EpistemicNode("tex_core", "industrial_retail_ops", "纺织车间挡车操作、断头接头与坯布验疵", 3,
                          ["经纱", "纬纱", "纱支", "织布机", "细纱机", "挡车", "断头接头", "验布", "疵点", "定型机"]),
            EpistemicNode("tex_blind_ops", "industrial_retail_ops", "商超SKU动销与互联网OKR预算（产销隔岗）", 0,
                          ["sku", "动销率", "okr", "kpi", "绩效校准", "hc预算"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_tex_1", "industrial_retail_ops", ["挡车", "断头", "织布机", "纱支", "疵点"],
                             "车间里机器一响就得眼疾手快巡台，经纱断头慢接几秒布面就出疵点了。"),
        ],
    },
    {
        "match_keywords": ("cashier", "retail", "超市营业员", "营业员", "收银员"),
        "primary_domain": "industrial_retail_ops",
        "nodes": [
            EpistemicNode("retail_core", "industrial_retail_ops", "商超陈列排面、临期盘点与损耗管控", 3,
                          ["sku", "动销率", "临期盘点", "陈列排面", "损耗率", "理货补货", "客单价"]),
            EpistemicNode("retail_adj", "industrial_retail_ops", "基础进销存与毛利概念", 2,
                          ["进销存", "毛利率"]),
            EpistemicNode("retail_blind_tex", "industrial_retail_ops", "纺织厂织机工艺与大厂OKR（产销隔岗）", 0,
                          ["经纱", "纬纱", "织布机", "细纱机", "okr", "hc预算"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_retail_1", "industrial_retail_ops", ["临期", "盘点", "陈列", "损耗", "理货"],
                             "理货最怕生鲜和奶制品没按先进先出倒架，过期一箱全算门店损耗。"),
        ],
    },
    {
        "match_keywords": ("department manager", "manager", "部门经理", "经理"),
        "primary_domain": "industrial_retail_ops",
        "nodes": [
            EpistemicNode("mgr_core", "industrial_retail_ops", "团队OKR/KPI绩效校准、HC预算与跨部门拉通", 3,
                          ["okr", "kpi", "绩效校准", "跨部门拉通", "hc预算"]),
            EpistemicNode("mgr_adj", "industrial_retail_ops", "经营毛利与供应链协作常识", 2,
                          ["毛利率", "客单价", "供应链账期"]),
            EpistemicNode("mgr_blind_tex", "industrial_retail_ops", "一线纺织织机实操（产管隔岗）", 0,
                          ["经纱", "纬纱", "挡车", "断头接头", "细纱机"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_mgr_1", "industrial_retail_ops", ["okr", "kpi", "绩效", "拉通", "hc"],
                             "跨部门拉通最怕权责模糊，目标不拆到具体责任人最后肯定互相扯皮。"),
        ],
    },
    {
        "match_keywords": ("shop owner", "个体户", "老板", "店主", "merchant"),
        "primary_domain": "industrial_retail_ops",
        "nodes": [
            EpistemicNode("owner_core", "industrial_retail_ops", "个体门店进销存、毛利翻台与现金流账期", 3,
                          ["毛利率", "翻台率", "客单价", "进销存", "供应链账期", "损耗率", "动销率"]),
            EpistemicNode("owner_adj", "industrial_retail_ops", "陈列理货与日常经营管理", 2,
                          ["sku", "陈列排面", "理货补货", "临期盘点"]),
            EpistemicNode("owner_blind_corp", "industrial_retail_ops", "大厂OKR校准与纺织机台实操（隔岗）", 0,
                          ["okr", "hc预算", "经纱", "纬纱", "细纱机"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_owner_1", "industrial_retail_ops", ["毛利率", "翻台率", "进销存", "账期", "客单价"],
                             "自己做小生意最看重现金流和账期，账面利润再好看，压货回不了款也白搭。"),
        ],
    },
    # --- 演艺音乐系：歌手 ---
    {
        "match_keywords": ("singer", "musician", "vocalist", "composer", "歌手", "音乐", "唱作"),
        "primary_domain": "music_stage",
        "nodes": [
            EpistemicNode("music_core", "music_stage", "现场声乐演绎、气息控制与录音棚监棚", 3,
                          ["声乐", "耳返", "录音棚", "真假音转换", "咽音", "共鸣腔", "监听"]),
            EpistemicNode("music_adj", "music_stage", "编曲审美与混音母带协作", 2,
                          ["编曲", "混音", "母带", "和声进行", "调音台", "分轨", "demo"]),
        ],
        "anecdotes": [
            WorkAnecdoteCard("anec_music_1", "music_stage", ["录音棚", "耳返", "声乐", "真假音", "咽音"],
                             "进棚录副歌真假音转换最吃气息控制，监听耳返稍微差一点状态就找不对。"),
        ],
    },
]


# ==============================================================================
# 3. 个人认知本体图谱 (PersonalEpistemicGraph) —— 骨架 + 硬核术语门控 + 耳濡目染
# ==============================================================================

class PersonalEpistemicGraph:
    """
    轻量级个人认知本体图谱（Ontology Skeleton + Technical Depth Gate + Partner Osmosis）：
    1. 维护个体独有的 L0~L3 知识子树（覆盖 19+ 常见社会职业，精确区分“同行不同岗”）；
    2. 硬核专业术语门控 + 生活常识豁免：仅出现日常身份词（如“小护士生了 8 斤男孩”）时直接归为 general_common，
       绝不把全人类共享的生活常识误判为专业盲区；
    3. 支持伴侣/挚友耳濡目染动态晋升 (L0 -> L1) 与微型职业直觉卡片按需召回。
    """

    OSMOSIS_PROMOTION_THRESHOLD: int = 2

    def __init__(
        self,
        profession: str = "",
        embedding_fn: Optional[Callable[[str], List[float]]] = None,
    ):
        self.profession: str = profession or ""
        self.embedding_fn = embedding_fn
        self.nodes: Dict[str, EpistemicNode] = {}
        self.anecdotes: Dict[str, WorkAnecdoteCard] = {}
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
            for dom_key, kw_tuple in PROFESSION_DOMAIN_KEYWORDS.items():
                if any(kw in prof_lower for kw in kw_tuple):
                    nid = f"prof_{dom_key}"
                    tech_terms = SPECIALIZED_DOMAIN_META.get(dom_key, {}).get("technical_terms", ())
                    self.nodes[nid] = EpistemicNode(
                        node_id=nid,
                        domain=dom_key,
                        title=f"{profession} 本职专业领域",
                        mastery_level=3,
                        keywords=list(tech_terms)[:16],
                        source="profession",
                    )

    @staticmethod
    def _detect_technical_domains(q_lower: str) -> Dict[str, List[str]]:
        """
        硬核专业术语门控：仅统计真正命中各行业【technical_terms】的领域及命中词，
        彻底排除“护士/医生/老师/警察/老板”等日常称呼引起的误报。
        """
        hits: Dict[str, List[str]] = {}
        for dom_key, meta in SPECIALIZED_DOMAIN_META.items():
            matched_terms = [
                t for t in meta.get("technical_terms", ())
                if t.lower() in q_lower
            ]
            if matched_terms:
                hits[dom_key] = matched_terms
        return hits

    def sync_from_traits_and_memories(
        self,
        traits: Sequence[Dict[str, Any]] = (),
        memories: Sequence[Any] = (),
    ) -> None:
        """将角色的正向个人特质爱好 (approach traits) 与正向亲历记忆动态同步挂载为认知子树节点"""
        for t in traits or ():
            t_dict = t.to_dict() if hasattr(t, "to_dict") else (t if isinstance(t, dict) else None)
            if not t_dict or str(t_dict.get("action_mode", "")).lower() != "approach":
                continue
            raw_entities = [str(e).strip() for e in (t_dict.get("linked_entities") or []) if str(e).strip()]
            if not raw_entities:
                continue
            joined = " ".join(raw_entities).lower()
            tech_hits = self._detect_technical_domains(joined)
            clusters = set(tech_hits.keys()) | (_detect_concept_clusters(joined) & set(SPECIALIZED_DOMAIN_META.keys()))
            emo_w = float(t_dict.get("emotional_weight", 0.5))
            level = 3 if emo_w >= 0.75 else 2

            for c in clusters:
                if c in SPECIALIZED_DOMAIN_META:
                    nid = f"passion_{c}_{raw_entities[0].lower()}"
                    if nid not in self.nodes:
                        kw_pool = list(dict.fromkeys(
                            raw_entities + list(SPECIALIZED_DOMAIN_META[c].get("technical_terms", ()))
                        ))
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
            if any(neg in fact_text for neg in NEGATION_EXPERIENCE_MARKERS):
                continue
            ents = [str(e).strip() for e in (node.involved_entities or []) if str(e).strip()]
            tech_hits = self._detect_technical_domains(f"{fact_text} {' '.join(ents)}".lower())
            for c in tech_hits:
                nid = f"exp_{c}_{ents[0].lower() if ents else 'mem'}"
                if nid not in self.nodes:
                    self.nodes[nid] = EpistemicNode(
                        node_id=nid,
                        domain=c,
                        title=f"亲历实践经验: {fact_text[:24]}",
                        mastery_level=2,
                        keywords=ents or tech_hits[c][:4],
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
        """高亲密对象 (intimacy >= 0.60) 提及 L0 盲区硬核术语满 2 次，自动晋升为 L1 耳濡目染节点"""
        if intimacy < 0.60 or not (user_input or "").strip():
            return []

        report = self.evaluate_input(user_input, traits=traits, memories=memories)
        if report.mastery_level != 0 or not report.detected_foreign_terms:
            return []

        primary_unfam_dom = report.unfamiliar_hit_domains[0] if report.unfamiliar_hit_domains else "general"
        promoted: List[EpistemicNode] = []

        for term in report.detected_foreign_terms:
            t_key = term.lower().strip()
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
            return lex if lex >= 0.35 else 0.0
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
        核心四级裁决流水线（带硬核专业术语门控，确保生活日常常识不误触发专业盲区）：
        1. 若输入未命中任何专业壁垒的硬核术语，也未精确命中个人本体树中的专业节点 -> 直接返回 general_common；
        2. 优先匹配个人本体树细粒度节点 (L0 同行隔岗 / L1 耳濡目染 / L2 同行相邻 / L3 核心看家专长)；
        3. 若命中外部专业壁垒的硬核术语且不在已知知识圈内 -> 返回 L0 out_of_domain。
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

        # 仅按【硬核专业术语】检测专业壁垒（例如“护士生了8斤男孩”无硬核医学术语 -> tech_domain_hits 为空）
        tech_domain_hits = self._detect_technical_domains(q_lower)
        input_spec = set(tech_domain_hits.keys())

        # 1. 在个人本体树上寻找最佳对齐节点
        scored_nodes: List[Tuple[float, EpistemicNode]] = []
        for node in self.nodes.values():
            s = self._score_node_match(q_lower, q_tokens, q_emb, node)
            if s >= 0.35:
                priority_bonus = 0.08 if node.mastery_level == 0 else (0.04 if node.mastery_level == 1 else 0.0)
                scored_nodes.append((s + priority_bonus, node))

        scored_nodes.sort(key=lambda item: (item[0], item[1].mastery_level), reverse=True)

        if scored_nodes:
            _, top_node = scored_nodes[0]
            lvl = top_node.mastery_level
            dom = top_node.domain

            if lvl == 0:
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

        # 2. 若没有任何硬核专业术语命中 -> 纯日常常识话题 (general_common)，不设任何专业盲区封印！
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
            for term in tech_domain_hits.get(dom, ()):
                if term not in foreign_terms:
                    foreign_terms.append(term)

        if familiar and not unfamiliar:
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
# 4. 统一对外评估与四级差异化 Prompt 渲染门面（含生活常识豁免铁律）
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
        """将 L0~L3 四级裁决 + 伴侣耳濡目染 + 职业直觉卡片渲染为精准的 System Prompt 行为边界"""
        if report.status == "general_common" or report.mastery_level < 0:
            return ""

        rel = avatar_state.get("active_relationship") or {}
        intimacy = float(rel.get("intimacy", 0.0))
        rel_type = str(rel.get("relation_type", "stranger")).lower()
        ocean = avatar_state.get("ocean_dna") or {}
        trait_A = float(ocean.get("A", 0.5))
        trait_E = float(ocean.get("E", 0.5))
        is_close = intimacy >= 0.50 or rel_type in ("spouse", "confidant", "friend", "parent", "child", "sibling")

        # --- L3: 核心看家专长 + 微型职业直觉卡片注入 ---
        if report.mastery_level == 3:
            anecdote_line = (
                f"- 💼 [PERSONAL WORK INTUITION SEED (绝对严禁照抄原文句式！)]: 背景参考——({report.recalled_anecdote})。"
                "扮演铁律：**绝对禁止**在回复中逐字复述括号里的故事或原句！仅提取其中的技术直觉，用你自己不超 15 字的极简口语点拨对方即可。\n"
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

        # --- L2: 同行业相邻常识 ---
        if report.mastery_level == 2:
            return (
                "### EPISTEMIC DOMAIN BOUNDARY (L2 同域相邻常识 - 懂通理不越界)\n"
                f"- 🔍 [L2 ADJACENT FAMILIARITY ({report.matched_node_title})]: As a `{profession}`, you understand the broad "
                "industry logic and workflow around this topic, though it's not your narrowest daily specialty. "
                "Engage naturally on the high-level principles without pretending to have memorized hyper-specific details.\n"
            )

        # --- L1: 伴侣/亲友耳濡目染 ---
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
                f"- COMMON-SENSE EXEMPTION: You still possess normal adult everyday common sense—respond naturally to everyday human aspects.\n"
                f"- AUTHENTIC L1 EXPRESSION: Show warm recognition without faking expertise (e.g., \"又是你常提的那个 {terms_str} 呀，虽然我还是搞不懂里面怎么写的，但替你高兴/别太累了\").\n"
            )

        # --- L0 (分支 A): 同行不同岗盲区 ---
        if report.status == "peer_blind_spot":
            terms_str = ", ".join(report.detected_foreign_terms) or report.matched_node_title
            return (
                "### EPISTEMIC DOMAIN BOUNDARY (L0 同行隔岗盲区 - 严禁跨方向装懂)\n"
                f"- ⚠️ [L0 SUB-DOMAIN BLIND SPOT ({report.matched_node_title})]: Although this shares a broad industry with `{profession}`, "
                f"`{terms_str}` belongs to a DIFFERENT specialized track/role that you do NOT practice hands-on!\n"
                "- COMMON-SENSE EXEMPTION: Respond naturally to everyday human/life aspects, only disclaiming the specialized sub-track mechanics.\n"
                "- AUTHENTIC PEER HUMILITY: Explicitly draw your sub-specialty boundary like a real professional "
                "(e.g., \"我是做药房药剂的，外科手术台上的事可不敢乱说\" or \"我平时不写这一块栈，具体细节不太熟\"), then briefly respond to their general point.\n"
            )

        # --- L0 (分支 B): 完全跨行业盲区 ---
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
            "- COMMON-SENSE EXEMPTION: You ONLY lack technical jargon/hands-on skills in this field—you STILL possess full everyday adult common sense "
            "(e.g., knowing an 8-jin newborn is a big baby, overtime is exhausting, exams are stressful). NEVER pretend everyday life facts are 'too technical'!\n"
            f"- AUTHENTIC CROSS-DOMAIN RESPONSE: {reaction_guide}\n"
        )

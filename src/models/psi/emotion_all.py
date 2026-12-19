# filename: emotion_all.py
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo
from src.logger_singleton import logger
from src.utils.util_json import ensure_shanghai_tz, SHANGHAI_TZ, now_shanghai


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, float(val)))


class _DirectedEmotionProxy(dict):
    """
    向后兼容的实时情绪字典代理视图：
    - 读取/遍历时展示 `global_emotions + directed_emotions[last_speaker_id]` 的完整 22 维快照；
    - 外部直接赋值（如单测 `e_layer.active_emotions["Anger"] = 0.0` 或 `["Hope"] = 0.8`）时，
      自动路由写回底层全局池或当前 `last_speaker_id` 专属靶向桶。
    """

    def __init__(self, owner: "OCCEmotionLayer"):
        super().__init__()
        self._owner = owner

    def sync_from_owner(self) -> None:
        merged = self._owner.get_emotions_for_speaker(self._owner.last_speaker_id)
        super().clear()
        super().update(merged)

    def __setitem__(self, key: str, value: float) -> None:
        fval = float(value)
        super().__setitem__(key, fval)
        self._owner._set_emotion_value(key, fval, speaker_id=self._owner.last_speaker_id)

    def update(self, *args, **kwargs) -> None:
        incoming = dict(*args, **kwargs)
        for k, v in incoming.items():
            self[k] = v


class OCCEmotionLayer:
    """
    完备即时情感层（双池指向性隔离升级版）：
    1. 实现全量 22 种 OCC 情感：
       - 12 种【自身境遇与自我归因情绪 (GLOBAL_EMOTION_NAMES)】：全局共享，跨对话者延续；
       - 10 种【人际靶向情绪 (DIRECTED_EMOTION_NAMES)】：按 speaker_id 独立分桶存储，彻底消除跨人串味。
    2. 实现基于大五人格连续矩阵的五大派系“观念内化过滤”扭曲网。
    3. 支持提取针对第三方的残余负面摩擦（External Lingering Emotions），供下游转化为“合理吐槽而非误伤眼前人”。
    """
    ALL_EMOTION_NAMES = [
        "Joy", "Distress", "Hope", "Fear", "Satisfaction", "Fears_Confirmed",
        "Relief", "Disappointment", "Happy_For", "Pity", "Resentment", "Gloating",
        "Pride", "Shame", "Admiration", "Reproach", "Liking", "Disliking",
        "Gratitude", "Anger", "Gratification", "Remorse"
    ]

    # 12 种无特定外部人际靶向的自身境遇/自我评价情绪（跨人延续）
    GLOBAL_EMOTION_NAMES = (
        "Joy", "Distress", "Hope", "Fear", "Satisfaction", "Fears_Confirmed",
        "Relief", "Disappointment", "Pride", "Shame", "Gratification", "Remorse"
    )

    # 10 种强对象指向性的人际情绪（按 speaker_id 分桶物理隔离）
    DIRECTED_EMOTION_NAMES = (
        "Happy_For", "Pity", "Resentment", "Gloating",
        "Admiration", "Reproach", "Liking", "Disliking",
        "Gratitude", "Anger"
    )

    # 跨对话者切换时需要做“归因隔离/可向亲密关系吐槽”提示的负向人际情绪
    NEGATIVE_DIRECTED_NAMES = ("Anger", "Reproach", "Disliking", "Resentment")

    # OCC 标准 11 组正反拮抗情绪对（6 组全局自身池 + 5 组人际靶向池）
    GLOBAL_OPPONENT_PAIRS: Tuple[Tuple[str, str], ...] = (
        ("Joy", "Distress"),
        ("Hope", "Fear"),
        ("Satisfaction", "Fears_Confirmed"),
        ("Relief", "Disappointment"),
        ("Pride", "Shame"),
        ("Gratification", "Remorse"),
    )
    DIRECTED_OPPONENT_PAIRS: Tuple[Tuple[str, str], ...] = (
        ("Happy_For", "Resentment"),
        ("Pity", "Gloating"),
        ("Admiration", "Reproach"),
        ("Liking", "Disliking"),
        ("Gratitude", "Anger"),
    )
    ALL_OPPONENT_PAIRS: Tuple[Tuple[str, str], ...] = GLOBAL_OPPONENT_PAIRS + DIRECTED_OPPONENT_PAIRS
    OPPONENT_MAP: Dict[str, str] = {
        **{pos: neg for pos, neg in ALL_OPPONENT_PAIRS},
        **{neg: pos for pos, neg in ALL_OPPONENT_PAIRS},
    }

    AMBIVALENCE_ARCHETYPES: Dict[Tuple[str, str], str] = {
        ("Joy", "Distress"): "Bittersweet Mixed Affect (悲喜交加：在欣慰与痛楚之间拉扯，切勿表现为纯粹狂喜或纯粹崩溃)",
        ("Hope", "Fear"): "Anxious Anticipation (患得患失：既抱有强烈期盼又深怕希望落空，语气克制试探)",
        ("Satisfaction", "Fears_Confirmed"): "Pyrrhic Realization (惨胜式释然：结果虽在意料之中但代价沉重)",
        ("Relief", "Disappointment"): "Hollow Relief (庆幸中夹杂失落：危机虽解除却难掩遗憾)",
        ("Pride", "Shame"): "Fragile Defensive Pride (自尊与羞耻撕扯：内心心虚却本能嘴硬护短)",
        ("Gratification", "Remorse"): "Guilty Accomplishment (成就感中混杂内疚自责)",
        ("Happy_For", "Resentment"): "Sour-Sweet Envy (替对方高兴的同时忍不住泛起微妙酸意与不甘)",
        ("Pity", "Gloating"): "Conflicted Schadenfreude (表面同情但心底掠过一丝验证预言的冷意)",
        ("Admiration", "Reproach"): "Reluctant Respect (不得不服其专业/逻辑，但仍挑剔反感其行事作风)",
        ("Liking", "Disliking"): "Love-Hate Ambivalence (口嫌体正直：既被吸引亲近又本能嫌弃排斥，切勿一边倒讨好或纯骂街)",
        ("Gratitude", "Anger"): "Grudging Softening (心里余怒未消，但因对方示好而拉不下脸继续硬怼，语气别扭松动)",
    }

    # 22 种 OCC 情绪向 2D 心境空间 (Valence, Arousal) 的单位投影方向向量
    EMOTION_VA_VECTORS: Dict[str, Tuple[float, float]] = {
        "Joy": (+0.90, +0.60),          "Distress": (-0.85, -0.30),
        "Hope": (+0.60, +0.40),         "Fear": (-0.75, +0.85),
        "Satisfaction": (+0.80, +0.20), "Fears_Confirmed": (-0.90, +0.50),
        "Relief": (+0.70, -0.50),       "Disappointment": (-0.75, -0.40),
        "Happy_For": (+0.65, +0.30),    "Pity": (-0.45, -0.25),
        "Resentment": (-0.70, +0.45),   "Gloating": (+0.40, +0.40),
        "Pride": (+0.80, +0.50),        "Shame": (-0.75, +0.30),
        "Admiration": (+0.65, +0.30),   "Reproach": (-0.60, +0.55),
        "Liking": (+0.60, +0.20),       "Disliking": (-0.65, +0.35),
        "Gratitude": (+0.80, +0.25),    "Anger": (-0.85, +0.90),
        "Gratification": (+0.85, +0.35), "Remorse": (-0.80, -0.20),
    }

    # 22 种 OCC 情绪的物理时间半衰期（单位：分钟）
    EMOTION_HALF_LIFE_MINUTES: Dict[str, float] = {
        # 瞬时反应组
        "Joy": 35.0, "Relief": 30.0, "Gloating": 30.0,
        # 常规情绪组
        "Hope": 90.0, "Fear": 75.0, "Satisfaction": 60.0, "Disappointment": 90.0,
        "Happy_For": 60.0, "Pity": 60.0, "Pride": 90.0, "Admiration": 90.0,
        "Liking": 120.0, "Gratitude": 120.0, "Gratification": 75.0,
        # 深度/粘滞情绪组
        "Distress": 180.0, "Anger": 150.0, "Reproach": 180.0,
        "Disliking": 240.0, "Shame": 240.0, "Remorse": 240.0,
        # 长期积怨组
        "Resentment": 720.0, "Fears_Confirmed": 360.0,
    }

    POSITIVE_EMOTION_NAMES = frozenset({
        "Joy", "Hope", "Satisfaction", "Relief", "Happy_For", "Gloating",
        "Pride", "Admiration", "Liking", "Gratitude", "Gratification",
    })
    NEGATIVE_EMOTION_NAMES = frozenset(ALL_EMOTION_NAMES) - POSITIVE_EMOTION_NAMES

    def __init__(self, initial_time: Optional[datetime] = None):
        self.global_emotions: Dict[str, float] = {name: 0.0 for name in self.GLOBAL_EMOTION_NAMES}
        self.directed_emotions: Dict[str, Dict[str, float]] = {}
        self.last_speaker_id: str = "unknown_stranger"
        self.last_updated_at: datetime = ensure_shanghai_tz(initial_time)
        # 记录最近一轮事件实际新激发的即时情绪火花与即时心境增量（供记忆情感印记精准锚定，防历史残留串味）
        self.last_turn_sparks: Dict[str, float] = {}
        self.last_turn_valence_delta: float = 0.0
        self.last_turn_arousal_delta: float = 0.0

        # 维护兼容旧调用方的动态代理字典
        self.active_emotions: _DirectedEmotionProxy = _DirectedEmotionProxy(self)
        self.active_emotions.sync_from_owner()

    def _ensure_speaker_bucket(self, speaker_id: str) -> Dict[str, float]:
        uid = speaker_id or "unknown_stranger"
        if uid not in self.directed_emotions:
            self.directed_emotions[uid] = {name: 0.0 for name in self.DIRECTED_EMOTION_NAMES}
        return self.directed_emotions[uid]

    def _set_emotion_value(self, emo_name: str, value: float, speaker_id: str = "unknown_stranger") -> None:
        clamped = max(0.0, min(1.0, float(value)))
        if emo_name in self.GLOBAL_EMOTION_NAMES:
            self.global_emotions[emo_name] = clamped
        elif emo_name in self.DIRECTED_EMOTION_NAMES:
            uid = speaker_id or "unknown_stranger"
            if clamped <= 0.0 and uid not in self.directed_emotions:
                return
            bucket = self._ensure_speaker_bucket(uid)
            bucket[emo_name] = clamped
            if all(v <= 0.0 for v in bucket.values()):
                self.directed_emotions.pop(uid, None)

    def _add_emotion_spark(
        self,
        emo_name: str,
        delta: float,
        speaker_id: str = "unknown_stranger",
        incoming_suppression: float = 0.45,
    ) -> None:
        if delta <= 0.0:
            return
        opp_name = self.OPPONENT_MAP.get(emo_name)

        if emo_name in self.GLOBAL_EMOTION_NAMES:
            # 新正向/负向火花先即时冲抵池内残存的反向拮抗情绪
            if opp_name and incoming_suppression > 0.0:
                opp_cur = self.global_emotions.get(opp_name, 0.0)
                if opp_cur > 0.0:
                    self.global_emotions[opp_name] = max(0.0, opp_cur - delta * incoming_suppression)
            cur = self.global_emotions.get(emo_name, 0.0)
            self.global_emotions[emo_name] = max(0.0, min(1.0, cur + delta))

        elif emo_name in self.DIRECTED_EMOTION_NAMES:
            bucket = self._ensure_speaker_bucket(speaker_id)
            if opp_name and incoming_suppression > 0.0:
                opp_cur = bucket.get(opp_name, 0.0)
                if opp_cur > 0.0:
                    bucket[opp_name] = max(0.0, opp_cur - delta * incoming_suppression)
            bucket[emo_name] = max(0.0, min(1.0, bucket.get(emo_name, 0.0) + delta))

    def _inhibit_pool_pairs(
        self,
        pool: Dict[str, float],
        pairs: Tuple[Tuple[str, str], ...],
        dominant_drag: float,
        subordinate_inhib: float,
        gap_threshold: float,
        mutual_damping: float,
    ) -> None:
        """
        对指定情绪池内的拮抗情绪对执行侧向相互抑制 (Lateral Mutual Inhibition)：
        - 一方明显占优 (gap >= gap_threshold)：强力压制弱势反向情绪，占优方承受轻微内耗拖累；
        - 双方势均力敌 (gap < gap_threshold)：双方适度内耗阻尼并保留共存，交由下游识别为【混合矛盾情绪态】。
        """
        for pos_emo, neg_emo in pairs:
            v_pos = pool.get(pos_emo, 0.0)
            v_neg = pool.get(neg_emo, 0.0)
            if v_pos <= 0.0 or v_neg <= 0.0:
                continue

            gap = abs(v_pos - v_neg)
            if gap >= gap_threshold:
                if v_pos > v_neg:
                    new_pos = max(0.0, v_pos - dominant_drag * v_neg)
                    new_neg = max(0.0, v_neg - subordinate_inhib * v_pos)
                else:
                    new_neg = max(0.0, v_neg - dominant_drag * v_pos)
                    new_pos = max(0.0, v_pos - subordinate_inhib * v_neg)
            else:
                new_pos = max(0.0, v_pos - mutual_damping * v_neg)
                new_neg = max(0.0, v_neg - mutual_damping * v_pos)

            pool[pos_emo] = min(1.0, new_pos)
            pool[neg_emo] = min(1.0, new_neg)

    def _apply_mutual_inhibition(self, speaker_id: str, inh_cfg=None) -> None:
        dom_drag = getattr(inh_cfg, "dominant_drag_ratio", 0.25)
        sub_inhib = getattr(inh_cfg, "subordinate_inhibition_ratio", 0.65)
        gap_thr = getattr(inh_cfg, "ambivalence_gap_threshold", 0.20)
        mut_damp = getattr(inh_cfg, "ambivalence_mutual_damping", 0.20)

        self._inhibit_pool_pairs(
            self.global_emotions, self.GLOBAL_OPPONENT_PAIRS, dom_drag, sub_inhib, gap_thr, mut_damp
        )
        uid = speaker_id or "unknown_stranger"
        if uid in self.directed_emotions:
            bucket = self.directed_emotions[uid]
            self._inhibit_pool_pairs(
                bucket, self.DIRECTED_OPPONENT_PAIRS, dom_drag, sub_inhib, gap_thr, mut_damp
            )
            if all(v <= 0.0 for v in bucket.values()):
                self.directed_emotions.pop(uid, None)

    def _evaluate_occ_spark(
            self,
            emo_key: str,
            raw_intensity: float,
            mood_mult: float,
            personality_layer,
            fallback_multiplier: float = 1.0,
    ) -> float:
        """
        优先从 personality_layer.config.occ_engine 读取声明式阈值与人格乘数公式；
        若该情绪未在 occ_engine.emotions 中声明，则平滑回退至 fallback_multiplier。
        """
        if raw_intensity <= 0.0:
            return 0.0

        occ_cfg = getattr(personality_layer.config, "occ_engine", None)
        formula = occ_cfg.emotions.get(emo_key) if occ_cfg and occ_cfg.emotions else None

        if formula is None:
            return raw_intensity * fallback_multiplier * mood_mult

        # 1. 计算人格触发阈值 (Threshold)
        thr_cfg = formula.threshold
        thr_trait = _clamp(personality_layer.get_trait(thr_cfg.ocean_trait), 0.0, 1.0)
        eff_thr_trait = (1.0 - thr_trait) if thr_cfg.invert_trait else thr_trait
        threshold = thr_cfg.base_multiplier * eff_thr_trait

        # 未超过心理触发门槛则不激发火花
        net_intensity = raw_intensity - threshold
        if net_intensity <= 0.0:
            return 0.0

        # 2. 连乘所有人格加权系数 (Personality Multipliers)
        p_mult = 1.0
        for comp in formula.personality_multipliers:
            t_val = _clamp(personality_layer.get_trait(comp.ocean_trait), 0.0, 1.0)
            eff_val = (1.0 - t_val) if comp.invert_trait else t_val
            p_mult *= (comp.base_offset + eff_val)

        return net_intensity * p_mult * mood_mult

    def get_ambivalent_emotions(self, speaker_id: str = "unknown_stranger", inh_cfg=None) -> List[Dict]:
        """
        检测当前对话者视角下处于【势均力敌拉扯态】的正反拮抗情绪对，
        避免下游 Prompt 同时注入两条截然相反的强情绪指令导致角色精神分裂。
        """
        min_val = getattr(inh_cfg, "ambivalence_min_intensity", 0.22)
        gap_thr = getattr(inh_cfg, "ambivalence_gap_threshold", 0.20) + 0.05
        merged = self.get_emotions_for_speaker(speaker_id)

        ambivalent_list: List[Dict] = []
        for pos_emo, neg_emo in self.ALL_OPPONENT_PAIRS:
            vp = merged.get(pos_emo, 0.0)
            vn = merged.get(neg_emo, 0.0)
            if vp >= min_val and vn >= min_val and abs(vp - vn) <= gap_thr:
                ambivalent_list.append({
                    "pos_emo": pos_emo,
                    "pos_val": round(vp, 2),
                    "neg_emo": neg_emo,
                    "neg_val": round(vn, 2),
                    "tension_score": round((vp + vn) / 2.0, 2),
                    "description": self.AMBIVALENCE_ARCHETYPES.get(
                        (pos_emo, neg_emo),
                        f"Torn between {pos_emo} and {neg_emo}"
                    ),
                })
        ambivalent_list.sort(key=lambda x: x["tension_score"], reverse=True)
        return ambivalent_list

    def get_emotions_for_speaker(self, speaker_id: str = "unknown_stranger") -> Dict[str, float]:
        """
        合成指定对话者视角下的完整 22 维情绪字典：
        全局自身情绪池 + 该 speaker_id 专属的人际靶向桶（自动屏蔽其他人的靶向情绪）。
        """
        uid = speaker_id or "unknown_stranger"
        speaker_bucket = self.directed_emotions.get(uid, {})
        result: Dict[str, float] = {}
        for name in self.ALL_EMOTION_NAMES:
            if name in self.GLOBAL_EMOTION_NAMES:
                result[name] = self.global_emotions.get(name, 0.0)
            else:
                result[name] = speaker_bucket.get(name, 0.0)
        return result

    def get_external_lingering_emotions(
        self,
        exclude_speaker_id: str = "unknown_stranger",
        min_intensity: float = 0.35,
    ) -> Dict[str, Dict[str, float]]:
        """
        提取针对【非当前说话人】的未消退强负面人际情绪余波（如刚被同事惹毛后面对伴侣）：
        返回格式: {"colleague_01": {"Reproach": 0.8, "Anger": 0.75}}
        """
        uid_exclude = exclude_speaker_id or "unknown_stranger"
        lingering: Dict[str, Dict[str, float]] = {}
        for other_uid, bucket in self.directed_emotions.items():
            if other_uid == uid_exclude:
                continue
            neg_hits = {
                emo: round(val, 2)
                for emo in self.NEGATIVE_DIRECTED_NAMES
                if (val := bucket.get(emo, 0.0)) >= min_intensity
            }
            if neg_hits:
                lingering[other_uid] = neg_hits
        return lingering

    def _decay_value(self, emo_name: str, cur_val: float, minutes: float, trait_N: float, trait_E: float) -> float:
        if cur_val <= 0.0 or minutes <= 0.0:
            return cur_val
        base_half_life = self.EMOTION_HALF_LIFE_MINUTES.get(emo_name, 90.0)
        if emo_name in self.NEGATIVE_EMOTION_NAMES:
            # 高神经质 N 的反刍效应延长负面情绪半衰期（最高 1.8 倍）
            rumination_factor = 1.0 + 0.8 * _clamp(trait_N, 0.0, 1.0)
        else:
            # 高外倾 E 适度延长正面余韵（最高 1.4 倍）
            rumination_factor = 1.0 + 0.4 * _clamp(trait_E, 0.0, 1.0)
        effective_half_life = max(1.0, base_half_life * rumination_factor)
        decayed = cur_val * (0.5 ** (minutes / effective_half_life))
        return 0.0 if decayed < 0.02 else decayed

    def update_decay(
        self,
        elapsed_minutes: Optional[float] = None,
        now: Optional[datetime] = None,
        trait_N: float = 0.5,
        trait_E: float = 0.5,
    ):
        """
        基于真实物理时间 Δt 推进全局情绪池与所有人际分桶的差异化指数衰减，
        并自动回收归零的空桶防内存膨胀。
        """
        self.last_updated_at = ensure_shanghai_tz(self.last_updated_at)
        current_dt = ensure_shanghai_tz(now)
        if elapsed_minutes is not None:
            minutes = max(0.0, float(elapsed_minutes))
            current_dt = self.last_updated_at + timedelta(minutes=minutes)
        else:
            minutes = max(0.0, (current_dt - self.last_updated_at).total_seconds() / 60.0)
        self.last_updated_at = current_dt

        if minutes > 0.0:
            for emo in self.GLOBAL_EMOTION_NAMES:
                self.global_emotions[emo] = self._decay_value(
                    emo, self.global_emotions[emo], minutes, trait_N, trait_E
                )

            empty_uids = []
            for uid, bucket in self.directed_emotions.items():
                for emo in self.DIRECTED_EMOTION_NAMES:
                    bucket[emo] = self._decay_value(
                        emo, bucket.get(emo, 0.0), minutes, trait_N, trait_E
                    )
                if all(v <= 0.0 for v in bucket.values()):
                    empty_uids.append(uid)

            for uid in empty_uids:
                del self.directed_emotions[uid]

        self.active_emotions.sync_from_owner()

    def calculate_occ_spikes(self, raw_appraisal: dict, personality_layer, mood_layer, speaker_id: str = "unknown_stranger"):
        """
        完备即时情感层结算中心（Phase 1 升级版）：
        1. 基于大五人格连续矩阵的归一化五大派系“观念内化过滤”扭曲网（修复归因偏误覆写 Bug）；
        2. 解耦当前说话人与被提及的第三方实体，避免 other_relationship 错位；
        3. 支持双极 future_desirability (正=Hope, 负=Fear) 与双极有界心境乘数；
        4. 全量 22 种 OCC 情绪按 2D (Valence, Arousal) 投影向量统一驱动中期心境层。
        """
        logger.debug("calculate_occ_spikes......begin")
        uid = speaker_id or "unknown_stranger"
        self.last_speaker_id = uid

        # 提取当前说话人的关系契约
        social_graph = personality_layer.config.social_graph
        rel_profile = social_graph.get_relation(uid)
        # 1. 提取当前底层的 OCEAN 核心观念基因 (皆为 0.0 ~ 1.0 之间的浮点数)
        trait_O = personality_layer.get_trait("O")
        trait_C = personality_layer.get_trait("C")
        trait_E = personality_layer.get_trait("E")
        trait_A = personality_layer.get_trait("A")
        trait_N = personality_layer.get_trait("N")

        # 2. 派系引力几何平均 + 理性基准 L1 归一化（消除 3 因子连乘塌缩与越界）
        cfg = personality_layer.config.cognitive_filter
        raw_factions: Dict[str, float] = {}
        for fac_name, fac_cfg in cfg.factions.items():
            product = 1.0
            factor_count = max(1, len(fac_cfg.trait_formula))
            for trait_name, invert in fac_cfg.trait_formula:
                val = _clamp(personality_layer.get_trait(trait_name), 0.0, 1.0)
                product *= (1.0 - val) if invert else val
            raw_factions[fac_name] = product ** (1.0 / factor_count)

        rational_anchor = 0.50
        norm_denom = rational_anchor + sum(raw_factions.values())
        w_factions = {k: v / norm_denom for k, v in raw_factions.items()}

        w_pessimist = w_factions.get("pessimist", 0.0)
        w_optimist = w_factions.get("optimist", 0.0)
        w_victim = w_factions.get("victim", 0.0)
        w_detachment = w_factions.get("detachment", 0.0)
        w_narcissist = w_factions.get("narcissist", 0.0)

        # 3. 提取原始评估输入
        raw_des = _clamp(raw_appraisal.get("desirability", 0.0), -1.0, 1.0)
        raw_blame = _clamp(raw_appraisal.get("blameworthiness", 0.0), -1.0, 1.0)
        raw_self_blame = _clamp(raw_appraisal.get("self_blameworthiness", 0.0), -1.0, 1.0)

        # 初始化内化过滤字典
        filtered_appraisal = {k: v for k, v in raw_appraisal.items()}
        filtered_appraisal["desirability"] = raw_des
        filtered_appraisal["blameworthiness"] = raw_blame
        filtered_appraisal["self_blameworthiness"] = raw_self_blame
        filtered_appraisal["future_desirability"] = _clamp(raw_appraisal.get("future_desirability", 0.0), -1.0, 1.0)
        filtered_appraisal.setdefault("prospect_status", "none")
        filtered_appraisal["other_desirability"] = _clamp(raw_appraisal.get("other_desirability", 0.0), -1.0, 1.0)
        filtered_appraisal["other_relationship"] = _clamp(raw_appraisal.get("other_relationship", 0.0), -1.0, 1.0)
        filtered_appraisal["appealingness"] = _clamp(raw_appraisal.get("appealingness", 0.0), -1.0, 1.0)
        logger.debug(f"filtered_appraisal: {filtered_appraisal}")

        # 4. 执行全连续动态扭曲（各派系按归一化权重撕扯原始输入）
        # --- 维度 A：好事 (raw_des > 0) / 维度 B：坏事 (raw_des <= 0) 的认知内化 ---
        dis_cfg = cfg.good_event_distortion if raw_des > 0 else cfg.bad_event_distortion
        pessimist_effect = w_pessimist * (raw_des * dis_cfg.pessimist)
        optimist_effect = w_optimist * (raw_des * dis_cfg.optimist)
        detachment_effect = w_detachment * (raw_des * dis_cfg.detachment)
        w_rest = max(0.0, 1.0 - (w_pessimist + w_optimist + w_detachment))
        rest_effect = w_rest * raw_des
        filtered_appraisal["desirability"] = _clamp(
            pessimist_effect + optimist_effect + detachment_effect + rest_effect, -1.0, 1.0
        )

        # --- 维度 C：归因偏误与责任内化（先处理他人批评扭曲，再叠加坏事衍生的甩锅/自恋防御，彻底修复覆写 Bug）---
        bias_cfg = cfg.attribution_bias
        if raw_blame < 0:
            logger.debug(f"negative criticism case: {raw_appraisal}")
            blame_after_criticism = (
                w_pessimist * (raw_blame * cfg.criticism_pessimist_multiplier)
                + w_detachment * (raw_blame * cfg.criticism_detachment_multiplier)
                + max(0.0, 1.0 - w_pessimist - w_detachment) * raw_blame
            )
        else:
            blame_after_criticism = raw_blame

        self_blame_after_bias = raw_self_blame
        if raw_des < 0:
            logger.debug(f"hurt attribution bias case: {raw_appraisal}")
            # 偏执受害者(victim)把坏事痛苦转化为对外界指责；自恋派(narcissist)既内化羞耻又反向防御攻击他人
            blame_after_criticism += w_victim * raw_des * bias_cfg.victim_blame_multiplier
            blame_after_criticism += w_narcissist * raw_des * bias_cfg.narcissist_external_blame_multiplier
            # 仅当非明显他人过错 (raw_blame >= -0.2) 或本身存在自责时，才触发自恋派自我羞耻内化，避免被陌生人冒犯时误触 Remorse=1.0
            if raw_blame >= -0.2 or raw_self_blame < 0:
                self_blame_after_bias += w_narcissist * raw_des * bias_cfg.narcissist_self_shame_multiplier

        filtered_appraisal["blameworthiness"] = _clamp(blame_after_criticism, -1.0, 1.0)
        filtered_appraisal["self_blameworthiness"] = _clamp(self_blame_after_bias, -1.0, 1.0)

        # --- 结束滤网，以下使用过滤后的内化数据进行双池路由 OCC 22 模型结算 ---
        desirability = filtered_appraisal["desirability"]
        future_desirability = filtered_appraisal["future_desirability"]
        prospect_status = filtered_appraisal["prospect_status"]
        blameworthiness = filtered_appraisal["blameworthiness"]
        self_blameworthiness = filtered_appraisal["self_blameworthiness"]
        other_desirability = filtered_appraisal["other_desirability"]
        other_relationship = filtered_appraisal["other_relationship"]
        appealingness = filtered_appraisal["appealingness"]

        # 解耦第三方实体与当前说话人：仅当未指明独立第三方或指向当前说话人时，才以当前说话人亲密度锚定
        other_entity_raw = raw_appraisal.get("other_entity_name")
        other_entity = str(other_entity_raw).strip() if other_entity_raw else ""
        is_third_party = bool(other_entity and other_entity.lower() not in (uid.lower(), "self", "speaker", "user"))
        if is_third_party:
            # 若该第三方已在社交图谱中登记，优先采用其真实关系值；否则尊重评估器对该第三方的独立判断
            if other_entity in social_graph.relationships:
                other_relationship = social_graph.relationships[other_entity].effective_intimacy
        elif uid != "unknown_stranger" and not (
            rel_profile.relation_type == "stranger" and rel_profile.interaction_count == 0
        ):
            other_relationship = rel_profile.effective_intimacy

        # 激活情感易伤乘数：越亲近的人（实时亲密度 >= 0.5）带来负面伤害或指责时，内心痛感显著放大
        vuln_amp = (
            1.0 + (rel_profile.emotional_vulnerability - 1.0) * 0.45
            if rel_profile.effective_intimacy >= 0.50 and rel_profile.emotional_vulnerability > 1.0
            else 1.0
        )
        if desirability < 0 and vuln_amp > 1.0:
            desirability = max(-1.0, desirability * vuln_amp)
        if blameworthiness < 0 and vuln_amp > 1.0:
            blameworthiness = max(-1.0, blameworthiness * vuln_amp)

        # 双极有界心境乘数（彻底杜绝极端低谷态下正向情绪翻负）
        neg_mult = (
            mood_layer.get_negative_mood_multiplier()
            if hasattr(mood_layer, "get_negative_mood_multiplier")
            else mood_layer.get_mood_multiplier()
        )
        pos_mult = (
            mood_layer.get_positive_mood_multiplier()
            if hasattr(mood_layer, "get_positive_mood_multiplier")
            else max(0.25, min(1.60, 2.0 - neg_mult))
        )

        inh_cfg = getattr(personality_layer.config, "mutual_inhibition", None)
        inc_sup = getattr(inh_cfg, "incoming_spark_suppression", 0.45)

        turn_sparks: Dict[str, float] = {}

        def _spark(emo_key: str, amount: float):
            if amount <= 0.0:
                return
            self._add_emotion_spark(emo_key, amount, uid, incoming_suppression=inc_sup)
            turn_sparks[emo_key] = turn_sparks.get(emo_key, 0.0) + amount

        # 0. 远期未来前瞻（双极：正=Hope，负=Fear）-> [全局自身池]
        if future_desirability > 0:
            hope_spark = future_desirability * (1.0 + trait_E) * (1.5 - trait_N) * pos_mult
            _spark("Hope", hope_spark)
        elif future_desirability < 0:
            fear_spark = abs(future_desirability) * (1.0 + trait_N) * neg_mult
            _spark("Fear", fear_spark)

        # 1.1 & 1.2 预期类与突发事件结果类 -> [全局自身池]
        if prospect_status == "expected":
            if desirability > 0:
                _spark("Hope", desirability * (1.0 + trait_E) * pos_mult)
            elif desirability < 0:
                _spark("Fear", abs(desirability) * (1.0 + trait_N) * neg_mult)
        elif prospect_status == "confirmed":
            if desirability > 0:
                _spark("Satisfaction", desirability * pos_mult)
            elif desirability < 0:
                _spark("Fears_Confirmed", abs(desirability) * neg_mult)
        elif prospect_status == "disconfirmed":
            if desirability > 0:
                _spark("Disappointment", desirability * neg_mult)
            elif desirability < 0:
                _spark("Relief", abs(desirability) * pos_mult)
        else:  # "none"
            if desirability > 0:
                joy_spark = self._evaluate_occ_spark(
                    "Joy", desirability, pos_mult, personality_layer,
                    fallback_multiplier=(1.0 + trait_E),
                )
                _spark("Joy", joy_spark)
            elif desirability < 0:
                distress_spark = self._evaluate_occ_spark(
                    "Distress", abs(desirability), neg_mult, personality_layer,
                    fallback_multiplier=(1.0 + trait_N),
                )
                _spark("Distress", distress_spark)

        # 1.3 他人遭遇 -> [按 speaker_id 隔离的人际靶向池]
        if other_desirability != 0:
            if other_relationship >= 0:
                if other_desirability > 0:
                    _spark("Happy_For", other_desirability * trait_A * pos_mult)
                else:
                    _spark("Pity", abs(other_desirability) * trait_A)
            else:
                if other_desirability > 0:
                    _spark("Resentment", other_desirability * neg_mult)
                elif desirability >= -0.10:
                    # 仅当讨厌的对象倒霉且【未连累自身/公众利益】时，才产生幸灾乐祸 (Gloating)
                    _spark("Gloating", abs(other_desirability))
                else:
                    # 若讨厌的对象干了损人不利己的坏事（如排放核废水污染海洋，desirability < -0.10），转为谴责而非幸灾乐祸
                    _spark("Reproach", abs(other_desirability) * 0.45 * neg_mult)

        # 2. 行为类：他人行为 -> [靶向池]，自身行为 -> [全局池]
        if blameworthiness > 0:
            _spark("Admiration", blameworthiness * pos_mult)
        elif blameworthiness < 0:
            _spark("Reproach", abs(blameworthiness) * neg_mult)

        if self_blameworthiness > 0:
            _spark("Pride", self_blameworthiness * (0.55 + 0.55 * trait_C) * pos_mult)
        elif self_blameworthiness < 0:
            # 修复低 N (-A 自信型) 人格乘零哑火：保留基础羞愧感知基座 0.50
            _spark("Shame", abs(self_blameworthiness) * (0.50 + 0.60 * trait_N) * neg_mult)

        # 3. 对象属性类 -> [靶向池]（修复低 O / 低 N 人格对喜好与厌恶乘零哑火的问题）
        if appealingness > 0:
            _spark("Liking", appealingness * (0.55 + 0.55 * trait_O) * pos_mult)
        elif appealingness < 0:
            # 自信型人格 (N≈0.07) 面对讨厌或越界事物同样具备明确的厌恶感，保留 0.65 基础敏感度基座
            _spark("Disliking", abs(appealingness) * (0.65 + 0.50 * trait_N) * neg_mult)

        # 4. 复合类：Gratitude/Anger -> [靶向池]，Gratification/Remorse -> [全局池]
        if desirability > 0 and blameworthiness > 0:
            _spark("Gratitude", ((desirability + blameworthiness) / 2.0) * (0.45 + 0.65 * trait_A) * pos_mult)
        if desirability < 0 and blameworthiness < 0:
            raw_anger = (abs(desirability) + abs(blameworthiness)) / 2.0
            anger_spark = self._evaluate_occ_spark(
                "Anger", raw_anger, neg_mult, personality_layer,
                fallback_multiplier=(1.5 - trait_A),
            )
            _spark("Anger", anger_spark)
        if desirability > 0 and self_blameworthiness > 0:
            _spark("Gratification", ((desirability + self_blameworthiness) / 2.0) * pos_mult)
        if desirability < 0 and self_blameworthiness < 0:
            raw_remorse = (abs(desirability) + abs(self_blameworthiness)) / 2.0
            remorse_spark = self._evaluate_occ_spark(
                "Remorse", raw_remorse, neg_mult, personality_layer,
                fallback_multiplier=(0.50 + 0.60 * trait_N),
            )
            _spark("Remorse", remorse_spark)

        # 4.5 处理由矛盾共存特质触发的双向微脉冲（保留“口嫌体正直”张力）
        for pulse in raw_appraisal.get("_ambivalent_pulses") or ():
            pair = pulse.get("pair")
            strength = float(pulse.get("strength", 0.0))
            if pair and len(pair) == 2 and strength > 0.0:
                pos_key, neg_key = pair
                self._add_emotion_spark(pos_key, strength, uid, incoming_suppression=0.0)
                self._add_emotion_spark(neg_key, strength, uid, incoming_suppression=0.0)
                turn_sparks[pos_key] = turn_sparks.get(pos_key, 0.0) + strength
                turn_sparks[neg_key] = turn_sparks.get(neg_key, 0.0) + strength

        # 5. 全量 22 情绪 -> 中期心境层 2D 投影联动，并记录本轮即时火花快照（供记忆情感印记精准锚定）
        self.last_turn_sparks = {k: round(min(1.0, v), 3) for k, v in turn_sparks.items() if v > 0.0}
        if turn_sparks:
            raw_dv = 0.0
            raw_da = 0.0
            for emo_key, spark_val in turn_sparks.items():
                v_dir, a_dir = self.EMOTION_VA_VECTORS.get(emo_key, (0.0, 0.0))
                clamped_spark = min(1.0, spark_val)
                raw_dv += clamped_spark * v_dir
                raw_da += clamped_spark * a_dir
            delta_v = _clamp(0.18 * raw_dv, -0.45, 0.45)
            delta_a = _clamp(0.15 * raw_da, -0.40, 0.40)
            self.last_turn_valence_delta = round(delta_v, 3)
            self.last_turn_arousal_delta = round(delta_a, 3)
            mood_layer.apply_physiological_impact(delta_v=delta_v, delta_a=delta_a)
        else:
            self.last_turn_valence_delta = 0.0
            self.last_turn_arousal_delta = 0.0

        # 6. 执行拮抗情绪侧向相互抑制（消除强相反情绪无衰减并存）
        self._apply_mutual_inhibition(uid, inh_cfg=inh_cfg)

        # 同步刷新兼容代理视图
        self.active_emotions.sync_from_owner()
        logger.debug("calculate_occ_spikes......end")

    def to_dict(self):
        return {
            "global_emotions": dict(self.global_emotions),
            "directed_emotions": {
                uid: dict(bucket) for uid, bucket in self.directed_emotions.items()
                if any(v > 0.0 for v in bucket.values())
            },
            "last_speaker_id": self.last_speaker_id,
            "last_updated_at": self.last_updated_at.isoformat(),
            # 保留旧版快照兼容字段
            "emotions": self.get_emotions_for_speaker(self.last_speaker_id),
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'OCCEmotionLayer':
        instance = cls()
        instance.last_speaker_id = str(data.get("last_speaker_id", "unknown_stranger"))

        ts_raw = data.get("last_updated_at")
        if isinstance(ts_raw, str):
            try:
                instance.last_updated_at = ensure_shanghai_tz(datetime.fromisoformat(ts_raw))
            except ValueError:
                instance.last_updated_at = ensure_shanghai_tz(None)
        elif isinstance(ts_raw, datetime):
            instance.last_updated_at = ensure_shanghai_tz(ts_raw)

        # 1. 优先恢复新版双池隔离结构
        if "global_emotions" in data or "directed_emotions" in data:
            raw_global = data.get("global_emotions", {})
            if isinstance(raw_global, dict):
                for emo_name, emo_val in raw_global.items():
                    if emo_name in instance.GLOBAL_EMOTION_NAMES:
                        instance.global_emotions[emo_name] = max(0.0, min(1.0, float(emo_val)))

            raw_directed = data.get("directed_emotions", {})
            if isinstance(raw_directed, dict):
                for uid, bucket in raw_directed.items():
                    if isinstance(bucket, dict):
                        clean_bucket = {
                            name: max(0.0, min(1.0, float(bucket.get(name, 0.0))))
                            for name in cls.DIRECTED_EMOTION_NAMES
                        }
                        if any(v > 0.0 for v in clean_bucket.values()):
                            instance.directed_emotions[str(uid)] = clean_bucket
        else:
            # 2. 无损兼容旧版扁平存档 ("emotions" 或 "active_emotions")
            saved_emotions = data.get("emotions") if "emotions" in data else data.get("active_emotions", {})
            if isinstance(saved_emotions, dict):
                for emo_name, emo_val in saved_emotions.items():
                    instance._set_emotion_value(emo_name, float(emo_val), speaker_id=instance.last_speaker_id)

        instance.active_emotions.sync_from_owner()
        return instance

# filename: personality.py
import random
from src.models.psi.engine_config import EngineConfig
from src.models.mbti2occ import MBTIToOCCEngine

class PersonalityLayer:
    """
    静态/极慢变性格观念层：
    1. 存储底层认知基因 (OCEAN)。
    2. 具备观念可塑性接口（缓慢自循环）。
    3. 🌟 新增：提供外部降维打击接口（顿悟/权威书籍反转）。
    """

    def __init__(self, mbti_string: str):
        self.config = EngineConfig()
        self.mbti = mbti_string.upper().strip()
        engine_tool = MBTIToOCCEngine()
        self.ocean = engine_tool.convert_mbti_to_ocean(self.mbti, engine_config=self.config)
        # 记录出厂先天人格基线，用于双向可塑性的弹性边界约束
        self.ocean_baseline = dict(self.ocean)

    def get_trait(self, trait_name: str) -> float:
        return self.ocean.get(trait_name, 0.5)

    def dynamic_reshape_trait(self, trait_name: str, delta: float, max_drift: float = 0.25):
        """
        【双向自循环接口】：支持负向磨损与正向疗愈的缓慢人格微调；
        施加向出厂基线 ocean_baseline 的弹性边界保护（最大自然偏移 ±max_drift），避免极端失真。
        """
        if trait_name in self.ocean:
            base = self.ocean_baseline.get(trait_name, self.ocean[trait_name])
            low = max(0.0, base - max_drift)
            high = min(1.0, base + max_drift)
            self.ocean[trait_name] = max(low, min(high, self.ocean[trait_name] + delta))

    # === 🌟 核心新增：外界权威/书籍直击灵魂的观念反转接口 ===
    def paradigm_shift_by_external_source(self, target_trait: str, trigger_text: str, force_value: float):
        """
        降维反转：接收到符合内在某种渴望的文本时，直接跳过缓慢更新与基线边界，瞬间重塑观念并刷新基线。
        """
        if target_trait in self.ocean:
            old_val = self.ocean[target_trait]
            new_val = max(0.0, min(1.0, force_value))
            self.ocean[target_trait] = new_val
            self.ocean_baseline[target_trait] = new_val
            print(f"\n📖 [观念崩塌与重塑] 受到外界核心刺激/阅读书籍。")
            print(f"触发文本: \"{trigger_text}\"")
            print(f"核心观念 [{target_trait}] 发生断裂式突变：{old_val:.2f} ──> {self.ocean[target_trait]:.2f}")

    # 追加入 personality.py 的 PersonalityLayer 类中
    def to_dict(self) -> dict:
        config_data = (
            self.config.model_dump()
            if hasattr(self.config, "model_dump")
            else self.config.dict()
        )
        return {
            "mbti": self.mbti,
            "ocean": self.ocean,
            "ocean_baseline": getattr(self, "ocean_baseline", dict(self.ocean)),
            "config": config_data  # 🌟 完整保留运行时的动态配置（含 social_graph 等）
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'PersonalityLayer':
        # 绕过 init 的随机转化，直接还原锁定数值
        instance = cls.__new__(cls)
        instance.mbti = data["mbti"]
        instance.ocean = dict(data["ocean"])
        instance.ocean_baseline = dict(data.get("ocean_baseline") or instance.ocean)
        if "config" in data and data["config"]:
            instance.config = (
                EngineConfig.model_validate(data["config"])
                if hasattr(EngineConfig, "model_validate")
                else EngineConfig(**data["config"])
            )
        else:
            instance.config = EngineConfig()

        return instance
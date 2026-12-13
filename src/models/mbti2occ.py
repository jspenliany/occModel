import random
from src.models.psi.engine_config import EngineConfig
from src.logger_singleton import logger

class MBTIToOCCEngine:
    def __init__(self):
        # Base mapping dict defining default values for each MBTI trait character
        # High value = closer to 1.0, Low value = closer to 0.0
        # self.trait_ranges = {
        #     'E': (0.65, 0.90), 'I': (0.10, 0.35),  # Maps to Extraversion
        #     'N': (0.65, 0.90), 'S': (0.10, 0.35),  # Maps to Openness
        #     'F': (0.65, 0.90), 'T': (0.10, 0.35),  # Maps to Agreeableness
        #     'J': (0.65, 0.90), 'P': (0.10, 0.35),  # Maps to Conscientiousness
        #     'T_suffix': (0.65, 0.90), 'A_suffix': (0.10, 0.35)  # Maps to Neuroticism
        # }
        logger.debug("MBTIToOCCEngine...init")
        self.engine_config = EngineConfig()

    def convert_mbti_to_ocean(self, mbti_string: str, engine_config: EngineConfig = None) -> dict:
        """
        Converts an MBTI string (e.g., 'INFP-T', 'INTJ-A') to an OCEAN profile.
        Values range between 0.0 and 1.0.
        """
        logger.debug('Converting MBTI to OCEAN...begin')
        clean_mbti = mbti_string.upper().strip()

        # 1. 解析基础 4 码与身份尾缀
        if "-" in clean_mbti:
            parts = clean_mbti.split("-")
            base_mbti = parts[0]
            suffix = parts[1] if len(parts) > 1 else ""
        else:
            base_mbti = clean_mbti
            suffix = ""

        if len(base_mbti) != 4:
            logger.error('Invalid MBTI string: {}'.format(mbti_string))
            raise ValueError("Invalid MBTI format. Expected format like 'INFJ-T' or 'ESTP'.")

        cfg = engine_config if engine_config is not None else self.engine_config
        ranges = cfg.mbti_ranges
        default_range = ranges.DEFAULT

        # 2. 核心显式解耦映射字典
        mbti_property_map = {
            'E': 'mbti_E', 'I': 'mbti_I',
            'N': 'mbti_N', 'S': 'mbti_S',
            'F': 'mbti_F', 'T': 'mbti_T',
            'J': 'mbti_J', 'P': 'mbti_P',
            'A': 'mbti_A',
            'T_suffix': 'mbti_T_suffix'
        }

        # 3. 提取各个轴的具体字符标识（非法尾缀映射为 'INVALID'，触发 DEFAULT 回退）
        char_E_I = base_mbti[0]
        char_N_S = base_mbti[1]
        char_T_F = base_mbti[2]
        char_P_J = base_mbti[3]

        if suffix == 'T':
            char_suffix = 'T_suffix'
        elif suffix == 'A':
            char_suffix = 'A'
        else:
            char_suffix = 'INVALID'

        # 4. 辅助抽样闭包：安全反射配置项中的高低浮点数区间
        def _sample_range(mbti_char: str) -> float:
            prop_name = mbti_property_map.get(mbti_char, "DEFAULT")
            val_range = getattr(ranges, prop_name, default_range)
            return random.uniform(*val_range)

        # 5. 组装规范 OCEAN 基因字典
        ocean = {
            "O": _sample_range(char_N_S),
            "C": _sample_range(char_P_J),
            "E": _sample_range(char_E_I),
            "A": _sample_range(char_T_F),
            "N": _sample_range(char_suffix)
        }
        logger.debug(f"MBTIToOCCEngine.convert_mbti_to_ocean..mbti_str {base_mbti} .result: {ocean}")
        logger.debug('Converting MBTI to OCEAN...end')
        return ocean


if __name__ == "__main__":
    engine = MBTIToOCCEngine()
    for persona in ("INTJ-A", "INFP-T"):
        ocean = engine.convert_mbti_to_ocean(persona)
        print(f"{persona} -> " + ", ".join(f"{k}: {v:.2f}" for k, v in ocean.items()))

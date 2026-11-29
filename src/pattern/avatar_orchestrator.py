import os,json
from src.models.psi.trait import TraitNormalizer
from src.pattern.psi_avatar import PsiAvatar
from src.logger_singleton import logger
from src.utils.util_json import extract_and_parse_json
from datetime import datetime
import zoneinfo

class DateTimeEncoder(json.JSONEncoder):
    """
    自定义的 JSON 编码器，专门拦截并自动序列化 datetime 对象。
    如果遭遇常规数据则正常移交系统底层处理。
    """
    def default(self, obj):
        if isinstance(obj, datetime):
            # 序列化为 ISO 格式字符串，例如: "2026-10-18T06:52:09+08:00"
            return obj.isoformat()
        return super().default(obj)

class AvatarOrchestrator:
    """管理多个数字生命，统一驱动流水线"""
    def __init__(self, llm_client, model_name="google/gemma-4-31b-it", storage_dir="data/psyche_storage"):
        self.llm_client = llm_client
        self.model_name = model_name
        self.avatars = {}
        self.trait_normalizer = TraitNormalizer(llm_client)
        #获取当前 avatar_orchestrator.py 所在的绝对目录 (即 src/pattern/)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 向上跳两层：src/pattern/ -> src/ -> 项目根目录
        project_root = os.path.abspath(os.path.join(current_dir, "../.."))
        #拼接指向根目录下的 data/psyche_storage
        self.storage_dir = os.path.join(project_root, "data", "psyche_storage")
        #确保目录被自动创建
        os.makedirs(self.storage_dir, exist_ok=True)

        logger.info(f"Strict path hydration complete: {self.storage_dir}")

    def register_avatar(self, key: str, avatar: PsiAvatar):
        self.avatars[key] = avatar
        avatar.trait_factory = self.trait_normalizer

    def get_avatar(self, key: str) -> PsiAvatar:
        if key and self.avatars[key]:
            return self.avatars[key]
        return PsiAvatar("default","intp","default",None, None)

    def process_pipeline(self, user_message: str, message_hist: str, speaker_id: str = "unknown_stranger", temperature: float = 0.4) -> dict:
        """核心批处理流：一键让所有注册的智能体感知外部世界并准备好状态"""
        for key, avatar in self.avatars.items():
            logger.info(f"Processing {key} character_name {avatar.get_charactor_name()} profession {avatar.get_profession()}")
            try:
                # 1. 情感反射阶段：让 LLM 评估当前事件对该角色的 OCC 冲击
                messages = avatar.get_reflect_payload(message_hist, user_message, speaker_id=speaker_id)
                response = self.llm_client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                )
                raw_text = response.choices[0].message.content.strip()
                appraisal_data = extract_and_parse_json(raw_text)

                # 2. 状态内化与时钟演进阶段
                avatar.apply_appraisal_and_tick(appraisal_data, speaker_id=speaker_id)

            except Exception as e:
                logger.error(f"Error processing emotional reflection for {key}: {e}")

    def generate_responses(self, context: str, user_message: str, speaker_id: str = "unknown_stranger", temperature: float = 0.4) -> dict:
        """批量生成所有角色的文本回复"""
        responses = {}
        for key, avatar in self.avatars.items():
            logger.info(f"Processing {key} character_name {avatar.get_charactor_name()} profession {avatar.get_profession()}  speaker_id {speaker_id}")
            try:
                messages = avatar.get_common_chat_payload(context, user_message, speaker_id=speaker_id)
                response = self.llm_client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                )
                responses[key] = response.choices[0].message.content.strip()
            except Exception as e:
                responses[key] = f"Generation Error: {e}"
        return responses

    def chat_turn(self, key: str, context: str, user_message: str, speaker_id: str = "unknown_stranger", reflect_tempe: float = 0.15, system_tempe: float = 0.75) -> str:
        avatar = self.avatars[key]

        # 1. 情感反射阶段：让 LLM 评估当前事件对该角色的 OCC 冲击
        reflect_payload = avatar.get_reflect_payload(context, user_message, speaker_id=speaker_id, user_plans=[{"plan_id": "p1", "title": "完成版本发布", "importance": 0.8}])
        response = self.llm_client.chat.completions.create(
            model=self.model_name, messages=reflect_payload, temperature=reflect_tempe
        )
        appraisal_data = extract_and_parse_json(response.choices[0].message.content.strip())

        # 2. 状态内化与时钟演进阶段（让心理时钟真正 Tick 起来！）
        avatar.apply_appraisal_and_tick(appraisal_data, speaker_id=speaker_id)

        # 3. 此时基于最新自然衰减、危机结算后的心理状态，生成文本回复（内生议程已在 get_common_chat_payload 内统一收口）
        chat_payload = avatar.get_common_chat_payload(context, user_message, speaker_id=speaker_id)
        chat_response = self.llm_client.chat.completions.create(
            model=self.model_name, messages=chat_payload, temperature=system_tempe
        )
        reply_text = chat_response.choices[0].message.content.strip()
        avatar.record_chat_turn(user_message, reply_text, speaker_id=speaker_id)
        return reply_text

    def append_trait(self, key: str, trait_text: str,trait_temp=0.15) -> dict:
        """添加特质"""
        logger.debug(f"Appending {key} to trait text: {trait_text}...begin")
        if key not in self.avatars:
            logger.info(f"No avatar found for {key}")
            return {}

        if self.avatars[key]:
            self.avatars[key].append_new_trait(trait_text,temperature=trait_temp)
        logger.debug(f"Successfully appended {key} to trait text: {trait_text}")
        return {}

    def save_all_avatars(self):
        """批量将所有注册的虚拟人状态持久化到本地磁盘"""
        for key, avatar in self.avatars.items():
            try:
                archive_data = avatar.export_avatar_state()
                file_path = os.path.join(self.storage_dir, f"{key}_psyche.json")
                logger.debug(f"Saving archive for {key}: {archive_data}")
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(archive_data, f, ensure_ascii=False, indent=2, cls=DateTimeEncoder)

                logger.info(f"Successfully saved persistence file for avatar key: {key}")
            except Exception as e:
                logger.error(f"Failed to save archive for {key}: {e}")

    def load_avatar_from_storage(self, key: str, lore_factory) -> bool:
        """从本地磁盘读取数据，动态重建或恢复某个特定的虚拟人（包含冷启动实例化与深层状态恢复）"""
        file_path = os.path.join(self.storage_dir, f"{key}_psyche.json")
        if not os.path.exists(file_path):
            logger.warning(f"No persistence file found for key: {key} at {file_path}")
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                archive_data = json.load(f)

            metadata = archive_data.get("metadata", {})

            # 1. 如果运行时实例不存在，利用元数据执行“冷启动”实例化
            if key not in self.avatars:
                logger.info(f"Cold starting avatar instance for key: {key} ...")
                new_avatar = PsiAvatar(
                    character_name=metadata.get("character_name", key),
                    mbti=metadata.get("mbti", "INTP-T"),
                    profession=metadata.get("profession", "unknown"),
                    lore_factory=lore_factory,
                    trait_factory=self.trait_normalizer
                )
                self.register_avatar(key, new_avatar)

            # 2. 调用 PsiAvatar 自身的反序列化方法，将深层状态、社交关系图谱与带时间戳的对话历史灌入内存
            self.avatars[key].load_avatar_state(archive_data)
            logger.info(f"Successfully hydrated avatar [{key}] from storage: {file_path}")
            return True

        except Exception as e:
            logger.error(f"Critical error during loading avatar [{key}] from storage: {e}")
            return False

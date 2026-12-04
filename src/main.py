# filename: main.py
from src.logger_singleton import logger
from src.models.psi.bridge import PSI3DGlassBridge
from src.prompts.prompt_renderer import LLMPromptRenderer
from src.pattern.lore_factory import DynamicLoreFactory
from openai import OpenAI
from src.utils.util_json import extract_and_parse_json
from openai.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam
)
from src.message.message_hist import AvatarChatHistory
from src.pattern.avatar_orchestrator import AvatarOrchestrator
from src.pattern.psi_avatar import PsiAvatar
from src.models.psi.trait import TraitNormalizer



def benchmark_pair_mbti_optimized(lore_factory: DynamicLoreFactory, load_old_snapshot=False):
    llm_client = OpenAI(base_url="http://0.0.0.0:8000/v1", api_key="no-key-required")
    trait_factory = TraitNormalizer(llm_client,"google/gemma-4-31b-it")
    # 初始化协调器
    orchestrator = AvatarOrchestrator(llm_client)

    # 注册角色（通过声明式配置，彻底消灭手动、重复创建变量的繁琐过程）
    orchestrator.register_avatar("cat_intja", PsiAvatar("cat_intja", "INTJ-A", "pharmacist", lore_factory,trait_factory))
    orchestrator.register_avatar("cat_esfpt", PsiAvatar("cat_esfpt", "ESFP-T", "brilliant singer", lore_factory,trait_factory))
    orchestrator.register_avatar("cat_intpt", PsiAvatar("cat_intpt", "INTP-T", "software engineer", lore_factory,trait_factory))

    message_hist = ""

    while True:
        user_input = input("\nUser: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            break

        user_message = user_input
        responses = {}

        # 🚀 优化后的整洁流：
        responses["cat_intja"] = orchestrator.chat_turn("cat_intja", message_hist, user_message)
        responses["cat_esfpt"] = orchestrator.chat_turn("cat_esfpt", message_hist, user_message)
        responses["cat_intpt"] = orchestrator.chat_turn("cat_intpt", message_hist, user_message)

        # 3. 统一结构化打印结果
        logger.info("\n" + "-" * 40 + " OUTPUT " + "-" * 40)
        logger.info(f"User Input: {user_message}")
        for key, reply in responses.items():
            logger.info(f"[{key} Response]: {reply}")
        logger.info("\n" + "-" * 88)

        message_hist += user_message
    orchestrator.save_all_avatars()


if __name__ == "__main__":
    lore_factory = DynamicLoreFactory()
    # run_avatar_pipeline(lore_factory)
    # debug_avatar_pipeline()
    # run_integrated_lifecycle_test()
    # benchmark_pair_mbti(lore_factory)
    benchmark_pair_mbti_optimized(lore_factory, False)

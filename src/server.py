# filename: server.py
import asyncio
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
import uvicorn
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel, Field
from src.logger_singleton import logger
from src.models.psi.engine_config import RelationalProfile
from src.pattern.avatar_orchestrator import AvatarOrchestrator
from src.pattern.lore_factory import DynamicLoreFactory
from src.pattern.psi_avatar import PsiAvatar
from src.prompts.display_rules import DisplayRuleCalculator
from src.utils.util_json import get_now_time_iso


# ==============================================================================
# 0. 全局引擎配置与 FastAPI 生命周期管理
# ==============================================================================
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://0.0.0.0:8000/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "no-key-required")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "google/gemma-4-31b-it")
STORAGE_DIR = os.getenv("PSI_STORAGE_DIR", "data/psyche_storage")

llm_client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
lore_factory = DynamicLoreFactory()
orchestrator = AvatarOrchestrator(
    llm_client=llm_client,
    model_name=LLM_MODEL_NAME,
    storage_dir=STORAGE_DIR,
    enable_async_consolidation=True,
    serialize_llm_calls=True,
)
orchestrator.load_avatar_from_storage("cat_hair",lore_factory)
orchestrator.load_avatar_from_storage("cat_meet",lore_factory)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        f"Virtual Person Managed Engine starting... model={LLM_MODEL_NAME} base_url={LLM_BASE_URL}"
    )
    yield
    logger.info("Virtual Person Managed Engine shutting down, saving states...")
    orchestrator.save_all_avatars(wait_consolidation=True)
    orchestrator.shutdown(wait=True)
    logger.info("Virtual Person Managed Engine stopped cleanly.")


app = FastAPI(
    title="Virtual Person Managed Engine API",
    version="0.2.0",
    lifespan=lifespan,
)


# ==============================================================================
# 1. 请求与响应契约（对齐 ADR-0007 + 扩展关系与节律字段）
# ==============================================================================
class TurnMessage(BaseModel):
    message_id: str
    sender_id: str
    sender_kind: Literal["USER", "PERSONA"] = "USER"
    content: str
    seq: Optional[int] = None
    timestamp: Optional[str] = None


class PersonaSnapshotRequest(BaseModel):
    config_id: str
    version: int = Field(..., ge=1)
    character_name: str
    mbti: str = "INTP-T"
    profession: str = "software engineer"
    core_lore: str = ""
    traits: List[Dict[str, Any]] = Field(default_factory=list)
    memories: List[Dict[str, Any]] = Field(default_factory=list)
    relationships: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="可选：人际关系契约列表（对齐 RelationalProfile 字段）",
    )


class ConversationUpsertRequest(BaseModel):
    persona_id: str
    persona_config_id: Optional[str] = None
    participants: List[Dict[str, Any]] = Field(default_factory=list)
    reset: bool = False
    recent_messages: List[TurnMessage] = Field(default_factory=list)


class TurnCreateRequest(BaseModel):
    turn_id: str
    speaker_id: str = "unknown_stranger"
    messages: List[TurnMessage] = Field(default_factory=list)
    context_hint: str = ""
    user_plans: Optional[List[Dict[str, Any]]] = None
    reflect_temperature: float = 0.15
    reply_temperature: float = 0.75


class TurnCommitRequest(BaseModel):
    status: Literal["COMMITTED", "SUPPRESSED"] = "COMMITTED"
    final_content: Optional[str] = None
    committed_seq: Optional[int] = None


class EngineErrorCode(str, Enum):
    PERSONA_NOT_READY = "PERSONA_NOT_READY"
    CONVERSATION_NOT_FOUND = "CONVERSATION_NOT_FOUND"
    STALE_VERSION = "STALE_VERSION"


def error_response(
    code: EngineErrorCode, message: str, http_status: int = 409
) -> JSONResponse:
    return JSONResponse(
        status_code=http_status,
        content={"error_code": code.value, "message": message},
    )


# ==============================================================================
# 2. 内存状态存储与单会话串行锁管理器
# ==============================================================================
class ConversationSession:
    def __init__(self, conversation_id: str, persona_id: str, config_id: str):
        self.conversation_id = conversation_id
        self.persona_id = persona_id
        self.persona_config_id = config_id
        self.committed_seq: int = 0
        self.seen_message_ids: set[str] = set()
        self.committed_messages: List[Dict[str, Any]] = []
        self.pending_turns: Dict[str, Dict[str, Any]] = {}


class ManagedEngineStore:
    def __init__(self):
        self.personas: Dict[str, Dict[str, Any]] = {}
        self.conversations: Dict[str, ConversationSession] = {}
        self._conv_locks: Dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def get_conv_lock(self, conversation_id: str) -> asyncio.Lock:
        return self._conv_locks[conversation_id]


store = ManagedEngineStore()


# ==============================================================================
# 3. 同步引擎推理辅助函数（供 asyncio.to_thread 调用，避免阻塞事件循环）
# ==============================================================================
def _run_pending_turn_sync(
    avatar: PsiAvatar,
    user_text: str,
    context_hint: str,
    speaker_id: str,
    user_plans: Optional[List[Dict[str, Any]]],
    reflect_temp: float,
    reply_temp: float,
) -> Dict[str, Any]:
    """
    执行单轮认知评估 + 心理内化 + 候选回复生成（不提前写历史、不触发异步巩固），
    严格等待 /commit 接口确认后再落盘。
    """
    lock_ctx = (
        orchestrator._llm_lock if orchestrator.serialize_llm_calls else nullcontext()
    )
    with lock_ctx:
        # 1. 统一单点认知评估 + 四级 OCC 调制 + 物理时钟推进与心理内化
        avatar.appraise_and_update(
            user_input=user_text,
            context=context_hint,
            speaker_id=speaker_id,
            user_plans=user_plans,
            temperature=reflect_temp,
        )

        # 2. 拍下本轮纯净情绪快照（供后续 commit 阶段异步巩固使用，防止串轮）
        emotion_snapshot = avatar.capture_turn_emotion_context(speaker_id=speaker_id)

        # 3. 生成候选回复
        chat_payload = avatar.get_common_chat_payload(
            context=context_hint,
            user_input=user_text,
            speaker_id=speaker_id,
        )
        chat_resp = llm_client.chat.completions.create(
            model=orchestrator.model_name,
            messages=chat_payload,
            temperature=reply_temp,
        )
        reply_text = (chat_resp.choices[0].message.content or "").strip()

    # 4. 提取最新心理状态与表里分离/拟真节律元数据
    state_snapshot = avatar.engine.get_current_avatar_state(speaker_id=speaker_id)
    strategy = DisplayRuleCalculator.compute(state_snapshot)

    return {
        "reply_text": reply_text,
        "emotion_snapshot": emotion_snapshot,
        "state_snapshot": state_snapshot,
        "masking_level": strategy.masking_level,
        "strategy_code": strategy.strategy_code,
        "suggested_delay_seconds": strategy.suggested_delay_seconds,
        "bubble_mode": strategy.bubble_mode,
    }


def _sync_avatar_history(avatar: PsiAvatar, messages: List[Dict[str, Any]]) -> None:
    """将 ConversationSession 的消息列表同步灌入 PsiAvatar 的短期历史窗口"""
    hydrated = []
    for m in messages:
        hydrated.append(
            {
                "role": "assistant" if m.get("sender_kind") == "PERSONA" else "user",
                "content": m.get("content", ""),
                "timestamp": m.get("timestamp") or get_now_time_iso(),
                "speaker": m.get("sender_id", "unknown"),
                "credibility": 0.75 if m.get("sender_kind") == "PERSONA" else 1.0,
            }
        )
    avatar.message_history.load_history(hydrated)


# ==============================================================================
# 4. 核心业务路由
# ==============================================================================
@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "protocol": "managed",
        "model": LLM_MODEL_NAME,
        "personas_count": len(store.personas),
        "conversations_count": len(store.conversations),
    }


@app.put("/v1/personas/{persona_id}")
async def upsert_persona(persona_id: str, req: PersonaSnapshotRequest):
    """同步全量人设快照至 PsiAvatar；按 version 拒绝旧数据"""
    start = time.perf_counter()
    existing = store.personas.get(persona_id)
    if existing and req.version < existing["version"]:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.warning(
            f"upsert_persona stale_version persona_id={persona_id} "
            f"incoming={req.version} current={existing['version']} elapsed_ms={elapsed_ms}"
        )
        return error_response(
            EngineErrorCode.STALE_VERSION,
            f"Incoming version {req.version} is older than {existing['version']}",
            http_status=status.HTTP_409_CONFLICT,
        )

    # 1. 创建或复用已注册的 PsiAvatar（保留运行中的情绪/心境/关系演化状态）
    avatar = orchestrator.avatars.get(persona_id)
    if avatar is None:
        avatar = PsiAvatar(
            character_name=req.character_name,
            mbti=req.mbti,
            profession=req.profession,
            lore_factory=lore_factory,
            trait_factory=orchestrator.trait_normalizer,
            llm_client=llm_client,
            model_name=LLM_MODEL_NAME,
        )
        orchestrator.register_avatar(persona_id, avatar)
    else:
        with avatar._state_lock:
            avatar.character_name = req.character_name
            avatar.profession = req.profession
            avatar.engine.profession = req.profession
            avatar.renderer.character_name = req.character_name
            avatar.renderer.profession = req.profession

    # 2. 同步特质、记忆、社交关系契约与 L0~L3 知识本体图谱
    now_iso = get_now_time_iso()
    if req.traits:
        avatar.update_trait(req.traits, update_time=now_iso)
    if req.memories:
        avatar.update_memory(req.memories, update_time=now_iso)
    for rel_dict in req.relationships:
        try:
            profile = RelationalProfile(**rel_dict)
            avatar.register_relationship(profile)
        except Exception as exc:
            logger.warning(f"Invalid relationship profile skipped for {persona_id}: {exc}")

    with avatar._state_lock:
        avatar.epistemic_graph.sync_from_traits_and_memories(
            traits=avatar.trait_list,
            memories=avatar.core_memories,
        )

    runtime_state = avatar.engine.get_current_avatar_state()
    store.personas[persona_id] = {
        "persona_id": persona_id,
        "config_id": req.config_id,
        "version": req.version,
        "character_name": req.character_name,
        "mbti": req.mbti,
        "profession": req.profession,
        "core_lore": req.core_lore,
        "runtime_state": runtime_state,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        f"upsert_persona persona_id={persona_id} config_id={req.config_id} "
        f"version={req.version} traits={len(avatar.trait_list)} "
        f"memories={len(avatar.core_memories)} elapsed_ms={elapsed_ms}"
    )
    return {
        "persona_id": persona_id,
        "config_id": req.config_id,
        "version": req.version,
        "status": "READY",
    }


@app.get("/v1/personas/{persona_id}/state")
async def get_persona_state(persona_id: str, speaker_id: str = "unknown_stranger"):
    """供前端心理看板实时拉取指定角色在当前说话人视角下的 3D-Glass 心理状态"""
    avatar = orchestrator.avatars.get(persona_id)
    if avatar is None:
        return error_response(
            EngineErrorCode.PERSONA_NOT_READY,
            f"Persona {persona_id} not synced yet",
            http_status=status.HTTP_404_NOT_FOUND,
        )
    state = avatar.engine.get_current_avatar_state(speaker_id=speaker_id)
    state["motive_tank"] = avatar.appraiser.motive_tank.snapshot()
    return {"persona_id": persona_id, "speaker_id": speaker_id, "state": state}


@app.put("/v1/conversations/{conversation_id}")
async def upsert_conversation(conversation_id: str, req: ConversationUpsertRequest):
    """绑定会话与人设版本；reset=True 时用 recent_messages 重建 PsiAvatar 短期记忆"""
    logger.debug("upsert_conversation---begin conversation_id %s", conversation_id)
    start = time.perf_counter()
    if req.persona_id not in store.personas or req.persona_id not in orchestrator.avatars:
        return error_response(
            EngineErrorCode.PERSONA_NOT_READY,
            f"Persona {req.persona_id} not synced yet",
            http_status=status.HTTP_409_CONFLICT,
        )

    async with store.get_conv_lock(conversation_id):
        persona = store.personas[req.persona_id]
        avatar = orchestrator.avatars[req.persona_id]
        cfg_id = req.persona_config_id or persona["config_id"]

        if req.reset or conversation_id not in store.conversations:
            session = ConversationSession(conversation_id, req.persona_id, cfg_id)
            for msg in req.recent_messages:
                if msg.message_id not in session.seen_message_ids:
                    session.seen_message_ids.add(msg.message_id)
                    msg_seq = (
                        msg.seq if msg.seq is not None else (session.committed_seq + 1)
                    )
                    session.committed_messages.append(
                        {
                            "message_id": msg.message_id,
                            "sender_id": msg.sender_id,
                            "sender_kind": msg.sender_kind,
                            "content": msg.content,
                            "seq": msg_seq,
                            "timestamp": msg.timestamp,
                        }
                    )
                    session.committed_seq = max(session.committed_seq, msg_seq)
            store.conversations[conversation_id] = session
            _sync_avatar_history(avatar, session.committed_messages)
        else:
            session = store.conversations[conversation_id]
            session.persona_id = req.persona_id
            session.persona_config_id = cfg_id

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            f"upsert_conversation conv_id={conversation_id} persona_id={req.persona_id} "
            f"reset={req.reset} seq={session.committed_seq} elapsed_ms={elapsed_ms}"
        )
        logger.debug(f"upsert_conversation conv_id={conversation_id} persona_id={req.persona_id}")
        return {
            "conversation_id": conversation_id,
            "persona_id": session.persona_id,
            "persona_config_id": session.persona_config_id,
            "committed_seq": session.committed_seq,
            "status": "BOUND",
        }


@app.post("/v1/conversations/{conversation_id}/turns")
async def create_turn(conversation_id: str, req: TurnCreateRequest):
    """串行追加消息、幂等去重、调用 OCC/PSI 引擎生成 pending 候选回复与拟真节律"""
    start = time.perf_counter()
    if conversation_id not in store.conversations:
        return error_response(
            EngineErrorCode.CONVERSATION_NOT_FOUND,
            f"Conversation {conversation_id} not bound",
            http_status=status.HTTP_409_CONFLICT,
        )

    async with store.get_conv_lock(conversation_id):
        session = store.conversations[conversation_id]
        avatar = orchestrator.avatars.get(session.persona_id)
        if session.persona_id not in store.personas or avatar is None:
            return error_response(
                EngineErrorCode.PERSONA_NOT_READY,
                f"Persona {session.persona_id} not ready",
                http_status=status.HTTP_409_CONFLICT,
            )

        # 幂等返回已存在的 pending turn（隐藏内部 _meta 字段）
        if req.turn_id in session.pending_turns:
            return session.pending_turns[req.turn_id]["response"]

        appended_count = 0
        user_chunks: List[str] = []
        effective_speaker = req.speaker_id

        for msg in req.messages:
            if msg.message_id in session.seen_message_ids:
                continue
            session.seen_message_ids.add(msg.message_id)
            next_seq = session.committed_seq + 1
            session.committed_messages.append(
                {
                    "message_id": msg.message_id,
                    "sender_id": msg.sender_id,
                    "sender_kind": msg.sender_kind,
                    "content": msg.content,
                    "seq": next_seq,
                    "timestamp": msg.timestamp,
                }
            )
            session.committed_seq = next_seq
            appended_count += 1
            if msg.sender_kind == "USER":
                clean = (msg.content or "").strip()
                if clean:
                    user_chunks.append(clean)
                if effective_speaker == "unknown_stranger" and msg.sender_id:
                    effective_speaker = msg.sender_id

        combined_user_text = "\n".join(user_chunks).strip()
        if not combined_user_text:
            state_snapshot = avatar.engine.get_current_avatar_state(
                speaker_id=effective_speaker
            )
            strategy = DisplayRuleCalculator.compute(state_snapshot)
            result = {
                "reply_text": "在。",
                "emotion_snapshot": {},
                "state_snapshot": state_snapshot,
                "masking_level": strategy.masking_level,
                "strategy_code": strategy.strategy_code,
                "suggested_delay_seconds": strategy.suggested_delay_seconds,
                "bubble_mode": strategy.bubble_mode,
            }
        else:
            result = await asyncio.to_thread(
                _run_pending_turn_sync,
                avatar,
                combined_user_text,
                req.context_hint,
                effective_speaker,
                req.user_plans,
                req.reflect_temperature,
                req.reply_temperature,
            )

        store.personas[session.persona_id]["runtime_state"] = result["state_snapshot"]
        pending_seq = session.committed_seq + 1

        response_payload = {
            "turn_id": req.turn_id,
            "conversation_id": conversation_id,
            "persona_id": session.persona_id,
            "status": "PENDING",
            "appended_messages": appended_count,
            "committed_seq": session.committed_seq,
            "pending_seq": pending_seq,
            "reply_text": result["reply_text"],
            "masking_level": result["masking_level"],
            "strategy_code": result["strategy_code"],
            "suggested_delay_seconds": result["suggested_delay_seconds"],
            "bubble_mode": result["bubble_mode"],
            "state_snapshot": result["state_snapshot"],
        }
        session.pending_turns[req.turn_id] = {
            "response": response_payload,
            "user_text": combined_user_text,
            "speaker_id": effective_speaker,
            "emotion_snapshot": result["emotion_snapshot"],
        }

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            f"create_turn conv_id={conversation_id} turn_id={req.turn_id} "
            f"speaker={effective_speaker} appended={appended_count} "
            f"mask={result['masking_level']} elapsed_ms={elapsed_ms}"
        )
        return response_payload


@app.post("/v1/conversations/{conversation_id}/turns/{turn_id}/commit")
async def commit_turn(
    conversation_id: str, turn_id: str, req: TurnCommitRequest
):
    """审核/落库后提交（写入对话历史并触发异步记忆巩固）或拦截（SUPPRESSED）"""
    start = time.perf_counter()
    if conversation_id not in store.conversations:
        return error_response(
            EngineErrorCode.CONVERSATION_NOT_FOUND,
            f"Conversation {conversation_id} not bound",
            http_status=status.HTTP_409_CONFLICT,
        )

    async with store.get_conv_lock(conversation_id):
        session = store.conversations[conversation_id]
        pending_entry = session.pending_turns.pop(turn_id, None)
        if not pending_entry:
            return {
                "turn_id": turn_id,
                "conversation_id": conversation_id,
                "status": req.status,
                "committed_seq": session.committed_seq,
            }

        if req.status == "SUPPRESSED":
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info(
                f"commit_turn conv_id={conversation_id} turn_id={turn_id} "
                f"status=SUPPRESSED seq={session.committed_seq} elapsed_ms={elapsed_ms}"
            )
            return {
                "turn_id": turn_id,
                "conversation_id": conversation_id,
                "status": "SUPPRESSED",
                "committed_seq": session.committed_seq,
            }

        pending_resp = pending_entry["response"]
        final_text = (
            req.final_content
            if req.final_content is not None
            else pending_resp["reply_text"]
        )
        final_seq = (
            req.committed_seq
            if req.committed_seq is not None
            else (session.committed_seq + 1)
        )
        session.committed_messages.append(
            {
                "message_id": f"reply_{turn_id}",
                "sender_id": session.persona_id,
                "sender_kind": "PERSONA",
                "content": final_text,
                "seq": final_seq,
                "timestamp": get_now_time_iso(),
            }
        )
        session.committed_seq = max(session.committed_seq, final_seq)

        # 仅在 COMMITTED 后写入 PsiAvatar 短期历史、推进内生议程并按门控提交异步双轨巩固
        avatar = orchestrator.avatars.get(session.persona_id)
        user_text = pending_entry["user_text"]
        speaker_id = pending_entry["speaker_id"]
        if avatar is not None and user_text:
            avatar.record_chat_turn(user_text, final_text, speaker_id=speaker_id)
            if (
                orchestrator.enable_async_consolidation
                and orchestrator.llm_client is not None
                and avatar.should_consolidate_turn(user_text, speaker_id=speaker_id)
            ):
                orchestrator._submit_async_consolidation(
                    avatar,
                    user_text,
                    final_text,
                    speaker_id,
                    emotion_context=pending_entry["emotion_snapshot"],
                )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            f"commit_turn conv_id={conversation_id} turn_id={turn_id} "
            f"status=COMMITTED seq={session.committed_seq} elapsed_ms={elapsed_ms}"
        )
        return {
            "turn_id": turn_id,
            "conversation_id": conversation_id,
            "status": "COMMITTED",
            "committed_seq": session.committed_seq,
        }
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8088, reload=False)
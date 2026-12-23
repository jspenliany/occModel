import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from enum import Enum
import os, re
import time, uvicorn
from typing import Any, Dict, List, Literal, Optional
import uuid
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from src.logger_singleton import logger
from src.models.psi.engine_config import RelationalProfile
from src.pattern.avatar_orchestrator import AvatarOrchestrator
from src.models.psi.engine_config import build_relational_profile

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


# ==============================================================================
# 0. 运行时配置与链路追踪上下文
# ==============================================================================
TRACE_ID_CTX: ContextVar[str] = ContextVar("trace_id", default="-")

ENGINE_INTERNAL_TOKEN = os.getenv("ENGINE_INTERNAL_TOKEN", "").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://0.0.0.0:8000/v1").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "help_yourself").strip()
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "google/gemma-4-31b-it").strip()
ENABLE_ASYNC_CONSOLIDATION = os.getenv("ENABLE_ASYNC_CONSOLIDATION", "true").lower() == "true"
SNAPSHOT_INTERVAL_SECONDS = int(os.getenv("SNAPSHOT_INTERVAL_SECONDS", "180"))

async def _periodic_snapshot_loop():
    """后台定时任务：每隔 N 秒将所有虚拟人心理状态异步落盘"""
    while True:
        await asyncio.sleep(SNAPSHOT_INTERVAL_SECONDS)
        if not store.orchestrator.avatars:
            continue
        try:
            # 定时快照不阻塞等待慢速 LLM 巩固，避免拖慢周期
            await asyncio.to_thread(
                store.orchestrator.save_all_avatars, wait_consolidation=False
            )
            logger.debug(
                f"Periodic psyche snapshot saved ({len(store.orchestrator.avatars)} personas)."
            )
        except Exception as exc:
            logger.error(f"Periodic psyche snapshot failed: {exc}")


def _recover_personas_from_disk() -> int:
    """服务启动时扫描 psyche_storage 目录，自动恢复上次落盘的虚拟人心理状态"""
    storage_dir = store.orchestrator.storage_dir
    if not os.path.isdir(storage_dir):
        return 0

    recovered = 0
    for fname in os.listdir(storage_dir):
        if not fname.endswith("_psyche.json"):
            continue
        persona_id = fname[: -len("_psyche.json")]
        ok = store.orchestrator.load_avatar_from_storage(
            persona_id, store.orchestrator.lore_factory
        )
        if ok:
            store.persona_meta.setdefault(
                persona_id,
                {
                    "config_id": "recovered_from_disk",
                    "version": 1,
                    "updated_at": _utc_now_iso(),
                },
            )
            recovered += 1
    return recovered

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_llm_client():
    if OpenAI is None or (not LLM_API_KEY and not LLM_BASE_URL):
        logger.warning("LLM_API_KEY / LLM_BASE_URL not configured; server running in DRY_RUN mode.")
        return None
    kwargs: Dict[str, Any] = {"api_key": LLM_API_KEY or "EMPTY"}
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    return OpenAI(**kwargs)
def _split_reply_bubbles(reply_text: str) -> List[str]:
    """按 || 或全角 ｜｜ 切分回复为多条气泡，自动去除首尾空白与空串"""
    if not reply_text:
        return []
    return [seg.strip() for seg in re.split(r"\|\||｜｜", reply_text) if seg and seg.strip()]

# ==============================================================================
# 1. 请求与响应强类型契约（对齐 ADR-0007，便于 Spring 对接）
# ==============================================================================
class EngineErrorCode(str, Enum):
    PERSONA_NOT_READY = "PERSONA_NOT_READY"
    CONVERSATION_NOT_FOUND = "CONVERSATION_NOT_FOUND"
    STALE_VERSION = "STALE_VERSION"
    TURN_CONFLICT = "TURN_CONFLICT"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    UNAUTHORIZED = "UNAUTHORIZED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ErrorResponse(BaseModel):
    error_code: EngineErrorCode
    message: str
    trace_id: str
    timestamp: str
    details: Optional[Any] = None


class TurnMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message_id: str = Field(..., min_length=1)
    sender_id: str = Field(..., min_length=1)
    sender_kind: Literal["USER", "PERSONA"] = "USER"
    content: str
    seq: Optional[int] = None
    timestamp: Optional[str] = None


class ParticipantContract(BaseModel):
    model_config = ConfigDict(extra="ignore")

    user_id: str = Field(..., min_length=1)
    relation_type: Literal[
        "stranger", "colleague", "leader", "friend",
        "alumni", "comrade", "relative", "immediate_family",
        "spouse", "parent", "child", "sibling",
    ] = "stranger"
    generation: Literal["elder", "peer", "junior"] = "peer"
    closeness: Literal["distant", "normal", "close", "intimate"] = "normal"
    gender: str = ""  # 对话人性别，如 "male" / "female"
    custom_label: str = ""  # 可选具体称呼，如 "二舅" / "部门王总" / "大学室友"
    intimacy_baseline: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    emotional_vulnerability: Optional[float] = Field(default=None, ge=0.5, le=3.0)
    power_dynamic: Optional[Literal["equal", "superior", "subordinate"]] = None
    social_contract_lore: str = f"本人是{gender}, 普通社交关系或陌生人。保持正常的社交边界、礼貌距离或默认防备。"


class PersonaSnapshotRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    config_id: str = Field(..., min_length=1)
    version: int = Field(..., ge=1)
    character_name: str = Field(..., min_length=1)
    gender: str = "male" # male female
    mbti: str = "INTP-T"
    profession: str = "software engineer"
    core_lore: str = ""
    traits: List[Dict[str, Any]] = Field(default_factory=list)
    memories: List[Dict[str, Any]] = Field(default_factory=list)


class PersonaUpsertResponse(BaseModel):
    persona_id: str
    config_id: str
    version: int
    status: Literal["READY"] = "READY"
    updated_at: str


class ConversationUpsertRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    persona_id: str = Field(..., min_length=1)
    persona_config_id: Optional[str] = None
    participants: List[ParticipantContract] = Field(default_factory=list)
    reset: bool = False
    recent_messages: List[TurnMessage] = Field(default_factory=list)


class ConversationUpsertResponse(BaseModel):
    conversation_id: str
    persona_id: str
    persona_config_id: str
    committed_seq: int
    status: Literal["BOUND"] = "BOUND"

class DisplayStrategyPayload(BaseModel):
    masking_level: float
    strategy_code: str
    suggested_delay_seconds: float
    bubble_mode: str

class TurnCreateResponse(BaseModel):
    turn_id: str
    conversation_id: str
    persona_id: str
    status: Literal["PENDING", "COMMITTED", "SUPPRESSED"]
    appended_messages: int
    committed_seq: int
    pending_seq: int
    reply_text: str
    bubbles: List[str] = Field(default_factory=list)
    display_strategy: DisplayStrategyPayload
    state_snapshot: Dict[str, Any]

class TurnCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    turn_id: str = Field(..., min_length=1)
    speaker_id: str = "unknown_stranger"
    messages: List[TurnMessage] = Field(default_factory=list)
    context_hint: str = ""
    user_plans: Optional[List[Dict[str, Any]]] = None


class TurnCommitRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal["COMMITTED", "SUPPRESSED"] = "COMMITTED"
    final_content: Optional[str] = None
    committed_seq: Optional[int] = None


class TurnCommitResponse(BaseModel):
    turn_id: str
    conversation_id: str
    status: Literal["COMMITTED", "SUPPRESSED"]
    committed_seq: int


class IdleTickRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    target_speaker_id: str = "unknown_stranger"
    elapsed_minutes: Optional[float] = Field(default=None, ge=0.0)
    generate_opening: bool = False


class IdleTickResponse(BaseModel):
    conversation_id: str
    persona_id: str
    should_initiate_chat: bool
    dominant_drive: str
    dominant_urgency: float
    proactive_opening_hint: str
    opening_message: Optional[str] = None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    protocol: Literal["managed"] = "managed"
    llm_mode: Literal["live", "dry_run"]
    model_name: str
    personas_count: int
    conversations_count: int


def error_response(
    code: EngineErrorCode,
    message: str,
    http_status: int = status.HTTP_409_CONFLICT,
    details: Optional[Any] = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error_code=code,
        message=message,
        trace_id=TRACE_ID_CTX.get(),
        timestamp=_utc_now_iso(),
        details=details,
    )
    return JSONResponse(status_code=http_status, content=payload.model_dump())


# ==============================================================================
# 2. 会话协议状态存储（仅管 conversation 账本，心理内核全权委托 AvatarOrchestrator）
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
        self.committed_turns: Dict[str, Dict[str, Any]] = {}

    def build_recent_openai_history(self, limit: int = 16) -> List[Dict[str, str]]:
        """仅导出当前 conversation_id 专属的短期对话历史，隔离同一人在私聊/群聊的上下文"""
        history: List[Dict[str, str]] = []
        for m in self.committed_messages[-limit:]:
            role = "assistant" if m["sender_kind"] == "PERSONA" else "user"
            history.append({"role": role, "content": m["content"]})
        return history


class ManagedEngineStore:
    def __init__(self):
        self.llm_client = _build_llm_client()
        self.orchestrator = AvatarOrchestrator(
            llm_client=self.llm_client,
            model_name=LLM_MODEL_NAME,
            enable_async_consolidation=ENABLE_ASYNC_CONSOLIDATION,
        )
        self.persona_meta: Dict[str, Dict[str, Any]] = {}
        self.conversations: Dict[str, ConversationSession] = {}
        self._conv_locks: Dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def get_conv_lock(self, conversation_id: str) -> asyncio.Lock:
        return self._conv_locks[conversation_id]


store = ManagedEngineStore()


# ==============================================================================
# 3. FastAPI 实例、生命周期、链路追踪与全局异常处理
# ==============================================================================
@asynccontextmanager
async def lifespan(_: FastAPI):
    # 1. 启动时自动从磁盘恢复历史心理快照
    recovered_count = await asyncio.to_thread(_recover_personas_from_disk)
    logger.info(
        f"Virtual Person Managed Engine API starting | model={store.orchestrator.model_name} "
        f"| recovered_personas={recovered_count} | snapshot_interval={SNAPSHOT_INTERVAL_SECONDS}s"
    )

    # 2. 启动后台定时落盘协程
    snapshot_task = asyncio.create_task(_periodic_snapshot_loop())
    try:
        yield
    finally:
        # 3. 优雅停机：取消定时任务 -> 等待在途记忆巩固 -> 执行最终全量落盘
        snapshot_task.cancel()
        try:
            await snapshot_task
        except asyncio.CancelledError:
            pass

        logger.info("Flushing final psyche snapshots before shutdown...")
        await asyncio.to_thread(
            store.orchestrator.save_all_avatars, wait_consolidation=True
        )
        store.orchestrator.shutdown(wait=True)


app = FastAPI(
    title="Virtual Person Managed Engine API",
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def trace_and_timing_middleware(request: Request, call_next):
    trace_id = (
        request.headers.get("X-Trace-Id")
        or request.headers.get("X-Request-Id")
        or uuid.uuid4().hex[:16]
    )
    token = TRACE_ID_CTX.set(trace_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        TRACE_ID_CTX.reset(token)

    response.headers["X-Trace-Id"] = trace_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


async def verify_internal_token(
    x_internal_token: Optional[str] = Header(default=None, alias="X-Internal-Token")
):
    if ENGINE_INTERNAL_TOKEN and x_internal_token != ENGINE_INTERNAL_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Internal-Token",
        )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    return error_response(
        EngineErrorCode.VALIDATION_ERROR,
        "Request payload validation failed",
        http_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
        details=exc.errors(),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException):
    code = (
        EngineErrorCode.UNAUTHORIZED
        if exc.status_code == status.HTTP_401_UNAUTHORIZED
        else EngineErrorCode.INTERNAL_ERROR
    )
    return error_response(code, str(exc.detail), http_status=exc.status_code)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception):
    logger.exception(f"[trace={TRACE_ID_CTX.get()}] Unhandled engine error: {exc}")
    return error_response(
        EngineErrorCode.INTERNAL_ERROR,
        "Internal engine error",
        http_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


# ==============================================================================
# 4. 核心业务路由
# ==============================================================================
@app.get("/healthz", response_model=HealthResponse)
async def healthz():
    return HealthResponse(
        status="ok",
        protocol="managed",
        llm_mode="live" if store.llm_client is not None else "dry_run",
        model_name=store.orchestrator.model_name,
        personas_count=len(store.persona_meta),
        conversations_count=len(store.conversations),
    )


@app.put(
    "/v1/personas/{persona_id}",
    response_model=PersonaUpsertResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def upsert_persona(persona_id: str, req: PersonaSnapshotRequest):
    """同步全量人设快照至 AvatarOrchestrator 共享实例；按 version 拒绝旧数据"""
    existing = store.persona_meta.get(persona_id)
    if existing and req.version < existing["version"]:
        return error_response(
            EngineErrorCode.STALE_VERSION,
            f"Incoming version {req.version} is older than {existing['version']}",
            http_status=status.HTTP_409_CONFLICT,
        )

    await asyncio.to_thread(
        store.orchestrator.upsert_persona_avatar,
        persona_id=persona_id,
        character_name=req.character_name,
        gender=req.gender,
        mbti=req.mbti,
        profession=req.profession,
        traits=req.traits,
        memories=req.memories,
    )
    now_iso = _utc_now_iso()
    store.persona_meta[persona_id] = {
        "config_id": req.config_id,
        "version": req.version,
        "updated_at": now_iso,
    }
    return PersonaUpsertResponse(
        persona_id=persona_id,
        config_id=req.config_id,
        version=req.version,
        status="READY",
        updated_at=now_iso,
    )


@app.put(
    "/v1/conversations/{conversation_id}",
    response_model=ConversationUpsertResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def upsert_conversation(conversation_id: str, req: ConversationUpsertRequest):
    """绑定会话到共享 persona_id；将参与者关系契约注册到该虚拟人的社交图谱"""
    if req.persona_id not in store.persona_meta:
        return error_response(
            EngineErrorCode.PERSONA_NOT_READY,
            f"Persona {req.persona_id} not synced yet",
            http_status=status.HTTP_409_CONFLICT,
        )

    async with store.get_conv_lock(conversation_id):
        meta = store.persona_meta[req.persona_id]
        cfg_id = req.persona_config_id or meta["config_id"]

        if req.reset or conversation_id not in store.conversations:
            session = ConversationSession(conversation_id, req.persona_id, cfg_id)
            for msg in req.recent_messages:
                if msg.message_id in session.seen_message_ids:
                    continue
                session.seen_message_ids.add(msg.message_id)
                msg_seq = msg.seq if msg.seq is not None else (session.committed_seq + 1)
                session.committed_messages.append({
                    "message_id": msg.message_id,
                    "sender_id": msg.sender_id,
                    "sender_kind": msg.sender_kind,
                    "content": msg.content,
                    "seq": msg_seq,
                })
                session.committed_seq = max(session.committed_seq, msg_seq)
            store.conversations[conversation_id] = session
        else:
            session = store.conversations[conversation_id]
            session.persona_id = req.persona_id
            session.persona_config_id = cfg_id

        # 将参与者关系注册到共享 PsiAvatar 的社交图谱中
        avatar = store.orchestrator.avatars[req.persona_id]
        for p in req.participants:
            avatar.register_relationship(
                build_relational_profile(
                    user_id=p.user_id,
                    relation_type=p.relation_type,
                    intimacy_baseline=p.intimacy_baseline,
                    generation=p.generation,
                    closeness=p.closeness,
                    gender=p.gender,
                    custom_label=p.custom_label,
                    emotional_vulnerability=p.emotional_vulnerability,
                    power_dynamic=p.power_dynamic,
                    social_contract_lore=p.social_contract_lore,
                )
            )

        return ConversationUpsertResponse(
            conversation_id=conversation_id,
            persona_id=session.persona_id,
            persona_config_id=session.persona_config_id,
            committed_seq=session.committed_seq,
            status="BOUND",
        )


@app.post(
    "/v1/conversations/{conversation_id}/turns",
    response_model=TurnCreateResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def create_turn(conversation_id: str, req: TurnCreateRequest):
    """串行追加会话消息、幂等去重、委托 AvatarOrchestrator 在共享人设上生成 pending 草稿"""
    if conversation_id not in store.conversations:
        return error_response(
            EngineErrorCode.CONVERSATION_NOT_FOUND,
            f"Conversation {conversation_id} not bound",
            http_status=status.HTTP_409_CONFLICT,
        )

    async with store.get_conv_lock(conversation_id):
        session = store.conversations[conversation_id]
        if session.persona_id not in store.orchestrator.avatars:
            return error_response(
                EngineErrorCode.PERSONA_NOT_READY,
                f"Persona {session.persona_id} not ready",
                http_status=status.HTTP_409_CONFLICT,
            )

        if req.turn_id in session.pending_turns:
            return TurnCreateResponse(**session.pending_turns[req.turn_id]["response"])
        if req.turn_id in session.committed_turns:
            return TurnCreateResponse(**session.committed_turns[req.turn_id]["create_response"])

        # 先截取本轮追加前的会话短期历史，再将新消息计入已见
        prior_history = session.build_recent_openai_history(limit=16)

        appended_count = 0
        user_chunks: List[str] = []
        for msg in req.messages:
            if msg.message_id in session.seen_message_ids:
                continue
            session.seen_message_ids.add(msg.message_id)
            next_seq = session.committed_seq + 1
            session.committed_messages.append({
                "message_id": msg.message_id,
                "sender_id": msg.sender_id,
                "sender_kind": msg.sender_kind,
                "content": msg.content,
                "seq": next_seq,
            })
            session.committed_seq = next_seq
            appended_count += 1
            if msg.sender_kind == "USER" and msg.content.strip():
                user_chunks.append(msg.content.strip())

        combined_user_text = "\n".join(user_chunks)

        prepared = await asyncio.to_thread(
            store.orchestrator.prepare_pending_turn,
            persona_id=session.persona_id,
            user_message=combined_user_text,
            speaker_id=req.speaker_id,
            context_hint=req.context_hint,
            recent_history=prior_history,
            user_plans=req.user_plans,
        )

        reply_text = prepared["reply_text"]
        bubbles = _split_reply_bubbles(reply_text)
        pending_seq = session.committed_seq + 1
        response_data = {
            "turn_id": req.turn_id,
            "conversation_id": conversation_id,
            "persona_id": session.persona_id,
            "status": "PENDING",
            "appended_messages": appended_count,
            "committed_seq": session.committed_seq,
            "pending_seq": pending_seq,
            "reply_text": reply_text,
            "bubbles": bubbles,
            "display_strategy": prepared["display_strategy"],
            "state_snapshot": prepared["state_snapshot"],
        }
        session.pending_turns[req.turn_id] = {
            "response": response_data,
            "speaker_id": req.speaker_id,
            "user_text": combined_user_text,
            "frozen_emo_ctx": prepared["frozen_emo_ctx"],
        }
        return TurnCreateResponse(**response_data)


@app.post(
    "/v1/conversations/{conversation_id}/turns/{turn_id}/commit",
    response_model=TurnCommitResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def commit_turn(conversation_id: str, turn_id: str, req: TurnCommitRequest):
    """Spring 审核落库后提交或拦截；仅 COMMITTED 时通知 AvatarOrchestrator 巩固记忆"""
    if conversation_id not in store.conversations:
        return error_response(
            EngineErrorCode.CONVERSATION_NOT_FOUND,
            f"Conversation {conversation_id} not bound",
            http_status=status.HTTP_409_CONFLICT,
        )

    async with store.get_conv_lock(conversation_id):
        session = store.conversations[conversation_id]

        if turn_id in session.committed_turns:
            prev = session.committed_turns[turn_id]
            if prev["status"] != req.status:
                return error_response(
                    EngineErrorCode.TURN_CONFLICT,
                    f"Turn {turn_id} already finalized as {prev['status']}",
                    http_status=status.HTTP_409_CONFLICT,
                )
            return TurnCommitResponse(
                turn_id=turn_id,
                conversation_id=conversation_id,
                status=prev["status"],
                committed_seq=prev["committed_seq"],
            )

        pending = session.pending_turns.pop(turn_id, None)
        if not pending:
            return TurnCommitResponse(
                turn_id=turn_id,
                conversation_id=conversation_id,
                status=req.status,
                committed_seq=session.committed_seq,
            )

        pending_resp = dict(pending["response"])
        if req.status == "SUPPRESSED":
            pending_resp["status"] = "SUPPRESSED"
            session.committed_turns[turn_id] = {
                "status": "SUPPRESSED",
                "committed_seq": session.committed_seq,
                "create_response": pending_resp,
            }
            return TurnCommitResponse(
                turn_id=turn_id,
                conversation_id=conversation_id,
                status="SUPPRESSED",
                committed_seq=session.committed_seq,
            )

        final_text = (
            req.final_content if req.final_content is not None else pending_resp["reply_text"]
        )
        final_seq = (
            req.committed_seq if req.committed_seq is not None else (session.committed_seq + 1)
        )
        session.committed_messages.append({
            "message_id": f"reply_{turn_id}",
            "sender_id": session.persona_id,
            "sender_kind": "PERSONA",
            "content": final_text,
            "seq": final_seq,
        })
        session.committed_seq = max(session.committed_seq, final_seq)

        await asyncio.to_thread(
            store.orchestrator.commit_pending_turn,
            persona_id=session.persona_id,
            user_message=pending["user_text"],
            final_reply=final_text,
            speaker_id=pending["speaker_id"],
            frozen_emo_ctx=pending["frozen_emo_ctx"],
        )

        pending_resp["status"] = "COMMITTED"
        pending_resp["reply_text"] = final_text
        pending_resp["bubbles"] = _split_reply_bubbles(final_text)
        pending_resp["committed_seq"] = session.committed_seq
        session.committed_turns[turn_id] = {
            "status": "COMMITTED",
            "committed_seq": session.committed_seq,
            "create_response": pending_resp,
        }
        return TurnCommitResponse(
            turn_id=turn_id,
            conversation_id=conversation_id,
            status="COMMITTED",
            committed_seq=session.committed_seq,
        )


@app.post(
    "/v1/conversations/{conversation_id}/idle-tick",
    response_model=IdleTickResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def idle_tick(conversation_id: str, req: IdleTickRequest):
    """供 Spring 定时任务驱动共享人设的静默物理时钟，按需生成主动搭话开场白"""
    if conversation_id not in store.conversations:
        return error_response(
            EngineErrorCode.CONVERSATION_NOT_FOUND,
            f"Conversation {conversation_id} not bound",
            http_status=status.HTTP_409_CONFLICT,
        )

    async with store.get_conv_lock(conversation_id):
        session = store.conversations[conversation_id]
        if req.generate_opening:
            res = await asyncio.to_thread(
                store.orchestrator.proactive_chat_if_needed,
                key=session.persona_id,
                target_speaker_id=req.target_speaker_id,
                elapsed_minutes=req.elapsed_minutes,
            )
            proposal = res["proposal"]
            opening_msg = res["message"] if res["initiated"] else None
        else:
            avatar = store.orchestrator.avatars[session.persona_id]
            proposal = await asyncio.to_thread(avatar.tick_idle, req.elapsed_minutes)
            opening_msg = None

        return IdleTickResponse(
            conversation_id=conversation_id,
            persona_id=session.persona_id,
            should_initiate_chat=bool(proposal.get("should_initiate_chat")),
            dominant_drive=str(proposal.get("dominant_drive", "")),
            dominant_urgency=float(proposal.get("dominant_urgency", 0.0)),
            proactive_opening_hint=str(proposal.get("proactive_opening_hint", "")),
            opening_message=opening_msg,
        )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8081, reload=False)
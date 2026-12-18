import asyncio
from collections import defaultdict
from datetime import datetime, timezone
from enum import Enum
import time
from typing import Any, Dict, List, Literal, Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Virtual Person Managed Engine API", version="0.1.0")


# ==============================================================================
# 1. 请求与响应契约（对齐 ADR-0007）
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
# 3. 核心业务路由
# ==============================================================================
@app.get("/healthz")
async def healthz():
  return {
      "status": "ok",
      "protocol": "managed",
      "personas_count": len(store.personas),
      "conversations_count": len(store.conversations),
  }


@app.put("/v1/personas/{persona_id}")
async def upsert_persona(persona_id: str, req: PersonaSnapshotRequest):
  """同步全量人设快照；按 version 拒绝旧数据"""
  start = time.perf_counter()
  existing = store.personas.get(persona_id)
  if existing and req.version < existing["version"]:
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    print(
        f"[WARN] persona_id={persona_id} stale_version={req.version}"
        f" current={existing['version']} elapsed_ms={elapsed_ms}"
    )
    return error_response(
        EngineErrorCode.STALE_VERSION,
        f"Incoming version {req.version} is older than {existing['version']}",
        http_status=status.HTTP_409_CONFLICT,
    )

  # 保留已有运行时心理状态（如果已存在），仅更新配置快照与版本
  runtime_state = (
      existing.get("runtime_state")
      if existing
      else {
          "mood_valence": 0.0,
          "mood_arousal": -0.05,
          "competence": 0.7,
          "faith_shield": 0.0,
          "giving_up_rate": 0.0,
          "active_emotions": {},
      }
  )

  store.personas[persona_id] = {
      "persona_id": persona_id,
      "config_id": req.config_id,
      "version": req.version,
      "character_name": req.character_name,
      "mbti": req.mbti,
      "profession": req.profession,
      "core_lore": req.core_lore,
      "traits": req.traits,
      "memories": req.memories,
      "runtime_state": runtime_state,
      "updated_at": datetime.now(timezone.utc).isoformat(),
  }

  elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
  # 不打印敏感正文，仅打结构化元数据
  print(
      f"[INFO] upsert_persona persona_id={persona_id}"
      f" config_id={req.config_id} version={req.version} elapsed_ms={elapsed_ms}"
  )
  return {
      "persona_id": persona_id,
      "config_id": req.config_id,
      "version": req.version,
      "status": "READY",
  }


@app.put("/v1/conversations/{conversation_id}")
async def upsert_conversation(conversation_id: str, req: ConversationUpsertRequest):
  """绑定会话与人设版本；reset=True 时用 recent_messages 重建上下文"""
  start = time.perf_counter()
  if req.persona_id not in store.personas:
    return error_response(
        EngineErrorCode.PERSONA_NOT_READY,
        f"Persona {req.persona_id} not synced yet",
        http_status=status.HTTP_409_CONFLICT,
    )

  async with store.get_conv_lock(conversation_id):
    persona = store.personas[req.persona_id]
    cfg_id = req.persona_config_id or persona["config_id"]

    if req.reset or conversation_id not in store.conversations:
      session = ConversationSession(conversation_id, req.persona_id, cfg_id)
      for msg in req.recent_messages:
        if msg.message_id not in session.seen_message_ids:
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

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    print(
        f"[INFO] upsert_conversation conv_id={conversation_id}"
        f" persona_id={req.persona_id} reset={req.reset}"
        f" seq={session.committed_seq} elapsed_ms={elapsed_ms}"
    )
    return {
        "conversation_id": conversation_id,
        "persona_id": session.persona_id,
        "persona_config_id": session.persona_config_id,
        "committed_seq": session.committed_seq,
        "status": "BOUND",
    }


@app.post("/v1/conversations/{conversation_id}/turns")
async def create_turn(conversation_id: str, req: TurnCreateRequest):
  """串行追加消息、幂等去重、生成 pending 回复"""
  start = time.perf_counter()
  if conversation_id not in store.conversations:
    return error_response(
        EngineErrorCode.CONVERSATION_NOT_FOUND,
        f"Conversation {conversation_id} not bound",
        http_status=status.HTTP_409_CONFLICT,
    )

  async with store.get_conv_lock(conversation_id):
    session = store.conversations[conversation_id]
    if session.persona_id not in store.personas:
      return error_response(
          EngineErrorCode.PERSONA_NOT_READY,
          f"Persona {session.persona_id} not ready",
          http_status=status.HTTP_409_CONFLICT,
      )

    # 幂等返回已存在的 pending turn
    if req.turn_id in session.pending_turns:
      return session.pending_turns[req.turn_id]

    persona = store.personas[session.persona_id]
    appended_count = 0
    latest_user_text = ""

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
      if msg.sender_kind == "USER":
        latest_user_text = msg.content

    # TODO: 在此处接入 CognitiveAppraiser + PSI3DGlassBridge + LLM 推理生成真实回复
    # 注意：这里先生成草稿进入 pending，等后端 commit 后才计入最终上下文
    reply_candidate = (
        f"[{persona['character_name']}] 收到：{latest_user_text}"
        if latest_user_text
        else "在。"
    )
    pending_seq = session.committed_seq + 1

    turn_payload = {
        "turn_id": req.turn_id,
        "conversation_id": conversation_id,
        "persona_id": session.persona_id,
        "status": "PENDING",
        "appended_messages": appended_count,
        "committed_seq": session.committed_seq,
        "pending_seq": pending_seq,
        "reply_text": reply_candidate,
        "state_snapshot": persona["runtime_state"],
    }
    session.pending_turns[req.turn_id] = turn_payload

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    print(
        f"[INFO] create_turn conv_id={conversation_id} turn_id={req.turn_id}"
        f" appended={appended_count} seq={session.committed_seq}"
        f" elapsed_ms={elapsed_ms}"
    )
    return turn_payload


@app.post("/v1/conversations/{conversation_id}/turns/{turn_id}/commit")
async def commit_turn(
    conversation_id: str, turn_id: str, req: TurnCommitRequest
):
  """后端完成审核/落库后提交或拦截（SUPPRESSED）pending 回复"""
  start = time.perf_counter()
  if conversation_id not in store.conversations:
    return error_response(
        EngineErrorCode.CONVERSATION_NOT_FOUND,
        f"Conversation {conversation_id} not bound",
        http_status=status.HTTP_409_CONFLICT,
    )

  async with store.get_conv_lock(conversation_id):
    session = store.conversations[conversation_id]
    pending = session.pending_turns.pop(turn_id, None)
    if not pending:
      # 幂等兼容重复 commit
      return {
          "turn_id": turn_id,
          "conversation_id": conversation_id,
          "status": req.status,
          "committed_seq": session.committed_seq,
      }

    if req.status == "SUPPRESSED":
      elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
      print(
          f"[INFO] commit_turn conv_id={conversation_id} turn_id={turn_id}"
          f" status=SUPPRESSED seq={session.committed_seq}"
          f" elapsed_ms={elapsed_ms}"
      )
      return {
          "turn_id": turn_id,
          "conversation_id": conversation_id,
          "status": "SUPPRESSED",
          "committed_seq": session.committed_seq,
      }

    final_text = (
        req.final_content
        if req.final_content is not None
        else pending["reply_text"]
    )
    final_seq = (
        req.committed_seq
        if req.committed_seq is not None
        else (session.committed_seq + 1)
    )
    session.committed_messages.append({
        "message_id": f"reply_{turn_id}",
        "sender_id": session.persona_id,
        "sender_kind": "PERSONA",
        "content": final_text,
        "seq": final_seq,
    })
    session.committed_seq = max(session.committed_seq, final_seq)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    print(
        f"[INFO] commit_turn conv_id={conversation_id} turn_id={turn_id}"
        f" status=COMMITTED seq={session.committed_seq}"
        f" elapsed_ms={elapsed_ms}"
    )
    return {
        "turn_id": turn_id,
        "conversation_id": conversation_id,
        "status": "COMMITTED",
        "committed_seq": session.committed_seq,
    }
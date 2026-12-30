# filename: server.py
import asyncio
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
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
orchestrator.load_avatar_from_storage("cat_hair", lore_factory)
orchestrator.load_avatar_from_storage("cat_meet", lore_factory)
SNAPSHOT_INTERVAL_SECONDS = int(os.getenv("PSI_SNAPSHOT_INTERVAL_SECONDS", "300"))


async def _periodic_snapshot_loop():
    while True:
        await asyncio.sleep(SNAPSHOT_INTERVAL_SECONDS)
        try:
            # 定时快照不阻塞等待在途 LLM 巩固任务，防止卡住定时协程
            await asyncio.to_thread(orchestrator.save_all_avatars, False)
            logger.debug(f"Periodic psyche snapshot saved ({len(orchestrator.avatars)} personas).")
        except Exception as exc:
            logger.error(f"Periodic psyche snapshot failed: {exc}")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        f"Virtual Person Managed Engine starting... model={LLM_MODEL_NAME} "
        f"base_url={LLM_BASE_URL} snapshot_interval={SNAPSHOT_INTERVAL_SECONDS}s"
    )
    snapshot_task = asyncio.create_task(_periodic_snapshot_loop())
    try:
        yield
    finally:
        snapshot_task.cancel()
        try:
            await snapshot_task
        except asyncio.CancelledError:
            pass
        logger.info("Virtual Person Managed Engine shutting down, saving states...")
        orchestrator.save_all_avatars(wait_consolidation=True)
        orchestrator.shutdown(wait=True)
        logger.info("Virtual Person Managed Engine stopped cleanly.")


app = FastAPI(
    title="Virtual Person Managed Engine API",
    version="0.2.1",
    lifespan=lifespan,
)


# ==============================================================================
# 1. 请求与响应契约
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
    gender: str = ""
    mbti: str = "INTP-T"
    profession: str = ""
    core_lore: str = ""
    traits: List[Dict[str, Any]] = Field(default_factory=list)
    memories: List[Dict[str, Any]] = Field(default_factory=list)
    relationships: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="可选：人际关系契约列表（对齐 RelationalProfile 字段）",
    )


RELATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "stranger": {
        "intimacy": 0.0,
        "vuln": 1.0,
        "power": "equal",
        "lore": "陌生路人。保持正常的社交边界、礼貌距离与默认防备。",
    },
    "colleague": {
        "intimacy": 0.25,
        "vuln": 1.1,
        "power": "equal",
        "lore": "职场同事。以工作协作为主，保持成年人职场分寸，不轻易交浅言深。",
    },
    "leader": {
        "intimacy": 0.15,
        "vuln": 1.2,
        "power": "superior",
        "lore": "职场领导/上级。保持职业尊重与情绪克制，避免当面顶撞。",
    },
    "friend": {
        "intimacy": 0.65,
        "vuln": 1.4,
        "power": "equal",
        "lore": "私交不错的朋友。说话轻松自然，可以适度调侃和分享真实想法。",
    },
    "alumni": {
        "intimacy": 0.40,
        "vuln": 1.2,
        "power": "equal",
        "lore": "同校校友。因共同的求学背景带有天然亲切感，交流比普通熟人更放松。",
    },
    "comrade": {
        "intimacy": 0.75,
        "vuln": 1.6,
        "power": "equal",
        "lore": "一起经历过历练的战友。信任基础深厚，说话直爽仗义、不绕弯子。",
    },
    "relative": {
        "intimacy": 0.35,
        "vuln": 1.15,
        "power": "equal",
        "lore": "普通亲戚。带有血缘/姻亲纽带，平时注重人情礼数与恰当分寸。",
    },
    "immediate_family": {
        "intimacy": 0.85,
        "vuln": 1.8,
        "power": "equal",
        "lore": "直属亲戚/至亲家人。血脉与生活深度绑定，说话无需客套，但彼此的冷漠或指责也最伤人。",
    },
}

CLOSENESS_OFFSET_MAP: Dict[str, tuple[float, str]] = {
    "distant": (-0.25, "平时联系不多或关系偏疏远，交流保留一定客气与分寸。"),
    "normal": (0.0, ""),
    "close": (0.20, "平时走动频繁、关系很热络，说话更随性放松。"),
    "intimate": (0.35, "彼此极度信任的铁关系，说话可以毫无顾忌、直来直去。"),
}

GENERATION_POWER_MAP: Dict[str, tuple[str, str]] = {
    "elder": ("superior", "对方是长辈，言语间保持基本敬意，避免当面顶撞。"),
    "peer": ("equal", ""),
    "junior": ("subordinate", "对方是晚辈，语气可带些长辈式的关照与指点。"),
    "younger": ("subordinate", "对方是晚辈，语气可带些长辈式的关照与指点。"),
}


class ParticipantContract(BaseModel):
    user_id: str
    relation_type: str = "stranger"
    generation: str = "peer"
    closeness: str = "normal"
    gender: str = ""
    custom_label: str = ""
    intimacy_baseline: Optional[float] = None
    emotional_vulnerability: Optional[float] = None
    power_dynamic: Optional[str] = None
    social_contract_lore: Optional[str] = None


class ConversationUpsertRequest(BaseModel):
    persona_id: str
    persona_config_id: Optional[str] = None
    participants: List[ParticipantContract] = Field(default_factory=list)
    reset: bool = False
    recent_messages: List[TurnMessage] = Field(default_factory=list)


def _register_participant_contracts(
    avatar: PsiAvatar, participants: List[ParticipantContract]
) -> None:
    """将参与者关系契约注册进该虚拟人的社交图谱（显式数值优先，否则按预设 + closeness/generation 计算）"""
    for contract in participants:
        user_id = (contract.user_id or "").strip()
        if not user_id or user_id.lower() in ("unknown_stranger", "anonymous", "none"):
            continue

        rel_key = (contract.relation_type or "").strip().lower() or "stranger"
        gen_key = (contract.generation or "peer").strip().lower()
        close_key = (contract.closeness or "normal").strip().lower()

        preset = RELATION_PRESETS.get(rel_key, RELATION_PRESETS["stranger"])
        c_offset, c_hint = CLOSENESS_OFFSET_MAP.get(close_key, (0.0, ""))
        g_power, g_hint = GENERATION_POWER_MAP.get(gen_key, ("equal", ""))

        if contract.intimacy_baseline is not None:
            intimacy = float(contract.intimacy_baseline)
        else:
            intimacy = round(max(-1.0, min(1.0, preset["intimacy"] + c_offset)), 3)

        vulnerability = (
            float(contract.emotional_vulnerability)
            if contract.emotional_vulnerability is not None
            else float(preset["vuln"])
        )

        if contract.power_dynamic:
            power = contract.power_dynamic
        elif rel_key in ("leader", "boss"):
            power = "superior"
        else:
            power = g_power if gen_key in ("elder", "junior", "younger") else preset["power"]

        if contract.social_contract_lore:
            lore = contract.social_contract_lore
        else:
            meta_tags = []
            if contract.custom_label:
                meta_tags.append(f"具体称呼/身份: {contract.custom_label}")
            if contract.gender:
                meta_tags.append(f"对方性别: {contract.gender}")
            meta_prefix = f"（{'，'.join(meta_tags)}）" if meta_tags else ""
            lore = f"{preset['lore']}{meta_prefix} {g_hint} {c_hint}".strip()

        try:
            profile = RelationalProfile(
                target_user_id=user_id,
                relation_type=rel_key,
                intimacy_baseline=intimacy,
                emotional_vulnerability=vulnerability,
                power_dynamic=power,
                social_contract_lore=lore,
                generation=gen_key,
                closeness=close_key,
                gender=contract.gender or "",
                custom_label=contract.custom_label or "",
            )
            avatar.register_relationship(profile)
            logger.info(
                f"register_relationship persona={avatar.character_name} "
                f"user_id={user_id} relation_type={profile.relation_type} "
                f"closeness={profile.closeness} intimacy={profile.intimacy_baseline} "
                f"power={profile.power_dynamic} stage={profile.relationship_stage}"
            )
        except Exception as exc:
            logger.warning(f"Invalid participant contract skipped user_id={user_id}: {exc}")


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

    def to_recent_history(self, limit: int = 16) -> List[Dict[str, str]]:
        """导出当前会话独立的短期对话历史，避免多会话共享同一个 PsiAvatar 时串台"""
        return [
            {
                "role": "assistant" if m.get("sender_kind") == "PERSONA" else "user",
                "content": m.get("content", ""),
            }
            for m in self.committed_messages[-limit:]
        ]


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
        "model": LLM_MODEL_NAME,
        "personas_count": len(store.personas),
        "conversations_count": len(store.conversations),
    }


@app.put("/v1/personas/{persona_id}")
async def upsert_persona(persona_id: str, req: PersonaSnapshotRequest):
    """同步全量人设快照至 PsiAvatar；按 version 拒绝旧数据，并异步抽取纯文本记忆"""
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
    if existing and req.version == existing["version"]:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.warning(
            f"upsert_persona idempotent_skip persona_id={persona_id} "
            f"incoming={req.version} current={existing['version']} elapsed_ms={elapsed_ms}"
        )
        return {
            "persona_id": persona_id,
            "version": req.version,
            "config_id": req.config_id,
            "status": "READY",
        }

    avatar = orchestrator.upsert_persona_avatar(
        persona_id=persona_id,
        character_name=req.character_name,
        gender=req.gender,
        mbti=req.mbti,
        profession=req.profession,
        traits=req.traits,
        memories=req.memories,
    )

    for rel_dict in req.relationships:
        try:
            profile = RelationalProfile(**rel_dict)
            avatar.register_relationship(profile)
        except Exception as exc:
            logger.warning(f"Invalid relationship profile skipped for {persona_id}: {exc}")

    runtime_state = avatar.engine.get_current_avatar_state()
    store.personas[persona_id] = {
        "persona_id": persona_id,
        "config_id": req.config_id,
        "version": req.version,
        "character_name": req.character_name,
        "gender": req.gender,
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
    """绑定会话与人设版本；reset=True 时用 recent_messages 重建会话短期记忆"""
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

        _register_participant_contracts(avatar, req.participants)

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
        else:
            session = store.conversations[conversation_id]
            session.persona_id = req.persona_id
            session.persona_config_id = cfg_id

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            f"upsert_conversation conv_id={conversation_id} persona_id={req.persona_id} "
            f"reset={req.reset} seq={session.committed_seq} elapsed_ms={elapsed_ms}"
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
    """串行追加消息、幂等去重、调用 orchestrator.prepare_pending_turn 生成候选回复"""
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

        if req.turn_id in session.pending_turns:
            return session.pending_turns[req.turn_id]["response"]

        # 先截取追加本轮消息之前的短期历史，避免当前输入被重复拼进 override_history
        prior_history = session.to_recent_history(limit=16)

        appended_count = 0
        user_chunks: List[str] = []
        effective_speaker = req.speaker_id

        for msg in req.messages:
            logger.debug(f"new msg id={msg.message_id} content={msg.content}")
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
            prep = {
                "reply_text": "在。",
                "state_snapshot": state_snapshot,
                "display_strategy": {
                    "masking_level": strategy.masking_level,
                    "strategy_code": strategy.strategy_code,
                    "suggested_delay_seconds": strategy.suggested_delay_seconds,
                    "bubble_mode": strategy.bubble_mode,
                },
                "frozen_emo_ctx": {},
            }
        else:
            prep = await asyncio.to_thread(
                orchestrator.prepare_pending_turn,
                persona_id=session.persona_id,
                user_message=combined_user_text,
                speaker_id=effective_speaker,
                context_hint=req.context_hint,
                recent_history=prior_history,
                user_plans=req.user_plans,
                reflect_tempe=req.reflect_temperature,
                system_tempe=req.reply_temperature,
            )

        store.personas[session.persona_id]["runtime_state"] = prep["state_snapshot"]
        pending_seq = session.committed_seq + 1
        ds = prep["display_strategy"]
        raw_reply = prep["reply_text"]
        bubbles = [b.strip() for b in raw_reply.split("||") if b.strip() or [raw_reply]]

        response_payload = {
            "turn_id": req.turn_id,
            "conversation_id": conversation_id,
            "persona_id": session.persona_id,
            "status": "PENDING",
            "appended_messages": appended_count,
            "committed_seq": session.committed_seq,
            "pending_seq": pending_seq,
            "reply_text": prep["reply_text"],
            "bubbles": bubbles,
            "masking_level": ds["masking_level"],
            "strategy_code": ds["strategy_code"],
            "suggested_delay_seconds": ds["suggested_delay_seconds"],
            "bubble_mode": ds["bubble_mode"],
            "state_snapshot": prep["state_snapshot"],
        }
        session.pending_turns[req.turn_id] = {
            "response": response_payload,
            "user_text": combined_user_text,
            "speaker_id": effective_speaker,
            "frozen_emo_ctx": prep["frozen_emo_ctx"],
        }

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            f"create_turn conv_id={conversation_id} turn_id={req.turn_id} "
            f"speaker={effective_speaker} appended={appended_count} "
            f"mask={ds['masking_level']} elapsed_ms={elapsed_ms}"
        )
        return response_payload


@app.post("/v1/conversations/{conversation_id}/turns/{turn_id}/commit")
async def commit_turn(
    conversation_id: str, turn_id: str, req: TurnCommitRequest
):
    """审核/落库后提交（委托 orchestrator.commit_pending_turn 写入历史并触发异步巩固）"""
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

        user_text = pending_entry["user_text"]
        if user_text:
            orchestrator.commit_pending_turn(
                persona_id=session.persona_id,
                user_message=user_text,
                final_reply=final_text,
                speaker_id=pending_entry["speaker_id"],
                frozen_emo_ctx=pending_entry["frozen_emo_ctx"],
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
    uvicorn.run(app, host="0.0.0.0", port=8081, reload=False)
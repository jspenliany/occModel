from datetime import datetime
from typing import Literal, cast

from src.models.memory.memory_node import ChatTurnNode
from src.utils.util_json import get_now_time_iso
from dataclasses import asdict

class AvatarChatHistory:
    """
    数字人专属强类型对话历史管理器
    1. 动态隔离 System Prompt 与上下文历史。
    2. 严格对齐 OpenAI SDK 的 ChatCompletionMessageParam 联合类型。
    """

    def __init__(self, max_turns: int = 10):
        # 🌟 内部队列只存储用户输入和 AI 的助理回复（不存 system，因为 system 实时在变）
        self.history: list[ChatTurnNode] = []
        self.max_turns = max_turns  # 限制历史轮数，防止 Token 爆表

    def add_user_message(
        self,
        content: str,
        speaker: str = "no init",
        credibility: float = 1.0,
        emotion_snapshot: dict | None = None,
    ) -> None:
        """记录当前回合人类用户的输入"""
        self.history.append(
            ChatTurnNode(
                role="user",
                content=content,
                timestamp=get_now_time_iso(),
                speaker=speaker,
                credibility=credibility,
                emotion_snapshot=dict(emotion_snapshot or {}),
            )
        )
        self._truncate_history()

    def add_assistant_message(
        self,
        content: str,
        speaker: str = "the machine",
        credibility: float = 0.75,
        emotion_snapshot: dict | None = None,
    ) -> None:
        """记录当前回合大模型生成的助理回复（写入真实角色名与情绪快照）"""
        self.history.append(
            ChatTurnNode(
                role="assistant",
                content=content,
                timestamp=get_now_time_iso(),
                speaker=speaker,
                credibility=credibility,
                emotion_snapshot=dict(emotion_snapshot or {}),
            )
        )
        self._truncate_history()

    def to_openai_messages(self, max_turns: int | None = None) -> list[dict[str, str]]:
        """导出标准 OpenAI multi-turn messages 列表（供 Phase 2 多轮上下文直接注入）"""
        turns = self.history if max_turns is None else self.history[-(max_turns * 2):]
        return [{"role": node.role, "content": node.content} for node in turns]

    def _truncate_history(self) -> None:
        """滑动窗口裁剪历史，1 turn = 1 user + 1 assistant"""
        while len(self.history) > self.max_turns * 2:
            self.history.pop(0)  # 剔除最早的记忆

    def export_history(self) -> list[dict]:
        """
        Flattens the ChatTurnNode objects into a list of pure dictionaries.
        Ensures perfect, crash-free json.dump compatibility.
        """
        try:
            exported = []
            for node in self.history:
                item = asdict(node)
                ts = item.get("timestamp")
                if isinstance(ts, datetime):
                    item["timestamp"] = ts.isoformat()
                exported.append(item)
            return exported
        except TypeError:
            return [
                {
                    "role": node.role,
                    "content": node.content,
                    "timestamp": node.timestamp.isoformat() if isinstance(node.timestamp, datetime) else str(node.timestamp),
                    "speaker": node.speaker,
                    "credibility": node.credibility
                }
                for node in self.history
            ]

    def load_history(self, history_data: list[dict]) -> None:
        """
        Hydrates incoming flat raw JSON dictionaries back into
        strongly-typed ChatTurnNode objects to restore immediate short-term memory.
        """
        if not history_data:
            self.history = []
            return

        hydrated = []
        for data in history_data:
            raw_ts = data.get("timestamp")
            if isinstance(raw_ts, datetime):
                ts_str = raw_ts.isoformat()
            elif isinstance(raw_ts, str) and raw_ts.strip():
                ts_str = raw_ts.strip()
            else:
                ts_str = get_now_time_iso()
            hydrated.append(
                ChatTurnNode(
                    role=cast(Literal["user", "assistant"], data.get("role", "user")),
                    content=data.get("content", ""),
                    timestamp=ts_str,
                    speaker=data.get("speaker", "unknown"),
                    credibility=float(data.get("credibility", 1.0)),
                    emotion_snapshot=dict(data.get("emotion_snapshot") or {}),
                )
            )
        self.history = hydrated
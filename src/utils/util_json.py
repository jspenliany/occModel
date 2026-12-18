import re, json
from datetime import datetime
from zoneinfo import ZoneInfo

def _strip_reasoning_tags(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<(?:thought|think|reasoning)>.*?</(?:thought|think|reasoning)>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<\|thought\|>.*?(?:<\|end_of_thought\|>|<\|/thought\|>)", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _try_repair_truncated_json(candidate: str) -> dict | None:
    """
    轻量级截断 JSON 自动闭合修复器：
    当本地模型输出到末尾仅缺少闭合括号 (如只差 `]}` 或截断在最后一个未完成元素) 时，
    尝试按引号/括号栈自动补全闭合符号，抢救已完整生成的特质与记忆数组。
    """
    s = candidate.strip()
    start = s.find("{")
    if start == -1:
        return None
    s = s[start:]

    # 先尝试直接补齐未闭合的括号栈；若末尾截断在半个字段里，回退到最后一个完整 '}' 处再补齐
    attempts = [s]
    last_obj_end = s.rfind("}")
    if last_obj_end > 0:
        attempts.append(s[: last_obj_end + 1])

    for attempt in attempts:
        # 去掉末尾多余逗号
        trimmed = re.sub(r",\s*$", "", attempt.rstrip())
        stack = []
        in_str = False
        escape = False
        for ch in trimmed:
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    stack.append("}")
                elif ch == "[":
                    stack.append("]")
                elif ch in ("}", "]") and stack and stack[-1] == ch:
                    stack.pop()
        if in_str:
            continue
        repaired = trimmed + "".join(reversed(stack))
        try:
            obj = json.loads(repaired)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def extract_and_parse_json(text: str, required_keys: tuple[str, ...] | None = None) -> dict:
    cleaned = _strip_reasoning_tags(text)

    def _matches_schema(obj: dict) -> bool:
        if not required_keys:
            return True
        return any(k in obj for k in required_keys)

    fenced_blocks = re.findall(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", cleaned, flags=re.IGNORECASE)
    for candidate in reversed(fenced_blocks):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and _matches_schema(obj):
                return obj
        except json.JSONDecodeError:
            repaired = _try_repair_truncated_json(candidate)
            if repaired is not None and _matches_schema(repaired):
                return repaired

    decoder = json.JSONDecoder()
    found_dicts = []
    idx = 0
    length = len(cleaned)
    while idx < length:
        brace_pos = cleaned.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(cleaned, brace_pos)
            if isinstance(obj, dict) and _matches_schema(obj):
                found_dicts.append(obj)
                idx = end_pos
                continue
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1

    if found_dicts:
        return found_dicts[-1]

    # 兜底：若顶层 JSON 因 max_tokens 在末尾缺闭合括号，尝试自动闭合抢救
    repaired_whole = _try_repair_truncated_json(cleaned)
    if repaired_whole is not None and _matches_schema(repaired_whole):
        return repaired_whole

    raise json.JSONDecodeError("No valid top-level JSON object matching required schema", cleaned, 0)

def extract_and_parse_json_list(text: str) -> list:
    """专门用于提取和解析 JSON 数组 [...] 的方法"""
    try:
        text = text.strip()
        # 1. 尝试匹配 ```json ... ``` 或 ``` ... ``` 内部的 [ ... ] 内容
        json_block_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', text, re.DOTALL)
        if json_block_match:
            text_to_parse = json_block_match.group(1)
        else:
            # 2. 如果没有 Markdown 标记，尝试直接匹配最外层的第一个 [ 到最后一个 ]
            just_json_match = re.search(r'(\[.*\])', text, re.DOTALL)
            text_to_parse = just_json_match.group(1) if just_json_match else text

        # 3. 将字符串转为 Python 列表
        return json.loads(text_to_parse)
    except Exception as e:
        # 优雅回退：解析失败时返回空列表，防止上层流水线崩塌
        return []

def get_now_time():
    tz = ZoneInfo("Asia/Shanghai")
    now = datetime.now(tz)

    # 2. 精确到秒（去掉微秒）
    now_sec = now.replace(microsecond=0)
    return now_sec


def get_now_time_iso() -> str:
    """返回标准 ISO-8601 格式时间字符串（UTC+8，精确到秒），与 ChatTurnNode.timestamp: str 对齐"""
    return get_now_time().isoformat()

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def now_shanghai() -> datetime:
    return datetime.now(SHANGHAI_TZ).replace(microsecond=0)

def ensure_shanghai_tz(dt: datetime) -> datetime:
    """统一归一化为 Asia/Shanghai 时区感知对象，防止 naive/aware 相减抛出 TypeError"""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=SHANGHAI_TZ)
    return dt.astimezone(SHANGHAI_TZ)
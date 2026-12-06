import re, json
from datetime import datetime
from zoneinfo import ZoneInfo

def _strip_reasoning_tags(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<(?:thought|think|reasoning)>.*?</(?:thought|think|reasoning)>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<\|thought\|>.*?(?:<\|end_of_thought\|>|<\|/thought\|>)", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def extract_and_parse_json(text: str) -> dict:
    cleaned = _strip_reasoning_tags(text)
    fenced_blocks = re.findall(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", cleaned, flags=re.IGNORECASE)
    for candidate in reversed(fenced_blocks):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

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
            if isinstance(obj, dict):
                found_dicts.append(obj)
                idx = end_pos
                continue
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1

    if found_dicts:
        return found_dicts[-1]

    return json.loads(cleaned)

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
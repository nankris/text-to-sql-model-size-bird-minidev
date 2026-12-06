"""Answer extraction, frozen before any model output is seen. CPU only."""
import re

FENCE = re.compile(r"```(?:sql|SQL|sqlite)?[ \t]*\n(.*?)```", re.S)


def extract_sql(reply: str, finish_reason: str = "stop"):
    """Return (sql, status). status in ok_fence, ok_nofence, truncated, empty.
    Rule: last closed ```sql block; else if truncated -> truncated (counts wrong);
    else the whole reply with fences stripped."""
    if reply is None or not reply.strip():
        return "", "empty"
    blocks = FENCE.findall(reply)
    if blocks:
        sql = blocks[-1].strip()
        return (sql, "ok_fence") if sql else ("", "empty")
    if finish_reason == "length":
        return "", "truncated"
    sql = re.sub(r"```(?:sql|SQL)?", "", reply).strip()
    return (sql, "ok_nofence") if sql else ("", "empty")

"""CPU post collection check for the q14b 2048 pilot. Usage: python3 -I post_check.py <gen_q14b.jsonl>
Checks per row: no error, finish stop or length, zero reasoning tokens, prompt tokens + 2048 <= 8192 (ContextReserveExceeded).
Reports truncated share (gate: below 0.20) and extraction share (gate: at least 0.95) by the frozen src/extract.py is NOT
recomputed here; run src/pilot_score.py for that. This file only reads the jsonl."""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
bad = [r for r in rows if r.get("error")]
ok = [r for r in rows if not r.get("error")]
over = [r["question_id"] for r in ok if (r.get("usage") or {}).get("prompt_tokens", 0) + 2048 > 8192]
reas = [r["question_id"] for r in ok if r.get("reasoning")]
trunc = [r["question_id"] for r in ok if r.get("finish") == "length"]
print(json.dumps({"rows": len(rows), "error_rows": len(bad), "context_reserve_exceeded": over, "reasoning_rows": reas,
                  "truncated_rows": len(trunc), "truncated_share": len(trunc) / max(1, len(ok)),
                  "max_prompt_tokens": max([(r.get("usage") or {}).get("prompt_tokens", 0) for r in ok] or [0]),
                  "max_completion_tokens": max([(r.get("usage") or {}).get("completion_tokens", 0) for r in ok] or [0])}))

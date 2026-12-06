"""CPU only harness gates (no model). Gold must score 100% on D1 (500) and D3 subset (200);
fenced gold wrapped in fake reasoning 100%; junk replies 0%. Writes data/harness_gates.json.
Usage: cd ~/ml && uv run python experiments/2026-11-22-text-to-sql-size-ladder/src/harness_gates.py
"""
import json, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from extract import extract_sql
from score import ex

D = Path(__file__).resolve().parents[1] / "data"
DB = Path.home() / "ml/data/bird/minidev/MINIDEV/dev_databases"


def load(p):
    return [json.loads(l) for l in (D / p).read_text().splitlines()]


def gate(rows, name, reply_fn, expect):
    def one(r):
        sql, st = extract_sql(reply_fn(r))
        c, s = ex(DB / r["db_id"] / f"{r['db_id']}.sqlite", sql, r["SQL"])
        return c, s, st, r["question_id"], r["db_id"]
    with ThreadPoolExecutor(8) as ex_:
        res = list(ex_.map(one, rows))
    acc = sum(c for c, *_ in res) / len(res)
    bad = [(q, db, s) for c, s, st, q, db in res if c != expect]
    return {"name": name, "n": len(res), "ex": acc, "n_not_expected": len(bad), "not_expected_sample": bad[:15],
            "status_counts": dict(Counter(s for _, s, *_ in res)), "extract_counts": dict(Counter(st for *_, st, _, _ in res))}


def main():
    d1 = load("baseline_inference__mini_dev_sqlite.jsonl")
    d3 = load("d3_subset200.jsonl")
    wrap = lambda r: "Let me think step by step.\n```sql\nSELECT 0\n```\nOops, final:\n```sql\n" + r["SQL"] + "\n```\nDone."
    out = [
        gate(d1, "d1_gold_fenced_reasoning", wrap, 1),
        gate(d1, "d1_gold_plain", lambda r: r["SQL"], 1),
        gate(d3, "d3_gold_fenced_reasoning", wrap, 1),
        gate(d1, "d1_select1", lambda r: "```sql\nSELECT 1\n```", 0),
        gate(d1, "d1_empty", lambda r: "", 0),
        gate(d1, "d1_prose_no_fence", lambda r: "I cannot determine the query.", 0),
    ]
    (D / "harness_gates.json").write_text(json.dumps(out, indent=1))
    for g in out:
        print(g["name"], "n", g["n"], "ex", round(g["ex"], 4), "unexpected", g["n_not_expected"], g["status_counts"])
        if g["n_not_expected"]:
            print("  sample", g["not_expected_sample"][:8])


if __name__ == "__main__":
    main()

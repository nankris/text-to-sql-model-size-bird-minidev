"""CPU only. Pre-approval checks for the text-to-SQL plan: prompt token lengths per tokenizer,
difficulty mix, and diff between the current Mini-Dev (2026 update) and the 2025-07-04 archive.
Usage: cd ~/ml && uv run python experiments/2026-11-22-text-to-sql-size-ladder/src/prompt_stats.py
"""
import hashlib, json, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np

REV = "5b256b5a9c17478f06ed6912612e9a14d17065c8"
BASE = f"https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/{REV}/"
OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)


def get(path):
    p = OUT / path.replace("/", "__")
    if not p.exists():
        urllib.request.urlretrieve(BASE + path, p)
    return p


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    pf = get("baseline_inference/mini_dev_sqlite.jsonl")
    df = get("data/mini_dev_sqlite.jsonl")
    af = get("archive/bird_mini_dev_2025-07-04/data/mini_dev_sqlite-00000-of-00001.json")
    rows = [json.loads(l) for l in pf.read_text().splitlines()]
    cur = [json.loads(l) for l in df.read_text().splitlines()]
    arch = json.loads(af.read_text())
    res = {"prompt_file_sha256": sha(pf), "data_file_sha256": sha(df), "archive_file_sha256": sha(af),
           "n_prompts": len(rows), "difficulty": dict(Counter(r["difficulty"] for r in rows)),
           "db_counts": dict(Counter(r["db_id"] for r in rows)),
           "prompt_chars": {k: float(v) for k, v in zip(["min", "median", "p90", "max"], np.percentile([len(r["prompt"]) for r in rows], [0, 50, 90, 100]))}}
    # tokenizer lengths
    from transformers import AutoTokenizer
    for name, repo in [("qwen2.5-coder", "Qwen/Qwen2.5-Coder-7B-Instruct"), ("gemma4", "unsloth/gemma-4-12b-it")]:
        try:
            tok = AutoTokenizer.from_pretrained(repo)
            L = np.array([len(tok(r["prompt"]).input_ids) for r in rows])
            res[f"tokens_{name}"] = {"repo": repo, "median": float(np.median(L)), "p95": float(np.percentile(L, 95)), "max": int(L.max())}
        except Exception as e:  # record and continue
            res[f"tokens_{name}"] = {"repo": repo, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    # archive vs current
    ak = {r.get("question_id"): r for r in arch}
    same_q = same_ev = same_sql = both = 0
    changed_ids = []
    for r in cur:
        a = ak.get(r["question_id"])
        if a is None:
            changed_ids.append(r["question_id"]); continue
        both += 1
        q = a.get("question") == r.get("question"); e = (a.get("evidence") or "") == (r.get("evidence") or ""); s = a.get("SQL") == r.get("SQL")
        same_q += q; same_ev += e; same_sql += s
        if not (q and e and s):
            changed_ids.append(r["question_id"])
    res["archive_vs_current"] = {"n_archive": len(arch), "n_current": len(cur), "matched_ids": both, "same_question": same_q,
                                 "same_evidence": same_ev, "same_sql": same_sql, "n_changed_or_new": len(changed_ids)}
    res["archive_has_evidence_nonempty"] = sum(bool(r.get("evidence")) for r in arch)
    res["current_has_evidence_nonempty"] = sum(bool(r.get("evidence")) for r in cur)
    (OUT / "prompt_stats.json").write_text(json.dumps(res, indent=1))
    (OUT / "changed_ids.json").write_text(json.dumps(sorted(changed_ids)))
    print(json.dumps({k: v for k, v in res.items() if k != "db_counts"}, indent=1))


if __name__ == "__main__":
    main()

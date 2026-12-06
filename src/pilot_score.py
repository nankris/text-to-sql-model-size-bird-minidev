"""Mac CPU: merge saved pilot generations from several sessions and score them by SQL execution.

Why this exists: the Colab runner only generates. Scoring needs the BIRD SQLite databases, which live on the Mac
(~/ml/data/bird/minidev). Scoring on the Mac from saved generations needs no GPU and no Colab time.

Rules (fixed here, before any pilot generation is scored):
1. Merge. Sources are given in order. For each (model, question_id) the first row without an error wins. Error rows
   are counted and never scored. A question_id present twice with different non error rows is reported, the first wins.
2. Extraction is recomputed from the saved reply and finish reason with src/extract.py (frozen), never trusted from the
   runner. Disagreement with the runner's own extract field is counted and reported.
3. Execution uses src/score.py (strict EX, set of rows equal, 120 s timeout). Gold comes from
   data/baseline_inference__mini_dev_sqlite.jsonl (field SQL). Gold errors are reported, not hidden.
4. Reported per model: n scored, EX with a Wilson 95% interval, valid SQL rate (prediction executed), extraction counts,
   truncation count, and for Q-7B vs Q-14B the discordance on the questions both have. The pilot is a harness and timing
   check. Nothing here changes a threshold, a sample size or a model, and pilot rows are never pooled with main rows.
5. The run is recorded through src/expkit.py (CPU, Mac, no approval needed). The config recorded is the effective scoring
   config itself, written to a file whose sha256 is the config_sha256 of run.json (it is NOT configs/pilot_d.yaml, which
   describes the Colab generation run).
6. Before scoring, all 11 BIRD Mini-Dev database files must exist under DB_ROOT (assert, no partial scoring). DB_ROOT is
   ~/ml/data/bird/minidev/MINIDEV/dev_databases (checked on disk 2026-11-24; the plan's earlier text omitted MINIDEV).

7. Order guard: 03-plan/main-run-selection.json and 03-plan/pilot-d-cu-measurements.json must be committed and unmodified
   (require_selection_committed); their sha256 values are recorded in the scoring config. No bypass flag.

Usage:
  cd ~/ml && uv run python experiments/2026-11-22-text-to-sql-size-ladder/src/pilot_score.py \
     --source q7b=05-runs/colab-pilot-c/out/pilot_out/gen_q7b.jsonl ... --tag pilot
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "06-analysis"))

from extract import extract_sql  # noqa: E402
from score import ex  # noqa: E402

ROOT = HERE.parent
DB_ROOT = Path.home() / "ml/data/bird/minidev/MINIDEV/dev_databases"
GOLD = ROOT / "data" / "baseline_inference__mini_dev_sqlite.jsonl"
N_DATABASES = 11


def check_db_files(db_root: Path, gold: dict[int, dict]) -> list[str]:
    """Assert that the 11 databases of Mini-Dev exist as <db_root>/<db_id>/<db_id>.sqlite. Returns the sorted db ids."""
    ids = sorted({r["db_id"] for r in gold.values()})
    assert len(ids) == N_DATABASES, f"gold file names {len(ids)} databases, expected {N_DATABASES}: {ids}"
    missing = [d for d in ids if not (Path(db_root) / d / f"{d}.sqlite").is_file()]
    assert not missing, f"missing database files under {db_root}: {missing}"
    return ids


SELECTION_FILES = ("03-plan/main-run-selection.json", "03-plan/pilot-d-cu-measurements.json")


def require_selection_committed(root: Path = ROOT) -> dict:
    """Refuse to score unless the mechanical selection and the CU measurements are committed and unmodified (plan 4.6 step 7,
    skeptic m4). Returns their sha256 values so the scoring run can record them. A guard against the wrong order, not a lock."""
    import subprocess
    root = Path(root)
    out = {}
    for rel in SELECTION_FILES:
        p = root / rel
        if p.is_symlink() or not p.is_file():
            raise SystemExit(f"BLOCKED: {rel} does not exist as a regular file; commit it before scoring any pilot output")
        # ls-files alone accepts staged additions; compare the exact HEAD blob as well as the index.
        committed = subprocess.run(["git", "-C", str(root), "show", f"HEAD:./{rel}"], capture_output=True)
        if committed.returncode:
            raise SystemExit(f"BLOCKED: {rel} is not committed (cannot read its HEAD blob)")
        staged = subprocess.run(["git", "-C", str(root), "diff", "--cached", "--quiet", "HEAD", "--", rel], capture_output=True)
        data = p.read_bytes()
        if staged.returncode != 0 or data != committed.stdout:
            raise SystemExit(f"BLOCKED: {rel} has uncommitted changes or its git state cannot be verified")
        import hashlib
        out[rel] = hashlib.sha256(data).hexdigest()

    return out


def sha256_path(p) -> str:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wilson(k: int, n: int):
    from stats import wilson_ci
    return wilson_ci(k, n)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def merge(sources: list[tuple[str, Path]]) -> tuple[dict, dict]:
    """sources: [(model_id, path), ...] in priority order. Returns ({model: {qid: row}}, report)."""
    merged: dict[str, dict[int, dict]] = {}
    rep: dict[str, dict] = {}
    for mid, path in sources:
        d = merged.setdefault(mid, {})
        r = rep.setdefault(mid, {"files": [], "rows_read": 0, "error_rows": 0, "duplicate_same": 0, "duplicate_conflict": 0})
        r["files"].append(str(path))
        for row in read_rows(path):
            r["rows_read"] += 1
            if "error" in row:
                r["error_rows"] += 1
                continue
            q = int(row["question_id"])
            row["_source"] = str(path)
            if q in d:
                same = d[q].get("reply") == row.get("reply")
                r["duplicate_same" if same else "duplicate_conflict"] += 1
                continue
            d[q] = row
    for mid in merged:
        rep[mid]["usable"] = len(merged[mid])
    return merged, rep


def score_rows(merged: dict, gold: dict[int, dict], db_root: Path, timeout: float = 120.0, workers: int = 4) -> list[dict]:
    jobs = [(mid, q, row) for mid, d in merged.items() for q, row in sorted(d.items())]

    def one(job):
        mid, q, row = job
        g = gold[q]
        sql, st = extract_sql(row.get("reply") or "", row.get("finish") or "stop")
        db = db_root / g["db_id"] / f"{g['db_id']}.sqlite"
        c, s = ex(db, sql, g["SQL"], timeout)
        return {"model": mid, "question_id": q, "db_id": g["db_id"], "correct": c, "exec_status": s, "extract": st,
                "extract_agrees_with_runner": (row.get("extract") == st) if "extract" in row else None, "finish": row.get("finish"),
                "source": row.get("_source")}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, jobs))


def summarize(scored: list[dict]) -> dict:
    out: dict = {"models": {}}
    by: dict[str, list[dict]] = {}
    for r in scored:
        by.setdefault(r["model"], []).append(r)
    for mid, rs in by.items():
        n = len(rs)
        k = sum(r["correct"] for r in rs)
        p, lo, hi = wilson(k, n)
        out["models"][mid] = {
            "n_scored": n, "ex": p, "ex_ci95": [lo, hi], "n_correct": k,
            "valid_sql_rate": sum(1 for r in rs if r["exec_status"] == "ok") / n,
            "exec_status_counts": dict(Counter(r["exec_status"] for r in rs)),
            "extract_counts": dict(Counter(r["extract"] for r in rs)),
            "truncated": sum(1 for r in rs if r["finish"] == "length"),
            "extract_disagrees_with_runner": sum(1 for r in rs if r["extract_agrees_with_runner"] is False),
        }
    if "q7b" in by and "q14b" in by:
        a = {r["question_id"]: r["correct"] for r in by["q7b"]}
        b = {r["question_id"]: r["correct"] for r in by["q14b"]}
        shared = sorted(set(a) & set(b))
        disc = sum(1 for q in shared if a[q] != b[q])
        out["q7b_vs_q14b"] = {"shared": len(shared), "discordant": disc, "discordance": disc / len(shared) if shared else None,
                              "q14b_only": sum(1 for q in shared if b[q] and not a[q]), "q7b_only": sum(1 for q in shared if a[q] and not b[q]),
                              "note": "pilot discordance; the preregistration updates the 6 point margin as a recorded Deviation only if it exceeds 0.40"}
    return out


def load_gold() -> dict[int, dict]:
    return {int(r["question_id"]): r for r in map(json.loads, GOLD.read_text().splitlines())}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", required=True, help="model_id=path, repeat; order is priority")
    ap.add_argument("--tag", default="pilot-score")
    ap.add_argument("--db-root", default=str(DB_ROOT))
    ap.add_argument("--gold", default=str(GOLD))
    ap.add_argument("--timeout", type=float, default=120.0)
    a = ap.parse_args(argv)
    import os
    import tempfile
    from expkit import start_run
    selection_sha256 = require_selection_committed(ROOT)   # selection and CU readings must be committed before any pilot row is scored
    gold = {int(r["question_id"]): r for r in map(json.loads, Path(a.gold).read_text().splitlines())}
    db_ids = check_db_files(Path(a.db_root), gold)   # assert all 11 database files exist before anything is scored
    sources = []
    for s in a.source:
        mid, p = s.split("=", 1)
        sources.append((mid, (ROOT / p) if not Path(p).is_absolute() else Path(p)))
    cfg = {"experiment": "text-to-sql-size-ladder", "kind": "pilot_scoring", "device": "cpu", "platform": "mac", "seeds": [0],
           "sources": a.source, "scorer": "src/score.py strict EX, timeout %s" % a.timeout, "db_root": str(a.db_root), "gold": str(a.gold),
           "database_ids_checked": db_ids, "selection_files_sha256": selection_sha256,
           "scorer_sha256": {"score.py": sha256_path(HERE / "score.py"), "extract.py": sha256_path(HERE / "extract.py"),
                             "pilot_score.py": sha256_path(__file__)}}
    # the config of this run is the effective scoring config above, not configs/pilot_d.yaml (that is the Colab generation config);
    # run.json config_sha256 is the sha256 of exactly these bytes, which are also saved in the run directory
    cfg_bytes = json.dumps(cfg, indent=1, sort_keys=True).encode()
    scratch = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    cfg_file = scratch / f"pilot_score_cfg_{a.tag}.json"
    cfg_file.write_bytes(cfg_bytes)
    cfg_path = str(cfg_file)
    with start_run(cfg, cfg_path, seed=0, tag=a.tag) as run:
        merged, rep = merge(sources)
        scored = score_rows(merged, gold, Path(a.db_root), a.timeout)
        summ = summarize(scored)
        summ["merge_report"] = rep
        run.save_raw("config_effective.json", cfg_bytes.decode())
        run.save_raw("scored.jsonl", scored)
        run.save_raw("summary.json", summ)
        run.metrics.update(summ)
        print(json.dumps({k: summ[k] for k in summ if k != "merge_report"}, indent=1, default=str))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()

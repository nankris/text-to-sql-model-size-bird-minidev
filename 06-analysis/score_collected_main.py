"""Score the collected D1 slice without pooling it with the earlier pilots.

Run from ~/ml with uv run python experiments/2026-11-22-text-to-sql-size-ladder/06-analysis/score_collected_main.py.
Uses the frozen extraction and read only SQLite execution functions. No inference.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pilot_score as P
from expkit import start_run


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    source = ROOT / "data/out/main_000/gen_ge4b.jsonl"
    generation_run = ROOT / "data/out/main_000/run.json"
    receipt = json.loads(generation_run.read_text())
    job = receipt["metrics"]["job"]
    assert receipt["status"] == "ok" and receipt["metrics"]["harness_gates_met"] is True
    assert receipt["metrics"]["gpu_check"]["passed"] is True
    assert job["dataset"] == "d1" and job["model"] == "ge4b"
    rows = P.read_rows(source)
    expected = set(job["ids"])
    assert len(rows) == len(expected) == 100
    assert {r["question_id"] for r in rows} == expected
    assert not any("error" in r for r in rows)
    assert all(r.get("score_eligible") is True for r in rows)
    assert sha(P.GOLD) == receipt["config"]["data_sha256"]["data/baseline_inference__mini_dev_sqlite.jsonl"]
    gold = P.load_gold()
    db_ids = P.check_db_files(P.DB_ROOT, gold)
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in (
        source, generation_run, P.GOLD, ROOT / "src/score.py", ROOT / "src/extract.py",
        ROOT / "src/pilot_score.py", ROOT / "06-analysis/stats.py", Path(__file__), ROOT / "uv.lock",
    )}
    db_hashes = {db: sha(P.DB_ROOT / db / f"{db}.sqlite") for db in db_ids}
    cfg = {
        "experiment": "text-to-sql-size-ladder", "kind": "descriptive_main_scoring",
        "device": "cpu", "platform": "mac", "seeds": [0], "dataset": "d1", "model": "ge4b",
        "n": 100, "source_generation_seed": job["seed"], "timeout_s": 120.0,
        "source_hashes": hashes, "database_sha256": db_hashes,
        "interval": "Wilson 95 percent, descriptive item uncertainty only",
        "main_status": "incomplete ladder, standalone descriptive slice, no primary hypothesis decision",
    }
    effective = ROOT / "06-analysis/main-d1-scoring-config.json"
    effective.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    with start_run(cfg, str(effective), seed=0, tag="ge4b-d1-100") as run:
        merged, merge_report = P.merge([("ge4b", source)])
        scored = P.score_rows(merged, gold, P.DB_ROOT, timeout=120.0, workers=4)
        summary = P.summarize(scored)
        assert len(scored) == 100 and len({r["question_id"] for r in scored}) == 100
        assert summary["models"]["ge4b"]["exec_status_counts"].get("gold_error", 0) == 0
        assert summary["models"]["ge4b"]["extract_disagrees_with_runner"] == 0
        summary.update(merge_report=merge_report, interpretation=cfg["main_status"], source_hashes=hashes)
        run.save_raw("config_effective.json", cfg)
        run.save_raw("scored.jsonl", scored)
        run.save_raw("summary.json", summary)
        run.metrics.update(summary)
        pointer = {"run_dir": str(run.dir.relative_to(ROOT)), "summary": summary}
        (ROOT / "06-analysis/main-d1-scored.json").write_text(json.dumps(pointer, indent=2) + "\n")
        print(json.dumps({"run_dir": str(run.dir), "model": summary["models"]["ge4b"]}, indent=2))


if __name__ == "__main__":
    main()

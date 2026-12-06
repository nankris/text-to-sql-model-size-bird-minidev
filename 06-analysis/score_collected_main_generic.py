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
    model, gen_dir = sys.argv[1], Path(sys.argv[2])
    source = ROOT / gen_dir / f"gen_{model}.jsonl"
    generation_run = ROOT / gen_dir / "run.json"
    receipt = json.loads(generation_run.read_text())
    job = receipt["metrics"]["job"]
    assert receipt["status"] == "ok" and receipt["metrics"]["harness_gates_met"] is True
    assert receipt["metrics"]["gpu_check"]["passed"] is True
    dataset = job["dataset"]
    assert dataset in ("d1", "d3") and job["model"] == model
    gold_path = P.GOLD if dataset == "d1" else ROOT / "data" / "d3_subset200.jsonl"
    P.GOLD = gold_path  # load_gold reads the module attribute
    rows = P.read_rows(source)
    expected = set(job["ids"])
    n_items = len(expected)
    assert len(rows) == n_items and n_items in (100, 150)
    assert {r["question_id"] for r in rows} == expected
    assert not any("error" in r for r in rows)
    # Registered rule (redesign-20261128.md line 25, Deviation 12 truncation rule): every row is scored by the frozen
    # extractor whatever the finish reason; score_eligible is descriptive only. Count ineligible rows instead of asserting.
    n_ineligible = sum(1 for r in rows if r.get("score_eligible") is not True)
    assert sha(gold_path) == receipt["config"]["data_sha256"][str(gold_path.relative_to(ROOT))]
    gold = P.load_gold()
    db_ids = P.check_db_files(P.DB_ROOT, gold)
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in (
        source, generation_run, P.GOLD, ROOT / "src/score.py", ROOT / "src/extract.py",
        ROOT / "src/pilot_score.py", ROOT / "06-analysis/stats.py", Path(__file__), ROOT / "uv.lock",
    )}
    db_hashes = {db: sha(P.DB_ROOT / db / f"{db}.sqlite") for db in db_ids}
    cfg = {
        "experiment": "text-to-sql-size-ladder", "kind": "descriptive_main_scoring",
        "device": "cpu", "platform": "mac", "seeds": [0], "dataset": dataset, "model": model,
        "n": n_items, "n_score_ineligible_rows_scored_anyway": n_ineligible, "source_generation_seed": job["seed"], "timeout_s": 120.0,
        "source_hashes": hashes, "database_sha256": db_hashes,
        "interval": "Wilson 95 percent, descriptive item uncertainty only",
        "main_status": f"descriptive {dataset.upper()} slice per model, no pooling with pilots, no primary hypothesis decision",
    }
    effective = ROOT / f"06-analysis/main-{dataset}-scoring-config-{model}.json"
    effective.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    with start_run(cfg, str(effective), seed=0, tag=f"{model}-{dataset}-{n_items}") as run:
        merged, merge_report = P.merge([(model, source)])
        scored = P.score_rows(merged, gold, P.DB_ROOT, timeout=120.0, workers=4)
        summary = P.summarize(scored)
        assert len(scored) == n_items and len({r["question_id"] for r in scored}) == n_items
        assert summary["models"][model]["exec_status_counts"].get("gold_error", 0) == 0
        assert summary["models"][model]["extract_disagrees_with_runner"] == 0
        summary.update(merge_report=merge_report, interpretation=cfg["main_status"], source_hashes=hashes)
        run.save_raw("config_effective.json", cfg)
        run.save_raw("scored.jsonl", scored)
        run.save_raw("summary.json", summary)
        run.metrics.update(summary)
        pointer = {"run_dir": str(run.dir.relative_to(ROOT)), "summary": summary}
        (ROOT / f"06-analysis/main-{dataset}-scored-{model}.json").write_text(json.dumps(pointer, indent=2) + "\n")
        print(json.dumps({"run_dir": str(run.dir), "model": summary["models"][model]}, indent=2))


if __name__ == "__main__":
    main()

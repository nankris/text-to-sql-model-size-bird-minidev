"""Freeze jobs from fresh pilot timing and a local quota receipt, no platform calls."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from kaggle_contract import pilot_gate, quota_available, sha
from main_reserve import split_main_jobs

ROOT = Path(__file__).resolve().parents[1]
ROSTERS = (("q3b", "ge4b", "q7b", "q14b", "g12b"),
           ("q3b", "q7b", "q14b", "g12b"), ("q7b", "q14b", "g12b"))


def stratified_ids(rows, n):
    rng = np.random.default_rng(2)
    groups = {db: [x["question_id"] for x in rows if x["db_id"] == db] for db in sorted({x["db_id"] for x in rows})}
    exact = {db: n*len(ids)/len(rows) for db, ids in groups.items()}
    counts = {db: int(value) for db, value in exact.items()}
    for db in sorted(groups, key=lambda db: (-(exact[db]-counts[db]), db))[:n-sum(counts.values())]:
        counts[db] += 1
    return sorted(q for db, ids in groups.items() for q in rng.permutation(ids)[:counts[db]])


def select(cfg, d1, d3, rows_by_model, quota, pilot_cost_h):
    if not math.isfinite(pilot_cost_h) or pilot_cost_h < 0:
        raise ValueError("Invalid measured pilot quota")
    # Pilot costs remain in the experiment allocation, never reset the budget clock.
    available = min(quota_available(quota["remaining_gpu_h"], quota["reserved_gpu_h"], cfg["allocated_gpu_count"]),
                    max(0, 24-pilot_cost_h))
    rates = {}
    for model in cfg["pilot_models"]:
        rows = rows_by_model[model]
        if not pilot_gate(rows, cfg["pilot_ids"]):
            raise ValueError("Fresh pilot gate failed, stop and report")
        steady = rows[3:]
        times = [r["wall_s"] for r in steady]
        if not times or any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError("Missing valid timing")
        rates[model] = sum(times)/len(times)/2*1.25
    rates["q3b"] = rates["q7b"]
    trials = []
    for roster in ROSTERS:
        for n in (500, 400, 300):
            ids = stratified_ids(d1, n)
            jobs = []
            for model in roster:
                jobs.extend(split_main_jobs(cfg, model, "d1", ids, rates[model]))
                if model in ("q7b", "q14b", "g12b"):
                    jobs.extend(split_main_jobs(cfg, model, "d3", [r["question_id"] for r in d3], rates[model]))
            total = sum(j["quota_h"] for j in jobs)
            trials.append(dict(roster=list(roster), n=n, quota_h=total, fits=total <= available))
            if total <= available:
                # Required conditional A0, then the descriptive speed block.
                a0_ids = sorted(np.random.default_rng(1).choice(500, 100, replace=False).tolist())
                extra = []
                for repeat, streams in enumerate((2, 2, 1)):
                    for job in split_main_jobs(cfg, "q7b", "d1", a0_ids, rates["q7b"]*2/streams):
                        extra.append(dict(job, block="a0", repeat=repeat, streams=streams))
                a0_h = sum(j["quota_h"] for j in extra)
                a0_included = total+a0_h <= available
                if a0_included:
                    jobs.extend(extra)
                    total += a0_h
                speed = []
                for repeat in range(2):
                    for model in roster:
                        for job in split_main_jobs(cfg, model, "d1", ids[:30], rates[model]*2):
                            speed.append(dict(job, block="speed", repeat=repeat, streams=1))
                speed_h = sum(j["quota_h"] for j in speed)
                speed_included = total+speed_h <= available
                if speed_included:
                    jobs.extend(speed)
                    total += speed_h
                return dict(outcome="PROPOSED_MAIN", n=n, roster=list(roster), rates=rates, trials=trials,
                    jobs={f"main_{i:03d}": dict(job, kind="full", seed=0) for i, job in enumerate(jobs)},
                    quota_h=total, pilot_cost_h=pilot_cost_h, available_gpu_h=available,
                    a0_included=a0_included, speed_included=speed_included)
    return dict(outcome="STOP_REPORT_PILOT_ONLY", jobs={}, trials=trials, available_gpu_h=available)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--quota-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/kaggle_redesign.json").read_text())
    sources, rows = {}, {}
    for model in cfg["pilot_models"]:
        source = args.pilot_root / model / f"gen_{model}.jsonl"
        provenance = json.loads((source.parent / "run.json").read_text())
        if provenance.get("status") != "ok" or provenance["config"]["engine"]["max_new_tokens"] != 2048:
            raise ValueError("Fresh successful redesign pilot required")
        if provenance["config"].get("platform") != "kaggle" or provenance["kind"] != "pilot":
            raise ValueError("Wrong pilot platform or kind")
        sources[str(source)] = sha(source.read_bytes())
        sources[str(source.parent / "run.json")] = sha((source.parent / "run.json").read_bytes())
        rows[model] = [json.loads(x) for x in source.read_text().splitlines()]
    quota = json.loads(args.quota_receipt.read_text())
    if not quota.get("observed_at_utc") or not quota.get("quota_reset_utc"):
        raise ValueError("Dated quota receipt required")
    result = select(cfg,
        [json.loads(x) for x in (ROOT / "data/baseline_inference__mini_dev_sqlite.jsonl").read_text().splitlines()],
        [json.loads(x) for x in (ROOT / "data/d3_subset200.jsonl").read_text().splitlines()], rows, quota, quota["experiment_pilot_gpu_h"])
    result.update(source_sha256=sources, quota_receipt_sha256=sha(args.quota_receipt.read_bytes()),
                  pilot_config_sha256=sha((ROOT / "configs/kaggle_redesign.json").read_bytes()),
                  status="PROPOSAL, commit and obtain fresh reviews before main pack")
    if args.output.exists():
        raise ValueError("Refusing to overwrite a frozen selection")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["outcome"])


if __name__ == "__main__":
    main()

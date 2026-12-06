"""Deviation 12 main job selection on Kaggle T4 x2. CPU only, no platform call, uses time and quota only, never accuracy.

Pre registered BEFORE any main run (plan: 03-plan/preregistration.md, Deviation 12). Candidates are tried in a fixed order and
the first one that passes the sequential admission simulation is selected. Nothing here reads a reply, a sql string or a score.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from kaggle_contract import sha
from main_reserve import split_main_jobs
from select_kaggle_run import stratified_ids

ROOT = Path(__file__).resolve().parents[1]
D1_MODELS = ("ge4b", "q7b", "q14b", "g12b")
D3_MODELS = ("q7b", "q14b", "g12b")
MARGIN = 1.25                 # registered speed margin of select_kaggle_run
GE4B_DECODE_TOK_S = 33.85     # median predicted_per_second of the 1 Dec ge4b rerun, per slot at -np 2
GE4B_TRUNC_FRACTION = 22 / 40
# D3 candidates, first fit wins. Order keeps P1 (q7b, q14b) whole as long as possible and cuts g12b first.
D3_CANDIDATES = (
    dict(name="C1", d3_n=dict(q7b=200, q14b=200, g12b=200)),
    dict(name="C2", d3_n=dict(q7b=200, q14b=200, g12b=150)),
    dict(name="C3", d3_n=dict(q7b=200, q14b=200, g12b=100)),
    dict(name="C4", d3_n=dict(q7b=150, q14b=150, g12b=100)),
)
# Job order: all D1 jobs first (the floor rule branch is computed from D1), then D3 in this model order.
D3_ORDER = ("q7b", "q14b", "g12b")


def ge4b_rates(base_s_per_item, max_new, slot_tokens_at_1024=1024):
    """Per item seconds for ge4b. Bound: every row that stopped at 1024 tokens runs to max_new. Expected: those rows end at 2048."""
    def extra(tokens):
        return GE4B_TRUNC_FRACTION * max(0, tokens - slot_tokens_at_1024) / GE4B_DECODE_TOK_S / 2
    return dict(bound=base_s_per_item + extra(max_new), expected=base_s_per_item + extra(2048))


def planning_rates(rates, cfg):
    """reserve = seconds per item used for the wall cap (bound times margin). expected = planning consumption."""
    ge_cap = next(m for m in cfg["models"] if m["id"] == "ge4b").get("max_new_tokens", cfg["engine"]["max_new_tokens"])
    ge = ge4b_rates(rates["ge4b"]["s_per_item"], ge_cap)
    out = {}
    for m in ("q7b", "q14b", "g12b"):
        out[m] = dict(reserve=rates[m]["s_per_item_2048_bound"] * MARGIN, expected=rates[m]["s_per_item_2048_bound"])
    out["ge4b"] = dict(reserve=ge["bound"] * MARGIN, expected=ge["expected"] * MARGIN)
    return out


def build_jobs(cfg, rates, d1_ids, d3_rows, d3_n):
    plan = planning_rates(rates, cfg)
    jobs = []
    def add(model, dataset, ids):
        for job in split_main_jobs(cfg, model, dataset, ids, plan[model]["reserve"]):
            items_s = len(job["ids"]) * plan[model]["expected"]
            expected_s = items_s + cfg["setup_reserve_s"] / 2 + rates[model]["load_s"] + 300  # download about half the reserve, load, collection
            jobs.append(dict(job, expected_billed_h=expected_s * cfg["allocated_gpu_count"] / 3600))
    for model in D1_MODELS:
        add(model, "d1", d1_ids)
    for model in D3_ORDER:
        ids = sorted(int(q) for q in stratified_ids(d3_rows, d3_n[model])) if d3_n[model] < len(d3_rows) else [r["question_id"] for r in d3_rows]
        add(model, "d3", ids)
    return jobs


def simulate(jobs, cfg, *, weekly_remaining_h, experiment_used_h, refresh_gpu_h=30.0, weekly_headroom_h=6.0, envelope_h=24.0):
    """Sequential admission: each job needs its full reserve within the weekly room (after headroom) and the experiment envelope.

    A job that does not fit this week is moved after the weekly refresh (phase B). Consumption is the expected billed hours.
    """
    weekly, used, phase, rows = weekly_remaining_h, experiment_used_h, "A", []
    for job in jobs:
        reserve = job["quota_h"]
        if phase == "A" and reserve > weekly - weekly_headroom_h:
            phase, weekly = "B", refresh_gpu_h
        fits_envelope = used + reserve <= envelope_h
        fits_week = reserve <= weekly - weekly_headroom_h
        rows.append(dict(phase=phase, reserve_h=round(reserve, 3), expected_h=round(job["expected_billed_h"], 3),
                         week_room_h=round(weekly - weekly_headroom_h, 3), envelope_room_h=round(envelope_h - used, 3),
                         admitted=bool(fits_envelope and fits_week)))
        weekly -= job["expected_billed_h"]
        used += job["expected_billed_h"]
    return rows, dict(experiment_used_end_h=round(used, 3), weekly_end_h=round(weekly, 3))


def select(cfg, rates, d1_ids, d3_rows, *, weekly_remaining_h, experiment_used_h):
    trials = []
    for cand in D3_CANDIDATES:
        jobs = build_jobs(cfg, rates, d1_ids, d3_rows, cand["d3_n"])
        sim, end = simulate(jobs, cfg, weekly_remaining_h=weekly_remaining_h, experiment_used_h=experiment_used_h)
        ok = all(r["admitted"] for r in sim)
        trials.append(dict(candidate=cand["name"], d3_n=cand["d3_n"], expected_total_h=round(sum(j["expected_billed_h"] for j in jobs), 2),
                           reserved_total_h=round(sum(j["quota_h"] for j in jobs), 2), fits=ok, **end))
        if ok:
            out = {}
            for i, (job, row) in enumerate(zip(jobs, sim)):
                out[f"main_{i:03d}"] = dict(job, kind="full", seed=0, phase=row["phase"], admit_room_h=row["week_room_h"],
                                           expected_billed_h=round(job["expected_billed_h"], 3))
            return dict(outcome="PROPOSED_MAIN", candidate=cand["name"], d3_n=cand["d3_n"], roster=list(D1_MODELS), jobs=out,
                        simulation=sim, trials=trials, quota_h=sum(j["quota_h"] for j in jobs),
                        available_gpu_h=max(j["quota_h"] for j in jobs))
    return dict(outcome="STOP_REPORT_PILOT_ONLY", jobs={}, trials=trials, available_gpu_h=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weekly-remaining-h", type=float, required=True)
    parser.add_argument("--experiment-used-h", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/kaggle_redesign.json").read_text())
    rates = json.loads((ROOT / "03-plan/main-launch-projection-20261201.json").read_text())["rates"]
    d1_ids = json.loads((ROOT / "03-plan/main-d1-ids-n100.json").read_text())["question_ids"]
    d3_rows = [json.loads(x) for x in (ROOT / "data/d3_subset200.jsonl").read_text().splitlines()]
    result = select(cfg, rates, d1_ids, d3_rows, weekly_remaining_h=args.weekly_remaining_h, experiment_used_h=args.experiment_used_h)
    if args.output.exists():
        raise ValueError("Refusing to overwrite a frozen selection")
    result.update(inputs=dict(weekly_remaining_h=args.weekly_remaining_h, experiment_used_h=args.experiment_used_h),
                  pilot_config_sha256=sha((ROOT / "configs/kaggle_redesign.json").read_bytes()),
                  status="Deviation 12 selection, commit and obtain the narrow check before the main pack")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["outcome"], result.get("candidate"))


if __name__ == "__main__":
    main()

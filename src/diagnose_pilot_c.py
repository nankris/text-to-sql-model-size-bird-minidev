"""CPU only diagnosis of Colab pilot c from its saved outputs. No model, GPU or network.

Reads 05-runs/colab-pilot-c/out/pilot_out and writes 03-plan/continuation-1-diagnosis.json.
Every number quoted in 03-plan/continuation-1.md comes from that JSON or from a stated formula below.
It does not score SQL: no accuracy, no discordance, nothing that depends on correctness is read.

Usage: python3 src/diagnose_pilot_c.py            (from the experiment root)
"""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "05-runs" / "colab-pilot-c" / "out" / "pilot_out"
DEST = ROOT / "03-plan" / "continuation-1-diagnosis.json"

# Plan section "Compute budget": hours per 500 D1 questions, guessed before any measurement.
PLAN_GUESS_H_PER_500 = {"q3b": 0.7, "q7b": 1.8, "q14b": 3.0, "ge4b": 1.1, "g12b": 2.6}

# Account ledger facts, all displayed balances, none independently attributed.
CU = {
    "balance_before_pilot_a": 192.01,
    "balance_after_pilot_a": 190.83,
    "balance_after_pilot_c_deletion": 187.44,
    "pilot_a_launch_to_deletion_min": 62.0,
    "pilot_bc_runtime_min_lower": 130.0,   # pilot b start 22:15 IST to deletion about 00:25 IST
    "pilot_bc_runtime_min_upper": 200.0,   # earliest possible allocation 21:05 IST (last failed attempt) to 00:25 IST
}


def rows_of(mid: str) -> list[dict]:
    p = OUT / f"gen_{mid}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def smi_of(mid: str) -> dict:
    p = OUT / f"smi_{mid}.csv"
    r = list(csv.DictReader(p.open()))
    sm = [int(x["sm_mhz"]) for x in r]
    return {"samples": len(r), "sm_mhz_mean": round(st.mean(sm), 1), "sm_mhz_median": st.median(sm),
            "sm_mhz_max": max(sm), "temp_c_max": max(int(x["temp_c"]) for x in r),
            "util_mean": round(st.mean(int(x["util"]) for x in r), 1), "mem_mib_max": max(int(x["mem_mib"]) for x in r)}


def model_stats(mid: str) -> dict:
    rows = rows_of(mid)
    ok = [r for r in rows if "error" not in r]
    err = [r for r in rows if "error" in r]
    w = [r["wall_s"] for r in ok]
    # two requests are in flight at all times (-np 2), so wall per question is sum(wall)/2/n while both slots stay busy.
    slot_s_per_q = sum(w) / 2 / len(ok)
    # first two completed requests carry the one time sm_75 PTX JIT on a fresh CUDA cache.
    steady = w[2:] if mid == "q7b" else w
    steady_s_per_q = sum(steady) / 2 / len(steady)
    pm = [r["timings"]["prompt_ms"] for r in ok]
    dm = [r["timings"]["predicted_ms"] for r in ok]
    ct = [r["usage"]["completion_tokens"] for r in ok]
    pt = [r["usage"]["prompt_tokens"] for r in ok]
    return {
        "rows_saved": len(rows), "rows_ok": len(ok), "rows_error": len(err),
        "error_rows": [{"question_id": r["question_id"], "error": r["error"], "wall_s": round(r["wall_s"], 1)} for r in err],
        "finish_length": sum(1 for r in ok if r.get("finish") == "length"),
        "reasoning_nonempty": sum(1 for r in ok if r.get("reasoning")),
        "cache_n_total": sum(r["timings"].get("cache_n", 0) for r in ok),
        "request_wall_s": {"mean": round(st.mean(w), 1), "median": round(st.median(w), 1), "min": round(min(w), 1), "max": round(max(w), 1)},
        "first_two_request_wall_s": [round(x, 1) for x in w[:2]],
        "slot_s_per_question_all": round(slot_s_per_q, 2),
        "slot_s_per_question_steady": round(steady_s_per_q, 2),
        "prompt_ms_mean": round(st.mean(pm)), "predicted_ms_mean": round(st.mean(dm)),
        "decode_share_of_request": round(sum(dm) / (sum(dm) + sum(pm)), 3),
        "completion_tokens_mean": round(st.mean(ct), 1), "prompt_tokens_mean": round(st.mean(pt), 1),
        "decode_tps_mean": round(st.mean(r["timings"]["predicted_per_second"] for r in ok), 2),
        "prefill_tps_mean": round(st.mean(r["timings"]["prompt_per_second"] for r in ok), 1),
        "smi": smi_of(mid),
        "question_ids_ok": sorted(int(r["question_id"]) for r in ok),
        "question_ids_error": sorted(int(r["question_id"]) for r in err),
    }


def main() -> None:
    pilot = json.loads((OUT / "pilot.json").read_text())
    run = json.loads((ROOT / "05-runs" / "colab-pilot-c" / "run.json").read_text())
    m = {k: model_stats(k) for k in ("q7b", "q14b", "g12b")}
    ids = [int(x) for x in pilot["pilot_question_ids"]]
    rec = run["models"]

    # Timeline in seconds from script start, from pilot_v2.log (DONE lines) and pilot.json.
    t_engine = pilot["engine"]["prepare_sec"]
    q7 = {"load": rec["q7b"]["load_sec"], "gen": rec["q7b"]["gen_wall_sec"], "end": 802.4}
    q14 = {"load": rec["q14b"]["load_sec"], "gen": rec["q14b"]["gen_wall_sec"], "end": 1903.6}
    g12_load_log = 86.0  # server_g12b.log: model loaded at 1:26.0 after server start (runner poll adds up to 2 s)
    g12_gen = round(2880.2 - 1903.6 - g12_load_log, 1)
    timeline = {
        "engine_and_setup_s": t_engine, "q7b": q7, "q14b": q14,
        "g12b": {"load_s_from_server_log": g12_load_log, "gen_window_s": g12_gen, "end": 2880.2, "killed_by_deadline": True},
        "ge4b": {"started": False, "reason": "g12b still running at the deadline; the next model loop iteration never ran"},
    }
    gen_total = q7["gen"] + q14["gen"] + g12_gen
    load_total = q7["load"] + q14["load"] + g12_load_log
    timeline["share"] = {"generation": round(gen_total / 2880.2, 3), "model_load": round(load_total / 2880.2, 3),
                         "engine_setup": round(t_engine / 2880.2, 3)}

    # Arithmetic: what finishing three models and all four would have needed at the measured rates.
    g_rate = m["g12b"]["slot_s_per_question_all"]
    g_full_end = 1903.6 + g12_load_log + 40 * g_rate
    ge_lo = 40 * m["q7b"]["slot_s_per_question_steady"]
    ge_hi = 40 * g_rate
    need = {
        "g12b_would_finish_at_s": round(g_full_end),
        "all_four_finish_at_s_range": [round(g_full_end + 100 + ge_lo), round(g_full_end + 100 + ge_hi)],
        "note": "ge4b is unmeasured; the range brackets it between the measured q7b steady rate and the measured g12b rate, with 100 s of load",
    }

    # Why ge4b shows a log: stale file from pilot b, same runtime, same output directory.
    ge_log = (OUT / "server_ge4b.log").read_text()
    stale = {"server_ge4b_log_mentions_port_8080": "port: 8080" in ge_log,
             "pilot_c_used_port": 18080,
             "meaning": "server_ge4b.log and smi_ge4b.csv were written by pilot b on the same runtime; pilot c never started ge4b"}

    # Resume bookkeeping for the continuation.
    done = {k: m[k]["question_ids_ok"] for k in m}
    todo = {k: sorted(set(ids) - set(done[k])) for k in m}
    todo["ge4b"] = list(ids)

    # Measured rate vs plan guess (slot method, steady state).
    plan_vs = {}
    for mid, hrs in PLAN_GUESS_H_PER_500.items():
        guess_s = hrs * 3600 / 500
        meas = m.get(mid, {}).get("slot_s_per_question_steady")
        plan_vs[mid] = {"plan_guess_s_per_q": round(guess_s, 1), "measured_s_per_q": meas,
                        "ratio": round(meas / guess_s, 2) if meas else None}

    # CU facts and the rate bound.
    a_rate_ub = (CU["balance_before_pilot_a"] - CU["balance_after_pilot_a"]) / (CU["pilot_a_launch_to_deletion_min"] / 60)
    delta_bc_ub = CU["balance_after_pilot_a"] - CU["balance_after_pilot_c_deletion"]
    cu = {
        **CU,
        "pilot_a_delta": round(CU["balance_before_pilot_a"] - CU["balance_after_pilot_a"], 2),
        "pilot_a_rate_upper_bound_cu_per_h": round(a_rate_ub, 2),
        "rate_bound_note": "launch to deletion was 62 min, allocation started earlier by an unknown amount, so the true T4 rate is at most this value, and lower if any other session consumed CU in that window",
        "delta_after_a_to_after_c": round(delta_bc_ub, 2),
        "delta_note": "includes all Colab use by any project between the two readings, including glimmer_runner.ipynb at about 0.26 CU/h for an unknown number of hours; no lower bound exists",
        "exp2_total_upper_bound_by_deltas": round(CU["balance_before_pilot_a"] - CU["balance_after_pilot_c_deletion"], 2),
        "exp2_time_based_at_plan_rate_2cu_h": {
            "pilot_a": round(CU["pilot_a_launch_to_deletion_min"] / 60 * 2.0, 2),
            "pilot_bc_low": round(CU["pilot_bc_runtime_min_lower"] / 60 * 2.0, 2),
            "pilot_bc_high": round(CU["pilot_bc_runtime_min_upper"] / 60 * 2.0, 2)},
    }

    out = {
        "generated_by": "src/diagnose_pilot_c.py", "source_dir": str(OUT.relative_to(ROOT)),
        "pilot_question_ids": ids, "models": m, "timeline_s": timeline, "arithmetic": need,
        "stale_artifacts": stale, "resume_todo": todo, "plan_guess_vs_measured": plan_vs, "cu": cu,
    }
    DEST.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("timeline_s", "arithmetic", "stale_artifacts", "plan_guess_vs_measured", "cu")}, indent=1))
    for k, v in m.items():
        print(k, {x: v[x] for x in ("rows_saved", "rows_ok", "rows_error", "slot_s_per_question_all", "slot_s_per_question_steady",
                                    "first_two_request_wall_s", "decode_share_of_request", "cache_n_total", "reasoning_nonempty", "finish_length")}, v["smi"])
    print("todo", {k: (len(v), v[:8]) for k, v in todo.items()})


if __name__ == "__main__":
    main()

"""CPU only main run feasibility projection from measured pilot c per question seconds (continuation 1, revised).

Writes 03-plan/continuation-1-projection.json and prints the tables used in 03-plan/continuation-1.md section 4.
The cost model lives in src/select_main_run.py (hours, margin, overhead, A0, speed block); this file only tabulates it.
No accuracy is used. Unmeasured inputs are labelled bounds. Pilot d is charged 1.0 h at the rate (wall cap 3600 s).

Usage: python3 src/project_main_run.py   (from the experiment root)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_main_run as sel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "03-plan" / "continuation-1-projection.json"
PILOT_D_H = 1.0
RATES = (1.0, 1.14, 2.0)


def rows() -> list[dict]:
    out = []
    for rname, roster in sel.ROSTERS.items():
        for n in sel.N_OPTIONS:
            for case in ("optimistic", "pessimistic"):
                spq = sel.s_per_q(case)
                h = sel.hours(roster, n, spq)
                a0 = sel.a0_hours(spq, case == "pessimistic")
                sp = sel.speed_block_hours(roster, spq, case == "pessimistic")
                row = {"set": rname, "n": n, "case": case, "hours": h["total_h"], "sessions": h["sessions"], "a0_hours": a0, "speed_block_hours": sp}
                for r in RATES:
                    spent = sel.SPENT_UPPER_BEFORE_PILOT_D + PILOT_D_H * r
                    tot = spent + h["total_h"] * r
                    row[f"total_cu@{r}"] = round(tot, 1)
                    row[f"fits_17@{r}"] = tot <= sel.CUT_CU
                    row[f"total_with_a0_speed_cu@{r}"] = round(tot + (a0 + sp) * r, 1)
                # break even rate for the 17 CU test: 4.57 + R x (1.0 + hours) = 17
                row["break_even_rate_17"] = round((sel.CUT_CU - sel.SPENT_UPPER_BEFORE_PILOT_D) / (PILOT_D_H + h["total_h"]), 2)
                row["break_even_rate_17_with_a0_speed"] = round((sel.CUT_CU - sel.SPENT_UPPER_BEFORE_PILOT_D) / (PILOT_D_H + h["total_h"] + a0 + sp), 2)
                out.append(row)
    return out


def main() -> None:
    res = rows()
    inputs = {"measured_s_per_q_steady": sel.MEASURED_S_PER_Q, "q3b_bounds_opt_pess": sel.Q3B_BOUNDS, "ge4b_bounds_opt_pess": sel.GE4B_BOUNDS,
              "rates_cu_per_h": RATES, "load_s": sel.LOAD_S, "download_s": sel.DOWNLOAD_S, "session_overhead_h": sel.SESSION_OVERHEAD_H,
              "session_compute_h": sel.SESSION_COMPUTE_H, "min_sessions": sel.MIN_SESSIONS, "speed_margin": sel.SPEED_MARGIN,
              "pilot_d_h": PILOT_D_H, "spent_cu_upper_before_pilot_d": sel.SPENT_UPPER_BEFORE_PILOT_D, "d3_n": sel.D3_N,
              "d3_models": sel.D3_MODELS, "single_stream_s_per_q_bounds": "[slot rate, 2 x slot rate] per model (np 1 is unmeasured)",
              "cut_cu": sel.CUT_CU}
    DEST.write_text(json.dumps({"inputs": inputs, "rows": res}, indent=1) + "\n")
    print("| set | n | case | main h | sessions | total CU @1.14 | fits 17 @1.14 | total CU @2.00 | break even CU/h | A0 h | speed block h | break even with A0+speed |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res:
        print(f"| {r['set']} | {r['n']} | {r['case']} | {r['hours']} | {r['sessions']} | {r['total_cu@1.14']} | {'yes' if r['fits_17@1.14'] else 'no'} | "
              f"{r['total_cu@2.0']} | {r['break_even_rate_17']} | {r['a0_hours']} | {r['speed_block_hours']} | {r['break_even_rate_17_with_a0_speed']} |")


if __name__ == "__main__":
    main()

"""Mechanical main run selection (continuation 1, fix B3). CPU only. Uses time and CU only, never accuracy.

Committed BEFORE pilot d runs and before any pilot scoring. After pilot d, the only inputs are the CU measurements Hari or
the collector records (03-plan/pilot-d-cu-measurements.json) and, optionally, the G-E4B generation rows (wall_s only).
Nothing in this file reads a reply, a sql string or a correctness flag.

Rule (plan: 03-plan/continuation-1.md section 4):
1. Rate R (CU per hour). Clean reading = every field of the measurement protocol is present, no other Colab session was
   active at allocation or at deletion, the balances are non increasing (b0 >= b1 >= b2), both panel readings lie in the
   plausible T4 range 0.5 to 5.0 CU/h, 0 < allocation_to_deletion_s <= 3600 + 600 (a longer time is a wall cap breach, not
   a clean reading), and the balance delta rate agrees with the larger panel reading within a factor of 2. Then
   R = max(panel_start, panel_end, (b0 - b2) / allocation_to_deletion_hours). Otherwise R = max(2.0, every panel reading recorded).
2. Spent CU S. If b2 is recorded and b2 <= b0: S = max(192.01 - b2, 4.57 + (b0 - b2), 4.57 + R x allocation_hours), so a CU top up
   or grant between pilot c and pilot d cannot hide pilot d's own spend (allocation_hours = allocation_to_deletion_s / 3600, 1.0
   when it is missing). Otherwise S = 4.57 + R x allocation_hours (1.0 h if duration is missing or invalid).
3. Seconds per question for the unmeasured models. Q-3B is never measured before the main run: the pessimistic bound 12.7 s
   (the measured Q-7B rate) is used. G-E4B uses the pilot d measured steady value when at least 30 of its 40 rows are ok
   (first two successful requests excluded, they carry the one time JIT), otherwise the pessimistic bound 24.83 s (G-12B). Error
   (timed out) rows are NOT dropped: each counts at max(its wall_s, 240 s request timeout), so the slowest requests stay in the mean.
4. Hours of a candidate (roster, n): generation hours (D1 n questions for every roster model plus D3 200 questions for Q-7B,
   Q-14B, G-12B, at the 2 stream slot rates) times the speed margin 1.10, plus 100 s load and 100 s download per model, plus
   0.25 h per session with sessions = max(2, ceil(compute hours / 6)).
5. Procedure. Rosters in order: five core, four (G-E4B cut), three (G-E4B and Q-3B cut). For each roster, n in 500, 400, 300:
   total = S + hours x R. The first (roster, n) with total <= 17.0 is selected (largest n of the first roster that fits).
6. If three models at n=300 exceed 17.0: outcome STOP_REPORT_PILOT_ONLY. Report the pilot only and ask Hari. No new n value
   is tried and D3 is never dropped.
A0 (reproducibility) and the single stream speed block are NOT part of the 17.0 test (the preregistered cut rule lists D1 and
D3 only). They are projected separately and run only while the live projection stays under 18 CU (see the plan).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

START_BALANCE = 192.01
SPENT_UPPER_BEFORE_PILOT_D = 4.57   # 192.01 minus 187.44
PLAN_RATE = 2.0
CUT_CU, STOP_CU, CAP_CU = 17.0, 18.0, 20.0
N_OPTIONS = (500, 400, 300)
D3_N = 200
D3_MODELS = ("q7b", "q14b", "g12b")
ROSTERS = {
    "five core": ("q3b", "q7b", "q14b", "ge4b", "g12b"),
    "four (G-E4B cut)": ("q3b", "q7b", "q14b", "g12b"),
    "three (G-E4B and Q-3B cut)": ("q7b", "q14b", "g12b"),
}
# measured, pilot c steady slot seconds per question at -np 2 (03-plan/continuation-1-diagnosis.json)
MEASURED_S_PER_Q = {"q7b": 12.7, "q14b": 26.06, "g12b": 24.83}
Q3B_BOUNDS = (5.0, 12.7)     # (optimistic = plan guess, pessimistic = measured Q-7B rate)
GE4B_BOUNDS = (7.9, 24.83)   # (optimistic = plan guess, pessimistic = measured G-12B rate)
LOAD_S, DOWNLOAD_S = 100.0, 100.0       # measured loads 42 to 138 s; fresh runtime downloads 60 to 98 s (pilot b)
SESSION_OVERHEAD_H = 0.25               # allocate, paste, engine prep (47 to 64 s), JIT, collect, delete, slack
SESSION_COMPUTE_H = 6.0                 # assumed compute hours per session; the 18 CU stop is checked at every boundary
MIN_SESSIONS = 2
SPEED_MARGIN = 1.10                     # session to session T4 speed allowance, an assumption, see the plan
MIN_OK_ROWS_GE4B = 30
REQUEST_TIMEOUT_S = 240.0               # runner request timeout; a timed out G-E4B row counts at least this long
PANEL_RANGE = (0.5, 5.0)                # plausible Resources panel CU/h for a T4 runtime
WALL_CAP_S, WALL_MARGIN_S = 3600.0, 600.0
DELTA_PANEL_FACTOR = 2.0                # balance delta rate and larger panel reading must agree within this factor


def s_per_q(case: str, ge4b_measured: float | None = None) -> dict[str, float]:
    """case: 'optimistic', 'pessimistic' or 'selection' (Q-3B pessimistic, G-E4B measured if available)."""
    d = dict(MEASURED_S_PER_Q)
    if case == "optimistic":
        d["q3b"], d["ge4b"] = Q3B_BOUNDS[0], GE4B_BOUNDS[0]
    elif case == "pessimistic":
        d["q3b"], d["ge4b"] = Q3B_BOUNDS[1], GE4B_BOUNDS[1]
    elif case == "selection":
        d["q3b"] = Q3B_BOUNDS[1]
        d["ge4b"] = ge4b_measured if ge4b_measured is not None else GE4B_BOUNDS[1]
    else:
        raise ValueError(case)
    return d


def hours(roster, n: int, spq: dict[str, float], margin: float = SPEED_MARGIN) -> dict:
    gen_s = sum(n * spq[m] for m in roster) + sum(D3_N * spq[m] for m in D3_MODELS if m in roster)
    gen_h = gen_s / 3600 * margin
    load_h = len(roster) * (LOAD_S + DOWNLOAD_S) / 3600
    compute_h = gen_h + load_h
    sessions = max(MIN_SESSIONS, math.ceil(compute_h / SESSION_COMPUTE_H))
    over_h = sessions * SESSION_OVERHEAD_H
    return {"gen_h": round(gen_h, 3), "load_download_h": round(load_h, 3), "sessions": sessions, "session_overhead_h": over_h,
            "total_h": round(compute_h + over_h, 3)}


def a0_hours(spq: dict[str, float], pessimistic: bool) -> float:
    """A0: Q-7B on 100 ids, two runs at -np 2, one at -np 1 (single stream seconds per question between slot and 2 x slot)."""
    s2 = spq["q7b"]
    s1 = 2 * s2 if pessimistic else s2
    return round((2 * 100 * s2 + 100 * s1 + 2 * LOAD_S) / 3600 * SPEED_MARGIN, 3)


def speed_block_hours(roster, spq: dict[str, float], pessimistic: bool) -> float:
    """Preregistered single stream block: per model 30 questions at -np 1 in two separate sessions (two server starts)."""
    tot = 0.0
    for m in roster:
        s1 = 2 * spq[m] if pessimistic else spq[m]
        tot += 2 * (30 * s1 + LOAD_S)
    return round(tot / 3600 * SPEED_MARGIN, 3)


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def determine_rate_and_spend(m: dict | None) -> dict:
    """m: the measurement protocol record (see MEASURE_FIELDS) or None."""
    out = {"rate": PLAN_RATE, "rate_basis": "fallback plan rate 2.0 (no clean reading)", "spent": SPENT_UPPER_BEFORE_PILOT_D + PLAN_RATE,
           "spent_basis": "fallback 4.57 + 2.0 (balance after settle not recorded)", "clean": False, "why_not_clean": []}
    if not m:
        out["why_not_clean"].append("no measurement record")
        return out
    need = ("b0_before_allocation", "b1_at_deletion", "b2_after_settle", "panel_cu_per_h_start", "panel_cu_per_h_end",
            "other_sessions_at_allocation", "other_sessions_at_deletion", "allocation_to_deletion_s")
    miss = [k for k in need if _num(m.get(k)) is None]
    why = [f"missing {k}" for k in miss]
    if not miss:
        if m["other_sessions_at_allocation"] != 0 or m["other_sessions_at_deletion"] != 0:
            why.append("another Colab session was active")
        if not (m["b0_before_allocation"] >= m["b1_at_deletion"] >= m["b2_after_settle"]):
            why.append("balances are not non increasing")
        if m["allocation_to_deletion_s"] <= 0:
            why.append("non positive allocation to deletion time")
        elif m["allocation_to_deletion_s"] > WALL_CAP_S + WALL_MARGIN_S:
            why.append(f"allocation to deletion {m['allocation_to_deletion_s']} s exceeds the {WALL_CAP_S:.0f} s wall cap plus "
                       f"{WALL_MARGIN_S:.0f} s margin (cap breach or typo, report it)")
        for k in ("panel_cu_per_h_start", "panel_cu_per_h_end"):
            if not (PANEL_RANGE[0] <= m[k] <= PANEL_RANGE[1]):
                why.append(f"{k} {m[k]} outside the plausible T4 range {PANEL_RANGE}")
        if not why:
            delta = (m["b0_before_allocation"] - m["b2_after_settle"]) / (m["allocation_to_deletion_s"] / 3600)
            pmax = max(m["panel_cu_per_h_start"], m["panel_cu_per_h_end"])
            if not (pmax / DELTA_PANEL_FACTOR <= delta <= pmax * DELTA_PANEL_FACTOR):
                why.append(f"balance delta rate {delta:.3f} CU/h disagrees with the panel {pmax} CU/h by more than a factor {DELTA_PANEL_FACTOR}")
    out["why_not_clean"] = why
    panels = [v for v in (_num(m.get("panel_cu_per_h_start")), _num(m.get("panel_cu_per_h_end"))) if v is not None]
    if why:
        out["rate"] = round(max([PLAN_RATE] + panels), 3)
        out["rate_basis"] = "fallback max(2.0, every recorded panel reading) (no clean reading)"
    else:
        delta_rate = (m["b0_before_allocation"] - m["b2_after_settle"]) / (m["allocation_to_deletion_s"] / 3600)
        out.update(clean=True, delta_rate=round(delta_rate, 3), rate=round(max(m["panel_cu_per_h_start"], m["panel_cu_per_h_end"], delta_rate), 3),
                   rate_basis="max(panel start, panel end, (b0 - b2) / allocation to deletion hours)")
    alloc = _num(m.get("allocation_to_deletion_s"))
    alloc_h = alloc / 3600 if alloc and alloc > 0 else 1.0
    out["spent"] = round(SPENT_UPPER_BEFORE_PILOT_D + out["rate"] * alloc_h, 2)
    out["spent_basis"] = "fallback 4.57 + R x allocation hours (1 h if duration missing or invalid)"
    b0, b2 = _num(m.get("b0_before_allocation")), _num(m.get("b2_after_settle"))
    if b2 is not None and b0 is not None and b2 <= b0:
        terms = {"192.01 - b2": START_BALANCE - b2, "4.57 + (b0 - b2)": SPENT_UPPER_BEFORE_PILOT_D + (b0 - b2),
                 "4.57 + R x allocation hours": SPENT_UPPER_BEFORE_PILOT_D + out["rate"] * alloc_h}
        name = max(terms, key=terms.get)
        out["spent"] = round(max(terms.values()), 2)
        out["spent_basis"] = f"max of three terms, binding term: {name} (b0 {b0}, b2 {b2})"
    return out


def ge4b_steady_s_per_q(rows: list[dict]) -> float | None:
    """Time only. Rows in completion order (file order). None when fewer than 30 ok rows.

    Timed out (error) rows are kept: they are the slowest requests, dropping them is survivorship bias. An error row counts at
    max(its wall_s, REQUEST_TIMEOUT_S)."""
    ok = [r for r in rows if "error" not in r and _num(r.get("wall_s")) is not None and r["wall_s"] > 0]
    if len(ok) < MIN_OK_ROWS_GE4B:
        return None
    steady = []
    warmup_ok = 0
    for r in rows:
        wall = _num(r.get("wall_s"))
        if "error" in r:
            # Even a timeout among the first two completions must stay in the estimate.
            steady.append(max(wall or 0.0, REQUEST_TIMEOUT_S))
        elif wall is None or wall <= 0:
            return None
        elif warmup_ok < 2:
            warmup_ok += 1
        else:
            steady.append(wall)
    return round(sum(steady) / 2 / len(steady), 2)


def select(rate: float, spent: float, ge4b_measured: float | None = None) -> dict:
    spq = s_per_q("selection", ge4b_measured)
    tried = []
    for rname, roster in ROSTERS.items():
        for n in N_OPTIONS:
            h = hours(roster, n, spq)
            total = round(spent + h["total_h"] * rate, 2)
            tried.append({"roster": rname, "n": n, "hours": h["total_h"], "total_cu": total, "fits_17": total <= CUT_CU})
            if total <= CUT_CU:
                a0 = a0_hours(spq, True) * rate
                sp = speed_block_hours(roster, spq, True) * rate
                return {"outcome": "SELECTED", "roster": rname, "models": list(roster), "n": n, "hours": h, "projected_total_cu": total,
                        "headroom_to_stop_18": round(STOP_CU - total, 2),
                        "a0_cu_pessimistic": round(a0, 2), "speed_block_cu_pessimistic": round(sp, 2),
                        "a0_fits_under_18": total + a0 <= STOP_CU,
                        "speed_block_fits_under_18_after_a0": total + a0 + sp <= STOP_CU,
                        "s_per_q_used": spq, "tried": tried}
    return {"outcome": "STOP_REPORT_PILOT_ONLY",
            "action": "Report the pilot only (timing, VRAM, gates) and ask Hari. No new n value, D3 is not dropped, no GPU run.",
            "s_per_q_used": spq, "tried": tried}


def decide(measurement: dict | None, ge4b_rows: list[dict] | None) -> dict:
    rs = determine_rate_and_spend(measurement)
    g = ge4b_steady_s_per_q(ge4b_rows) if ge4b_rows else None
    dec = select(rs["rate"], rs["spent"], g)
    dec["rate_and_spend"] = rs
    dec["ge4b_steady_s_per_q_measured"] = g
    return dec


MEASURE_FIELDS = {
    "b0_before_allocation": "CU balance read in the Colab UI before allocating the runtime",
    "other_sessions_at_allocation": "number of other active Colab sessions (Manage sessions) at allocation, must be 0",
    "panel_cu_per_h_start": "consumption rate shown in the Resources panel right after allocation",
    "panel_cu_per_h_end": "consumption rate shown in the Resources panel just before deletion",
    "other_sessions_at_deletion": "other active sessions at deletion, must be 0",
    "allocation_to_deletion_s": "seconds from allocation to deletion (UI or launch record timestamps)",
    "b1_at_deletion": "balance read immediately after deletion",
    "b2_after_settle": "balance read again 10 minutes after deletion (settle delay)",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="mechanical main run selection (time and CU only)")
    ap.add_argument("--measurements", default=None, help="JSON with the MEASURE_FIELDS keys; absent means the plan rate fallback")
    ap.add_argument("--ge4b-gen", default=None, help="gen_ge4b.jsonl from pilot d (only wall_s and error are read)")
    ap.add_argument("--out", default=str(ROOT / "03-plan" / "main-run-selection.json"))
    a = ap.parse_args(argv)
    m = json.loads(Path(a.measurements).read_text()) if a.measurements else None
    rows = None
    if a.ge4b_gen:
        rows = [{"wall_s": r.get("wall_s"), **({"error": 1} if "error" in r else {})}
                for r in map(json.loads, Path(a.ge4b_gen).read_text().splitlines()) if r]
    dec = decide(m, rows)
    Path(a.out).write_text(json.dumps(dec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in dec.items() if k not in ("tried", "s_per_q_used")}, indent=1))
    return 0 if dec["outcome"] == "SELECTED" else 4


if __name__ == "__main__":
    sys.exit(main())

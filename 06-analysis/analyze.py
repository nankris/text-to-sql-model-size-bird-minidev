"""Stage 6: read 05-runs/, write claims.json, tables/ and figures/. No hand-typed numbers.

uv run python 06-analysis/analyze.py
Each claim: {"id", "value", "ci": [lo, hi] | null, "n", "unit", "runs": [...], "desc"}
verify_numbers.py checks every number in 08-writeup/draft.md against this file.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from stats import bootstrap_ci

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_runs(kind: str = "full"):
    runs = []
    for rj in sorted((ROOT / "05-runs").glob("*/run.json")):
        r = json.loads(rj.read_text())
        if r.get("kind") == kind and r.get("status") == "ok":
            r["_dir"] = rj.parent
            runs.append(r)
    return runs


def main() -> None:
    kind = "full"
    runs = load_runs(kind)
    if not runs:
        kind = "pilot"
        runs = load_runs(kind)  # allowed for smoke tests only; claims are marked pilot
    claims = []
    per_seed = []
    for r in runs:
        rows = [json.loads(l) for l in (r["_dir"] / "items.jsonl").read_text().splitlines() if l.strip()]
        per_seed.append(np.mean([x["score"] for x in rows]))
    if per_seed:
        m, lo, hi = bootstrap_ci(per_seed, seed=0, B=5000)
        claims.append({"id": "mean_score", "value": round(m, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(per_seed),
                       "unit": "score", "runs": [r["run_id"] for r in runs], "desc": f"mean item score over seeds ({kind})"})
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    with (HERE / "tables" / "summary.md").open("w") as f:
        f.write("| claim | value | 95% CI | n |\n|---|---|---|---|\n")
        for c in claims:
            f.write(f"| {c['id']} | {c['value']} | {c['ci']} | {c['n']} |\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if claims:
            c = claims[0]
            plt.figure(figsize=(4, 3))
            plt.errorbar([0], [c["value"]], yerr=[[c["value"] - c["ci"][0]], [c["ci"][1] - c["value"]]], fmt="o", capsize=4)
            plt.xticks([0], [c["id"]]); plt.ylabel(c["unit"]); plt.tight_layout()
            plt.savefig(HERE / "figures" / "summary.png", dpi=150)
    except ImportError:
        pass
    out = {"generated_by": "06-analysis/analyze.py", "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
           "data_kind": kind, "claims": claims}
    (HERE / "claims.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {len(claims)} claims from {len(runs)} {kind} runs")


if __name__ == "__main__":
    main()

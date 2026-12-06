"""Reproduce historical truncation diagnostics using saved artifacts on CPU."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = "05-runs/colab-pilot-c/out/pilot_out"
D = "05-runs/colab-pilot-d/20261126-114426-pilot-s1-d"


def diagnose(root=ROOT):
    sources = [(m, f"{C}/gen_{m}.jsonl") for m in ("q7b", "q14b", "g12b")]
    sources += [(m, f"{D}/gen_{m}.jsonl") for m in ("ge4b", "g12b")]
    merged, hashes, attempts = {}, {}, {}
    for model, rel in sources:
        b = (root / rel).read_bytes()
        hashes[rel] = hashlib.sha256(b).hexdigest()
        rows = [json.loads(line) for line in b.splitlines() if line.strip()]
        attempts[rel] = dict(rows=len(rows), errors=sum("error" in x for x in rows),
                             truncated=sum(x.get("finish") == "length" for x in rows))
        for row in rows:
            if "error" in row:
                continue
            key = (model, int(row["question_id"]))
            if key in merged and merged[key] != row:
                raise ValueError("Conflicting completed historical rows")
            merged[key] = row
    prompts = {int(x["question_id"]): x for x in map(json.loads,
               (root / "data/baseline_inference__mini_dev_sqlite.jsonl").read_text().splitlines())}
    models, per_prompt = {}, []
    for model in sorted({m for m, _ in merged}):
        rows = [v for (m, _), v in merged.items() if m == model]
        n, k = len(rows), sum(x["finish"] == "length" for x in rows)
        models[model] = dict(n=n, truncated=k, truncation_percent=100*k/n,
            extraction_counts=dict(Counter(x["extract"] for x in rows)),
            completion_tokens_max=max(x["usage"]["completion_tokens"] for x in rows))
    for q in sorted({q for _, q in merged}):
        p = prompts[q]
        per_prompt.append(dict(question_id=q, db_id=p["db_id"],
            prompt_sha256=hashlib.sha256(p["prompt"].encode()).hexdigest(),
            models={m: {k: row.get(k) for k in ("finish", "extract", "usage", "wall_s")}
                    for (m, qid), row in sorted(merged.items()) if qid == q}))
    measurements = json.loads((root / "03-plan/pilot-d-cu-measurements.json").read_text())
    selection = json.loads((root / "03-plan/main-run-selection.json").read_text())
    return dict(status="historical diagnostics only", models=models, per_prompt=per_prompt,
        source_sha256=hashes, attempts=attempts,
        accounting=dict(historical_selection=selection["outcome"],
            charged_cu=selection["rate_and_spend"]["spent"],
            pilot_d_account_delta_cu=round(measurements["b0_before_allocation"]-measurements["b2_after_settle"], 2),
            exact_experiment_spend_cu=None,
            limitations="Shared account, missing final panel rate and precise billing interval"))


if __name__ == "__main__":
    out = ROOT / "06-analysis/redesign-20261128-diagnostics.json"
    out.write_text(json.dumps(diagnose(), indent=2) + "\n")
    print(out)

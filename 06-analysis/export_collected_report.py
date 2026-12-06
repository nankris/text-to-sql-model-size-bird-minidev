"""Descriptive report export; run after score_collected_main.py. No inference."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stats import bootstrap_ci, paired_bootstrap_diff

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads((ROOT / p).read_text())


def rows(p):
    return [json.loads(s) for s in (ROOT / p).read_text().splitlines() if s.strip()]


def main():
    pointer = read("06-analysis/main-d1-scored.json")
    main_dir = pointer["run_dir"]
    ms = read(main_dir + "/summary.json")["models"]["ge4b"]
    scored = rows(main_dir + "/scored.jsonl")
    pilot_dir = "05-runs/20261201-005716-pilot_scoring-s0-pilot-colab-d-rerun-20261201"
    ps = read(pilot_dir + "/summary.json")["models"]
    pilot_rows = rows(pilot_dir + "/scored.jsonl")
    assert len(scored) == 100 and sum(r["correct"] for r in scored) == ms["n_correct"]
    main_boot = bootstrap_ci([r["correct"] for r in scored], B=10000, seed=0)
    a = {r["question_id"]: r["correct"] for r in pilot_rows if r["model"] == "q7b"}
    b = {r["question_id"]: r["correct"] for r in pilot_rows if r["model"] == "q14b"}
    assert set(a) == set(b) and len(a) == 40
    ids = sorted(a)
    diff = paired_bootstrap_diff([a[i] for i in ids], [b[i] for i in ids], B=10000, seed=0)
    claims = []

    def claim(cid, value, source, locator, ci=None, unit="count"):
        out = {"id": cid, "value": value, "unit": unit, "runs": [source], "locator": locator}
        if ci is not None:
            out["ci"] = list(ci)
        claims.append(out)

    for mid, s, source in [("ge4b_d1", ms, main_dir)] + [(mid + "_pilot", ps[mid], pilot_dir) for mid in ("q7b", "q14b", "g12b")]:
        for key in ("n_scored", "n_correct"):
            claim(mid + "_" + key, s[key], source, "summary.json models " + mid.split("_")[0] + " " + key)
        claim(mid + "_ex_pct", 100 * s["ex"], source, "summary.json ex and ex_ci95 multiplied by 100", [100 * x for x in s["ex_ci95"]], "percent")
    claim("main_sql_executed", ms["exec_status_counts"]["ok"], main_dir, "summary.json exec_status_counts.ok")
    claim("main_executable_incorrect", ms["exec_status_counts"]["ok"] - ms["n_correct"], main_dir, "exec_status_counts.ok minus n_correct")
    claim("main_gold_errors", ms["exec_status_counts"].get("gold_error", 0), main_dir, "summary.json exec_status_counts.gold_error default zero")
    claim("main_extraction_disagreements", ms["extract_disagrees_with_runner"], main_dir, "summary.json extract_disagrees_with_runner")
    claim("main_bootstrap_ex_pct", 100 * main_boot[0], main_dir, "scored.jsonl correct, percentile bootstrap B=10000 seed=0", [100 * x for x in main_boot[1:]], "percent")
    claim("qwen_pilot_gap_pp", 100 * diff[0], pilot_dir, "paired q14b minus q7b correct, bootstrap B=10000 seed=0", [100 * x for x in diff[1:]], "percentage points")
    claim("bootstrap_resamples", 10000, "06-analysis/export_collected_report.py", "bootstrap arguments B=10000")
    claim("bootstrap_seed", 0, "06-analysis/export_collected_report.py", "bootstrap arguments seed=0")
    claim("confidence_level", 95, "06-analysis/stats.py", "Wilson alpha=.05 and bootstrap alpha=.05", unit="percent")
    generation = read("data/out/main_000/run.json")
    for key, value, loc in [
        ("main_max_new_tokens", generation["metrics"]["max_new_tokens"], "metrics.max_new_tokens"),
        ("main_source_seed", generation["metrics"]["job"]["seed"], "metrics.job.seed"),
        ("main_generation_runs", 1, "single collected generation run"),
    ]:
        claim(key, value, "data/out/main_000", "run.json " + loc)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "descriptive only, primary ladder incomplete",
        "independent_verification": "PENDING",
        "bootstrap_B": 10000, "bootstrap_seed": 0,
        "claims": claims,
        "source_files_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
            main_dir + "/summary.json", main_dir + "/scored.jsonl", main_dir + "/run.json",
            pilot_dir + "/summary.json", pilot_dir + "/scored.jsonl", "data/out/main_000/run.json",
        )},
    }
    (ROOT / "06-analysis/claims.json").write_text(json.dumps(report, indent=2) + "\n")
    images = ROOT / "08-writeup/images"
    images.mkdir(parents=True, exist_ok=True)

    def table(path, title, subtitle, data, note):
        fig, ax = plt.subplots(figsize=(12.8, 3.9), dpi=150)
        fig.patch.set_facecolor("#f8fafc")
        ax.set_facecolor("#f8fafc")
        ax.axis("off")
        fig.text(.035, .89, title, fontsize=20, weight="bold", color="#0f172a")
        fig.text(.035, .80, subtitle, fontsize=11, color="#334155")
        t = ax.table(cellText=data, colLabels=["Model", "Correct / n", "EX", "Wilson 95% interval"],
                     cellLoc="left", colLoc="left", colWidths=[.40, .17, .13, .30], bbox=[0, .12, 1, .57])
        t.auto_set_font_size(False)
        t.set_fontsize(12)
        for (row, col), cell in t.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            cell.set_linewidth(.6)
            cell.PAD = .07
            cell.set_facecolor("#e2e8f0" if row == 0 else "#ffffff")
            if row == 0:
                cell.get_text().set_weight("bold")
        fig.text(.035, .075, note, fontsize=10, color="#475569")
        fig.subplots_adjust(left=.035, right=.965, top=.79, bottom=.12)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def tabrow(name, s):
        return [name, f'{s["n_correct"]} / {s["n_scored"]}', f'{100*s["ex"]:.1f}%',
                f'{100*s["ex_ci95"][0]:.1f}% to {100*s["ex_ci95"][1]:.1f}%']

    table(images / "descriptive_d1_table.png", "Collected D1 slice", "Standalone descriptive sample, BIRD Mini Dev",
          [tabrow("Gemma 4 E4B", ms)], "Single run, Q4_K_M, Kaggle T4. No paired model comparison.")
    table(images / "small_pilot_table.png", "Earlier small pilot", "Same 40 questions, reported separately from the D1 slice",
          [tabrow(name, ps[mid]) for name, mid in [("Qwen2.5 Coder 7B", "q7b"), ("Qwen2.5 Coder 14B", "q14b"), ("Gemma 4 12B", "g12b")]],
          "Colab T4, Q4_K_M. Intervals describe item uncertainty, not generation repeatability.")
    lo, hi = [100 * x for x in ms["ex_ci95"]]
    dlo, dhi = [100 * x for x in diff[1:]]
    draft = f'''# A SQL pilot that could not answer the size question

Gemma 4 E4B answered {ms["n_correct"]} of {ms["n_scored"]} BIRD Mini Dev questions correctly in the collected run. Execution accuracy was {100*ms["ex"]:.1f}%, with a Wilson 95% interval of {lo:.1f}% to {hi:.1f}%.

I had planned a model size comparison. The remaining comparative runs are held pending budget reconciliation and have not been collected. This is a small pilot report with a separate descriptive sample, and it does not establish which model size to choose.

## The collected sample

![Gemma 4 E4B execution accuracy on the separate D1 sample](images/descriptive_d1_table.png)

The run used Q4_K_M weights, the pinned llama.cpp CUDA release, greedy decoding and a maximum of {generation["metrics"]["max_new_tokens"]:,} new tokens. It ran on a Kaggle T4 with a check that the model process had allocated GPU memory before requests started. The collected sample contains {ms["n_scored"]} unique questions, with generation seed {generation["metrics"]["job"]["seed"]}. I scored the saved replies on the Mac CPU against the local SQLite databases.

The metric is strict execution accuracy: execute the predicted query and the reference query on the same database, then compare their sets of result rows. A query that runs can still answer the wrong question. Here, {ms["exec_status_counts"]["ok"]} queries executed and {ms["exec_status_counts"]["ok"]-ms["n_correct"]} of those returned the wrong result. Every reference query executed successfully.

The scoring script recomputed SQL extraction from the saved replies. Its extraction agreed with the generation record on every item. That checks a data handling step; it does not validate the benchmark labels or prove that matching one database means the query is correct on every possible database.

## What the earlier pilot contained

![Execution accuracy on the earlier small pilot, kept separate from the D1 sample](images/small_pilot_table.png)

Those models saw the same 40 pilot questions. The Qwen comparison has a paired accuracy difference of {100*diff[0]:.1f} percentage points for the larger model, with a 95% paired bootstrap interval of {dlo:.1f} to {dhi:.1f} points. I used {report["bootstrap_B"]:,} item resamples and bootstrap seed {report["bootstrap_seed"]}. The interval includes both signs, so this pilot cannot settle the size question.

The Gemma 12B pilot includes saved answers from separate sessions. The E4B sample above uses a different question selection and generation allowance, so I have not calculated a difference between it and the pilot models. These tables must stay separate.

## Why the comparison is incomplete

The reviewed launch rule reserves free GPU time for the remaining workload and a shared headroom allowance. After collecting the E4B sample, the allocation estimate and the platform quota change did not agree. The remaining runs are on hold until that accounting is reconciled. I have not treated a partial collection as a completed comparison or changed the paired analysis after seeing the score.

An earlier Kaggle pilot had also produced no usable model answers. Its telemetry was consistent with CPU fallback, although the cause was not proved. I added and reviewed the GPU execution check before counting the later collected run.

## What this leaves open

The uncertainty intervals resample questions or use a binomial model. They do not measure variation across repeated generation seeds. Quantized weights and this prompt recipe are the scope of the report. There is no unquantized baseline here.

The benchmark source is [BIRD Mini Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev), pinned in the reproduction files. Related evaluations include [OmniSQL](https://arxiv.org/abs/2503.02240) and the prompt study [DAIL SQL](https://arxiv.org/abs/2308.15363). Their reported scores are not matched baselines for this setup; I have not copied leaderboard numbers into the comparison.

I would not choose a production SQL model from these samples. The recorded questions and scorer are enough to reproduce the descriptive counts. A model size claim still needs the matched comparison that this run never completed.
'''
    archive = ROOT / "08-writeup/archive"
    archive.mkdir(exist_ok=True)
    for name in ("draft.md", "substack-draft.md"):
        target = ROOT / "08-writeup" / name
        old = archive / (name.replace(".md", "-before-collected-d1.md"))
        if target.exists() and not old.exists():
            shutil.copyfile(target, old)
        target.write_text(draft)
    analysis = f'''# Descriptive collected D1 analysis

Source: {main_dir}. Single collected ge4b D1 slice, not a complete ladder.

EX {ms["n_correct"]}/{ms["n_scored"]} = {ms["ex"]:.6f}, Wilson 95% [{ms["ex_ci95"][0]:.8f}, {ms["ex_ci95"][1]:.8f}].
Percentile bootstrap B=10000 seed=0: {main_boot}.
SQL executed {ms["exec_status_counts"]["ok"]}; gold errors zero; extraction disagreement zero.
The earlier Qwen pilot paired difference q14b minus q7b is {diff}, B=10000 seed=0.

No E4B cross sample effect, size ranking, primary saturation or floor decision is made. Remaining main comparative runs are held pending budget reconciliation; this is not a permanent ladder STOP decision. Source hashes and locators are in claims.json. The earlier pilot and collected main slice are never pooled. Wilson intervals and item bootstrap do not capture generation repeat variability. A separate independent verification is pending. Cost attribution is omitted because the allocation estimate and official quota delta require reconciliation.

Reproduce with score_collected_main.py then export_collected_report.py, from ~/ml through uv run python. All raw input outputs and database hashes are recorded in main-d1-scoring-config.json. Frozen score.py, extract.py and pilot_score.py are unchanged. Drafts remain local and unpublished. The existing full pipeline verification file is not updated to PASS by this export.
'''
    (ROOT / "06-analysis/descriptive-main-analysis.md").write_text(analysis)
    notes = f'''# Draft handoff, internal

Current complete draft: substack-draft.md and draft.md. Images: images/descriptive_d1_table.png and images/small_pilot_table.png. Older drafts archived locally. Do not use old truncation images.

Actual CPU scoring run: {main_dir}. claims.json contains generated numeric claims and source hashes. Read descriptive-main-analysis.md for scope. Main ladder incomplete; no cross sample ranking or E4B truncation finding. No cost claim.

'''
    (ROOT / "08-writeup/substack-draft-notes.md").write_text(notes)
    print(json.dumps({"main_ex": ms["ex"], "main_ci": ms["ex_ci95"], "qwen_pilot_diff": diff, "claims": len(claims)}, indent=2))


if __name__ == "__main__":
    main()

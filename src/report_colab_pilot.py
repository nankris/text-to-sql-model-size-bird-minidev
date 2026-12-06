"""CPU only metadata recovery, not an expkit run or stage 6 analysis.

cd ~/ml && uv run python experiments/2026-11-22-text-to-sql-size-ladder/src/report_colab_pilot.py
No browser, network, subprocess, model inference, torch or MLX calls.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "05-runs/colab-pilot-a"


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    launch = json.loads((RUN / "launch.json").read_text())
    obs = json.loads((RUN / "observations.json").read_text())
    text = (RUN / "diagnostics-at-stop.txt").read_text()
    diagnostic, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    after = obs["resources_after"]
    if sha(ROOT / after["source"]) != after["sha256"]:
        raise ValueError("Screenshot changed since visual transcription")
    if diagnostic["build"]["ok"] or "models" in diagnostic:
        raise ValueError("Diagnostics differ from failed compilation evidence")
    start = datetime.fromisoformat(launch["start_ist"].replace(" ", "T") + ":00+05:30")
    end = datetime.fromisoformat(obs["deletion"]["time"])
    elapsed = Decimal(str((end - start).total_seconds())) / 60
    limit = Decimal(obs["limits"]["pilot_hours"]) * 60
    delta = Decimal(str(launch["cu_before"])) - Decimal(after["available_cu"])
    progress = [int(p) for p in re.findall(r"\[\s*(\d+)%\]", text)]
    gpu = re.findall(r"Tesla T4, (\d+) MiB, (\d+) %", text)
    if not progress or len(gpu) != 1:
        raise ValueError("Expected saved compiler and GPU snapshots")
    memory, utilization = map(int, gpu[0])
    # Explicit observation from Hari, not a deduction from missing local files.
    predictions = obs["generation"]["predictions"]
    if predictions != 0:
        raise ValueError("This recovery is only for the zero prediction pilot")
    metrics = {
        "report_kind": "operational_budget_only_not_stage6",
        "launch_to_deletion_minutes": float(elapsed),
        "time_precision": "minute endpoints, not process or billing telemetry",
        "original_pilot_limit_minutes": float(limit),
        "overrun_minutes": float(max(Decimal(0), elapsed - limit)),
        "displayed_account_cu_before": str(launch["cu_before"]),
        "displayed_account_cu_after": after["available_cu"],
        "displayed_account_cu_delta": str(delta),
        "cu_attribution": "displayed account delta, not independently attributed invoice",
        "displayed_usage_cu_per_hour_approximately": after["usage_cu_per_hour_displayed_approximately"],
        "displayed_active_sessions": after["active_sessions"],
        "latest_saved_compile_progress_percent": progress[-1],
        "snapshot_gpu_memory_mib": memory,
        "snapshot_gpu_utilization_percent": utilization,
        "predictions": predictions,
        "sql_accuracy": None,
        "prefill_tokens_per_second": None,
        "decode_tokens_per_second": None,
        "full_run_n": None,
        "uncertainty": "No scientific estimates, effect sizes or CIs: zero predictions, sparse operational snapshots only",
    }
    sources = ["05-runs/colab-pilot-a/" + p for p in (
        "launch.json", "observations.json", "diagnostics-at-stop.txt")]
    sources.append(after["source"])
    record = {
        "run_id": "colab-pilot-a", "kind": "pilot",
        "status": "blocked_runtime_deleted",
        "record_type": "legacy_metadata_recovery",
        "generated_by": "src/report_colab_pilot.py",
        "expkit_managed": False, "not_an_expkit_run": True,
        "recovered_on": obs["recorded_date"],
        "provenance": "Retrospective recovery from saved evidence and Hari's report, not run instrumentation",
        "start": launch["start_ist"] + " IST, launch record, minute precision",
        "end": obs["deletion"]["time"],
        "wall_s": None, "seed": None,
        "seed_note": "Source used default_rng(1) for pilot selection; global seeding and expkit invocation not evidenced",
        "config_path": None, "config_sha256": None,
        "config_note": "Legacy inline config, not configs/pilot.yaml (that config is CPU/Mac, not CUDA/Colab)",
        "git": {"runtime_commit": None, "local_pre_repair_commit": obs["pre_repair_git_commit"]},
        "submitted_script": launch["script"],
        "pre_repair_driver_sha256": obs["legacy_driver_sha256_before_archival_guard"],
        "submission_note": "Launch and later local driver hashes differ; relaunch sequence not independently recovered",
        "env": {
            "scope": "partial observed remote environment, NOT a full freeze",
            "gpu": diagnostic["gpu"], "cpu_count": diagnostic["nproc"],
            "observed_package_pins": diagnostic["pip_hf"],
            "llama_commit": diagnostic["llama_commit"],
            "python": None, "cuda_toolkit": None, "cmake": None, "host_compiler": None,
        },
        "diagnostic_earlier_attempt": diagnostic,
        "diagnostic_warning": "JSON started/build.sec belong to an earlier attempt; later compiler tail is separate. 63.3 s is not total build or runtime time.",
        "data": {
            "revision": "5b256b5a9c17478f06ed6912612e9a14d17065c8",
            "prompt_sha256": diagnostic["prompt_sha256"],
            "prompt_sha_ok_reported": diagnostic["prompt_sha_ok"],
        },
        "approval": {"historical_reference": launch["approval"], "current_scope": "CPU only report/repair; no new runtime"},
        "metrics": metrics,
        "sources_sha256": {p: sha(ROOT / p) for p in sources},
        "limitations": [
            "No complete remote output archive, full remote environment freeze or continuous telemetry recovered",
            "GPU zero readings are a snapshot, not continuous utilization or proof of no billing",
            "No successful pilot; no stage 5 or stage 6 pass; full run n undecided",
        ],
    }
    write_json(RUN / "metrics.json", metrics)
    write_json(RUN / "run.json", record)
    (ROOT / "env/colab-pilot-observed-requirements.txt").write_text(
        "# Partial observed remote pins, NOT a complete environment.\n" + "\n".join(diagnostic["pip_hf"]) + "\n")
    packages = {p: importlib.metadata.version(p) for p in ("matplotlib", "numpy")}
    (ROOT / "env/report-requirements.txt").write_text(
        "# Local CPU report only, not Colab environment.\n" + "\n".join(f"{p}=={v}" for p, v in packages.items()) + "\n")
    write_json(ROOT / "env/report-environment.json", {
        "scope": "CPU report only", "python": sys.version,
        "executable": sys.executable, "packages": packages})

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "logs/.matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "logs/.matplotlib/xdg"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    balances = [float(launch["cu_before"]), float(after["available_cu"])]
    axes[0].scatter([0, 1], balances, s=100, color="#315c89")
    axes[0].set_xticks([0, 1], ["Before launch\nlegacy balance record", "After deletion\nsaved Resources image"])
    axes[0].set_xlim(-0.5, 1.5)
    axes[0].set_ylim(min(balances) - 0.5, max(balances) + 0.5)
    axes[0].set_ylabel("Displayed account CU, truncated axis")
    axes[0].set_title(f"Displayed account delta: {delta} CU")
    for x, value in enumerate(balances):
        axes[0].annotate(f"{value:.2f}", (x, value), xytext=(0, 10), textcoords="offset points", ha="center")
    axes[1].barh([0], [float(elapsed)], color="#9b6129", height=0.35)
    axes[1].set_yticks([0], ["Launch to deletion"])
    axes[1].set_xlim(0, float(elapsed) * 1.2)
    axes[1].set_xlabel("Minutes, reported endpoints at minute precision")
    axes[1].set_title("Observed operational interval")
    axes[1].text(float(elapsed) + 1, 0, f"{elapsed:g}", va="center")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Failed Colab pilot: operational evidence only", fontsize=14)
    fig.text(0.5, 0.08,
             f"Saved compiler tail: {progress[-1]}% | T4 snapshot: {memory} MiB, {utilization}% utilization | Predictions: {predictions}\n"
             f"After deletion: approximately {after['usage_cu_per_hour_displayed_approximately']} CU/h, {after['active_sessions']} active sessions.\n"
             "Account delta is not an attributed invoice. No burn curve, throughput or SQL accuracy inferred.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.22, 1, 0.94))
    fig.savefig(RUN / "operational-budget.png", dpi=160)
    plt.close(fig)

    (RUN / "summary.md").write_text(f"""# Legacy Colab pilot recovery, 2026-11-23

Status: pilot_blocked_runtime_deleted, stage 5. No stage 5 or stage 6 pass. Operational failure report only, not experimental analysis. run.json is explicitly retrospective metadata recovery, not an expkit run. No runtime or browser was opened by this report.

## Metrics and provenance

| Metric | Value | Source and limitation |
|---|---|---|
| Launch | {launch['start_ist']} IST | launch.json, minute precision, not independently remeasured |
| Runtime deleted | {end.strftime('%Y-%m-%d %H:%M')} IST | Hari's recovery request, minute precision |
| Launch to deletion | {elapsed:g} minutes | Endpoint difference, not exact process or billing time |
| Original pilot limit | {limit:g} minutes | Original 0.8 h stop rule, unchanged |
| Overrun | {metrics['overrun_minutes']:g} minutes | Model-only clock extension was invalid |
| Displayed CU before | {launch['cu_before']} | launch.json, exact reading time not recovered |
| Displayed CU after | {after['available_cu']} | Saved Resources screenshot, visually verified |
| Displayed account delta | {delta} CU | Balance difference, not independently attributed invoice |
| After deletion usage | approximately {after['usage_cu_per_hour_displayed_approximately']} CU/h | Saved display, no live query |
| After deletion sessions | {after['active_sessions']} | Saved display says not connected, no idle runtime at capture |
| Latest saved build progress | {progress[-1]} percent | Compiler tail, not total compile time or completion |
| GPU memory and utilization | {memory} MiB, {utilization} percent | One T4 snapshot, not continuous telemetry |
| Predictions | {predictions} | Hari reports no generation; diagnostics contain no model results |
| SQL accuracy, throughput, inference VRAM | Not measured | Zero predictions is not zero percent accuracy |
| Full run n | Undecided | Valid pilot required before original cut rule can be applied |

No CIs or effect sizes apply to these sparse operational records. No SQL performance, ranking, template validation or statistical conclusion is supported. No pilot predictions are pooled into results.

## Versions and attempt boundaries

Observed llama.cpp commit: {diagnostic['llama_commit']}. Observed package pins: {', '.join(diagnostic['pip_hf'])}. Hardware: {diagnostic['gpu']}; CPU count: {diagnostic['nproc']}. These are partial observed versions, not a full lock or a successful server build. Remote Python, CUDA toolkit, CMake and host compiler were not recovered.

Diagnostics wrapper timestamp: {text.splitlines()[0]}. Its JSON started value is {diagnostic['started']}, a later script attempt than the 09:37 IST launch. Its failed build sec field is {diagnostic['build']['sec']}, not the entire pilot or completed compile time. Later compiler tail and wait lines are separate snapshots. Exact per-attempt time and billing allocation cannot be reconstructed.

Original submitted script hash and later local driver hash differ; run.json preserves both without inventing a deployed sequence. The driver bypassed expkit and is now archived against execution. Future execution must use src/expkit.py with actual config, environment, seeds, approval and a total deadline including setup.

## Artifacts and reproduction

Raw evidence: diagnostics-at-stop.txt and launch.json. Manual transcription: observations.json. Unchanged screenshot: ../../logs/2026-11-23-colab-resources-runtime-deleted.png. Source SHA256 values are in run.json. Screenshot cell footer says 10:38 AM; deletion time comes from Hari, not image pixels.

metrics.json, run.json and operational-budget.png are generated by src/report_colab_pilot.py. Chart shows only endpoint balances and launch to deletion duration, not an interpolated burn curve or attributed invoice. Local report pins are in env/report-requirements.txt; partial remote pins are separately labeled in env/colab-pilot-observed-requirements.txt.

    cd ~/ml && uv run python experiments/2026-11-22-text-to-sql-size-ladder/src/report_colab_pilot.py

Recovery prerequisites: recovery.md. Corrected history and new blocker: issues-found/. Original preregistration criteria are unchanged, with a dated deviation for overrun, invalid clock extension and expkit bypass. No runtime, WhatsApp, TickTick, email, publishing or remote push is part of this repair. Experiment and batch are not DONE.
""")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

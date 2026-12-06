"""Generation runner for the proposed redesign, only reviewed packs may execute."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import re
import signal
import subprocess
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

from extract import extract_sql
from kaggle_contract import digest, length_report, pilot_gate, require_admission, require_reviews


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_pack(root):
    header = json.loads((root / "pack.json").read_text())
    if header["proposal_only"]:
        raise ValueError("Proposal pack cannot execute, fresh independent reviews required")
    for rel, expected in header["inputs"].items():
        if file_sha(root / rel) != expected:
            raise ValueError("Packed review input hash differs")
    evidence = require_reviews(root, header["inputs"], committed=False)
    if evidence != header["reviews"] or digest(header["inputs"]) != header["reviewed_inputs_sha256"]:
        raise ValueError("Pack review evidence differs")
    return header


class ContextReserveExceeded(ValueError):
    """Counted as prompt overflow in analysis, the preregistration requires zero."""


GPU_QUERY = "uuid,driver_version,clocks.max.sm,memory.total"


def gpu_identity(run_cmd=subprocess.run):
    """Per host identity, so speed and VRAM numbers can be labelled cross session."""
    out = run_cmd(["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader"],
                  capture_output=True, text=True, check=True, timeout=20).stdout
    keys = GPU_QUERY.split(",")
    return [dict(zip(keys, (v.strip() for v in line.split(",")))) for line in out.splitlines() if line.strip()]


class GpuCheckFailed(RuntimeError):
    """The server is not executing on the allocated GPU. Raised before any model request."""


SMI_MEMORY = ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"]
SMI_APPS = ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"]
OFFLOAD = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.I)
CUDA_LINE = re.compile(r"ggml_cuda_init: found \d+ CUDA devices|load_backend: loaded CUDA backend|\bCUDA0\b")
GPU_CHECK_POLL_S = 5.0


def _csv(text):
    return [[v.strip() for v in line.split(",")] for line in text.splitlines() if line.strip()]


def _smi(cmd, run_cmd):
    result = run_cmd(cmd, capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError(f"nvidia-smi exited {result.returncode}")
    return result.stdout


def evaluate_gpu(server_pid, log_text, run_cmd, device_index="0"):
    """One observation, returns (evidence, failures). Any tool error is a failure, never a pass."""
    evidence, failures = dict(server_pid=server_pid, device_index=device_index), []
    try:
        rows = _csv(_smi(SMI_MEMORY, run_cmd))
        row = next((r for r in rows if r[0] == device_index), None)
        evidence["memory_rows"] = rows
        if row is None or not row[2].isdigit() or int(row[2]) <= 0:
            failures.append("zero or missing memory.used on the allocated device")
        device_uuid = row[1] if row else None
        apps = _csv(_smi(SMI_APPS, run_cmd))
        evidence["compute_apps"] = apps
        mine = [a for a in apps if a[0] == str(server_pid) and a[1] == device_uuid and a[2].isdigit() and int(a[2]) > 0]
        if not mine:
            failures.append("server pid not listed with memory on the allocated device")
    except Exception as exc:  # A missing or failing tool must fail the check.
        evidence["tool_error"] = type(exc).__name__
        failures.append("nvidia-smi could not be read")
    offloads = [(int(a), int(b)) for a, b in OFFLOAD.findall(log_text)]
    evidence["offloaded_layers"] = offloads
    evidence["cuda_backend_lines"] = CUDA_LINE.findall(log_text)[:5]
    if any(a != b or a == 0 for a, b in offloads):
        failures.append("server log shows layers not fully offloaded")
    return evidence, failures


def gpu_execution_check(run_dir, server_process, server_log, run_cmd=subprocess.run, *, poll_s=GPU_CHECK_POLL_S,
                        sleep=time.sleep, clock=time.monotonic):
    """Runs after the server is ready and before any model request. Always writes gpu_check.json.

    Retries only until poll_s so a late driver report is not a false alarm. Raises GpuCheckFailed.
    """
    begin = clock()
    while True:
        log_text = Path(server_log).read_text(errors="replace") if Path(server_log).exists() else ""
        evidence, failures = evaluate_gpu(server_process.pid, log_text, run_cmd)
        if not failures or clock()-begin >= poll_s or server_process.poll() is not None:
            break
        sleep(1)
    result = dict(passed=not failures, failures=failures, elapsed_s=clock()-begin, **evidence)
    (Path(run_dir) / "gpu_check.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if failures:
        raise GpuCheckFailed("GPU execution check failed, no model request was made")
    return result


def model_limits(cfg, model):
    """Output limit and slot size for one model. Default is the registered 2048 and 8192, per model values are Deviation 12."""
    return (model.get("max_new_tokens", cfg["engine"]["max_new_tokens"]), model.get("slot_ctx", 8192))


def body_for(item, cfg, seed):
    return dict(messages=[dict(role="user", content=item["prompt"])],
        temperature=0.0, top_k=1, max_tokens=cfg["engine"]["max_new_tokens"],
        cache_prompt=False, seed=seed)


def generate(items, cfg, post, output, deadline):
    """Transport is injected so CPU tests never require a GPU or socket."""
    lock = threading.Lock()
    rows = []
    def one(item):
        if time.monotonic() + cfg["request_timeout_s"] >= deadline:
            return
        start = time.monotonic()
        base = dict(question_id=item["question_id"], db_id=item["db_id"])
        try:
            response = post("/v1/chat/completions", body_for(item, cfg, cfg["seed"]))
            choice = response["choices"][0]
            reply = choice["message"].get("content") or ""
            finish = choice["finish_reason"]
            sql, extraction = extract_sql(reply, finish)
            usage = response["usage"]
            if usage["prompt_tokens"] + cfg["engine"]["max_new_tokens"] > cfg.get("slot_ctx", 8192):
                raise ContextReserveExceeded("Context reserve exceeded")
            # score_eligible is descriptive. The frozen extractor and scorer ignore it.
            base.update(reply=reply, finish=finish, sql=sql, extract=extraction,
                score_eligible=finish != "length",
                reasoning=choice["message"].get("reasoning_content") or choice["message"].get("reasoning") or "",
                usage=usage, timings=response.get("timings", {}))
        except Exception as exc:
            # Exception text may contain transport details, retain only the class.
            base.update(error=type(exc).__name__)
        base["wall_s"] = time.monotonic()-start
        with lock:
            with output.open("a") as f:
                f.write(json.dumps(base) + "\n")
                f.flush()
                os.fsync(f.fileno())
            rows.append(base)
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.get("streams", 2)) as pool:
        list(pool.map(one, items))
    return rows


def prepare_engine(cfg, artifacts, work):
    for key, asset in cfg["engine"]["assets"].items():
        archive = artifacts / Path(asset["url"]).name
        if file_sha(archive) != asset["sha256"]:
            raise ValueError("Prebuilt CUDA archive hash differs")
        dest = work / key
        dest.mkdir()
        with tarfile.open(archive) as tar:
            tar.extractall(dest, filter="data")
    servers = list((work / "llama").rglob("llama-server"))
    if len(servers) != 1:
        raise ValueError("Expected one prebuilt server")
    server = servers[0]
    server.chmod(0o755)
    library_dirs = {str(server.parent)} | {str(p.parent) for p in work.rglob("*.so*")}
    # Keep the platform's own entries, Kaggle resolves libcuda.so.1 and libnvidia-ml.so.1 through them.
    inherited = [x for x in os.environ.get("LD_LIBRARY_PATH", "").split(":") if x]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=":".join(sorted(library_dirs) + inherited),
               CUDA_CACHE_PATH=str(work / "cuda_cache"))
    version = subprocess.run([str(server), "--version"], env=env, capture_output=True, text=True, timeout=30, check=True)
    if "12648" not in version.stdout + version.stderr:
        raise ValueError("Unexpected engine version")
    (work / "version.txt").write_text(version.stdout + version.stderr)
    return server, env


def run_job(root, artifacts, job_id, admission):
    started = time.monotonic()
    runner_started_utc = dt.datetime.now(dt.timezone.utc)  # Observed runner start, not an inferred physical allocation start.
    header = validate_pack(root)  # Must happen before any GPU query or engine execution.
    cfg = json.loads((root / "configs/kaggle_redesign.json").read_text())
    jobs = json.loads((root / "jobs.json").read_text())
    job = jobs[job_id]
    if job["kind"] != "pilot" and not header.get("main"):
        raise ValueError("Main jobs require the separate frozen selection pack")
    receipt = json.loads(admission.read_text())
    remaining = require_admission(receipt, cfg, job, job_id,
        header["reviewed_inputs_sha256"], runner_started_utc)
    if remaining < cfg["request_timeout_s"]:
        raise ValueError("Allocation reserve already consumed")
    cfg = dict(cfg, streams=job.get("streams", 2), seed=job.get("seed", cfg["seed"]))
    import expkit
    expkit.ROOT = root
    # The parent records CPU metadata, only llama.cpp may initialize CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with expkit.start_run(dict(cfg, kind=job["kind"], device="cuda", platform="kaggle"),
                          str(root / "configs/kaggle_redesign.json"), seed=cfg["seed"], tag=job_id) as run:
        run.metrics.update(pack_inputs_sha256=header["reviewed_inputs_sha256"],
                           job=job, runner_started_utc=runner_started_utc.isoformat(),
                           admission_observed_at_utc=receipt["observed_at_utc"],
                           quota_basis="Allocated GPU count times allocation hours")
        work = run.dir / "work"
        work.mkdir()
        server_process = None
        process_lock = threading.Lock()
        stop_sampling = threading.Event()
        hard_s = min(remaining, cfg["pilot_script_cap_s"] if job["kind"] == "pilot" else cfg["main_script_cap_s"])
        deadline = started + hard_s

        def terminate_server():
            with process_lock:
                if server_process is not None and server_process.poll() is None:
                    os.killpg(server_process.pid, signal.SIGKILL)

        def expire():
            terminate_server()
            (run.dir / "deadline.json").write_text(json.dumps(dict(deadline_hit=True, script_cap_s=hard_s)))
            os._exit(124)

        if deadline <= time.monotonic():
            raise TimeoutError("Setup consumed script allowance")
        timer = threading.Timer(deadline-time.monotonic(), expire)
        timer.daemon = True
        timer.start()
        try:
            devices = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, check=True, timeout=20).stdout.splitlines()
            if len(devices) != cfg["allocated_gpu_count"] or any("T4" not in x for x in devices):
                raise ValueError("Allocated GPU count or type differs from reviewed quota plan")
            run.metrics.update(allocated_gpus=devices, billed_gpu_count=len(devices), gpu_identity=gpu_identity())
            run.save_raw("admission.json", json.loads(admission.read_text()))
            run.save_raw("packages.json", {p.metadata["Name"]: p.version for p in importlib.metadata.distributions() if p.metadata["Name"]})
            model = next(m for m in cfg["models"] if m["id"] == job["model"])
            max_new, slot_ctx = model_limits(cfg, model)
            cfg = dict(cfg, engine=dict(cfg["engine"], max_new_tokens=max_new), slot_ctx=slot_ctx)
            run.metrics.update(max_new_tokens=max_new, slot_ctx=slot_ctx)
            model_path = artifacts / model["file"]
            if file_sha(model_path) != model["sha256"]:
                raise ValueError("Model file hash differs")
            server, env = prepare_engine(cfg, artifacts, work)
            port = 18080
            context = str(cfg["slot_ctx"]*cfg["streams"])
            command = [str(server), "-m", str(model_path), "-ngl", "99", "-c", context, "-np", str(cfg["streams"]), "-fa", "on",
                "--host", "127.0.0.1", "--port", str(port), "--seed", str(cfg["seed"]), "--no-webui"]
            if model.get("gemma"):
                command += ["--jinja", "--chat-template-kwargs", '{"enable_thinking": false}']
            run.save_raw("server_command.json", dict(command=command, model_sha256=model["sha256"]))
            with (run.dir / "server.log").open("w") as log:
                with process_lock:
                    server_process = subprocess.Popen(command, stdout=log, stderr=log, env=env, start_new_session=True)
                def post(path, body):
                    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                        json.dumps(body).encode(), {"Content-Type": "application/json"})
                    with urllib.request.urlopen(request, timeout=cfg["request_timeout_s"]) as response:
                        return json.load(response)
                ready_by = min(deadline-cfg["request_timeout_s"], time.monotonic()+cfg["load_cap_s"])
                while True:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except Exception:
                        pass
                    if server_process.poll() is not None or time.monotonic() >= ready_by:
                        raise RuntimeError("Server did not become ready")
                    time.sleep(1)
                # Before the sampler, the template probe and the first generation request.
                try:
                    run.metrics.update(gpu_check=gpu_execution_check(run.dir, server_process, run.dir / "server.log"))
                except GpuCheckFailed:
                    run.metrics.update(gpu_check=json.loads((run.dir / "gpu_check.json").read_text()), complete=False)
                    raise
                def sample():
                    while not stop_sampling.is_set():
                        result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=10)
                        with (run.dir / "smi.jsonl").open("a") as f:
                            f.write(json.dumps(dict(monotonic=time.monotonic(), values=result.stdout.strip())) + "\n")
                        stop_sampling.wait(1)
                sampler = threading.Thread(target=sample, daemon=True)
                sampler.start()
                source = root / ("data/d3_subset200.jsonl" if job["dataset"] == "d3" else "data/baseline_inference__mini_dev_sqlite.jsonl")
                items = [x for x in map(json.loads, source.read_text().splitlines()) if x["question_id"] in job["ids"]]
                items.sort(key=lambda x: (x["db_id"], x["question_id"]))
                for item in items[:3]:
                    rendered = post("/apply-template", dict(messages=[dict(role="user", content=item["prompt"])]))
                    run.save_raw(f"rendered_{item['question_id']}.json", rendered)
                rows = generate(items, cfg, post, run.dir / f"gen_{model['id']}.jsonl", deadline)
                run.metrics.update(length_report=length_report(rows), complete=len(rows)==len(items), harness_gates_met=pilot_gate(rows, job["ids"]),
                    script_elapsed_s=hard_s-(deadline-time.monotonic()))
                if not run.metrics["complete"] or (job["kind"] == "pilot" and not run.metrics["harness_gates_met"]):
                    raise RuntimeError("Pilot gate failed, stop and report")
        finally:
            stop_sampling.set()
            terminate_server()
            timer.cancel()
            run.save_raw("quota_record.json", dict(cu=None, exact_allocation_gpu_hours=None,
                runner_started_utc=runner_started_utc.isoformat(),
                script_gpu_hours_lower_bound=cfg["allocated_gpu_count"]*(hard_s-(deadline-time.monotonic()))/3600,
                note="Operator must record allocation start, job termination, quota before and after"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--admission", type=Path, required=True)
    args = parser.parse_args()
    run_job(args.root, args.artifacts, args.job, args.admission)

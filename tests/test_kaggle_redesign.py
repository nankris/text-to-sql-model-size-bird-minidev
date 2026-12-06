"""CPU contract and mock transport checks, no GPU or remote results."""
import copy
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

import build_kaggle
from extract import extract_sql
from kaggle_contract import REVIEWS, digest, length_report, pilot_gate, quota_available, require_admission, require_reviews, snapshot, split_jobs
import kaggle_assets
from kaggle_runner import body_for, generate, gpu_identity, validate_pack
from redesign_evidence import diagnose
from select_kaggle_run import select, stratified_ids

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT / "configs/kaggle_redesign.json").read_text())


def test_historical_diagnostics_match_saved_gates_and_ids():
    result = diagnose()
    assert {m: (v["n"], v["truncated"]) for m, v in result["models"].items()} == {
        "q7b": (40, 0), "q14b": (40, 0), "ge4b": (40, 23), "g12b": (40, 5)}
    assert len(result["per_prompt"]) == 40
    assert all(len(p["models"]) == 4 for p in result["per_prompt"])
    assert result["accounting"]["charged_cu"] == 23.18
    assert result["accounting"]["pilot_d_account_delta_cu"] == .59
    assert result["accounting"]["exact_experiment_spend_cu"] is None


@pytest.mark.parametrize("count", [1, 2])
def test_split_accounts_allocated_devices_and_every_id(count):
    jobs = split_jobs("q14b", "d1", list(range(500)), 100, gpu_count=count)
    assert [q for j in jobs for q in j["ids"]] == list(range(500))
    assert len(jobs) == 3
    assert all(j["projected_wall_s"] <= 19800 < 21600 for j in jobs)
    assert sum(j["quota_h"] for j in jobs) == pytest.approx(count*(50000+3*1800)/3600)


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf"), 19000])
def test_invalid_or_unfit_timing_refused(seconds):
    with pytest.raises(ValueError):
        split_jobs("q7b", "d1", [1], seconds)


def test_shared_weekly_headroom_and_experiment_limit():
    assert quota_available(30, 0) == 24
    assert quota_available(20, 5) == 9
    assert quota_available(5, 0) == 0
    with pytest.raises(ValueError):
        quota_available(31, 0)


def mock_row(q):
    return dict(question_id=q, usage=dict(prompt_tokens=100, completion_tokens=8),
        finish="stop", extract="ok_fence", reply="```sql\nSELECT 1\n```", reasoning="", wall_s=1.0)


@pytest.mark.parametrize("change", ["missing", "duplicate", "error", "overflow", "reasoning", "length", "extract"])
def test_pilot_gates_still_fail_closed(change):
    rows = [mock_row(q) for q in range(40)]
    if change == "missing": rows.pop()
    if change == "duplicate": rows[-1]["question_id"] = 0
    if change == "error": rows[0]["error"] = "CPU fixture"
    if change == "overflow": rows[0]["usage"]["prompt_tokens"] = 6145
    if change == "reasoning": rows[0]["reasoning"] = "CPU fixture"
    if change == "length":
        for row in rows[:8]: row["finish"] = "length"
    if change == "extract":
        for row in rows[:3]: row["extract"] = "empty"
    assert not pilot_gate(rows, list(range(40)))


def test_gate_boundary_and_context_reserve():
    rows = [mock_row(q) for q in range(40)]
    for row in rows[:7]: row["finish"] = "length"
    for row in rows[:2]: row["extract"] = "empty"
    rows[0]["usage"]["prompt_tokens"] = 6144
    assert pilot_gate(rows, list(range(40)))


def test_transport_mock_uses_symmetric_cap_and_checkpoints_errors(tmp_path):
    cfg = config()
    cfg["request_timeout_s"] = 1
    items = [dict(question_id=q, db_id="CPU_fixture", prompt=f"CPU fixture {q}") for q in range(4)]
    seen = []
    def post(path, body):
        seen.append(body)
        if body["messages"][0]["content"].endswith("1"):
            raise RuntimeError("private transport detail must not enter output")
        return dict(choices=[dict(message=dict(content="```sql\nSELECT 1\n```"), finish_reason="length")],
                    usage=dict(prompt_tokens=100, completion_tokens=2048))
    output = tmp_path / "cpu_mock.jsonl"
    rows = generate(items, cfg, post, output, time.monotonic()+10)
    assert len(rows) == 4 == len(output.read_text().splitlines())
    assert all(b["max_tokens"] == 2048 and not b["cache_prompt"] for b in seen)
    assert next(r for r in rows if r["question_id"] == 1)["error"] == "RuntimeError"
    assert all(not r["score_eligible"] for r in rows if "error" not in r)
    assert "private transport" not in output.read_text()
    assert all(set(body_for(item, cfg, 1)["messages"][0]) == {"role", "content"} for item in items)


def test_no_new_request_without_timeout_reserve(tmp_path):
    rows = generate([dict(question_id=1, db_id="CPU_fixture", prompt="CPU fixture")], config(),
                    lambda *args: pytest.fail("Transport must not be called"), tmp_path / "unused", time.monotonic())
    assert rows == []


def test_proposal_pack_reproducible_hashes_and_refuses_before_gpu(tmp_path):
    a = build_kaggle.build(ROOT, tmp_path / "a", proposal=True)
    b = build_kaggle.build(ROOT, tmp_path / "b", proposal=True)
    assert a == b
    assert a["proposal_only"]
    unpack = tmp_path / "replica"
    with zipfile.ZipFile(tmp_path / "a/experiment.zip") as z:
        z.extractall(unpack)
    with pytest.raises(ValueError, match="Proposal pack cannot execute"):
        validate_pack(unpack)
    assert a["members"]["configs/kaggle_redesign.json"] == snapshot(ROOT)["configs/kaggle_redesign.json"]


def test_old_reviews_cannot_clear_redesign():
    # Missing critiques, REVISE critiques, or PASS critiques bound to an older digest (the v2 pair is bound
    # to 945f972d, superseded by Deviation 6) must all refuse.
    with pytest.raises(ValueError, match="Fresh independent review missing|no unambiguous final approval verdict|Fresh review binding differs"):
        require_reviews(ROOT, snapshot(ROOT), committed=False)


def test_time_only_selector_and_cumulative_pilot_quota():
    cfg = config()
    d1 = [dict(question_id=q, db_id=str(q % 11)) for q in range(500)]
    d3 = d1[:200]
    rows = {m: [mock_row(q) for q in cfg["pilot_ids"]] for m in cfg["pilot_models"]}
    quota = dict(remaining_gpu_h=30, reserved_gpu_h=0)
    result = select(cfg, d1, d3, rows, quota, 0)
    assert result["outcome"] == "PROPOSED_MAIN" and result["n"] == 500
    changed = copy.deepcopy(rows)
    for model in changed.values():
        for row in model: row.update(correct=False, sql="CPU fixture", reply="different CPU fixture")
    assert select(cfg, d1, d3, changed, quota, 0) == result
    stopped = select(cfg, d1, d3, rows, quota, 24)
    assert stopped["outcome"] == "STOP_REPORT_PILOT_ONLY"
    assert stopped["available_gpu_h"] == 0
    assert len(stratified_ids(d1, 300)) == 300
    assert stratified_ids(d1, 300) == stratified_ids(d1, 300)


def receipt_at(now):
    return dict(observed_at_utc=(now-dt.timedelta(minutes=30)).isoformat(),
        quota_reset_utc=(now+dt.timedelta(days=7)).isoformat(), job_id="pilot_q7b",
        allocated_gpu_count=2, reviewed_inputs_sha256="CPU fixture", remaining_gpu_h=30,
        other_reserved_gpu_h=0, experiment_gpu_h_used=0, termination_route_verified=True,
        platform_wall_cap_s=6600)


@pytest.mark.parametrize("change", [None, "stale", "after_start", "start_in_receipt", "count", "quota", "used", "route", "binding"])
def test_admission_binds_quota_and_termination_with_runner_clock(change):
    cfg = config()
    now = dt.datetime(2026, 11, 28, 12, tzinfo=dt.timezone.utc)
    receipt = receipt_at(now)
    if change == "stale": receipt["observed_at_utc"] = (now-dt.timedelta(minutes=61)).isoformat()
    if change == "after_start": receipt["observed_at_utc"] = (now+dt.timedelta(seconds=1)).isoformat()
    if change == "start_in_receipt": receipt["allocation_started_utc"] = now.isoformat()
    if change == "count": receipt["allocated_gpu_count"] = 1
    if change == "quota": receipt["other_reserved_gpu_h"] = 23
    if change == "used": receipt["experiment_gpu_h_used"] = 23
    if change == "route": receipt["termination_route_verified"] = False
    if change == "binding": receipt["reviewed_inputs_sha256"] = "different CPU fixture"
    if change is None:
        assert require_admission(receipt, cfg, {"kind": "pilot"}, "pilot_q7b", "CPU fixture", now) == 6000
    else:
        with pytest.raises(ValueError):
            require_admission(receipt, cfg, {"kind": "pilot"}, "pilot_q7b", "CPU fixture", now)


def test_admission_accepts_slow_queue_within_window():
    cfg = config()
    now = dt.datetime(2026, 11, 28, 12, tzinfo=dt.timezone.utc)
    receipt = receipt_at(now)
    receipt["observed_at_utc"] = (now-dt.timedelta(minutes=59)).isoformat()
    assert require_admission(receipt, cfg, {"kind": "pilot"}, "pilot_q7b", "CPU fixture", now) == 6000


def test_scoring_ignores_length_flag_and_truncation_report_counts_fences():
    closed = "```sql\nSELECT 1\n```"
    assert extract_sql(closed, "length") == extract_sql(closed, "stop") == ("SELECT 1", "ok_fence")
    assert extract_sql("SELECT 1 FROM", "length") == ("", "truncated")
    rows = [dict(finish="length", extract="ok_fence"), dict(finish="length", extract="truncated"),
            dict(finish="stop", extract="ok_fence"), dict(error="X")]
    assert length_report(rows) == dict(n=4, truncated=2, truncated_with_closed_fence=1)


def test_gpu_identity_parses_query_and_context_reserve_is_distinct_error(tmp_path):
    seen = []
    def fake(cmd, **kw):
        seen.append(cmd)
        return type("R", (), dict(stdout="GPU-abc, 550.54, 1590 MHz, 15360 MiB\n"))()
    ident = gpu_identity(fake)
    assert ident == [dict(uuid="GPU-abc", driver_version="550.54", **{"clocks.max.sm": "1590 MHz", "memory.total": "15360 MiB"})]
    assert "uuid,driver_version,clocks.max.sm,memory.total" in seen[0][1]
    cfg = dict(config(), request_timeout_s=1)
    post = lambda path, body: dict(choices=[dict(message=dict(content="x"), finish_reason="stop")],
                                   usage=dict(prompt_tokens=6200, completion_tokens=1))
    rows = generate([dict(question_id=1, db_id="CPU_fixture", prompt="p")], cfg, post, tmp_path / "o.jsonl", time.monotonic()+10)
    assert rows[0]["error"] == "ContextReserveExceeded"


def test_one_kernel_per_job_each_hash_in_manifest(tmp_path):
    manifest = build_kaggle.build(ROOT, tmp_path / "k", proposal=True)
    jobs = json.loads(zipfile.ZipFile(tmp_path / "k/experiment.zip").read("jobs.json"))
    kernels = sorted(p.name for p in (tmp_path / "k").glob("kernel*.py"))
    assert kernels == sorted(f"kernel_{j}.py" for j in jobs) and len(jobs) == 4
    for job in jobs:
        text = (tmp_path / "k" / f"kernel_{job}.py").read_text()
        assert text.count(f"JOB = {json.dumps(job)}") == 1
        assert sum(f"JOB = {json.dumps(other)}\n" in text for other in jobs) == 1
        assert manifest["artifacts"][f"kernel_{job}.py"] == hashlib.sha256(text.encode()).hexdigest()
    assert "kernel.py" not in manifest["artifacts"]


def run_git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True)


def test_production_build_from_clean_clone_validates_and_refuses_alteration(tmp_path):
    if not run_git(ROOT, "status", "--porcelain", "--", "src", "tests", "configs", "03-plan", "data").stdout.strip() == "":
        pytest.skip("Working tree has uncommitted review inputs, the clone would not match")
    clone = tmp_path / "clone"
    run_git(tmp_path, "clone", "-q", str(ROOT), str(clone))
    inputs = snapshot(clone)
    stub = f"CPU fixture critique\nREVIEWED-INPUTS-SHA256: {digest(inputs)}\nVERDICT: PASS\n"
    for name in REVIEWS:
        (clone / "04-review" / name).write_text(stub)
    out = tmp_path / "out"
    code = subprocess.run([sys.executable, str(clone / "src/build_kaggle.py"), "--output", str(out)],
        env=dict(os.environ, PYTHONPATH=str(clone / "src")), capture_output=True, text=True)
    assert code.returncode == 0, code.stderr
    extracted = tmp_path / "pack"
    with zipfile.ZipFile(out / "experiment.zip") as z:
        z.extractall(extracted)
    assert validate_pack(extracted)["reviewed_inputs_sha256"] == digest(inputs)
    (extracted / "src/extract.py").write_text((extracted / "src/extract.py").read_text() + "\n# altered\n")
    with pytest.raises(ValueError, match="Packed review input hash differs"):
        validate_pack(extracted)


# Staging change, per job download inside the kernel, setup time only.
import http.server
import threading


def fake_pins(tmp_payloads):
    cfg = copy.deepcopy(config())
    model = next(m for m in cfg["models"] if m["id"] == "q7b")
    model["sha256"] = hashlib.sha256(tmp_payloads["model"]).hexdigest()
    for key in ("llama", "cudart"):
        cfg["engine"]["assets"][key]["sha256"] = hashlib.sha256(tmp_payloads[key]).hexdigest()
    return cfg, model


class Handler(http.server.BaseHTTPRequestHandler):
    payloads, hits, ranges = {}, [], []

    def do_GET(self):
        self.hits.append(self.path)
        self.ranges.append(self.headers.get("Range"))
        body = self.payloads.get(self.path.rsplit("/", 1)[-1])
        self.send_response(200 if body is not None else 404)
        self.end_headers()
        if body is not None:
            self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    payloads = dict(model=b"m" * 5000, llama=b"l" * 3000, cudart=b"c" * 2000)
    Handler.payloads, Handler.hits, Handler.ranges = {}, [], []
    cfg, model = fake_pins(payloads)
    names = {model["file"]: payloads["model"],
             **{Path(cfg["engine"]["assets"][k]["url"]).name: payloads[k] for k in ("llama", "cudart")}}
    Handler.payloads = names
    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}/"
    yield cfg, model, {n: base + n for n in names}, payloads
    httpd.shutdown()


def test_kernel_uses_observed_kaggle_dataset_mount_paths(tmp_path):
    """Deviation 9, Kaggle mounts private datasets under /kaggle/input/datasets/<owner>/<slug>/."""
    build_kaggle.build(ROOT, tmp_path / "k", proposal=True)
    mount = "/kaggle/input/datasets/nandigamharikrishna"
    for path in (tmp_path / "k").glob("kernel_*.py"):
        text = path.read_text()
        assert f'PACK = pathlib.Path("{mount}/exp2-redesign/experiment.zip.b64")' in text
        assert f'ADMISSION = pathlib.Path("{mount}/exp2-admission/admission.json")' in text
        assert "/kaggle/input/exp2-" not in text


def test_kernel_downloads_and_verifies_before_runner_call(tmp_path):
    build_kaggle.build(ROOT, tmp_path / "k", proposal=True)
    for path in (tmp_path / "k").glob("kernel_*.py"):
        text = path.read_text()
        fetch, runner = text.index("kaggle_assets.fetch_assets("), text.index("src/kaggle_runner.py")
        assert fetch < runner and text.index("import kaggle_assets") < fetch
        assert '"--artifacts", str(ASSETS)' in text and 'ASSETS = pathlib.Path("/kaggle/temp/exp2-assets")' in text
        assert "/kaggle/input/exp2-assets" not in text and "/kaggle/working/exp2-assets" not in text
        assert "pip" not in text and "token" not in text.lower()
        compile(text, str(path), "exec")
    manifest = json.loads((tmp_path / "k/manifest.json").read_text())
    assert manifest["kernel_requirements"]["enable_internet"] is True
    assert "kaggle_assets.py" in {n.rsplit("/", 1)[-1] for n in manifest["members"]}


def test_pilot_caps_hold_script_setup_and_collection_under_six_hours():
    cfg = config()
    assert cfg["pilot_script_cap_s"] == 4800 and cfg["setup_reserve_s"] == 1200
    assert cfg["pilot_script_cap_s"] + cfg["setup_reserve_s"] + 600 <= cfg["pilot_wall_cap_s"] < 21600
    build_kaggle.check_pilot_caps(cfg)
    for key, value in (("pilot_wall_cap_s", 5400), ("pilot_wall_cap_s", 21600), ("setup_reserve_s", 1201)):
        with pytest.raises(ValueError):
            build_kaggle.check_pilot_caps(dict(cfg, **{key: value}))


def test_fetch_only_own_model_verifies_and_logs(server, tmp_path):
    cfg, model, urls, payloads = server
    other = [m["file"] for m in cfg["models"] if m["id"] != "q7b"]
    log = kaggle_assets.fetch_assets(cfg, "q7b", tmp_path / "assets", tmp_path / "log.json",
        deadline=time.monotonic()+60, url_override=urls)
    assert sorted(p.name for p in (tmp_path / "assets").iterdir()) == sorted(urls)
    assert not any(o in " ".join(Handler.hits) for o in other)
    assert len(Handler.hits) == 3 and all(r is None for r in Handler.ranges)  # no Range header, no resume
    saved = json.loads((tmp_path / "log.json").read_text())
    assert saved["ok"] and saved["bytes"] == 10000 and len(saved["files"]) == 3
    assert {f["sha256"] for f in saved["files"]} == {hashlib.sha256(v).hexdigest() for v in payloads.values()}
    assert all({"start_utc", "end_utc", "bytes", "sha256"} <= set(f) for f in saved["files"])


def test_hash_mismatch_raises_and_leaves_no_file(server, tmp_path):
    cfg, model, urls, payloads = server
    Handler.payloads[model["file"]] = b"x" * 5000
    with pytest.raises(ValueError, match="sha256 mismatch"):
        kaggle_assets.fetch_assets(cfg, "q7b", tmp_path / "assets", tmp_path / "log.json",
            deadline=time.monotonic()+60, url_override=urls)
    assert not (tmp_path / "assets" / model["file"]).exists()
    assert not list((tmp_path / "assets").glob("*.part"))
    assert json.loads((tmp_path / "log.json").read_text())["ok"] is False


def test_engine_archive_mismatch_raises(server, tmp_path):
    cfg, model, urls, payloads = server
    cfg["engine"]["assets"]["cudart"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        kaggle_assets.fetch_assets(cfg, "q7b", tmp_path / "assets", tmp_path / "log.json",
            deadline=time.monotonic()+60, url_override=urls)


@pytest.mark.parametrize("pin", [None, "", "ABC", "g" * 64])
def test_null_or_malformed_model_pin_raises_before_any_network(server, tmp_path, pin):
    cfg, model, urls, payloads = server
    model["sha256"] = pin
    with pytest.raises(ValueError, match="pin"):
        kaggle_assets.fetch_assets(cfg, "q7b", tmp_path / "assets", tmp_path / "log.json",
            deadline=time.monotonic()+60, url_override=urls)
    assert Handler.hits == [] and not (tmp_path / "assets").exists()


def test_shipped_config_null_q3b_pin_refuses():
    with pytest.raises(ValueError, match="pin"):
        kaggle_assets.plan_assets(config(), "q3b")


def test_every_pilot_job_plans_only_its_own_model():
    cfg = config()
    for mid in cfg["pilot_models"]:
        names = [n for n, _, _ in kaggle_assets.plan_assets(cfg, mid)]
        own = next(m for m in cfg["models"] if m["id"] == mid)
        assert names[0] == own["file"] and len(names) == 3
        assert sum(n.endswith(".gguf") for n in names) == 1
        assert kaggle_assets.plan_assets(cfg, mid)[0][1].startswith(f"https://huggingface.co/{own['repo']}/resolve/{own['revision']}/")


def test_download_beyond_setup_reserve_raises(server, tmp_path):
    cfg, model, urls, payloads = server
    with pytest.raises(TimeoutError):
        kaggle_assets.fetch_assets(cfg, "q7b", tmp_path / "assets", tmp_path / "log.json",
            deadline=time.monotonic()-1, url_override=urls)
    assert not list((tmp_path / "assets").glob("*.part"))


# Fix round 4, setup watchdog, receipt precheck, main job reserve and kill ordering.
import main_reserve

SRC = str(ROOT / "src")


class TrickleHandler(http.server.BaseHTTPRequestHandler):
    """Declares a large body, then sends one byte every 0.2 s, a slow but alive connection."""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "10000000")
        self.end_headers()
        try:
            while True:
                self.wfile.write(b"x")
                self.wfile.flush()
                time.sleep(0.2)
        except OSError:
            pass

    def log_message(self, *a):
        pass


@pytest.fixture
def trickle():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TrickleHandler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/slow"
    httpd.shutdown()


SETUP_SCRIPT = '''
import json, sys, time
sys.path.insert(0, sys.argv[1])
import kaggle_assets
cfg = json.loads(open(sys.argv[2]).read())
urls = json.loads(sys.argv[3])
reserve = float(sys.argv[4])
started = time.monotonic()
dog = kaggle_assets.arm_watchdog(started + reserve - time.monotonic(), sys.argv[5])
try:
    kaggle_assets.fetch_assets(cfg, "q7b", sys.argv[6], sys.argv[7], deadline=started + reserve, url_override=urls)
finally:
    dog.cancel()
time.sleep(float(sys.argv[8]))
print("finished")
'''


def run_setup(tmp_path, cfg, urls, reserve, after_sleep=0):
    script = tmp_path / "setup_script.py"
    script.write_text(SETUP_SCRIPT)
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    begin = time.monotonic()
    done = subprocess.run([sys.executable, str(script), SRC, str(tmp_path / "cfg.json"), json.dumps(urls), str(reserve),
        str(tmp_path / "marker.json"), str(tmp_path / "assets"), str(tmp_path / "log.json"), str(after_sleep)],
        capture_output=True, text=True, timeout=30)
    return done, time.monotonic() - begin


def test_watchdog_ends_setup_within_reserve_on_slow_socket(trickle, tmp_path):
    cfg = copy.deepcopy(config())
    for m in cfg["models"]:
        if m["id"] == "q7b":
            m["sha256"] = "a" * 64
    for key in ("llama", "cudart"):
        cfg["engine"]["assets"][key]["sha256"] = "b" * 64
    names = [m["file"] for m in cfg["models"] if m["id"] == "q7b"] + \
        [Path(cfg["engine"]["assets"][k]["url"]).name for k in ("llama", "cudart")]
    reserve = 2
    done, elapsed = run_setup(tmp_path, cfg, {n: trickle for n in names}, reserve)
    assert done.returncode == 124, done.stderr
    assert reserve <= elapsed < reserve + 3, elapsed  # Reserve plus interpreter start and a small margin.
    marker = json.loads((tmp_path / "marker.json").read_text())
    assert marker["exit_code"] == 124 and marker["kind"].startswith("setup_watchdog_expired")


def test_watchdog_is_cancelled_when_download_finishes(server, tmp_path):
    cfg, model, urls, payloads = server
    done, elapsed = run_setup(tmp_path, cfg, urls, 2, after_sleep=3)
    assert done.returncode == 0 and "finished" in done.stdout, done.stderr
    assert elapsed > 3 and not (tmp_path / "marker.json").exists()


def test_watchdog_exit_function_runs_even_if_marker_cannot_be_written(tmp_path):
    codes = []
    timer = kaggle_assets.arm_watchdog(0, tmp_path / "missing_dir" / "m.json", exit_fn=codes.append)
    timer.join(2)
    assert codes == [124]


def make_kernel_fixture(tmp_path, receipt):
    """Run the generated kernel text with its platform paths pointed at a temp directory."""
    out = tmp_path / "k"
    build_kaggle.build(ROOT, out, proposal=True)
    text = (out / "kernel_pilot_q7b.py").read_text()
    (tmp_path / "input").mkdir()
    (tmp_path / "input/experiment.zip.b64").write_bytes((out / "experiment.zip.b64").read_bytes())
    (tmp_path / "adm.json").write_text(json.dumps(receipt))
    for old, new in (("/kaggle/input/datasets/nandigamharikrishna/exp2-redesign/experiment.zip.b64", str(tmp_path / "input/experiment.zip.b64")),
                     ("/kaggle/input/datasets/nandigamharikrishna/exp2-admission/admission.json", str(tmp_path / "adm.json")),
                     ("/kaggle/temp/exp2-assets", str(tmp_path / "assets")),
                     ("/kaggle/working/exp2-setup-download.json", str(tmp_path / "setup.json")),
                     ("/kaggle/working/exp2-setup-watchdog.json", str(tmp_path / "dog.json")),
                     ("/kaggle/working/exp2", str(tmp_path / "root"))):
        assert old in text
        text = text.replace(old, new)
    kernel = tmp_path / "kernel_run.py"
    kernel.write_text(text)
    return kernel


@pytest.mark.parametrize("change", ["stale", "job", "gpu", "wall", "digest"])
def test_bad_receipt_refused_before_any_download(tmp_path, change):
    now = dt.datetime.now(dt.timezone.utc)
    receipt = receipt_at(now)
    header_digest = json.loads(zipfile.ZipFile(ROOT / "05-runs/redesign-20261128-proposal/experiment.zip").read("pack.json"))["reviewed_inputs_sha256"]
    receipt["reviewed_inputs_sha256"] = header_digest
    if change == "stale":
        receipt["observed_at_utc"] = (now-dt.timedelta(hours=3)).isoformat()
    elif change == "job":
        receipt["job_id"] = "pilot_q14b"
    elif change == "gpu":
        receipt["allocated_gpu_count"] = 1
    elif change == "wall":
        receipt["platform_wall_cap_s"] = 21000
    else:
        receipt["reviewed_inputs_sha256"] = "0" * 64
    kernel = make_kernel_fixture(tmp_path, receipt)
    done = subprocess.run([sys.executable, str(kernel)], capture_output=True, text=True, timeout=60)
    assert done.returncode != 0
    assert "ValueError" in done.stderr and ("Admission" in done.stderr or "Platform" in done.stderr), done.stderr
    # Nothing was downloaded, no asset directory, no setup log, no watchdog marker.
    assert not (tmp_path / "assets").exists() and not (tmp_path / "setup.json").exists() and not (tmp_path / "dog.json").exists()


def test_precheck_accepts_a_good_receipt_and_runs_before_watchdog_and_fetch(tmp_path):
    now = dt.datetime.now(dt.timezone.utc)
    pack = tmp_path / "pack"
    with zipfile.ZipFile(ROOT / "05-runs/redesign-20261128-proposal/experiment.zip") as z:
        z.extractall(pack)
    receipt = receipt_at(now)
    receipt["reviewed_inputs_sha256"] = json.loads((pack / "pack.json").read_text())["reviewed_inputs_sha256"]
    (tmp_path / "r.json").write_text(json.dumps(receipt))
    assert kaggle_assets.precheck_admission(pack, tmp_path / "r.json", "pilot_q7b", now) == 6000
    text = (ROOT / "05-runs/redesign-20261128-proposal/kernel_pilot_q7b.py").read_text()
    assert text.index("precheck_admission") < text.index("arm_watchdog") < text.index("fetch_assets(") < text.index("watchdog.cancel()") < text.index("kaggle_runner.py")


def test_kernel_arms_watchdog_before_fetch_and_cancels_in_finally(tmp_path):
    build_kaggle.build(ROOT, tmp_path / "k", proposal=True)
    for path in (tmp_path / "k").glob("kernel_*.py"):
        text = path.read_text()
        assert text.index("arm_watchdog(") < text.index("fetch_assets(") < text.index("finally:") < text.index("watchdog.cancel()")
        assert "KERNEL_STARTED + cfg[\"setup_reserve_s\"]" in text


def pilot_job():
    return dict(kind="pilot")


@pytest.mark.parametrize("setup_s", [0, 60, 600, 1200])
def test_kernel_timeout_never_precedes_the_runner_deadline(setup_s):
    cfg = config()
    now = dt.datetime.now(dt.timezone.utc)
    jobs = [dict(kind="pilot")] + [dict(kind="full", wall_cap_s=w) for w in (4000, 10000, 19800)]
    for job in jobs:
        wall = cfg["pilot_wall_cap_s"] if job["kind"] == "pilot" else job["wall_cap_s"]
        receipt = dict(receipt_at(now), platform_wall_cap_s=wall, job_id="j")
        remaining = require_admission(receipt, cfg, job, "j", "CPU fixture", now)
        cap = cfg["pilot_script_cap_s"] if job["kind"] == "pilot" else cfg["main_script_cap_s"]
        runner_deadline_s = min(remaining, cap)  # What kaggle_runner computes, from the runner's own start.
        assert kaggle_assets.runner_allowance_s(cfg, job) == runner_deadline_s
        timeout = kaggle_assets.runner_timeout_s(cfg, job)
        assert timeout == runner_deadline_s + cfg["runner_kill_grace_s"] > runner_deadline_s
        # Setup used does not shorten the timeout, so the runner always fires first.
        assert timeout > runner_deadline_s
        # Worst case kernel time stays under six hours: setup, runner timeout, collection.
        assert setup_s + timeout + 600 < 21600


def test_pilot_timeout_matches_the_reviewed_pilot_arithmetic():
    cfg = config()
    assert kaggle_assets.runner_timeout_s(cfg, dict(kind="pilot")) == 4860
    assert 1200 + 4860 < cfg["pilot_wall_cap_s"]


def test_setup_over_reserve_raises():
    cfg = config()
    kaggle_assets.check_setup_used(1200, cfg)
    with pytest.raises(RuntimeError):
        kaggle_assets.check_setup_used(1200.5, cfg)


def test_main_reserve_holds_download_load_and_collection():
    cfg = config()
    assert main_reserve_total(cfg) == 2400 and main_reserve_total(cfg) > 1800
    ids = list(range(500))
    jobs = main_reserve.split_main_jobs(cfg, "q14b", "d1", ids, 100)
    assert sorted(i for j in jobs for i in j["ids"]) == ids
    for job in jobs:
        items = len(job["ids"]) * 100
        assert job["wall_cap_s"] >= items + 2400
        assert job["wall_cap_s"] <= cfg["job_wall_cap_s"] < 21600
        assert job["quota_h"] == cfg["allocated_gpu_count"] * job["wall_cap_s"] / 3600
        main_reserve.check_main_job(cfg, job)
    # The old reserve of 1800 no longer passes the builder check.
    for old in split_jobs("q14b", "d1", ids, 100):
        with pytest.raises(ValueError):
            main_reserve.check_main_job(cfg, old)
    with pytest.raises(ValueError):
        main_reserve.check_main_job(cfg, dict(jobs[0], quota_h=jobs[0]["quota_h"] + 1))


def main_reserve_total(cfg):
    return main_reserve.main_reserve_s(cfg)


def test_main_worst_case_and_pilot_caps_are_checked_by_the_builder():
    cfg = config()
    build_kaggle.check_main_caps(cfg)
    for key, value in (("job_wall_cap_s", 20500), ("setup_reserve_s", 3000), ("main_script_cap_s", 19300)):
        with pytest.raises(ValueError):
            build_kaggle.check_main_caps(dict(cfg, **{key: value}))


def test_pack_ships_as_base64_and_a_tampered_copy_is_refused(tmp_path):
    out = tmp_path / "k"
    build_kaggle.build(ROOT, out, proposal=True)
    import base64
    assert base64.b64decode((out / "experiment.zip.b64").read_bytes()) == (out / "experiment.zip").read_bytes()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["artifacts"]["experiment.zip.b64"] == build_kaggle.sha((out / "experiment.zip.b64").read_bytes())
    for path in out.glob("kernel_*.py"):
        text = path.read_text()
        assert "experiment.zip.b64" in text and "base64.b64decode(PACK.read_bytes(), validate=True)" in text
        assert text.index("Pack hash differs") < text.index("ZipFile(io.BytesIO(PACK_BYTES))")
    receipt = receipt_at(dt.datetime.now(dt.timezone.utc))
    (tmp_path / "t").mkdir()
    kernel = make_kernel_fixture(tmp_path / "t", receipt)
    data = (tmp_path / "t/input/experiment.zip.b64").read_bytes()
    (tmp_path / "t/input/experiment.zip.b64").write_bytes(data[:-8] + b"AAAAAAA=")
    done = subprocess.run([sys.executable, str(kernel)], capture_output=True, text=True, timeout=60)
    assert done.returncode != 0 and ("Pack hash differs" in done.stderr or "Error" in done.stderr)
    assert not (tmp_path / "t/assets").exists()


# ---- GPU execution check (Deviation 10), fake nvidia-smi on PATH, CPU only ----
import stat
import kaggle_runner


def fake_smi(tmp_path, *, memory="0, GPU-aaa, 10234", apps="4242, GPU-aaa, 9800", exit_code=0):
    """Executable named nvidia-smi that answers the two queries the check makes."""
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    script = d / "nvidia-smi"
    script.write_text(f'''#!/bin/sh
[ {exit_code} -ne 0 ] && exit {exit_code}
case "$*" in
  *query-compute-apps*) printf '%s\\n' "{apps}" ;;
  *query-gpu=index,uuid,memory.used*) printf '%s\\n' "{memory}" ;;
esac
''')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return d


class FakeServer:
    pid = 4242
    def poll(self):
        return None


def run_check(tmp_path, bindir, log="", poll_s=0.0):
    (tmp_path / "server.log").write_text(log)
    def run_cmd(cmd, **kw):
        env = dict(os.environ, PATH=str(bindir))  # Only the fake is reachable, a missing tool is a real missing tool.
        return subprocess.run(["/bin/sh", "-c", 'exec "$0" "$@"', *cmd], env=env, **kw)
    return kaggle_runner.gpu_execution_check(tmp_path, FakeServer(), tmp_path / "server.log", run_cmd, poll_s=poll_s)


def test_gpu_check_passes_with_memory_pid_and_full_offload(tmp_path):
    log = "ggml_cuda_init: found 1 CUDA devices\nload_tensors: offloaded 29/29 layers to GPU\n"
    result = run_check(tmp_path, fake_smi(tmp_path), log)
    saved = json.loads((tmp_path / "gpu_check.json").read_text())
    assert result["passed"] and saved["passed"] and saved["offloaded_layers"] == [[29, 29]] and saved["cuda_backend_lines"]


def test_gpu_check_passes_when_log_has_no_offload_lines_but_smi_confirms(tmp_path):
    assert run_check(tmp_path, fake_smi(tmp_path), "no backend lines at default verbosity\n")["passed"]


def test_gpu_check_zero_memory_fails_fast_before_any_request(tmp_path):
    started = time.monotonic()
    with pytest.raises(kaggle_runner.GpuCheckFailed):
        run_check(tmp_path, fake_smi(tmp_path, memory="0, GPU-aaa, 0"))
    saved = json.loads((tmp_path / "gpu_check.json").read_text())
    assert not saved["passed"] and any("zero or missing memory" in f for f in saved["failures"])
    assert time.monotonic()-started < 5  # No request path exists in the check, ordering is asserted on run_job below.


def test_gpu_check_missing_server_pid_fails(tmp_path):
    with pytest.raises(kaggle_runner.GpuCheckFailed):
        run_check(tmp_path, fake_smi(tmp_path, apps="9999, GPU-aaa, 9800"))
    assert any("server pid" in f for f in json.loads((tmp_path / "gpu_check.json").read_text())["failures"])


def test_gpu_check_pid_on_other_device_or_zero_memory_fails(tmp_path):
    for apps in ("4242, GPU-bbb, 9800", "4242, GPU-aaa, 0", ""):
        with pytest.raises(kaggle_runner.GpuCheckFailed):
            run_check(tmp_path, fake_smi(tmp_path, apps=apps))


def test_gpu_check_cannot_be_bypassed_by_a_missing_or_failing_tool(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(kaggle_runner.GpuCheckFailed):
        run_check(tmp_path, empty)  # nvidia-smi not found
    assert json.loads((tmp_path / "gpu_check.json").read_text())["tool_error"]
    with pytest.raises(kaggle_runner.GpuCheckFailed):
        run_check(tmp_path, fake_smi(tmp_path, exit_code=9))


def test_gpu_check_partial_offload_in_log_fails_even_with_memory(tmp_path):
    with pytest.raises(kaggle_runner.GpuCheckFailed):
        run_check(tmp_path, fake_smi(tmp_path), "load_tensors: offloaded 12/29 layers to GPU\n")


def test_gpu_check_retries_only_within_poll_window(tmp_path):
    calls = []
    def run_cmd(cmd, **kw):
        calls.append(cmd[1])
        mem = "0, GPU-aaa, 0" if len(calls) <= 2 else "0, GPU-aaa, 500"
        out = "4242, GPU-aaa, 500" if "compute-apps" in cmd[1] else mem
        return type("R", (), dict(returncode=0, stdout=out))()
    (tmp_path / "server.log").write_text("")
    ticks = iter(range(100))
    result = kaggle_runner.gpu_execution_check(tmp_path, FakeServer(), tmp_path / "server.log", run_cmd,
                                               poll_s=5, sleep=lambda s: None, clock=lambda: next(ticks))
    assert result["passed"]


def test_check_runs_after_ready_and_before_every_model_request_in_run_job():
    import inspect
    src = inspect.getsource(kaggle_runner.run_job)
    check = src.index("gpu_execution_check(")
    assert src.index("/health") < check < min(src.index("sample()"), src.index("/apply-template"), src.index("generate(items"))
    assert "-ngl" in src and '"99"' in src and "CUDA_VISIBLE_DEVICES" in inspect.getsource(kaggle_runner.prepare_engine)


def test_engine_env_keeps_platform_library_path(tmp_path, monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/nvidia/lib64:/usr/local/cuda/lib64")
    import inspect
    src = inspect.getsource(kaggle_runner.prepare_engine)
    assert 'os.environ.get("LD_LIBRARY_PATH"' in src and "+ inherited" in src

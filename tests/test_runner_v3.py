"""Real tests for the pilot d runner (src/colab_pilot_v3.py) against the fake llama server. CPU only, no network, no GPU, no Colab.

Run:  cd ~/ml && uv run --with pytest python -m pytest experiments/2026-11-22-text-to-sql-size-ladder/tests -q -p no:cacheprovider
"""
import json
import random
import socket
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest
import yaml

import build_colab_v3 as builder
import colab_pilot_v3 as v3
import extract as ref_extract
from conftest import CONT, FIRST, REAL, FakeHooks, build_header, make_repo, pilot_ids, free_ports


# helpers -------------------------------------------------------------------------------------------------------------
def make(repo, tmp_path, header_mod=None, hooks=None, knobs=None, log=None, pilot_cls=v3.Pilot, hooks_cls=FakeHooks, reserve_ports=True):
    header, _ = build_header(repo, tmp_path)
    if reserve_ports:
        header["ports"] = free_ports(4)
    header["deadman_path"] = str(tmp_path / "deadman_armed.json")
    if header_mod:
        header_mod(header)
    hooks = hooks or hooks_cls(repo, knobs=knobs, log_path=log)
    pilot = pilot_cls(header, hooks, work=tmp_path / "work", root=tmp_path / "replica", zip_path=tmp_path / "out.zip")
    return pilot, hooks


def read_rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


# 1. resume todo sets -------------------------------------------------------------------------------------------------
def test_resume_todo_sets(tmp_path):
    ids = pilot_ids()
    # g12b: 35 ok rows saved, plus an error row for one of the 5 missing ids (a timed out row is not "done")
    repo = make_repo(tmp_path, g12b_error_ids=(ids[36],))
    pilot, _ = make(repo, tmp_path, reserve_ports=False)
    assert pilot.H["resume"]["g12b"]["rows_error"] == 1
    sub = [{"question_id": q, "db_id": "db", "prompt": f"QID={q}"} for q in ids]
    todo_q7, n7 = pilot.todo_for("q7b", sub)
    todo_14, n14 = pilot.todo_for("q14b", sub)
    todo_g, ng = pilot.todo_for("g12b", sub)
    todo_e, ne = pilot.todo_for("ge4b", sub)
    assert (todo_q7, n7) == ([], 40) and (todo_14, n14) == ([], 40)
    assert ng == 35 and [r["question_id"] for r in todo_g] == ids[35:]      # the 5 missing, errored one included
    assert ne == 0 and [r["question_id"] for r in todo_e] == ids          # ge4b was never run


def test_builder_active_models_and_run_order(tmp_path):
    repo = make_repo(tmp_path)
    header, _ = build_header(repo, tmp_path)
    assert header["active_models"] == ["ge4b", "g12b"]                      # ge4b first, q7b and q14b skipped
    assert [m["id"] for m in header["models"]] == ["q7b", "q14b", "ge4b", "g12b"]
    assert header["budget_schedule"]["ok"]


# 2. extract parity ---------------------------------------------------------------------------------------------------
def test_extract_parity_with_src_extract():
    cases = ["", "  ", None, "SELECT 1", "```sql\nSELECT 1\n```", "think\n```sql\nSELECT 1\n```\nfix\n```SQL\nSELECT 2\n```",
             "```sqlite\nSELECT 3\n```", "```\nSELECT 4\n```", "```sql\n\n```", "step\n```sql\nSELECT 4 FROM", "```sql\nSELECT 5", "a ```sql SELECT 6 ``` b",
             "```sql\r\nSELECT 7\r\n```", "x\n```sql\nSELECT 'é'\n```\ny"]
    rng = random.Random(0)
    alphabet = ["```sql\n", "```\n", "```", "SELECT 1", "\n", " ", "FROM t", "```SQL\n", "```sqlite\n", "x"]
    cases += ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12))) for _ in range(500)]
    for reply in cases:
        for fin in ("stop", "length"):
            assert v3.extract_sql(reply, fin) == ref_extract.extract_sql(reply, fin), (reply, fin)
    assert v3.FENCE.pattern == ref_extract.FENCE.pattern


def test_extract_unit_cases():
    assert v3.extract_sql("a\n```sql\nSELECT 1\n```\nb\n```sql\nSELECT 2\n```") == ("SELECT 2", "ok_fence")
    assert v3.extract_sql("```sql\nSELECT 4 FROM", "length") == ("", "truncated")
    assert v3.extract_sql("SELECT 3")[1] == "ok_nofence" and v3.extract_sql("  ")[1] == "empty"


# 3. deadline path writes the zip and COLLECT_READY before the kill ---------------------------------------------------
class SlowAfterModel(FakeHooks):
    """Holds the main thread after ge4b so that the watchdog reaches the hard deadline. hard_kill only records, it does not kill."""
    zip_path = None

    def after_model(self, path):
        time.sleep(14)

    def hard_kill(self):
        out = Path(self.zip_path).parent
        self.at_kill = {"zip_exists": Path(self.zip_path).exists()}
        if Path(self.zip_path).exists():
            with zipfile.ZipFile(self.zip_path) as z:
                self.at_kill["names"] = z.namelist()
                rj = [n for n in z.namelist() if n.endswith("/run.json")]
                self.at_kill["status"] = json.loads(z.read(rj[0]))["status"] if rj else None
        ready = list(out.rglob("COLLECT_READY"))
        self.at_kill["ready"] = json.loads(ready[0].read_text()) if ready else None
        runs = sorted(out.rglob("05-runs/*/run.json"))
        self.run_dir = runs[0].parent if runs else None  # the base hook records the run.json it finds here
        super().hard_kill()


def test_deadline_path_produces_zip_and_collect_ready_before_kill(tmp_path):
    repo = make_repo(tmp_path)

    def mod(h):
        h["budget"].update(script_deadline_s=10, request_timeout_s=1, min_left_to_start_model_s=0.5, download_min_left_s=0.5)
        h["budget"]["models"]["ge4b"]["gen_s"] = 0.6

    hooks = SlowAfterModel(repo)
    hooks.zip_path = tmp_path / "out.zip"
    pilot, _ = make(repo, tmp_path, header_mod=mod, hooks=hooks)
    pilot.run_all()
    assert hooks.killed, "the watchdog never reached the hard deadline"
    k = hooks.at_kill
    assert k["zip_exists"], "no zip existed when the kill was issued"
    assert k["ready"]["pilot_verdict"] == "FAIL"
    assert hooks.kill_snapshot["pilot_verdict"]["verdict"] == "FAIL"
    assert k["ready"] and k["ready"]["deadline_hit"] is True and k["ready"]["sha256"]
    assert any(n.endswith("gen_ge4b.jsonl") for n in k["names"])
    assert k["status"] == "error: hard_deadline_killed"                      # run.json was rewritten before the zip
    final = json.loads(next((tmp_path / "replica" / "05-runs").glob("*/COLLECT_READY")).read_text())
    assert final["deadline_hit"] is True            # the later normal finish keeps the flag


def test_normal_path_zip_and_collect_ready_without_deadline_flag(tmp_path):
    repo = make_repo(tmp_path)
    pilot, _ = make(repo, tmp_path)
    pilot.run_all()
    ready = json.loads((pilot.out / "COLLECT_READY").read_text())
    assert ready["deadline_hit"] is False and Path(ready["zip"]).exists()
    with zipfile.ZipFile(ready["zip"]) as z:
        names = z.namelist()
    assert any(n.endswith("run.json") for n in names) and any(n.endswith("gen_g12b.jsonl") for n in names)
    assert not any(n.endswith("COLLECT_READY") for n in names)


# 4. generation budget stops cleanly, no error rows -------------------------------------------------------------------
def test_generation_budget_stops_cleanly_with_no_error_rows(tmp_path):
    repo = make_repo(tmp_path)
    log = tmp_path / "requests.log"

    def mod(h):
        h["budget"]["models"]["ge4b"]["gen_s"] = 1.0

    pilot, _ = make(repo, tmp_path, header_mod=mod, knobs={"ge4b": {"FAKE_DELAY_S": "0.25"}}, log=log)
    pilot.run_all()
    r = pilot.R["models"]["ge4b"]
    rows = read_rows(pilot.out / "gen_ge4b.jsonl")
    assert r["stopped_early"] == "model generation budget" and r["complete"] is False
    assert 0 < len(rows) < 40
    assert all("error" not in x for x in rows), "a budget stop must not create error rows"
    assert r["errors"] == 0
    served = [json.loads(x) for x in log.read_text().splitlines()]
    ge4b_requests = [x for x in served if int(x["qid"]) in {x2["question_id"] for x2 in rows}]
    assert len(ge4b_requests) >= len(rows)                                   # every request that started was recorded as a row
    assert pilot.R["models"]["g12b"]["complete"] is True                      # the next model still ran
    assert [x["question_id"] for x in read_rows(pilot.out / "gen_g12b.jsonl")] and len(read_rows(pilot.out / "gen_g12b.jsonl")) == 5


def test_full_run_rows_only_for_todo_and_provenance(tmp_path):
    repo = make_repo(tmp_path)
    pilot, hooks = make(repo, tmp_path)
    pilot.run_all()
    assert len(read_rows(pilot.out / "gen_ge4b.jsonl")) == 40 and len(read_rows(pilot.out / "gen_g12b.jsonl")) == 5
    assert not (pilot.out / "gen_q7b.jsonl").exists() and not (pilot.out / "gen_q14b.jsonl").exists()
    assert hooks.fetched.count("fake_q7b") == 0
    rj = json.loads((pilot.out / "run.json").read_text())
    assert rj["status"] == "ok"
    # the continuation 1 line, not only the 23 Nov line, is in run.json (B11)
    assert rj["config"]["approval_continuation"] == CONT and rj["metrics"]["approval_continuation"] == CONT
    assert rj["approval"] == FIRST
    assert "session" not in rj["metrics"], "R must not be written twice into run.metrics"
    assert rj["metrics"]["models"]["ge4b"]["complete"] is True and rj["metrics"]["run_order"] == ["q7b", "q14b", "ge4b", "g12b"]


# 5. dry-run cell blocked, builder gates ------------------------------------------------------------------------------
def test_dry_run_builds_without_review_files_and_cell_is_blocked(tmp_path):
    repo = make_repo(tmp_path, approval=False, reviews=False)
    with pytest.raises(SystemExit):
        builder.build(repo, tmp_path / "real", dry_run=False)               # no reviews, no approval: refused
    header, out = build_header(repo, tmp_path, dry_run=True)
    assert header["dry_run"] is True and header["approval_continuation"] is None and header["approval_original"] is None
    assert set(header["missing_review_files"]) == set(builder.REVIEW_FILES)
    assert (out / "cell.txt").exists()
    assert "APPROVED-BY-HARI" not in __import__("base64").b64decode(header["files"]["04-review/approval.md"]["b64"]).decode()
    hooks = FakeHooks(repo)
    pilot_header, _ = build_header(repo, tmp_path / "x", dry_run=True)
    p2 = v3.Pilot({**pilot_header, "deadman_path": str(tmp_path / "d.json")}, hooks, work=tmp_path / "w2", root=tmp_path / "r2", zip_path=tmp_path / "z2.zip")
    with pytest.raises(SystemExit, match="dry run"):
        p2.run_all()
    assert not (tmp_path / "r2" / "05-runs").exists() and hooks.fetched == []


def test_real_build_blocked_without_continuation_approval(tmp_path):
    repo = make_repo(tmp_path, approval=False)
    with pytest.raises(SystemExit, match="continuation 1"):
        builder.build(repo, tmp_path / "o", dry_run=False)
    repo2 = make_repo(tmp_path / "b", approval=True, reviews=False)
    with pytest.raises(SystemExit, match="missing 04-review"):
        builder.build(repo2, tmp_path / "o2", dry_run=False)


def test_runner_refuses_header_without_matching_approval_line(tmp_path):
    repo = make_repo(tmp_path)
    for mod in (lambda h: h.update(approval_continuation=None),
                lambda h: h.update(approval_continuation="APPROVED-BY-HARI: 2026-11-25 10:00 IST continuation 12 x"),
                lambda h: h.update(approval_continuation="APPROVED-BY-HARI: 2026-11-25 10:00 IST continuation 1 not in file")):
        pilot, hooks = make(repo, tmp_path / str(id(mod)), header_mod=mod, reserve_ports=False)
        with pytest.raises(SystemExit, match="BLOCKED"):
            pilot.run_all()
        assert hooks.fetched == []


# 6. approval regex ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("line,ok", [
    ("APPROVED-BY-HARI: 2026-11-25 10:00 IST continuation 1 pilot d", True),
    ("APPROVED-BY-HARI: 2026-11-25 continuation-1", True),
    ("APPROVED-BY-HARI: 2026-11-25 Continuation_1.", True),
    ("APPROVED-BY-HARI: 2026-11-25 \"go, continuation 1\"", True),
    ("APPROVED-BY-HARI: 2026-11-25 continuation1", True),
    ("APPROVED-BY-HARI: 2026-11-25 continuation 10", False),
    ("APPROVED-BY-HARI: 2026-11-25 continuation-12 pilot", False),
    ("APPROVED-BY-HARI: 2026-11-25 continuation 11", False),
    ("APPROVED-BY-HARI: 2026-11-25 discontinuation 1", False),
    ("APPROVED-BY-HARI: 2026-11-25 continuation 2", False),
    ("APPROVED-BY-HARI: continuation 1 (no date)", False),
    ("approved-by-hari: 2026-11-25 continuation 1", True),   # re.I, same as expkit's first line matching style
    ("  APPROVED-BY-HARI: 2026-11-25 continuation 1", False),  # callers strip; the regex itself is anchored
    ("NOTE APPROVED-BY-HARI: 2026-11-25 continuation 1", False),
    (FIRST, False),
])
def test_approval_regex_cases(line, ok):
    assert bool(builder.APPROVAL_RE.match(line)) is ok
    assert bool(v3.CONT_APPROVAL_RE.match(line)) is ok


def test_runner_and_builder_regex_identical():
    assert builder.APPROVAL_RE.pattern == v3.CONT_APPROVAL_RE.pattern and builder.APPROVAL_RE.flags == v3.CONT_APPROVAL_RE.flags


# 7. fail closed on sha, pinned G-12B ---------------------------------------------------------------------------------
def test_etag_mismatch_fails_closed_and_next_model_still_runs(tmp_path):
    repo = make_repo(tmp_path)

    class BadEtag(FakeHooks):
        def head_etag(self, url):
            return "0" * 64 if "E4B" in url or "ge4b" in url else super().head_etag(url)

    pilot, _ = make(repo, tmp_path, hooks=BadEtag(repo))
    pilot.run_all()
    assert pilot.R["downloads"]["ge4b"]["status"] == "error" and "differs" in pilot.R["downloads"]["ge4b"]["error"]
    assert "dropped" in pilot.R["models"]["ge4b"] and not (pilot.out / "gen_ge4b.jsonl").exists()
    assert pilot.R["models"]["g12b"]["complete"] is True


def test_g12b_sha_must_equal_pilot_c_pinned_value(tmp_path):
    repo = make_repo(tmp_path)
    pilot, _ = make(repo, tmp_path, header_mod=lambda h: h["expected_sha256"].update(g12b="1" * 64))
    pilot.run_all()
    d = pilot.R["downloads"]["g12b"]
    assert d["status"] == "error" and d["sha_matches_pinned"] is False and d["sha_matches_hf_lfs_etag"] is True
    assert "dropped" in pilot.R["models"]["g12b"] and not (pilot.out / "gen_g12b.jsonl").exists()
    assert pilot.R["models"]["ge4b"]["complete"] is True


def test_no_reference_hash_fails_closed(tmp_path):
    repo = make_repo(tmp_path)

    class NoEtag(FakeHooks):
        def head_etag(self, url):
            return None

    pilot, _ = make(repo, tmp_path, hooks=NoEtag(repo), header_mod=lambda h: h["expected_sha256"].pop("ge4b"))
    pilot.run_all()
    assert pilot.R["downloads"]["ge4b"]["status"] == "error" and "no reference" in pilot.R["downloads"]["ge4b"]["error"]
    assert pilot.R["downloads"]["g12b"]["status"] == "ready"                 # pinned value alone is enough


def test_stale_reused_file_is_replaced(tmp_path):
    repo = make_repo(tmp_path)
    pilot, hooks = make(repo, tmp_path)
    (tmp_path / "work").mkdir(parents=True, exist_ok=True)
    (tmp_path / "work" / "gemma-4-E4B-it-Q4_K_M.gguf").write_bytes(b"partial garbage")
    pilot.run_all()
    d = pilot.R["downloads"]["ge4b"]
    assert d["status"] == "ready" and "reused_file_rejected_sha256" in d and "gemma-4-E4B-it-Q4_K_M.gguf" in hooks.fetched


def test_builder_pins_every_active_model_sha(tmp_path):
    repo = make_repo(tmp_path)
    header, _ = build_header(repo, tmp_path)
    assert set(header["expected_sha256"]) == {"ge4b", "g12b"}
    cfg = yaml.safe_load((repo / "configs" / "pilot_d.yaml").read_text())
    pj = repo / "05-runs" / "colab-pilot-c" / "out" / "pilot_out" / "pilot.json"
    d = json.loads(pj.read_text())
    d["downloads"].pop("g12b")
    pj.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="g12b"):
        builder.pinned_shas(repo, cfg, ["ge4b", "g12b"])


# 8. server lifecycle in finally --------------------------------------------------------------------------------------
class FailingSave(v3.Pilot):
    """Raises inside a worker thread of the first model after one row, i.e. after the server was started."""
    def save(self):
        r = self.R.get("models", {}).get("ge4b", {})
        if r.get("rows_so_far") == 1 and not getattr(self, "_raised", False):
            self._raised = True
            raise RuntimeError("injected failure after server start")
        super().save()


def test_server_and_smi_released_after_exception_and_next_model_binds_same_port(tmp_path):
    repo = make_repo(tmp_path)
    pilot, hooks = make(repo, tmp_path, pilot_cls=FailingSave)
    pilot.run_all()
    assert "error" in pilot.R["models"]["ge4b"] and "injected failure" in pilot.R["models"]["ge4b"]["error"]
    assert pilot.R["models"]["g12b"]["complete"] is True, "second model could not bind the port: the first server leaked"
    port = pilot.R["port"]
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1)             # nothing listens after the run
    assert not [t for t in threading.enumerate() if isinstance(t, v3.Smi) and t.is_alive()]


# 9. GPU memory baseline ----------------------------------------------------------------------------------------------
def test_gpu_memory_baseline_recorded_before_first_server_and_peak_is_net(tmp_path):
    repo = make_repo(tmp_path)

    class Smi500(FakeHooks):
        calls = 0

        def smi_fields(self):
            return "memory.used"

        def smi_sample(self, fields):
            Smi500.calls += 1
            return ["500"] if Smi500.calls <= 2 else ["2500"]             # call 1: first baseline, call 2: ge4b baseline, then the sampler

    pilot, _ = make(repo, tmp_path, hooks=Smi500(repo))
    pilot.run_all()
    assert pilot.R["gpu_mem_baseline_first_mib"] == 500
    r = pilot.R["models"]["ge4b"]
    assert r["gpu_mem_baseline_mib"] == 500 and r["peak_vram_mib"] == 2500 and r["peak_vram_net_of_baseline_mib"] == 2000


# 10. time budget -----------------------------------------------------------------------------------------------------
def test_real_pilot_d_config_schedule_fits_under_soft_deadline():
    cfg = yaml.safe_load((REAL / "configs" / "pilot_d.yaml").read_text())
    assert [m["id"] for m in cfg["models"]][2:] == ["ge4b", "g12b"], "ge4b must run before the g12b remainder"
    s = v3.worst_case_schedule(cfg["budget"], ["ge4b", "g12b"])
    assert s["ok"] and s["sum_s"] == 2480 and s["soft_deadline_s"] == 2520 and s["slack_s"] == 40
    assert cfg["budget"]["script_deadline_s"] <= 2880 < cfg["budget"]["runtime_wall_cap_s"]
    assert cfg["budget"]["cu_cap_pilot_d"] == 2.0 and cfg["budget"]["runtime_wall_cap_s"] == 3600


def test_schedule_not_ok_is_detected_and_builder_refuses(tmp_path):
    cfg = yaml.safe_load((REAL / "configs" / "pilot_d.yaml").read_text())
    B = {**cfg["budget"], "script_deadline_s": 2100}                          # the draft value: g12b first would not have fit either
    assert not v3.worst_case_schedule(B, ["ge4b", "g12b"])["ok"]
    B2 = {**cfg["budget"], "script_deadline_s": 2900}
    assert not v3.worst_case_schedule(B2, ["ge4b", "g12b"])["ok"]             # beyond 0.8 h
    repo = make_repo(tmp_path)
    p = repo / "configs" / "pilot_d.yaml"
    c = yaml.safe_load(p.read_text())
    c["budget"]["script_deadline_s"] = 30
    p.write_text(yaml.safe_dump(c, sort_keys=False))
    import subprocess
    # Refresh synthetic reviews for the deliberately changed fixture inputs.
    # Production verdicts are never edited by this CPU test.
    digest = builder.reviewed_inputs(repo)["sha256"]
    for name in builder.CRITIQUE_FILES:
        (repo / "04-review" / name).write_text(
            f"TEST FIXTURE ONLY\nREVIEWED-INPUTS-SHA256: {digest}\nVERDICT: PASS\n")
    subprocess.run(["git", "-C", str(repo), "commit", "-qam", "tight"], check=True)
    with pytest.raises(SystemExit, match="worst case schedule"):
        builder.build(repo, tmp_path / "o")


# 11. deadman and cell ------------------------------------------------------------------------------------------------
def test_deadman_cell_is_required_and_records_times(tmp_path):
    repo = make_repo(tmp_path)
    _, out = build_header(repo, tmp_path)
    d = (out / "deadman_cell.txt").read_text()
    compile(d, "deadman", "exec")
    assert "REQUIRED" in d and "OPTIONAL" not in d and "unassign_utc" in d and "armed_utc" in d and "deadman_armed.json" in d
    cell = (out / "cell.txt").read_text()
    compile(cell, "cell", "exec")
    assert "deadman" in cell


def test_deadman_warning_and_record(tmp_path):
    repo = make_repo(tmp_path)

    def mod(h):
        h["budget"]["watchdog_poll_s"] = 0.05

    pilot, _ = make(repo, tmp_path, header_mod=mod)
    pilot.t0 -= 119.9                                                         # the 120 s check fires on the first watchdog poll
    pilot.B["script_deadline_s"] = 100000
    pilot.run_all()
    assert pilot.R["deadman_armed_at_120s"] is False and pilot.R["deadman_armed_at_end"] is False


def test_replica_files_match_embedded_hashes(tmp_path):
    repo = make_repo(tmp_path)
    pilot, _ = make(repo, tmp_path)
    pilot.run_all()
    for rel, ent in pilot.H["files"].items():
        assert v3.sha256_file(tmp_path / "replica" / rel) == ent["sha256"]


# 9. round 2 fixes: T4 gate, pilot verdict, save race, ports --------------------------------------------------------------
class NamedGpuHooks(FakeHooks):
    gpu = "FakeGPU"
    smi_reading = "2500"      # faked nvidia-smi memory.used reading in MiB; the run is on the allocated GPU

    def gpu_name(self):
        return self.gpu

    def smi_fields(self):
        return "memory.used"

    def smi_sample(self, fields):
        if self.smi_reading == "ERR":
            raise RuntimeError("nvidia-smi not queryable")
        return [self.smi_reading]


def _gpu_hooks(repo, name):
    h = NamedGpuHooks(repo)
    h.gpu = name
    return h


def _require_gpu(h):
    h["budget"]["require_gpu"] = True


@pytest.mark.parametrize("name", ["NVIDIA A100-SXM4-40GB, 40960 MiB, 535.1", "NVIDIA L4, 23034 MiB, 535.1",
                                  "", "Tesla T4, 40960 MiB, 535.1", "Tesla T40, 15360 MiB, 535.1"])
def test_runner_refuses_non_t4_gpu_and_starts_nothing(tmp_path, name):
    repo = make_repo(tmp_path)
    hooks = _gpu_hooks(repo, name)
    pilot, _ = make(repo, tmp_path, header_mod=_require_gpu, hooks=hooks, reserve_ports=False)
    pilot.run_all()
    assert hooks.fetched == [], "a wrong GPU must not download anything"
    assert not list(pilot.out.glob("gen_*.jsonl")) and not list(pilot.out.glob("server_*.log"))
    ready = json.loads((pilot.out / "COLLECT_READY").read_text())
    assert "not a Tesla T4" in ready["refused"] and ready["pilot_verdict"] == "FAIL" and Path(ready["zip"]).exists()
    rj = json.loads((pilot.out / "run.json").read_text())
    assert rj["status"].startswith("pilot_fail") and rj["pilot_verdict"]["verdict"] == "FAIL"
    assert rj["metrics"]["gpu"] == name and rj["metrics"]["gpu_is_t4"] is False


def test_t4_run_passes_and_run_json_status_is_ok(tmp_path):
    repo = make_repo(tmp_path)
    hooks = _gpu_hooks(repo, "Tesla T4, 15360 MiB, 535.104.05")
    pilot, _ = make(repo, tmp_path, header_mod=_require_gpu, hooks=hooks)
    pilot.run_all()
    rj = json.loads((pilot.out / "run.json").read_text())
    assert rj["status"] == "ok" and rj["pilot_verdict"] == {"verdict": "PASS", "reasons": []}
    assert json.loads((pilot.out / "COLLECT_READY").read_text())["pilot_verdict"] == "PASS"


def test_pilot_verdict_fails_when_both_models_are_dropped(tmp_path):
    repo = make_repo(tmp_path)
    pilot, _ = make(repo, tmp_path, knobs={"ge4b": {"FAKE_EXIT_RC": "1"}, "g12b": {"FAKE_EXIT_RC": "1"}})
    pilot.run_all()
    rj = json.loads((pilot.out / "run.json").read_text())
    assert rj["status"].startswith("pilot_fail") and rj["pilot_verdict"]["verdict"] == "FAIL"
    assert any("ge4b" in r and "dropped" in r for r in rj["pilot_verdict"]["reasons"])
    assert any("g12b" in r and "dropped" in r for r in rj["pilot_verdict"]["reasons"])
    assert rj["metrics"]["checks"] == {}, "the old per model checks stay empty here, the verdict is what catches it"


def test_pilot_verdict_fails_on_one_error_row_and_on_short_rows(tmp_path):
    repo = make_repo(tmp_path)
    q = str(pilot_ids()[3])
    pilot, _ = make(repo, tmp_path, knobs={"ge4b": {"FAKE_FAIL_QIDS": q}})
    pilot.run_all()
    v = pilot.R["pilot_verdict"]
    assert v["verdict"] == "FAIL" and any(r.startswith("ge4b") and "1 errors" in r for r in v["reasons"])
    # budget stop: fewer rows than todo
    pilot2, _ = make(repo, tmp_path / "b", header_mod=lambda h: h["budget"]["models"]["ge4b"].update(gen_s=0.5), knobs={"ge4b": {"FAKE_DELAY_S": "0.25"}})
    pilot2.run_all()
    assert pilot2.R["pilot_verdict"]["verdict"] == "FAIL"


def test_pilot_verdict_fails_when_hard_deadline_was_hit(tmp_path):
    repo = make_repo(tmp_path)

    def mod(h):
        h["budget"].update(script_deadline_s=10, request_timeout_s=1, min_left_to_start_model_s=0.5, download_min_left_s=0.5)
        h["budget"]["models"]["ge4b"]["gen_s"] = 0.6

    hooks = SlowAfterModel(repo)
    hooks.zip_path = tmp_path / "out.zip"
    pilot, _ = make(repo, tmp_path, header_mod=mod, hooks=hooks)
    pilot.run_all()
    assert pilot.R["pilot_verdict"]["verdict"] == "FAIL" and "hard deadline hit" in pilot.R["pilot_verdict"]["reasons"]


def test_state_writer_cannot_mutate_during_save_encoding(tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    pilot, _ = make(repo, tmp_path, reserve_ports=False)
    pilot.out = tmp_path / "o"
    pilot.out.mkdir()
    encoding, release, attempted, mutated = (threading.Event() for _ in range(4))
    real = v3.json.dumps

    def paused(obj, *a, **k):
        if obj is pilot.R:
            encoding.set()
            assert release.wait(3)
        return real(obj, *a, **k)

    def mutate():
        attempted.set()
        pilot.update_state(deadman_armed_at_120s=False, deadline_note="concurrent write")
        mutated.set()

    monkeypatch.setattr(v3.json, "dumps", paused)
    saver = threading.Thread(target=pilot.save)
    saver.start()
    assert encoding.wait(3)
    writer = threading.Thread(target=mutate)
    writer.start()
    assert attempted.wait(3)
    try:
        assert not mutated.wait(0.1), "state writer bypassed the encoder lock"
    finally:
        release.set()
        saver.join(3)
        writer.join(3)
    assert not saver.is_alive() and not writer.is_alive()
    pilot.save()
    state = json.loads((pilot.out / "state.json").read_text())
    assert state["deadline_note"] == "concurrent write" and "save_skipped" not in state


def test_save_survives_concurrent_mutation(tmp_path):
    repo = make_repo(tmp_path)
    pilot, _ = make(repo, tmp_path, reserve_ports=False)
    pilot.out = tmp_path / "o"
    pilot.out.mkdir()
    pilot.R["downloads"] = {"x": {}}
    stop = threading.Event()

    def mutate():
        i = 0
        while not stop.is_set():
            with pilot.lock:
                pilot.R["downloads"]["x"][f"k{i}"] = i
                i += 1
                if i > 100:
                    pilot.R["downloads"]["x"].clear()
                    i = 0
            time.sleep(0.0001)

    t = threading.Thread(target=mutate)
    t.start()
    try:
        for _ in range(100):
            pilot.save()
    finally:
        stop.set()
        t.join()
    assert json.loads((pilot.out / "state.json").read_text())["downloads"]


def test_each_model_gets_its_own_port_record_and_exited_server_is_restarted_once(tmp_path):
    repo = make_repo(tmp_path)

    class ExitFirst(FakeHooks):
        n = 0

        def server_cmd(self, eng, model, path, port, help_flags):
            cmd = super().server_cmd(eng, model, path, port, help_flags)
            ExitFirst.n += 1
            if ExitFirst.n == 1:                    # the first server start for ge4b dies at once, like a bind failure
                cmd = ["env", "FAKE_EXIT_RC=1", *cmd[1:]]
            return cmd

    pilot, _ = make(repo, tmp_path, hooks=ExitFirst(repo))
    pilot.run_all()
    r = pilot.R["models"]["ge4b"]
    assert r["complete"] is True and r["server_restarted_after_exit_rc"] == 1
    assert r["port"] != pilot.R["ports_used"]["ge4b"]["port"] or len(pilot.H["ports"]) == 1
    assert set(pilot.R["ports_used"]) == {"ge4b", "g12b"} and pilot.R["models"]["g12b"]["port"]
    assert pilot.R["pilot_verdict"]["verdict"] == "PASS"


def test_fatal_before_generation_is_failed_in_collected_run(tmp_path, monkeypatch):
    repo = make_repo(tmp_path)

    class BrokenEngine(FakeHooks):
        def prepare_engine(self, pilot):
            raise RuntimeError("injected engine setup failure")

    monkeypatch.setattr(v3, "find_free_port", lambda candidates: (18080, []))
    pilot, hooks = make(repo, tmp_path, hooks=BrokenEngine(repo), reserve_ports=False)
    with pytest.raises(RuntimeError, match="engine setup"):
        pilot.run_all()
    rec = json.loads((pilot.out / "run.json").read_text())
    assert rec["pilot_verdict"]["verdict"] == "FAIL"
    assert "fatal error" in rec["pilot_verdict"]["reasons"]
    assert "injected engine" in rec["metrics"]["fatal"]
    assert rec["status"].startswith("pilot_fail")
    ready = json.loads((pilot.out / "COLLECT_READY").read_text())
    assert ready["pilot_verdict"] == "FAIL" and hooks.pkilled
    with zipfile.ZipFile(ready["zip"]) as z:
        saved = json.loads(z.read(next(n for n in z.namelist() if n.endswith('/run.json'))))
    assert saved["pilot_verdict"] == rec["pilot_verdict"]
    assert pilot.stop_all.is_set()


def test_pilot_verdict_cannot_pass_with_empty_or_inconsistent_work(tmp_path):
    repo = make_repo(tmp_path)
    pilot, _ = make(repo, tmp_path, reserve_ports=False)
    pilot.update_state(finished=True, gpu_is_t4=True)
    for mid, n in (("ge4b", 40), ("g12b", 5)):
        pilot.set_model(mid, {"rows": n, "todo": n, "complete": True, "errors": 0})
    assert pilot.pilot_verdict()["verdict"] == "PASS"
    pilot.R["models"]["ge4b"].update(rows=0, todo=0)
    assert pilot.pilot_verdict()["verdict"] == "FAIL"
    pilot.H["active_models"] = []
    assert "active models differ from resume work" in pilot.pilot_verdict()["reasons"]


def test_killed_server_is_reaped_before_next_model(tmp_path, monkeypatch):
    from types import SimpleNamespace
    repo = make_repo(tmp_path)
    pilot, _ = make(repo, tmp_path, reserve_ports=False)
    pilot.out = tmp_path / "out"
    pilot.out.mkdir()
    pilot.DL["ge4b"] = {"status": "ready", "path": "unused", "size": 1, "sha256": "fixture"}
    events = []

    class StubbornServer:
        def poll(self):
            return None
        def terminate(self):
            events.append("terminate")
        def kill(self):
            events.append("kill")
        def wait(self, timeout):
            events.append("wait")
            if events == ["terminate", "wait"]:
                raise v3.subprocess.TimeoutExpired("fake", timeout)
            return -9

    monkeypatch.setattr(v3.subprocess, "Popen", lambda *a, **k: StubbornServer())
    monkeypatch.setattr(v3, "Smi", lambda *a: SimpleNamespace(start=lambda: None, is_alive=lambda: False, peak=0))
    model = next(m for m in pilot.H["models"] if m["id"] == "ge4b")
    pilot.B["models"]["ge4b"]["load_s"] = 0
    sub = [{"question_id": 1, "prompt": "QID=1"}]
    res = pilot.run_model(model, sub, 0, sub, {"help_flags": {}}, {}, pilot.H["ports"][0])
    assert "dropped" in res and events == ["terminate", "wait", "kill", "wait"]


# 10. GPU execution check (port of the exp 2 kaggle_runner check, deviation 10) ----------------------------------------------
def _gpu_check_run(tmp_path, reading, poll_s=0.0):
    repo = make_repo(tmp_path)
    hooks = _gpu_hooks(repo, "Tesla T4, 15360 MiB, 535.104.05")
    hooks.smi_reading = reading
    pilot, _ = make(repo, tmp_path, header_mod=_require_gpu, hooks=hooks)
    orig = pilot.gpu_execution_check
    pilot.gpu_execution_check = lambda poll_s_=poll_s: orig(poll_s=poll_s_)
    pilot.run_all()
    return pilot, json.loads((pilot.out / "run.json").read_text())


def test_gpu_check_pass_records_the_reading_in_run_json(tmp_path):
    pilot, rj = _gpu_check_run(tmp_path, "2500")
    for mid in pilot.H["active_models"]:
        chk = rj["metrics"]["models"][mid]["gpu_check"]
        assert chk["passed"] is True and chk["memory_used_mib"] == 2500 and chk["readings"] == [2500]
    assert rj["status"] == "ok" and rj["pilot_verdict"]["verdict"] == "PASS"


@pytest.mark.parametrize("reading", ["0", "ERR"])
def test_gpu_check_zero_or_unreadable_memory_fails_fast_before_any_request(tmp_path, reading):
    pilot, rj = _gpu_check_run(tmp_path, reading)
    first = pilot.H["active_models"][0]
    r = rj["metrics"]["models"][first]
    assert r["gpu_check"]["passed"] is False and r["gpu_check"]["memory_used_mib"] in (0, None)
    assert "gpu execution check failed" in r["dropped"]
    assert not (pilot.out / f"gen_{first}.jsonl").exists(), "no model request or output file before the check"
    assert rj["pilot_verdict"]["verdict"] == "FAIL" and rj["status"].startswith("pilot_fail")
    assert any("dropped" in x for x in rj["pilot_verdict"]["reasons"])


def test_gpu_check_retries_for_a_late_driver_report_then_passes(tmp_path):
    repo = make_repo(tmp_path)
    hooks = _gpu_hooks(repo, "Tesla T4, 15360 MiB, 535.104.05")
    pilot, _ = make(repo, tmp_path, header_mod=_require_gpu, hooks=hooks)
    seq = iter([0, None, 1800])
    pilot.gpu_mem_used = lambda: next(seq)
    chk = pilot.gpu_execution_check(poll_s=30)
    assert chk["passed"] is True and chk["readings"] == [0, None, 1800] and chk["memory_used_mib"] == 1800


def test_gpu_check_with_a_fake_nvidia_smi_on_path(tmp_path, monkeypatch):
    """The real Hooks.smi_sample path against a fake nvidia-smi executable, pass and fail."""
    import os
    import stat
    repo = make_repo(tmp_path)
    for reading, expect in (("3100", True), ("0", False)):
        bindir = tmp_path / f"bin{reading}"
        bindir.mkdir()
        exe = bindir / "nvidia-smi"
        exe.write_text(f"#!/bin/sh\necho {reading}\n")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
        pilot, _ = make(repo, tmp_path / reading, header_mod=_require_gpu, hooks=FakeHooks(repo))
        pilot.smi_fields = "memory.used"
        pilot.hooks.smi_sample = v3.Hooks.smi_sample.__get__(pilot.hooks)
        chk = pilot.gpu_execution_check(poll_s=0)
        assert chk["passed"] is expect and chk["memory_used_mib"] == int(reading)

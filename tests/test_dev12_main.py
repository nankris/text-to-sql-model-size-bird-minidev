"""Deviation 12 CPU checks: per model output limit and slot size, Kaggle only job selection. No GPU, no network."""
import inspect
import json
import time
from pathlib import Path

import pytest

import build_kaggle
import kaggle_runner
import select_kaggle_main_dev12 as dev12
from kaggle_runner import body_for, generate, model_limits

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT / "configs/kaggle_redesign.json").read_text())


def rates():
    return json.loads((ROOT / "03-plan/main-launch-projection-20261201.json").read_text())["rates"]


def d1_ids():
    return json.loads((ROOT / "03-plan/main-d1-ids-n100.json").read_text())["question_ids"]


def d3_rows():
    return [json.loads(x) for x in (ROOT / "data/d3_subset200.jsonl").read_text().splitlines()]


def model(cfg, mid):
    return next(m for m in cfg["models"] if m["id"] == mid)


def test_only_ge4b_has_a_larger_limit_and_slot():
    cfg = config()
    assert model_limits(cfg, model(cfg, "ge4b")) == (4096, 12288)
    for mid in ("q7b", "q14b", "g12b", "q3b"):
        assert model_limits(cfg, model(cfg, mid)) == (2048, 8192)
    assert cfg["engine"]["max_new_tokens"] == 2048


def test_ge4b_request_body_and_context_reserve_use_model_limits(tmp_path):
    cfg = config()
    mx, slot = model_limits(cfg, model(cfg, "ge4b"))
    cfg = dict(cfg, engine=dict(cfg["engine"], max_new_tokens=mx), slot_ctx=slot, request_timeout_s=1)
    seen = []
    def post(path, body):
        seen.append(body)
        tokens = dict(long=5670, short=3000, huge=8300)[body["messages"][0]["content"]]
        return dict(choices=[dict(message=dict(content="```sql\nSELECT 1\n```"), finish_reason="stop")],
                    usage=dict(prompt_tokens=tokens, completion_tokens=5))
    items = [dict(question_id=i, db_id="x", prompt=p) for i, p in enumerate(("long", "short", "huge"))]
    rows = {r["question_id"]: r for r in generate(items, cfg, post, tmp_path / "o.jsonl", time.monotonic() + 10)}
    assert all(b["max_tokens"] == 4096 for b in seen)
    assert "error" not in rows[0] and "error" not in rows[1]          # 5670 + 4096 <= 12288
    assert rows[2]["error"] == "ContextReserveExceeded"               # 8300 + 4096 > 12288


def test_default_models_keep_the_registered_8192_reserve(tmp_path):
    cfg = dict(config(), request_timeout_s=1)
    post = lambda path, body: dict(choices=[dict(message=dict(content="x"), finish_reason="stop")],
                                   usage=dict(prompt_tokens=6200, completion_tokens=1))
    rows = generate([dict(question_id=1, db_id="x", prompt="p")], cfg, post, tmp_path / "o.jsonl", time.monotonic() + 10)
    assert rows[0]["error"] == "ContextReserveExceeded"


def test_runner_sets_context_from_slot_and_streams():
    src = inspect.getsource(kaggle_runner.run_job)
    assert 'str(cfg["slot_ctx"]*cfg["streams"])' in src
    assert "8192*cfg" not in src
    assert src.index("model_limits(cfg, model)") < src.index("gpu_execution_check(")


@pytest.mark.parametrize("change", [dict(max_new_tokens=8192, slot_ctx=16384), dict(max_new_tokens=4096, slot_ctx=8192),
                                    dict(max_new_tokens=1024, slot_ctx=8192), dict(max_new_tokens=4096, slot_ctx=12289),
                                    dict(max_new_tokens=4096)])
def test_builder_refuses_unsafe_model_limits(change):
    cfg = config()
    model(cfg, "ge4b").update(change)
    if "slot_ctx" not in change:
        model(cfg, "ge4b").pop("slot_ctx")
    with pytest.raises(ValueError):
        build_kaggle.check_model_limits(cfg)


def test_builder_accepts_the_committed_limits():
    build_kaggle.check_model_limits(config())


def test_ge4b_timing_bound_and_expected_arithmetic():
    r = dev12.ge4b_rates(13.87, 4096)
    assert r["bound"] == pytest.approx(13.87 + 22 / 40 * 3072 / 33.85 / 2)
    assert r["expected"] == pytest.approx(13.87 + 22 / 40 * 1024 / 33.85 / 2)
    assert r["bound"] > r["expected"] > 13.87


def test_selection_is_kaggle_only_four_models_d1_first_each_job_under_six_billed_hours():
    result = dev12.select(config(), rates(), d1_ids(), d3_rows(), weekly_remaining_h=21.6, experiment_used_h=8.05)
    assert result["outcome"] == "PROPOSED_MAIN"
    jobs = list(result["jobs"].values())
    assert [(j["model"], j["dataset"]) for j in jobs][:4] == [("ge4b", "d1"), ("q7b", "d1"), ("q14b", "d1"), ("g12b", "d1")]
    assert all(j["dataset"] == "d3" for j in jobs[4:]) and {j["model"] for j in jobs[4:]} == {"q7b", "q14b", "g12b"}
    assert all(j["quota_h"] < 6 and j["wall_cap_s"] <= config()["job_wall_cap_s"] for j in jobs)
    for j in jobs[:4]:
        assert j["ids"] == d1_ids()
    assert "colab" not in json.dumps(result).lower()


def test_selection_fits_quota_and_envelope_with_headroom():
    result = dev12.select(config(), rates(), d1_ids(), d3_rows(), weekly_remaining_h=21.6, experiment_used_h=8.05)
    used = 8.05 + sum(j["expected_billed_h"] for j in result["jobs"].values())
    assert used <= 24 and 21.6 - sum(j["expected_billed_h"] for j in result["jobs"].values()) >= 6
    assert all(row["admitted"] for row in result["simulation"])


def test_full_design_does_not_fit_and_cut_order_is_fixed():
    result = dev12.select(config(), rates(), d1_ids(), d3_rows(), weekly_remaining_h=21.6, experiment_used_h=8.05)
    assert [t["candidate"] for t in result["trials"]] == ["C1", "C2", "C3", "C4"]
    assert [t["fits"] for t in result["trials"]] == [False, False, False, True]
    assert result["candidate"] == "C4" and result["d3_n"] == dict(q7b=150, q14b=150, g12b=100)


def test_conservative_used_hours_stop_instead_of_cutting_further():
    result = dev12.select(config(), rates(), d1_ids(), d3_rows(), weekly_remaining_h=21.6, experiment_used_h=8.66)
    assert result["outcome"] == "STOP_REPORT_PILOT_ONLY" and result["jobs"] == {}


def test_d3_subsets_are_deterministic_stratified_and_inside_the_registered_200():
    rows = d3_rows()
    all_ids = {r["question_id"] for r in rows}
    a = dev12.build_jobs(config(), rates(), d1_ids(), rows, dict(q7b=150, q14b=150, g12b=100))
    b = dev12.build_jobs(config(), rates(), d1_ids(), rows, dict(q7b=150, q14b=150, g12b=100))
    assert [j["ids"] for j in a] == [j["ids"] for j in b]
    d3 = {j["model"]: j["ids"] for j in a if j["dataset"] == "d3"}
    assert [len(d3[m]) for m in ("q7b", "q14b", "g12b")] == [150, 150, 100]
    assert all(set(ids) <= all_ids for ids in d3.values())


def test_build_accepts_per_job_room_and_refuses_a_job_above_its_room(tmp_path):
    result = dev12.select(config(), rates(), d1_ids(), d3_rows(), weekly_remaining_h=21.6, experiment_used_h=8.05)
    assert all(j["quota_h"] <= j["admit_room_h"] for j in result["jobs"].values())
    src = inspect.getsource(build_kaggle.build)
    assert "admit_room_h" in src and "selection[\"available_gpu_h\"]" in src


def test_d3_subsets_are_nested_so_every_registered_pair_shares_its_ids():
    jobs = dev12.build_jobs(config(), rates(), d1_ids(), d3_rows(), dict(q7b=150, q14b=150, g12b=100))
    d3 = {j["model"]: set(j["ids"]) for j in jobs if j["dataset"] == "d3"}
    assert d3["q7b"] == d3["q14b"] and d3["g12b"] <= d3["q14b"]


def test_committed_selection_matches_a_fresh_run_of_the_selector():
    committed = json.loads((ROOT / "03-plan/redesign-20261128-main-selection.json").read_text())
    fresh = dev12.select(config(), rates(), d1_ids(), d3_rows(), weekly_remaining_h=21.6, experiment_used_h=8.05)
    assert committed["jobs"] == json.loads(json.dumps(fresh["jobs"]))
    assert committed["candidate"] == "C4"


def test_proposal_main_pack_builds_from_the_committed_selection(tmp_path):
    import zipfile
    sel = json.loads((ROOT / "03-plan/redesign-20261128-main-selection.json").read_text())
    assert sel["pilot_config_sha256"] == build_kaggle.sha((ROOT / "configs/kaggle_redesign.json").read_bytes())
    manifest = build_kaggle.build(ROOT, tmp_path / "k", proposal=True, main=True)
    kernels = sorted(p.name for p in (tmp_path / "k").glob("kernel*.py"))
    assert kernels == [f"kernel_main_{i:03d}.py" for i in range(7)]
    jobs = json.loads(zipfile.ZipFile(tmp_path / "k/experiment.zip").read("jobs.json"))
    assert [(j["model"], j["dataset"], len(j["ids"])) for j in jobs.values()] == [
        ("ge4b", "d1", 100), ("q7b", "d1", 100), ("q14b", "d1", 100), ("g12b", "d1", 100),
        ("q7b", "d3", 150), ("q14b", "d3", 150), ("g12b", "d3", 100)]
    assert manifest["proposal_only"] is True

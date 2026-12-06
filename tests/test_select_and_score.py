"""Tests for the mechanical main run selection (src/select_main_run.py) and the scoring guards (src/pilot_score.py). CPU only."""
import json
import sys
from pathlib import Path

import pytest

import pilot_score
import select_main_run as sel

CLEAN = {"b0_before_allocation": 187.44, "b1_at_deletion": 186.5, "b2_after_settle": 186.4, "panel_cu_per_h_start": 1.0, "panel_cu_per_h_end": 1.0,
         "other_sessions_at_allocation": 0, "other_sessions_at_deletion": 0, "allocation_to_deletion_s": 3300}


def test_clean_reading_uses_max_of_panel_and_balance_delta():
    r = sel.determine_rate_and_spend(CLEAN)
    delta = (187.44 - 186.4) / (3300 / 3600)
    assert r["clean"] and r["rate"] == round(max(1.0, delta), 3) and r["spent"] == round(192.01 - 186.4, 2)


@pytest.mark.parametrize("change,why", [
    ({"b0_before_allocation": None}, "missing"),
    ({"panel_cu_per_h_end": None}, "missing"),
    ({"other_sessions_at_deletion": 1}, "another Colab session"),
    ({"other_sessions_at_allocation": 2}, "another Colab session"),
    ({"b2_after_settle": 187.9}, "non increasing"),
    ({"allocation_to_deletion_s": 0}, "non positive"),
])
def test_unclean_reading_falls_back_to_plan_rate(change, why):
    r = sel.determine_rate_and_spend({**CLEAN, **change})
    assert not r["clean"] and r["rate"] == 2.0 and any(why in w for w in r["why_not_clean"])


def test_no_measurement_at_all_is_plan_rate_and_spend_upper_bound():
    r = sel.determine_rate_and_spend(None)
    assert r["rate"] == 2.0 and r["spent"] == pytest.approx(6.57) and not r["clean"]


def test_unclean_but_balance_known_still_charges_all_displayed_loss():
    r = sel.determine_rate_and_spend({**CLEAN, "other_sessions_at_deletion": 1})
    # unclean: R = max(2.0, panels) = 2.0, and S also charges 4.57 + R x allocation hours (3300 s)
    assert r["rate"] == 2.0 and r["spent"] == round(max(192.01 - 186.4, 4.57 + 2.0 * 3300 / 3600), 2)


def test_selection_is_largest_n_of_first_fitting_roster_and_never_invents_n():
    for rate in (0.5, 0.8, 1.0, 1.05, 1.09, 1.1, 1.2, 1.5, 2.0):
        d = sel.select(rate, 5.6, None)
        for t in d["tried"]:
            assert t["n"] in (500, 400, 300)
        if d["outcome"] == "SELECTED":
            assert d["n"] in (500, 400, 300) and d["projected_total_cu"] <= 17.0
            # nothing earlier in the order fits
            earlier = d["tried"][:-1]
            assert all(not t["fits_17"] for t in earlier)
            assert "q7b" in d["models"] and "q14b" in d["models"] and "g12b" in d["models"]   # D3 models never dropped
        else:
            assert d["outcome"] == "STOP_REPORT_PILOT_ONLY"
            assert len(d["tried"]) == 9 and all(not t["fits_17"] for t in d["tried"])


def test_three_models_at_300_over_17_cu_stops_and_asks_hari():
    d = sel.select(2.0, 6.57, None)
    assert d["outcome"] == "STOP_REPORT_PILOT_ONLY" and "ask Hari" in d["action"] and "D3 is not dropped" in d["action"]
    last = d["tried"][-1]
    assert last["roster"].startswith("three") and last["n"] == 300 and not last["fits_17"]


def test_low_rate_selects_five_core_largest_n_first():
    d = sel.select(0.4, 5.0, None)
    assert d["outcome"] == "SELECTED" and d["roster"] == "five core" and d["n"] == 500


def test_roster_cut_order_is_ge4b_then_q3b():
    names = list(sel.ROSTERS)
    assert sel.ROSTERS[names[1]] == tuple(m for m in sel.ROSTERS[names[0]] if m != "ge4b")
    assert sel.ROSTERS[names[2]] == tuple(m for m in sel.ROSTERS[names[1]] if m != "q3b")


def test_q3b_always_pessimistic_and_ge4b_fallback_or_measured():
    assert sel.s_per_q("selection")["q3b"] == 12.7 and sel.s_per_q("selection")["ge4b"] == 24.83
    assert sel.s_per_q("selection", 9.0)["ge4b"] == 9.0


def test_ge4b_time_needs_30_ok_rows_and_skips_first_two():
    rows = [{"wall_s": 100.0}, {"wall_s": 100.0}] + [{"wall_s": 20.0}] * 28
    assert sel.ge4b_steady_s_per_q(rows) == 10.0
    assert sel.ge4b_steady_s_per_q(rows[:29]) is None
    assert sel.ge4b_steady_s_per_q(rows[:31] + [{"wall_s": 1.0, "error": 1}] * 5) > sel.ge4b_steady_s_per_q(rows[:31])   # errors are kept


def test_decision_does_not_read_correctness_fields(tmp_path):
    rows = [{"wall_s": 20.0, "reply": "SELECT 1", "sql": "x", "correct": 1}] * 40
    f = tmp_path / "g.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "sel.json"
    rc = sel.main(["--ge4b-gen", str(f), "--out", str(out)])
    assert rc == 4 and json.loads(out.read_text())["outcome"] == "STOP_REPORT_PILOT_ONLY"   # no measurements: plan rate 2.0
    src = Path(sel.__file__).read_text()
    assert "correct" not in src.split('"""', 2)[2].replace("never reads a correctness", "")  # code body has no correctness access


def test_hours_include_d3_and_a0_speed_blocks_are_reported_separately():
    spq = sel.s_per_q("selection")
    h3 = sel.hours(sel.ROSTERS["three (G-E4B and Q-3B cut)"], 300, spq)
    gen_h = (300 * (12.7 + 26.06 + 24.83) + 200 * (12.7 + 26.06 + 24.83)) / 3600 * sel.SPEED_MARGIN
    assert h3["gen_h"] == pytest.approx(gen_h, abs=1e-3) and h3["sessions"] >= 2
    assert sel.a0_hours(spq, True) > sel.a0_hours(spq, False) > 0
    assert sel.speed_block_hours(sel.ROSTERS["five core"], spq, True) > sel.speed_block_hours(sel.ROSTERS["three (G-E4B and Q-3B cut)"], spq, True)


# scoring guards ------------------------------------------------------------------------------------------------------
def test_check_db_files_asserts_all_11(tmp_path):
    gold = {i: {"db_id": f"db{i % 11}"} for i in range(100)}
    for d in range(11):
        (tmp_path / f"db{d}").mkdir()
        (tmp_path / f"db{d}" / f"db{d}.sqlite").write_text("")
    assert len(pilot_score.check_db_files(tmp_path, gold)) == 11
    (tmp_path / "db3" / "db3.sqlite").unlink()
    with pytest.raises(AssertionError, match="db3"):
        pilot_score.check_db_files(tmp_path, gold)
    with pytest.raises(AssertionError, match="expected 11"):
        pilot_score.check_db_files(tmp_path, {1: {"db_id": "a"}})


def test_real_db_root_has_all_11_databases_if_present():
    if not pilot_score.DB_ROOT.exists():
        pytest.skip("BIRD databases are not on this machine")
    assert pilot_score.DB_ROOT.parts[-2:] == ("MINIDEV", "dev_databases")
    assert len(pilot_score.check_db_files(pilot_score.DB_ROOT, pilot_score.load_gold())) == 11


def test_pilot_score_does_not_label_run_with_pilot_d_yaml():
    src = Path(pilot_score.__file__).read_text()
    code = src.split('"""', 2)[2]
    assert 'ROOT / "configs" / "pilot_d.yaml"' not in code


# round 2 (skeptic M3, M4) ---------------------------------------------------------------------------------------------
def test_top_up_between_pilot_c_and_d_cannot_hide_pilot_d_spend():
    m = {**CLEAN, "b0_before_allocation": 290.0, "b1_at_deletion": 289.1, "b2_after_settle": 289.0, "panel_cu_per_h_start": 1.0,
         "panel_cu_per_h_end": 1.0, "allocation_to_deletion_s": 3600}
    r = sel.determine_rate_and_spend(m)
    assert r["clean"] and r["rate"] == 1.0 and r["spent"] >= 5.57     # the old rule gave 4.57 and selected a plan costing 17.17 CU
    assert r["spent"] == 5.57 and sel.select(r["rate"], r["spent"], None)["outcome"] == "SELECTED"
    d = sel.select(r["rate"], r["spent"], None)
    assert d["projected_total_cu"] <= 17.0 and d["roster"].startswith("three")


def test_spend_never_below_4_57_plus_balance_drop_or_rate_times_hours():
    for b0, b2 in ((187.44, 186.4), (250.0, 249.0), (500.0, 499.5), (192.01, 191.0)):
        m = {**CLEAN, "b0_before_allocation": b0, "b1_at_deletion": b2 + 0.05, "b2_after_settle": b2}
        r = sel.determine_rate_and_spend(m)
        assert r["spent"] >= round(4.57 + (b0 - b2), 2) - 0.005
        if r["clean"]:
            assert r["spent"] >= round(4.57 + r["rate"] * 3300 / 3600, 2) - 0.005


def test_zero_panel_reading_is_not_clean_and_falls_back():
    m = {**CLEAN, "panel_cu_per_h_start": 0, "panel_cu_per_h_end": 0}
    r = sel.determine_rate_and_spend(m)
    assert not r["clean"] and r["rate"] == 2.0 and any("plausible T4 range" in w for w in r["why_not_clean"])


@pytest.mark.parametrize("panel", [0.1, 0.49, 5.01, 20.0])
def test_panel_outside_plausible_range_is_not_clean(panel):
    r = sel.determine_rate_and_spend({**CLEAN, "panel_cu_per_h_start": panel})
    assert not r["clean"] and r["rate"] == max(2.0, panel, 1.0)


def test_inflated_allocation_duration_is_not_clean_and_charged():
    m = {**CLEAN, "panel_cu_per_h_start": 0, "panel_cu_per_h_end": 0, "allocation_to_deletion_s": 36000}
    r = sel.determine_rate_and_spend(m)
    assert not r["clean"] and r["rate"] == 2.0 and any("wall cap" in w for w in r["why_not_clean"])
    assert r["spent"] >= 4.57 + 2.0 * 10                      # the stated duration is charged, so the plan stops rather than picks the largest roster
    assert sel.select(r["rate"], r["spent"], None)["outcome"] == "STOP_REPORT_PILOT_ONLY"


def test_allocation_at_cap_plus_margin_is_still_clean_but_not_beyond():
    assert sel.determine_rate_and_spend({**CLEAN, "allocation_to_deletion_s": 4200, "b2_after_settle": 185.5})["clean"]
    assert not sel.determine_rate_and_spend({**CLEAN, "allocation_to_deletion_s": 4201, "b2_after_settle": 185.5})["clean"]


def test_balance_delta_must_agree_with_panel_within_factor_2():
    big_panel = sel.determine_rate_and_spend({**CLEAN, "panel_cu_per_h_start": 4.5, "panel_cu_per_h_end": 4.5})
    assert not big_panel["clean"] and any("disagrees with the panel" in w for w in big_panel["why_not_clean"]) and big_panel["rate"] == 4.5
    tiny_delta = sel.determine_rate_and_spend({**CLEAN, "b1_at_deletion": 187.44, "b2_after_settle": 187.4})
    assert not tiny_delta["clean"] and tiny_delta["rate"] == 2.0


def test_non_numeric_field_counts_as_missing():
    r = sel.determine_rate_and_spend({**CLEAN, "panel_cu_per_h_start": "could not read"})
    assert not r["clean"] and r["rate"] == 2.0 and "missing panel_cu_per_h_start" in r["why_not_clean"]


def test_ge4b_timeouts_stay_in_the_mean():
    ok = [{"wall_s": 20.0}] * 30
    slow = [{"wall_s": 0.5, "error": 1}] * 10                  # a timed out row may carry a short or missing wall_s: counted at 240 s
    biased = sel.ge4b_steady_s_per_q(ok)
    assert biased == 10.0
    with_to = sel.ge4b_steady_s_per_q(ok + slow)
    assert with_to == round((28 * 20.0 + 10 * 240.0) / 2 / 38, 2) and with_to > sel.GE4B_BOUNDS[0]
    assert sel.ge4b_steady_s_per_q(ok + [{"error": 1}] * 10) == with_to
    # the plan's pessimistic bound is reached through the normal rule: this mean exceeds it
    assert with_to > 24.83 * 0.5 and sel.select(0.9, 5.57, with_to)["roster"] != "five core"


def test_selection_with_unmeasured_error_rows_cannot_pick_five_core_at_09():
    ok = [{"wall_s": 20.0}] * 30
    g = sel.ge4b_steady_s_per_q(ok + [{"wall_s": 240.0, "error": 1}] * 10)
    assert sel.select(0.9, 5.57, g)["roster"] != "five core"


def test_pilot_score_refuses_unless_selection_files_are_committed(tmp_path):
    import subprocess
    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), *a], capture_output=True, text=True, check=True)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "03-plan").mkdir()
    with pytest.raises(SystemExit, match="does not exist"):
        pilot_score.require_selection_committed(tmp_path)
    for rel in pilot_score.SELECTION_FILES:
        (tmp_path / rel).write_text("{}")
    with pytest.raises(SystemExit, match="not committed"):
        pilot_score.require_selection_committed(tmp_path)
    git("add", "-A")
    git("commit", "-q", "-m", "x")
    got = pilot_score.require_selection_committed(tmp_path)
    assert set(got) == set(pilot_score.SELECTION_FILES) and all(len(v) == 64 for v in got.values())
    (tmp_path / pilot_score.SELECTION_FILES[0]).write_text('{"a": 1}')
    with pytest.raises(SystemExit, match="uncommitted"):
        pilot_score.require_selection_committed(tmp_path)


def test_pilot_score_main_calls_the_guard_before_scoring():
    src = Path(pilot_score.__file__).read_text()
    assert src.index("require_selection_committed(ROOT)") < src.index("check_db_files(Path(a.db_root)") and "selection_files_sha256" in src


@pytest.mark.parametrize("field", list(CLEAN))
@pytest.mark.parametrize("bad", [float('nan'), float('inf'), -float('inf'), True])
def test_measurement_nonfinite_or_boolean_is_not_clean(field, bad):
    r = sel.determine_rate_and_spend({**CLEAN, field: bad})
    assert not r["clean"] and r["rate"] >= 2.0
    import math
    assert math.isfinite(r["spent"]) and math.isfinite(r["rate"])


def test_fallback_spend_uses_recorded_high_panel_without_balances():
    r = sel.determine_rate_and_spend({"panel_cu_per_h_start": 8.0})
    assert r["spent"] == 12.57 and r["rate"] == 8.0 and not r["clean"]


def test_ge4b_early_timeouts_are_not_discarded_as_jit_warmup():
    rows = [{"error": "timeout", "wall_s": 240}] * 2 + [{"wall_s": 20}] * 30
    assert sel.ge4b_steady_s_per_q(rows) == round((2 * 240 + 28 * 20) / 2 / 30, 2)


@pytest.mark.parametrize("wall", [None, -1, 0, float('nan'), float('inf'), "fast"])
def test_invalid_success_duration_uses_pessimistic_bound(wall):
    assert sel.ge4b_steady_s_per_q([{"wall_s": 20}] * 30 + [{"wall_s": wall}]) is None


def _selection_repo(tmp_path):
    from conftest import git
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "03-plan").mkdir()
    for rel in pilot_score.SELECTION_FILES:
        (tmp_path / rel).write_text("{}")
    return git


def test_scoring_guard_rejects_staged_additions_without_head(tmp_path):
    git = _selection_repo(tmp_path)
    git(tmp_path, "add", "-A")
    with pytest.raises(SystemExit, match="not committed"):
        pilot_score.require_selection_committed(tmp_path)


def test_scoring_guard_rejects_staged_modification_and_hidden_worktree_edit(tmp_path):
    git = _selection_repo(tmp_path)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "selection fixture")
    rel = pilot_score.SELECTION_FILES[0]
    (tmp_path / rel).write_text('{"changed":true}')
    git(tmp_path, "add", rel)
    with pytest.raises(SystemExit, match="uncommitted"):
        pilot_score.require_selection_committed(tmp_path)
    # Index differs from HEAD even if working bytes were restored.
    (tmp_path / rel).write_text('{}')
    with pytest.raises(SystemExit, match="uncommitted"):
        pilot_score.require_selection_committed(tmp_path)
    git(tmp_path, "reset", "-q", "HEAD", "--", rel)
    git(tmp_path, "update-index", "--assume-unchanged", rel)
    (tmp_path / rel).write_text('{"hidden":true}')
    with pytest.raises(SystemExit, match="uncommitted"):
        pilot_score.require_selection_committed(tmp_path)


def test_scoring_guard_fails_closed_when_git_diff_fails(tmp_path, monkeypatch):
    import subprocess
    git = _selection_repo(tmp_path)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "selection fixture")
    real = subprocess.run
    def failed(args, **kwargs):
        if "diff" in args:
            return subprocess.CompletedProcess(args, 128, stdout=b'', stderr=b'git error')
        return real(args, **kwargs)
    monkeypatch.setattr(subprocess, "run", failed)
    with pytest.raises(SystemExit, match="cannot be verified"):
        pilot_score.require_selection_committed(tmp_path)

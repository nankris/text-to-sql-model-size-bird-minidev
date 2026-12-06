"""CPU-only launch gate regressions. All PASS documents here are synthetic fixtures."""
import hashlib
import json
from pathlib import Path

import pytest

import build_colab_v3 as builder
from conftest import build_header, git, make_repo


def commit(root):
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fixture mutation")


def test_bound_reviews_build_and_preserve_evidence(tmp_path):
    root = make_repo(tmp_path)
    header, out = build_header(root, tmp_path)
    assert header["reviewed_inputs"] == builder.reviewed_inputs(root)
    assert len(header["review_evidence"]) == 2
    assert not header["git"]["dirty"]
    for name in builder.CRITIQUE_FILES:
        evidence = header["review_evidence"][name]
        assert evidence["sha256"] == hashlib.sha256((root / "04-review" / name).read_bytes()).hexdigest()
        assert evidence["verdict"] == "PASS"
        assert f"04-review/{name}" in header["files"]
    assert json.loads((out / "header.json").read_text())["review_evidence"] == header["review_evidence"]


@pytest.mark.parametrize("name", builder.CRITIQUE_FILES)
@pytest.mark.parametrize("body", [
    "review", "VERDICT: REVISE", "VERDICT: FAIL", "VERDICT: PASS\nVERDICT: REVISE",
    "VERDICT: REVISE\nVERDICT: PASS", "VERDICT: PASS\nVERDICT: PASS",
    "VERDICT: PASS\nPending blocker", "Quoted example: VERDICT: PASS", "VERDICT: pass",
    "**VERDICT: REVISE**\nVERDICT: PASS", "> VERDICT: REVISE\nVERDICT: PASS", "- VERDICT: REVISE\n\nVERDICT: PASS",
    "# VERDICT: FAIL\nVERDICT: PASS", "`VERDICT: REVISE`\nVERDICT: PASS", "**VERDICT: PASS**\nVERDICT: PASS",
])
def test_nonpassing_or_ambiguous_review_blocks_before_output(tmp_path, name, body):
    root = make_repo(tmp_path)
    digest = builder.reviewed_inputs(root)["sha256"]
    (root / "04-review" / name).write_text(f"REVIEWED-INPUTS-SHA256: {digest}\n{body}\n")
    commit(root)
    out = tmp_path / "rejected"
    with pytest.raises(SystemExit, match="final VERDICT: PASS"):
        builder.build(root, out)
    assert not out.exists()


@pytest.mark.parametrize("binding", ["", "REVIEWED-INPUTS-SHA256: " + "0" * 64,
    "REVIEWED-INPUTS-SHA256: {digest}\nREVIEWED-INPUTS-SHA256: {digest}"])
def test_pass_without_exact_single_binding_is_rejected(tmp_path, binding):
    root = make_repo(tmp_path)
    digest = builder.reviewed_inputs(root)["sha256"]
    (root / "04-review" / builder.CRITIQUE_FILES[0]).write_text(binding.format(digest=digest) + "\nVERDICT: PASS\n")
    commit(root)
    with pytest.raises(SystemExit, match="matching REVIEWED-INPUTS-SHA256"):
        builder.build(root, tmp_path / "out")


@pytest.mark.parametrize("rel", ["src/extract.py", "configs/pilot_d.yaml", "03-plan/continuation-1.md",
    "04-review/approval.md", "04-review/continuation-1-response.md", "pyproject.toml", "uv.lock", "tests/added.py",
    "data/gold_added.jsonl", "06-analysis/stats.py", "05-runs/colab-pilot-c/metrics.json", "05-runs/colab-pilot-c/out/pilot_out/gen_q7b.jsonl"])
def test_committed_input_change_invalidates_old_reviews(tmp_path, rel):
    root = make_repo(tmp_path)
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write("\n# prospective change\n")
    commit(root)
    with pytest.raises(SystemExit, match="matching REVIEWED-INPUTS-SHA256"):
        builder.build(root, tmp_path / "out")


def test_review_documents_excluded_from_input_digest_but_preserved_as_evidence(tmp_path):
    root = make_repo(tmp_path)
    before = builder.reviewed_inputs(root)
    p = root / "04-review" / builder.CRITIQUE_FILES[0]
    p.write_text("TEST FIXTURE extra explanation\n" + p.read_text())
    commit(root)
    assert builder.reviewed_inputs(root) == before
    header, _ = build_header(root, tmp_path)
    assert header["review_evidence"][p.name]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("rel", ["src/extract.py", "pyproject.toml", "uv.lock", "tests/untracked.py"])
def test_dirty_or_untracked_input_blocks(tmp_path, rel):
    root = make_repo(tmp_path)
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write("\n# not committed\n")
    with pytest.raises(SystemExit, match="not committed"):
        builder.build(root, tmp_path / "out")


def test_allow_dirty_cannot_bypass_real_build(tmp_path):
    root = make_repo(tmp_path)
    with pytest.raises(SystemExit, match="only permitted with --dry-run"):
        builder.build(root, tmp_path / "out", allow_dirty=True)


def test_git_failure_cannot_look_like_clean_tree(tmp_path):
    root = tmp_path / "not-a-repository"
    root.mkdir()
    with pytest.raises(SystemExit, match="git"):
        builder.build(root, tmp_path / "out")


def test_symlink_review_input_rejected(tmp_path):
    root = make_repo(tmp_path)
    (root / "src" / "linked.py").symlink_to(root / "src" / "extract.py")
    commit(root)
    with pytest.raises(SystemExit, match="not a regular file"):
        builder.build(root, tmp_path / "out")


def test_empty_tracked_snapshot_is_not_reviewable(tmp_path):
    git(tmp_path, "init", "-q")
    with pytest.raises(SystemExit, match="no tracked review inputs"):
        builder.reviewed_inputs(tmp_path)


@pytest.mark.parametrize("committed", [False, True])
def test_change_during_build_is_rejected_before_output(tmp_path, monkeypatch, committed):
    root = make_repo(tmp_path)
    original = builder.load_runner

    def change_inputs(path):
        runner = original(path)
        with (path / "src" / "extract.py").open("a") as f:
            f.write("\n# concurrent change\n")
        if committed:
            commit(path)
        return runner

    monkeypatch.setattr(builder, "load_runner", change_inputs)
    out = tmp_path / "not-written"
    with pytest.raises(SystemExit, match="changed while building"):
        builder.build(root, out)
    assert not out.exists()

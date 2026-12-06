"""Build the Colab cell for pilot d (continuation 1). CPU only; it launches nothing.

    cd ~/ml && uv run python experiments/2026-11-22-text-to-sql-size-ladder/src/build_colab_v3.py [--dry-run]

Refuses (exit 2) unless all of these hold:
1. tracked source, config, plans, reviews, tests and dependency files are committed and clean,
2. both continuation critiques end with a single VERDICT: PASS and bind the exact input digest;
   continuation-1-response.md exists,
3. 04-review/approval.md holds a line starting APPROVED-BY-HARI: that mentions continuation 1 as a whole token
   (continuation 1, continuation-1, continuation_1; not continuation 10 or 12). Hari's own words; this builder and the
   agents never write that line,
4. the resume source files match the sha256 recorded when pilot c was collected, and the pilot question ids match,
5. pilot c's pilot.json records a sha256 for every model that still has work (G-12B included); these are pinned in the
   header and the runner refuses a model file with any other sha256,
6. the budgeted time schedule (setup, per model download wait, load, generation window, tail, teardown) fits under the
   soft deadline and the deadline is inside 0.8 h (2880 s) and the 3600 s wall cap.
--dry-run skips 2 and 3 (the missing review files are listed in the header), strips every approval line from the embedded
approval.md, writes no approval line in the header and marks the header dry_run, so the produced cell stops at once.
The deadman cell is a REQUIRED step (see deadman_cell.txt and the plan checklist).
Output goes to 05-runs/colab-pilot-d/ (cell.txt, deadman_cell.txt, script_embedded.py, header.json).
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import zlib
from pathlib import Path

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
# data (gold SQL used by pilot_score), 06-analysis (stats.py imported by the scorer) and the pilot c run (resume sources and the
# metrics.json their hashes are checked against) are scoring and resume inputs, so they are bound by the reviewed digest too.
TRACKED = ("src", "configs", "03-plan", "04-review", "tests", "data", "06-analysis", "05-runs/colab-pilot-c", "pyproject.toml", "uv.lock")
APPROVAL_RE = re.compile(r"^APPROVED-BY-HARI:\s*\d{4}-\d{2}-\d{2}.*\bcontinuation[ _-]?1\b", re.I)
FIRST_APPROVAL_RE = re.compile(r"^APPROVED-BY-HARI:\s*\d{4}-\d{2}-\d{2}")
REVIEW_FILES = ("continuation-1-skeptic.md", "continuation-1-reviewer.md", "continuation-1-response.md")
CRITIQUE_FILES = REVIEW_FILES[:2]


def sh(root: Path, *a: str) -> str:
    r = subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("BLOCKED: cannot verify git state")
    return r.stdout.strip()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def reviewed_inputs(root: Path) -> dict:
    """Content binding excludes only the two critiques, avoiding a self-referential hash.

    Reviewers record REVIEWED-INPUTS-SHA256: <sha256> before their final verdict.
    Hash the canonical JSON path-to-content-hash map, UTF-8, sorted keys, compact separators.
    The response, plans, source, tests, approval and dependency locks remain in scope.
    This binds evidence, not reviewer identity; the operator must still obtain real critiques.
    """
    excluded = {f"04-review/{f}" for f in CRITIQUE_FILES}
    names = sh(root, "ls-files", "-z", "--", *TRACKED).split("\0")
    manifest = {}
    for rel in sorted(n for n in names if n and n not in excluded):
        p = root / rel
        if p.is_symlink() or not p.is_file():
            raise SystemExit(f"BLOCKED: reviewed input is not a regular file: {rel}")
        manifest[rel] = sha(p.read_bytes())
    if not manifest:
        raise SystemExit("BLOCKED: no tracked review inputs")
    digest = sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    return {"sha256": digest, "files": manifest}


def norm_review_line(line: str) -> str:
    """Strip markdown decoration (quote, list, heading, emphasis, code ticks) from both ends of a review line."""
    return line.strip().strip(">-*#_`| \t").strip()


def require_passing_reviews(root: Path, digest: str) -> dict:
    evidence = {}
    for name in CRITIQUE_FILES:
        p = root / "04-review" / name
        lines = [norm_review_line(line) for line in p.read_text().splitlines() if line.strip()]
        lines = [line for line in lines if line]
        # a VERDICT token anywhere in a line counts, whatever markdown decoration surrounds it (fail closed on decorated REVISE lines)
        verdicts = [line for line in lines if re.search(r"\bVERDICT\b", line, re.I)]
        if verdicts != ["VERDICT: PASS"] or not lines or lines[-1] != "VERDICT: PASS":
            raise SystemExit(f"BLOCKED: {name} requires a single final VERDICT: PASS")
        bindings = [line for line in lines if line.startswith("REVIEWED-INPUTS-SHA256:")]
        if bindings != [f"REVIEWED-INPUTS-SHA256: {digest}"]:
            raise SystemExit(f"BLOCKED: {name} has no matching REVIEWED-INPUTS-SHA256 binding")
        evidence[name] = {"sha256": sha(p.read_bytes()), "verdict": "PASS", "reviewed_inputs_sha256": digest}
    return evidence


def resume_block(root: Path, cfg: dict) -> tuple[dict, list[int]]:
    rs = cfg["resume"]
    base = root / rs["source_run"]
    known = json.loads((root / rs["sources_sha256_from"]).read_text())["sources_sha256"]
    out = {}
    for mid, rel in rs["files"].items():
        p = base / rel
        got = sha(p.read_bytes())
        want = known.get(rel)
        if got != want:
            raise SystemExit(f"BLOCKED: resume source {p} sha256 {got} differs from collected record {want}")
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        done = sorted({int(r["question_id"]) for r in rows if "error" not in r and r.get("finish")})
        out[mid] = {"done_ids": done, "source_file": f"{rs['source_run']}/{rel}", "source_sha256": got,
                    "rows_total": len(rows), "rows_error": sum(1 for r in rows if "error" in r)}
    pj = base / rs["pilot_json"]
    want = known.get(rs["pilot_json"])
    if want and sha(pj.read_bytes()) != want:
        raise SystemExit("BLOCKED: pilot c pilot.json hash differs from the collected record")
    ids = [int(x) for x in json.loads(pj.read_text())["pilot_question_ids"]]
    return out, ids


def pinned_shas(root: Path, cfg: dict, active: list[str]) -> dict:
    """sha256 of every model file with work left, as recorded by pilot c's own run (downloads block of pilot.json)."""
    rs = cfg["resume"]
    pj = json.loads((root / rs["source_run"] / rs["pilot_json"]).read_text())
    dl = pj.get("downloads") or {}
    out = {}
    for mid in active:
        sha_ = (dl.get(mid) or {}).get("sha256")
        if not sha_:
            raise SystemExit(f"BLOCKED: pilot c pilot.json records no sha256 for {mid}; cannot pin the model file")
        out[mid] = sha_
    return out


def load_runner(root: Path):
    spec = importlib.util.spec_from_file_location("colab_pilot_v3_for_build", root / "src" / "colab_pilot_v3.py")
    mod = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True   # never leave __pycache__ in a tracked input directory
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = keep
    return mod


def build(root: Path, outdir: Path, *, dry_run: bool = False, allow_dirty: bool = False) -> dict:
    import yaml
    root = Path(root)
    if allow_dirty and not dry_run:
        raise SystemExit("BLOCKED: --allow-dirty is only permitted with --dry-run")
    dirty = sh(root, "status", "--porcelain", "--", *TRACKED)
    if dirty and not allow_dirty:
        raise SystemExit(f"BLOCKED: tracked inputs are not committed:\n{dirty}")
    missing_reviews = [f for f in REVIEW_FILES if not (root / "04-review" / f).exists()]
    if missing_reviews and not dry_run:
        raise SystemExit(f"BLOCKED: missing 04-review/{missing_reviews[0]} (prospective review not done)")
    inputs = reviewed_inputs(root)
    review_evidence = {} if dry_run else require_passing_reviews(root, inputs["sha256"])
    appr_text = (root / "04-review" / "approval.md").read_text()
    lines = [x.strip() for x in appr_text.splitlines()]
    first = next((x for x in lines if FIRST_APPROVAL_RE.match(x)), None)
    cont = next((x for x in lines if APPROVAL_RE.match(x)), None)
    if cont is None and not dry_run:
        raise SystemExit("BLOCKED: 04-review/approval.md has no APPROVED-BY-HARI line for continuation 1")
    cfg_path = root / "configs" / "pilot_d.yaml"
    cfg_bytes = cfg_path.read_bytes()
    cfg = yaml.safe_load(cfg_bytes)
    resume, ids = resume_block(root, cfg)
    assert len(ids) == cfg["pilot_n"], "pilot id count differs from config"
    active = [m["id"] for m in cfg["models"] if [q for q in ids if q not in set(resume.get(m["id"], {}).get("done_ids", []))]]
    expected_sha = pinned_shas(root, cfg, active)
    runner = load_runner(root)
    sched = runner.worst_case_schedule(cfg["budget"], active)
    if not sched["ok"]:
        raise SystemExit(f"BLOCKED: worst case schedule {sched['sum_s']} s does not fit under the soft deadline {sched['soft_deadline_s']} s "
                         f"(hard {sched['hard_deadline_s']} s, wall cap {cfg['budget']['runtime_wall_cap_s']} s, 0.8 h = 2880 s)")
    assert runner.CONT_APPROVAL_RE.pattern == APPROVAL_RE.pattern, "runner and builder approval regex differ"

    files = {}
    evidence_paths = () if dry_run else tuple(f"04-review/{f}" for f in REVIEW_FILES)
    for rel in ("src/expkit.py", "04-review/approval.md", "configs/pilot_d.yaml", *evidence_paths):
        b = (root / rel).read_bytes()
        files[rel] = {"b64": base64.b64encode(b).decode(), "sha256": sha(b)}
    if dry_run:
        # a dry run cell must never satisfy the approval guard, whatever approval.md says
        stripped = "\n".join(x for x in appr_text.splitlines() if not FIRST_APPROVAL_RE.match(x.strip())).encode()
        files["04-review/approval.md"] = {"b64": base64.b64encode(stripped).decode(), "sha256": sha(stripped)}

    header = {
        "experiment": cfg["experiment"], "kind": cfg["kind"], "continuation": cfg["continuation"], "label": cfg["label"],
        "platform": cfg["platform"], "device": cfg["device"], "seed": cfg["seeds"][0], "pilot_n": cfg["pilot_n"],
        "config_name": cfg["config_name"], "config": cfg, "config_sha256": sha(cfg_bytes),
        "git": {"commit": sh(root, "rev-parse", "HEAD"), "dirty": bool(dirty)},
        "plan_sha256": sha((root / "03-plan" / "preregistration.md").read_bytes()),
        "continuation_plan_sha256": sha((root / "03-plan" / "continuation-1.md").read_bytes()),
        "approval_original": None if dry_run else first, "approval_continuation": None if dry_run else cont, "dry_run": dry_run,
        "missing_review_files": missing_reviews, "expected_sha256": expected_sha, "active_models": active, "budget_schedule": sched,
        "reviewed_inputs": inputs, "review_evidence": review_evidence,
        "built_ist": dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "builder_sha256": sha(Path(__file__).read_bytes()),
        "prompt": cfg["data"]["prompt"], "assets": cfg["engine"]["assets"], "ports": cfg["ports"], "models": cfg["models"],
        "budget": cfg["budget"], "resume": resume, "expected_question_ids": ids, "files": files,
    }
    src = (root / "src" / "colab_pilot_v3.py").read_text()
    assert src.count("__HEADER__") == 1, "script must contain exactly one header placeholder"
    hj = json.dumps(header)
    assert "'''" not in hj, "header contains a triple quote"
    body = src.replace("__HEADER__", hj)
    body_sha = sha(body.encode())
    blob = base64.b64encode(zlib.compress(body.encode(), 9)).decode()
    cell = ("import zlib,base64,hashlib,subprocess\n"
            f"d=zlib.decompress(base64.b64decode('{blob}'))\n"
            f"assert hashlib.sha256(d).hexdigest()=='{body_sha}'\n"
            "open('/content/pilot_v3.py','wb').write(d)\n"
            "subprocess.Popen('cd /content && nohup python3 -u pilot_v3.py > /content/pilot_v3.log 2>&1 &', shell=True)\n"
            "print('launched', hashlib.sha256(d).hexdigest()[:16])\n"
            "print('REQUIRED NEXT STEP: run the deadman cell now (deadman_cell.txt), then record CU/h from the Resources panel')\n")
    cap = int(cfg["budget"]["runtime_wall_cap_s"]) - 300
    deadman = ("# REQUIRED STEP. Run this cell in the notebook kernel immediately after the pilot cell (the runner warns at 120 s and records\n"
               "# deadman_armed in run.json if it is missing). It attempts runtime unassignment even if no collector is attached,\n"
               "# BUT runtime.unassign() is relayed through the connected notebook frontend (Chrome tab), so it is not independent of the\n"
               "# operator machine. The local timer (plan 3.5) is independent of the kernel but still needs the awake Mac/deletion transport.\n"
               "# Data not copied by then is lost. REQUIRED: arming this cell is now a mandatory checklist step (pilot a overran by 14 minutes without it).\n"
               "import json, threading, time, datetime\n"
               "def _now(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')\n"
               "def _up():\n"
               "    try: return float(open('/proc/uptime').read().split()[0])\n"
               "    except Exception: return None\n"
               f"_rec = {{'armed_utc': _now(), 'cap_s': {cap}, 'runtime_uptime_s_at_arming': _up(), 'unassign_utc': None, 'unassign_error': None}}\n"
               "def _save(): open('/content/deadman_armed.json', 'w').write(json.dumps(_rec))\n"
               f"def _deadman(sec={cap}):\n"
               "    time.sleep(sec)\n"
               "    _rec['unassign_utc'] = _now(); _save()\n"
               "    try:\n"
               "        from google.colab import runtime\n"
               "        runtime.unassign()\n"
               "    except Exception as e:\n"
               "        _rec['unassign_error'] = str(e); _save()\n"
               "        print('deadman could not unassign:', e)\n"
               "_save()\n"
               "threading.Thread(target=_deadman, daemon=True).start()\n"
               f"print('deadman armed at', _rec['armed_utc'], 'for {cap} s; runtime uptime at arming', _rec['runtime_uptime_s_at_arming'])\n")
    compile(deadman, "deadman", "exec")
    if not dry_run:
        if sh(root, "status", "--porcelain", "--", *TRACKED):
            raise SystemExit("BLOCKED: inputs changed while building")
        if reviewed_inputs(root) != inputs or require_passing_reviews(root, inputs["sha256"]) != review_evidence:
            raise SystemExit("BLOCKED: reviewed snapshot changed while building")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "cell.txt").write_text(cell)
    (outdir / "deadman_cell.txt").write_text(deadman)
    (outdir / "script_embedded.py").write_text(body)
    summary = {k: v for k, v in header.items() if k not in ("files", "config", "models", "resume")}
    summary.update(script_sha256=body_sha, cell_chars=len(cell),
                   resume={m: {k: v for k, v in r.items() if k != "done_ids"} | {"n_done": len(r["done_ids"])} for m, r in resume.items()},
                   embedded_file_sha256={k: v["sha256"] for k, v in files.items()})
    (outdir / "header.json").write_text(json.dumps(summary, indent=1))
    return {"script_sha256": body_sha, "cell_chars": len(cell), "header": header, "outdir": str(outdir)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    out = Path(a.out) if a.out else root / "05-runs" / "colab-pilot-d"
    r = build(root, out, dry_run=a.dry_run, allow_dirty=a.allow_dirty)
    print(r["script_sha256"], r["cell_chars"], "dry_run" if a.dry_run else "REAL", r["outdir"])


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            raise SystemExit(2)
        raise

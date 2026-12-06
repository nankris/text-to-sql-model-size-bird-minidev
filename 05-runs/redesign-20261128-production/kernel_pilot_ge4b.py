import base64, hashlib, io, json, pathlib, subprocess, sys, time, zipfile
# Kernel metadata must enable internet and the GPU. Dataset sources are only the pack and the admission receipt.
KERNEL_STARTED = time.monotonic()
# Kaggle extracts uploaded zip and tar files, so the pack ships as base64 text and is decoded and hash checked here.
PACK = pathlib.Path("/kaggle/input/datasets/nandigamharikrishna/exp2-redesign/experiment.zip.b64")
ASSETS = pathlib.Path("/kaggle/temp/exp2-assets")  # Not /kaggle/working, so the GGUF is never saved as output.
SETUP_LOG = pathlib.Path("/kaggle/working/exp2-setup-download.json")
WATCHDOG_MARKER = pathlib.Path("/kaggle/working/exp2-setup-watchdog.json")
ADMISSION = pathlib.Path("/kaggle/input/datasets/nandigamharikrishna/exp2-admission/admission.json")
JOB = "pilot_ge4b"
EXPECTED = "4225589311c61054e242e49c1a12a13b74c25c224f66ee342004bfc809896cc5"
PACK_BYTES = base64.b64decode(PACK.read_bytes(), validate=True)
if hashlib.sha256(PACK_BYTES).hexdigest() != EXPECTED:
    raise RuntimeError("Pack hash differs")
ROOT = pathlib.Path("/kaggle/working/exp2")
ROOT.mkdir(exist_ok=False)
with zipfile.ZipFile(io.BytesIO(PACK_BYTES)) as z:
    z.extractall(ROOT)
cfg = json.loads((ROOT / "configs/kaggle_redesign.json").read_text())
jobs = json.loads((ROOT / "jobs.json").read_text())
# Setup, not measured. The staged receipt is validated first, so a bad receipt wastes no download time.
sys.path.insert(0, str(ROOT / "src"))
import kaggle_assets
kaggle_assets.precheck_admission(ROOT, ADMISSION, JOB)
# Hard stop for setup, a stalled or slow socket cannot hold the allocation past the reserve.
watchdog = kaggle_assets.arm_watchdog(KERNEL_STARTED + cfg["setup_reserve_s"] - time.monotonic(), WATCHDOG_MARKER)
try:
    kaggle_assets.fetch_assets(cfg, jobs[JOB]["model"], ASSETS, SETUP_LOG, deadline=KERNEL_STARTED + cfg["setup_reserve_s"])
finally:
    watchdog.cancel()
kaggle_assets.check_setup_used(time.monotonic() - KERNEL_STARTED, cfg)
# Later than the runner's own deadline, so the runner writes its deadline and quota files and stops the server first.
subprocess.run([sys.executable, str(ROOT / "src/kaggle_runner.py"), "--root", str(ROOT),
    "--artifacts", str(ASSETS), "--job", JOB, "--admission", str(ADMISSION)], check=True,
    timeout=kaggle_assets.runner_timeout_s(cfg, jobs[JOB]))

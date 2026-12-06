"""Build the Colab cell text for colab_pilot_v2.py (header embeds provenance; script is zlib+base64)."""
import base64, hashlib, json, subprocess, sys, zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "src/colab_pilot_v2.py").read_text()
appr = next((l.strip() for l in (ROOT / "04-review/approval.md").read_text().splitlines() if l.strip().startswith("APPROVED-BY-HARI")), None)
git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
header = {"experiment": "text-to-sql-size-ladder", "kind": "pilot", "platform": "colab", "device": "cuda", "deadline_s": 2880,
          "approval": appr, "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "src", "configs", "03-plan")),
          "config_sha256": hashlib.sha256((ROOT / "configs/full.yaml").read_bytes()).hexdigest(),
          "plan_sha256": hashlib.sha256((ROOT / "03-plan/preregistration.md").read_bytes()).hexdigest(),
          "batch_instruction": "engine b12648 prebuilt CUDA per Hari 2026-11-23 20:37-20:39 IST batch brief; see Deviation in 03-plan"}
body = src.replace("__HEADER__", json.dumps(header))
assert "'''" not in json.dumps(header)
open("/tmp/x", "w") if False else None
sha = hashlib.sha256(body.encode()).hexdigest()
blob = base64.b64encode(zlib.compress(body.encode(), 9)).decode()
cell = ("import zlib,base64,hashlib,subprocess\n"
        f"d=zlib.decompress(base64.b64decode('{blob}'))\n"
        f"assert hashlib.sha256(d).hexdigest()=='{sha}'\n"
        "open('/content/pilot_v2.py','wb').write(d)\n"
        "subprocess.Popen('cd /content && nohup python3 -u pilot_v2.py > /content/pilot_v2.log 2>&1 &', shell=True)\n"
        "print('launched', hashlib.sha256(d).hexdigest()[:16])\n")
out = ROOT / "05-runs" / "colab-pilot-b"; out.mkdir(parents=True, exist_ok=True)
(out / "cell.txt").write_text(cell); (out / "script_embedded.py").write_text(body)
(out / "header.json").write_text(json.dumps({**header, "script_sha256": sha, "cell_chars": len(cell)}, indent=1))
print(sha, len(cell))

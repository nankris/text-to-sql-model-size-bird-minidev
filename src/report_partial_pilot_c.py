"""CPU report of incomplete pilot, no accuracy estimates or stage pass."""
from pathlib import Path
import json
import hashlib
import statistics
import os

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / '05-runs/colab-pilot-c'
RAW = RUN / 'out/pilot_out'

def main():
    d = json.loads((RAW / 'pilot.json').read_text())
    assert d['deadline_hit'] and d['elapsed_s'] >= 2880
    rows = {}
    for name in ('q7b', 'q14b', 'g12b', 'ge4b'):
        p = RAW / f'gen_{name}.jsonl'
        rr = [json.loads(s) for s in p.read_text().splitlines() if s.strip()] if p.exists() else []
        assert len({r['question_id'] for r in rr}) == len(rr)
        rows[name] = {
            'saved_rows': len(rr),
            'completed_model_record': name in d['models'],
            'extract_counts': {k: sum(r.get('extract') == k for r in rr) for k in sorted({r.get('extract', '') for r in rr})},
            'finish_counts': {k: sum(r.get('finish') == k for r in rr) for k in sorted({r.get('finish', '') for r in rr})},
        }
        if name in d['models']:
            for k in ('n', 'gen_wall_sec', 'load_sec', 'decode_tps_mean', 'prefill_tps_mean', 'peak_vram_mib', 'overflow'):
                rows[name][k] = d['models'][name].get(k)
    sources = {str(p.relative_to(RUN)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((RUN / 'out').rglob('*')) if p.is_file()}
    metrics = {
        'kind': 'incomplete_operational_pilot_not_stage6',
        'status': 'hard_deadline_runtime_deleted',
        'full_run_authorized_by_pilot': False,
        'stage5_pass': False,
        'reason': '48 minute deadline hit before all four models completed; no SQL execution scoring',
        'expkit_managed': False,
        'provenance_note': 'Script embeds git/config/plan/approval hashes and records environment, but does not invoke src/expkit.py. Repair before another run.',
        'started_utc': d['started_utc'],
        'elapsed_s': d['elapsed_s'],
        'runtime_deleted_ist': '2026-11-24 00:25 approximately',
        'cu_balance_after': 187.44,
        'cu_note': 'Displayed account balance, not run attributed. Another project session glimmer_runner.ipynb was active.',
        'models': rows,
        'sql_accuracy': None,
        'sources_sha256': sources,
    }
    (RUN / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    (RUN / 'run.json').write_text(json.dumps({**metrics, 'header': d['header'], 'hardware': d['gpu']}, indent=2) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'logs/.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(list(rows), [v['saved_rows'] for v in rows.values()], color=['#306998', '#306998', '#c98338', '#aaa'])
    ax.axhline(40, color='black', linestyle=':', label='40 intended per model')
    ax.set_ylabel('Saved pilot generations')
    ax.set_title('Incomplete Colab pilot, hard stop at 48 minutes')
    ax.legend()
    fig.tight_layout()
    fig.savefig(RUN / 'completion.png', dpi=160)
    plt.close(fig)
    summary = '''# Colab pilot c, incomplete

The 48 minute watchdog stopped the retry. Qwen 7B and 14B each completed 40 generations. Gemma 12B saved 37 rows before the stop; Gemma E4B never started. There is no SQL execution accuracy estimate and no permission from this pilot to begin the main run.

Qwen 7B took 612.1 seconds for generation, with mean decode throughput 20.19 tokens per second and peak VRAM 5351 MiB. Qwen 14B took 1056.4 seconds, with mean decode throughput 10.00 tokens per second and peak VRAM 11489 MiB. These are operational pilot measurements on a single T4, without uncertainty estimates. Both completed arms returned 40 extractable SQL fences and no context overflow. An extractable fence does not establish SQL correctness.

The first retry, pilot b, failed on all four models because port 8080 could not be bound. Its output remains in colab-pilot-b/out. The process occupying the port was not identified. Pilot c changed the port to 18080 before launch and reused downloaded files with SHA256 verification. Raw files, environment freeze and model logs are under out/. metrics.json records their hashes. completion.png shows saved row counts.

The retry began at 17:46:20 UTC on 23 November and stopped at 2880.2 seconds, about 00:04 IST on 24 November. The runtime was deleted around 00:25 IST after collection. That left about 21 minutes of idle runtime after the process stop; the process watchdog did not delete the cloud runtime. A blocking delegation delayed collection. Future collectors must remain free to collect before starting long auxiliary work.

Resources showed 187.44 account compute units after deletion. The only remaining session was glimmer_runner.ipynb, belonging to another project; it was not modified. The account delta cannot be assigned solely to this experiment. No additional Colab job was started while that session was active.

Stage 5 remains open. The runner embeds provenance hashes and seeds the requests but does not invoke src/expkit.py, which is required by the pipeline. Fix that before another run. Completing both Gemma arms also needs a prospective reviewed continuation and cumulative budget check. Never extend the elapsed deadline after seeing this failure or treat these generations as final evidence.
'''
    (RUN / 'summary.md').write_text(summary)
    print(json.dumps({'saved_rows': {k:v['saved_rows'] for k,v in rows.items()}, 'stage5_pass': False, 'report': str(RUN / 'summary.md')}))

if __name__ == '__main__':
    main()

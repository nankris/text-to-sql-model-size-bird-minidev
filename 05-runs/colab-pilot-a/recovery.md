# CPU only recovery recommendation, 2026-11-23

Status: preparation recommendation only. No new runtime, browser connection, GPU work, model download or CUDA compilation was performed by this repair. This is not a validated replacement runner. Experiment and batch remain incomplete.

## Blocker

The CUDA server build consumed the pilot window before any generation. The saved compiler tail reaches 47 percent and a T4 snapshot reads 0 MiB and 0 percent utilization. This does not establish continuous utilization or a completed compile time. The runtime was deleted at 10:39 IST as reported by Hari; the saved Resources screenshot confirms no active sessions and approximately zero usage at capture. There is no idle runtime to retain or reconnect in this scope.

## Preparation before requesting another runtime

Prefer a pinned, vetted llama.cpp CUDA server artifact. No artifact is currently vetted. If no trustworthy compatible binary exists, compile off GPU on an appropriate CPU CUDA toolchain host, without purchasing compute. Do not spend another GPU allocation compiling. Building CUDA code off GPU still requires a compatible CUDA toolkit and host; this Apple CPU report did not validate such a build.

Pin the exact immutable llama commit, artifact SHA256, source and build provenance, compiler, CMake, CUDA toolkit and linked library versions. Baseline observed commit is b1b770d90d94cad9e9ea5b993bdbc383a522fb28, historically requested via v1.0.0. Do not rely on the tag or moving latest UI asset. If changing commit, document and review that change before execution. Inspect the pinned build source to verify both LLAMA_BUILD_UI=OFF and LLAMA_USE_PREBUILT_UI=OFF and that no asset download remains. Those flags bypassed the earlier UI fetch path, but did not prove a successful CUDA build.

On the exact proposed Linux CUDA binary, validate its dependency resolution, startup, --help and compiled sm75 kernel coverage using CPU inspection where possible (for example ELF dependency and CUDA cubin inspection). Archive those outputs and hashes. Architecture 75 was configured in the legacy command, not proven in a successfully linked artifact. Do not claim this Mac's different binary establishes T4 compatibility. Hardware execution and GPU fit remain unverified until a separately authorized pilot.

Validate the exact server's accepted options, not current generic documentation: -ngl 99, -c 16384, -np 2, -fa on, --no-webui, --jinja and --chat-template-kwargs. Confirm the 8192 context per slot behavior, health endpoint, /apply-template, chat completion response fields, timing fields and cache control. For each pinned model template verify whether {"enable_thinking": false} is accepted and actually suppresses thinking. Syntax acceptance alone is not behavioral validation. No Gemma thinking, template, flash attention, memory fit or throughput claim was validated in the failed pilot. Preserve unvalidated items as blockers.

## Runner repair required before execution

The legacy src/colab_pilot.py bypassed expkit and installed huggingface_hub without a pin. It is now guarded against execution and retained for audit. Future remote execution must go through src/expkit.py start_run, record the exact remote config (platform colab, device cuda, never the CPU pilot config), source/config/model/data hashes, immutable server artifact, actual environment freeze, seeds, approval and raw outputs. Do not invoke expkit merely to backfill this legacy record or invent its missing fields.

Implement and CPU test a total launch relative deadline including setup, download, server load, all requests and cleanup. A between-model check is not a hard stop; child processes and orphan builds must be terminated on deadline or failure. Reusing a binary requires verifying its commit and artifact hash, not merely checking file existence. Do not continue from any untracked orphan process.

Use observed partial package pins in env/colab-pilot-observed-requirements.txt only as recovered evidence, not a complete lockfile. Remote Python, CUDA toolkit, CMake, host compiler and the full environment freeze were not saved. Obtain and pin them before the next attempt. Existing model and dataset revisions remain in the source and full config; no model was loaded in this pilot.

Original preregistration criteria remain unchanged. Do not restart the clock after compilation or change the 17 CU projection rule. Any prospective change requires a dated amendment, affected plan review and Hari's approval before GPU use. Current instruction permits CPU only repair, not a new runtime. After a valid pilot supplies actual prefill, decode, load, template and fit measurements, apply the original cut rule. Full run n remains undecided; no invented throughput or sample size selection is permitted.

# Colab pilot c, incomplete

The 48 minute watchdog stopped the retry. Qwen 7B and 14B each completed 40 generations. Gemma 12B saved 37 rows before the stop; Gemma E4B never started. There is no SQL execution accuracy estimate and no permission from this pilot to begin the main run.

Qwen 7B took 612.1 seconds for generation, with mean decode throughput 20.19 tokens per second and peak VRAM 5351 MiB. Qwen 14B took 1056.4 seconds, with mean decode throughput 10.00 tokens per second and peak VRAM 11489 MiB. These are operational pilot measurements on a single T4, without uncertainty estimates. Both completed arms returned 40 extractable SQL fences and no context overflow. An extractable fence does not establish SQL correctness.

The first retry, pilot b, failed on all four models because port 8080 could not be bound. Its output remains in colab-pilot-b/out. The process occupying the port was not identified. Pilot c changed the port to 18080 before launch and reused downloaded files with SHA256 verification. Raw files, environment freeze and model logs are under out/. metrics.json records their hashes. completion.png shows saved row counts.

The retry began at 17:46:20 UTC on 23 November and stopped at 2880.2 seconds, about 00:04 IST on 24 November. The runtime was deleted around 00:25 IST after collection. That left about 21 minutes of idle runtime after the process stop; the process watchdog did not delete the cloud runtime. A blocking delegation delayed collection. Future collectors must remain free to collect before starting long auxiliary work.

Resources showed 187.44 account compute units after deletion. The only remaining session was glimmer_runner.ipynb, belonging to another project; it was not modified. The account delta cannot be assigned solely to this experiment. No additional Colab job was started while that session was active.

Stage 5 remains open. The runner embeds provenance hashes and seeds the requests but does not invoke src/expkit.py, which is required by the pipeline. Fix that before another run. Completing both Gemma arms also needs a prospective reviewed continuation and cumulative budget check. Never extend the elapsed deadline after seeing this failure or treat these generations as final evidence.

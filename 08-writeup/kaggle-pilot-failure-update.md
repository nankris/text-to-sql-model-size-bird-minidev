# The SQL pilot returned only timeouts

Status: unpublished pilot update. No new accuracy comparison.

The Kaggle retry of Qwen2.5 Coder 7B produced no usable answers. I requested 40 BIRD Mini Dev questions with the same Q4_K_M model, greedy decoding, and a larger allowance of 2048 new tokens. The run saved 14 request records before it stopped. All 14 are timeouts at about 600 seconds each. Calling those records completed answers would be wrong.

The run lasted 4231.784 seconds. Its completion and harness checks both failed. There is no execution accuracy estimate to put beside the earlier Colab pilot, which got 3 of 40 correct at a 1024 token cap. The unanswered questions in this retry cannot tell me whether the larger cap improves SQL accuracy.

## The hardware check failed too

Kaggle allocated two Tesla T4 devices. The saved server command asked llama.cpp build b12648 to offload 99 layers, but all 3938 saved telemetry samples showed zero MiB of GPU memory on both devices. That is consistent with the server falling back to CPU execution. I have not established why its CUDA backend did not load, so this run gives me no T4 throughput comparison either.

This was a single operational pilot. There are no repeated seeds, confidence intervals or model quality conclusions from it. The useful evidence is that the requests timed out and the telemetry never showed the expected GPU memory use.

## I stopped the ladder

The plan required the whole redesigned pilot to stop if any model failed its validity checks. I removed the queued Gemma E4B job after checking the raw Qwen records. The remaining models have not been run under this design.

A longer timeout would spend more compute without establishing that the GPU is doing the work. Any further run needs a prospective repair with a CUDA execution check before model requests begin, reviewed against the recorded stop rule. The earlier Colab results remain a separate small pilot, with their original settings and limitations.

Background: [BIRD Mini Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev), [llama.cpp release b12648](https://github.com/ggml-org/llama.cpp/releases/tag/b12648), and the [Qwen2.5 Coder 7B GGUF checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF). The raw run and collection audit are local in the private experiment repository.

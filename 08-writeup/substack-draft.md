# A SQL pilot that could not answer the size question

Gemma 4 E4B answered 21 of 100 BIRD Mini Dev questions correctly in the collected run. Execution accuracy was 21.0%, with a Wilson 95% interval of 14.2% to 30.0%.

I had planned a model size comparison. The remaining comparative runs are held pending budget reconciliation and have not been collected. This is a small pilot report with a separate descriptive sample, and it does not establish which model size to choose.

## The collected sample

![Gemma 4 E4B execution accuracy on the separate D1 sample](images/descriptive_d1_table.png)

The run used Q4_K_M weights, the pinned llama.cpp CUDA release, greedy decoding and a maximum of 4,096 new tokens. It ran on a Kaggle T4 with a check that the model process had allocated GPU memory before requests started. The collected sample contains 100 unique questions, with generation seed 0. I scored the saved replies on the Mac CPU against the local SQLite databases.

The metric is strict execution accuracy: execute the predicted query and the reference query on the same database, then compare their sets of result rows. A query that runs can still answer the wrong question. Here, 86 queries executed and 65 of those returned the wrong result. Every reference query executed successfully.

The scoring script recomputed SQL extraction from the saved replies. Its extraction agreed with the generation record on every item. That checks a data handling step; it does not validate the benchmark labels or prove that matching one database means the query is correct on every possible database.

## What the earlier pilot contained

![Execution accuracy on the earlier small pilot, kept separate from the D1 sample](images/small_pilot_table.png)

Those models saw the same 40 pilot questions. The Qwen comparison has a paired accuracy difference of 5.0 percentage points for the larger model, with a 95% paired bootstrap interval of -7.5 to 17.5 points. I used 10,000 item resamples and bootstrap seed 0. The interval includes both signs, so this pilot cannot settle the size question.

The Gemma 12B pilot includes saved answers from separate sessions. The E4B sample above uses a different question selection and generation allowance, so I have not calculated a difference between it and the pilot models. These tables must stay separate.

## Why the comparison is incomplete

The reviewed launch rule reserves free GPU time for the remaining workload and a shared headroom allowance. After collecting the E4B sample, the allocation estimate and the platform quota change did not agree. The remaining runs are on hold until that accounting is reconciled. I have not treated a partial collection as a completed comparison or changed the paired analysis after seeing the score.

An earlier Kaggle pilot had also produced no usable model answers. Its telemetry was consistent with CPU fallback, although the cause was not proved. I added and reviewed the GPU execution check before counting the later collected run.

## What this leaves open

The uncertainty intervals resample questions or use a binomial model. They do not measure variation across repeated generation seeds. Quantized weights and this prompt recipe are the scope of the report. There is no unquantized baseline here.

The benchmark source is [BIRD Mini Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev), pinned in the reproduction files. Related evaluations include [OmniSQL](https://arxiv.org/abs/2503.02240) and the prompt study [DAIL SQL](https://arxiv.org/abs/2308.15363). Their reported scores are not matched baselines for this setup; I have not copied leaderboard numbers into the comparison.

I would not choose a production SQL model from these samples. The recorded questions and scorer are enough to reproduce the descriptive counts. A model size claim still needs the matched comparison that this run never completed.

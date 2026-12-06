# Does a Bigger Model Write Better SQL?

A small descriptive experiment compares local language models on BIRD Mini Dev text-to-SQL execution accuracy.

**Write-up:** [Does a Bigger Model Write Better SQL? Tested on Four Local Models](https://nandigamharikrishna.substack.com/p/does-a-bigger-model-write-better) on Tech in General.

## Question

Do larger local models produce more accurate SQL on BIRD Mini Dev?

## Setup

Qwen2.5 Coder 7B and 14B, Gemma 4 E4B and 12B were run quantized as Q4_K_M with llama.cpp CUDA and greedy decoding on a Kaggle T4. The D1 set has 100 questions; the older D3 set has 150 for each Qwen model and 100 for Gemma 4 12B. The output limit was 2048 tokens except for Gemma 4 E4B, which had 4096. Accuracy compares the result-row sets of predicted and reference queries on the same SQLite database. The setup and deviations are recorded in [the draft](08-writeup/draft.md).

## Results

Correct counts below are from [the D1 analysis](06-analysis/main-d1-paired-descriptive-20261203b.txt) and [the D3 analysis](06-analysis/main-d3-paired-descriptive-q7b-q14b-g12b.txt).

| Model | D1 correct / total | D3 correct / total |
|---|---:|---:|
| Qwen2.5 Coder 7B | 7/100 | 65/150 |
| Qwen2.5 Coder 14B | 12/100 | 73/150 |
| Gemma 4 E4B | 21/100 | — |
| Gemma 4 12B | 20/100 | 57/100 |

The registered comparisons were inconclusive; see [the final analysis](06-analysis/final-registered-analysis.md). D1 was treated as floor-limited.

## Reproduce

From a fresh clone, install Python dependencies and rebuild the descriptive tables from committed item-level scores on CPU:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python 06-analysis/main_d1_paired_descriptive.py
python 06-analysis/main_d3_paired_descriptive.py q7b q14b g12b
```

These commands overwrite their corresponding descriptive text files with regenerated output. They do not execute SQL or run models. The scored records are in `05-runs/`; databases, question packs, generated model replies and weights are not included, so rescoring and model generation require obtaining the matching external inputs. The historical GPU launch builders also depend on planning and review artifacts that are not distributed; they are retained as research code and do not provide a complete fresh-clone launch workflow. A full rerun requires a CUDA GPU, a llama.cpp build, model weights, and the matching BIRD data; no paid API is required. Dataset and model downloads require network access and may be subject to their own terms.

## Repository layout

- `src/`: generation, scoring, and experiment utilities.
- `configs/`: experiment settings.
- `05-runs/`: saved scored records and run metadata.
- `06-analysis/`: analysis scripts and results.
- `08-writeup/`: experiment write-up.

## Licences

Code is under the [MIT licence](LICENSE). [BIRD Mini Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev) is CC BY-SA 4.0; databases and question packs are not redistributed. Qwen2.5 Coder 7B and 14B are Apache-2.0. Gemma 4 models are governed by the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Model weights are not redistributed.

## Caveats

This is a small, single-seed, single-prompt study. The planned sample and model ladder were cut, and the output budget differed for Gemma 4 E4B. D3 model sample sizes differ. The registered comparisons are inconclusive, and uncertainty from generation variability is not captured. The committed scores permit descriptive aggregation but do not independently reproduce SQL execution without the excluded inputs. The historical generation workflow is incomplete in this public copy.

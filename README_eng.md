[Русская версия](README.md)

# LLM Adaptation for Brand Tone of Voice

**Prompt Engineering vs. QLoRA | Qwen3.5-4B & 9B | RTX 3060 12 GB**

An independent applied ML study by Mikhail Demkov comparing prompt-based and parameter-efficient adaptation for rewriting neutral text in the communication style of T-Bank's Telegram channel while preserving factual content.

## Key findings

- QLoRA significantly improved content preservation and reduced judge-detected critical errors compared with the selected few-shot configurations of the same model size.
- No statistically significant difference in Tone of Voice Score (ToVS) was detected in the three primary comparisons. This does not establish equivalence.
- The 4B QLoRA model required 66.4% less peak allocated VRAM than 9B Few-shot for single requests and processed the batch workload 33.2% faster. However, its mean single-request latency was 29.2% higher in the tested implementation with unmerged adapters.

## Experimental design

Two models (Qwen3.5-4B and Qwen3.5-9B) were evaluated with four strategies each: baseline, zero-shot, dynamic few-shot (k=3 for 4B; k=5 for 9B), and QLoRA. The same 279 held-out inputs were used across all eight configurations (2,232 generations and 4,464 judge calls).

The dataset was created using reverse text style transfer, LLM-based quality checks, and deterministic checks for numbers and link placeholders. BGE-M3 semantic grouping was used to keep related publications from leaking across the primary splits. The final corpus contained 4,416 pairs: 1,729 train, 226 validation, 279 test, and 2,182 historical pairs excluded from the main experiment.

## Test results

| Model | Strategy | ToVS ↑ | CPS ↑ | CER ↓ | Detected errors |
|---|---|---:|---:|---:|---:|
| 4B | Baseline | 0.8086 | 0.9683 | 6.81% | 19 |
| 4B | Zero-shot | 0.8501 | 0.9152 | 13.26% | 37 |
| 4B | Few-shot (k=3) | 0.8765 | 0.9256 | 11.11% | 31 |
| 4B | QLoRA | 0.8838 | 0.9968 | 0.72% | 2 |
| 9B | Baseline | 0.8157 | 0.9545 | 6.09% | 17 |
| 9B | Zero-shot | 0.8620 | 0.9425 | 6.81% | 19 |
| 9B | Few-shot (k=5) | 0.8902 | 0.9703 | 4.66% | 13 |
| 9B | QLoRA | 0.8853 | 0.9939 | 0.36% | 1 |

ToVS measures style adherence, CPS measures content preservation, and CER is the proportion of generations with a critical error detected by the LLM judge (GPT-5.4). The primary statistical analysis used paired differences, cluster bootstrap (10,000 resamples), cluster sign-flip permutation tests (20,000 draws), and Holm correction across nine comparisons. All three CPS and all three CER comparisons were significant after correction; none of the ToVS comparisons were significant.

## Inference benchmark

| Metric | 4B QLoRA | 9B Few-shot |
|---|---:|---:|
| Mean TTFT (single, n=30) | 0.355 s | 2.678 s |
| Mean latency (single) | 19.75 s | 15.28 s |
| Peak allocated VRAM (single) | 3.21 GiB | 9.54 GiB |
| Batch workload time (n=279) | 28.03 min | 41.94 min |
| Batch throughput | 0.1659 requests/s | 0.1109 requests/s |

Measured on RTX 3060 12 GB with NF4 quantization, BF16 computation and static batching; generation timings exclude retrieval and tokenization. Batch sizes were selected separately. Validation prompting experiments were conducted on a Colab T4; do not directly compare those timings with the local benchmark.

## Notebook workflow

Run stages in order, not all notebooks simultaneously. Filenames below follow the local project layout.

| Stage | Notebook | Purpose |
|---|---|---|
| 1 | `01_Data_Preparation.ipynb` | Prepare corpus, neutralize publications, quality control, split dataset |
| 2 | `02_Prompting_And_Evaluation.ipynb` | Derive style specification, build prompts and retrieval, calibrate judge, select few-shot configurations |
| 3 | `03_QLoRA_Fine_Tuning.ipynb` | Train 4B and 9B adapters and evaluate on validation data |
| 4 | `04_Test_Eval.ipynb` | Generate test outputs, evaluate, run paired statistics and inference benchmarks |
| Optional | `exp.ipynb` | Exploratory analysis; not required for the main pipeline |

**Reproducibility status:** this is a research notebook workflow, not a fully portable one-command package. Some stages use Google Colab and Google Drive; others use local paths and CUDA. The original data and certain artifacts are not included in the public repository. Full reproduction requires authorized data, the relevant model/API access, compatible dependencies, and the path adjustments below. Exact bitwise reproduction is not guaranteed.

## Environment setup

Original local setup: Windows, Python 3.12, NVIDIA RTX 3060 (12 GB), 16 GB system RAM. Recorded local versions: PyTorch 2.11.0+cu128, Transformers 5.27.0, PEFT 0.22.0, bitsandbytes 0.50.2, Accelerate 1.16.0. Colab used a separate environment. Exported dependency locks should be generated from the actual environments before release; these recorded versions alone are not a complete lockfile.

Core dependencies: PyTorch with CUDA support, Transformers, PEFT, bitsandbytes, Accelerate, datasets, sentence-transformers, FlagEmbedding, sentencepiece, OpenAI SDK, NumPy, pandas, SciPy, matplotlib, tqdm, emoji, tiktoken, Jupyter/ipykernel. Install a compatible CUDA-enabled PyTorch build from https://pytorch.org/get-started/locally/ first; install the remaining dependencies using the provided `requirements.txt` (a starter list, not a tested lockfile).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# Install compatible CUDA PyTorch using the official installation selector.
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name tbank-tov --display-name "Python (TBank ToV)"
```

Select the kernel in VS Code/Jupyter. For Colab, mount Drive and set the project directory; use Colab Secrets for `OPENAI_API_KEY`. For local execution, set `OPENAI_API_KEY` in the environment (never commit credentials). Replace Colab-only imports and hard-coded Drive paths if running those notebooks locally. For example:

```python
import os
from pathlib import Path
from openai import OpenAI

PROJECT_DIR = Path(os.environ.get("TBANK_TOV_DIR", str(Path.cwd()))).resolve()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
```

Check every repeated initialization cell, not just the first one. In notebooks importing helper functions from other notebooks, update the referenced filenames to match this repository. Paid API calls require sufficient quota and access to the exact judge/neutralization model IDs; review costs before running. The original local training used `use_kernels=False` to avoid unavailable optimized kernels. Restart the kernel between large model stages if needed.

## Required inputs and generated artifacts (private workspace)

```text
TBank_ToV/
├── result.json                   # authorized Telegram export, stage 1 input
├── dataset_v1/
│   ├── train.jsonl
│   ├── validation.jsonl
│   ├── test.jsonl
│   ├── historical.jsonl
│   └── manifest.json
└── experiments_v1/
    ├── prompts/prompts_v1.json
    ├── retrieval/validation_retrieval_v1.jsonl
    ├── evaluation/evaluation_config_draft_v1.json
    ├── generations/validation_pilot_v1.jsonl
    ├── selected_prompting_config_v1.json
    ├── adapters/
    ├── final_test_config_v1.json
    └── test/
        ├── evaluation/test_scored_v1.jsonl
        ├── statistics/hypothesis_tests_v1.csv
        └── benchmark/
```

This is a guide to key artifacts, not an exhaustive dependency manifest. Stage 1 must produce the final JSONL splits and manifest; if an older notebook version does not contain the final export cells, those cells must be restored before running stage 2. Stage 2 produces prompts, retrieval and validation artifacts; stage 3 produces adapters and the frozen test configuration. Stage 4 consumes these artifacts and writes test generations, judge scores, aggregate statistics and benchmark outputs. Existing successful JSONL logs may be reused by resume logic; start in a clean workspace for a fresh run.

A compatible dataset row contains `id`, `date`, `semantic_group_id`, `split`, `neutral_text`, `target_text`, `dqs`, and `dataset_source`. Keep IDs unique and primary split groups disjoint. The manifest contains integrity hashes; create a matching manifest for any replacement data. An authorized replacement corpus permits testing the method, not reproducing the exact reported results.

## Data availability and limitations

The public repository is intended to contain source code and reviewed aggregate results only. The original Telegram export, text pairs, per-example outputs, embeddings and trained adapters are not distributed unless the necessary rights and platform permissions have been verified. This study is independent and is not affiliated with or endorsed by T-Bank.

The metrics are proxies based on an LLM judge. Calibration revealed weak discrimination between original and neutralized texts, and human-editor agreement was not established. Statistical significance does not establish metric validity. Results are specific to the dataset, models, quantization and inference implementation used in the experiments.

## Citation

Mikhail Demkov. *LLM Adaptation for Brand Tone of Voice: Prompt Engineering vs. QLoRA*. Independent applied research project, 2026.

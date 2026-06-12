# C — Yandex ML Challenge 2026, Contest C

**Goal:** small LLM inference on school questions. Baseline: vLLM 0.11.0 + Qwen3-0.6B.

## Files at root

| File | Purpose |
|---|---|
| `task.md` | Full competition rules |
| `dataset_ml_challenge.parquet` | 10K training rows (query + answer) |
| `simple_solution.zip` | Baseline solution (extract to inspect) |

## Entrypoint

`solution.py` — runs on container start. Reads `/workspace/input.pickle` (list of `{rid, question}`), writes `/workspace/output.json` (list of `{rid, answer}`). One answer per rid, no extras.

## Hard constraints

- **No network** at inference time — everything must ship in the image/zip
- **15 min** for 4000 queries on **L4 / 15GB VRAM / 8 CPU**
- Image < 20 GB, zip < 10 GB

## Weights

```sh
pip install -U "huggingface_hub>=0.23"
python download_weights.py   # → ./weights/ (Qwen3-0.6B, ~1.2 GB)
```

Must include `weights/` in zip and Docker image — no internet inside container.

## Docker

```sh
docker build -t my-solution .
mkdir -p out
docker run --rm --gpus all \
  -v "$PWD/example-dataset.pickle":/workspace/input.pickle \
  -v "$PWD/out":/workspace/out \
  my-solution
cat out/output.json
```

Base image: `cr.yandex/crp2q2b12lka2f8enigt/pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime` (PyTorch pre-installed).

## vLLM quirks (non-obvious)

- `VLLM_WORKER_MULTIPROC_METHOD=spawn` env required (already set in `solution.py`)
- `dtype="bfloat16"`, `gpu_memory_utilization=0.9`, `max_model_len=4096`
- `temperature=0.0`, `top_k=-1`
- Qwen3 chat template: `enable_thinking=False` — suppresses chain-of-thought tokens

## Training data

```python
import pandas as pd
df = pd.read_parquet("dataset_ml_challenge.parquet", engine="pyarrow")
```

## Zip submission

Flat structure — `Dockerfile`, `solution.py`, `weights/` at root. No wrapper folder, no double-nesting.

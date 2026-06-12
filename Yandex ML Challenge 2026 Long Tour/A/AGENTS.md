# AGENTS.md

## What this repo is

Yandex ML Challenge 2026 — combinatorial puzzle solver. Submission = `train.py` + `solve.py` + `Dockerfile` (+ optional `model.pt`).

At contest runtime the organizer **injects `gym.py` into `/workspace`**; participant code lives in `/opt/participant`. Never bundle your own `gym.py`.

---

## Directory layout

```
task.md          – Problem statement (Russian)
baseline/        – All participant code; work here
  gym.py         – Local copy of env (mirrors organizer's; may differ for hidden puzzles)
  train.py       – Fine-tunes ValueNet; writes model.pt + meta.json
  solve.py       – Loads model.pt; runs A* with V(s) heuristic; writes output_actions.csv
  common.py      – Tokenization, state_key(), backward_walks()
  model.py       – ValueNet architecture
  search.py      – Batched A* (solve_astar)
  check.py       – Validates output_actions.csv; writes verdict.txt + score.json
  generate_states.py – Generates input_states.jsonl
  Dockerfile     – python:3.11-slim + numpy + tqdm + torch (CPU-only)
  test_local.sh  – Full pipeline without Docker
  test_docker.sh – Full pipeline inside Docker (mirrors CI)
  viz_utils/     – Visualization helpers; not part of submission
  vizualization.ipynb  – Note: single 'a' in "vizualization"
```

---

## Puzzles (ENV_ID)

| `ENV_ID` | Puzzle |
|---|---|
| `game_15_2d` | 4×4 sliding tiles |
| `toggle_lights` | 7×7 Lights-Out |
| `cylinder_game` | 6×6 rotate-slide cylinder |

---

## Developer commands

All commands run from `baseline/`.

### Full pipeline (recommended for quick validation)
```bash
./test_local.sh <ENV_ID> [num_instances]
# e.g.
./test_local.sh game_15_2d 5
./test_local.sh toggle_lights 2

# Short time limits for smoke testing
TRAIN_TIME_LIMIT=60 SOLVE_TIME_LIMIT=30 ./test_local.sh toggle_lights 2
```
Results land in `baseline/work_test_local/`.

### Step-by-step (manual)
```bash
# 1. Generate instances
ENV_ID=game_15_2d python generate_states.py
ENV_ID=game_15_2d python generate_states.py --num_instances 20 --seed 42

# 2. Train
ENV_ID=game_15_2d python train.py
ENV_ID=game_15_2d python train.py --time_limit 60

# 3. Solve
ENV_ID=game_15_2d python solve.py
ENV_ID=game_15_2d python solve.py --time_limit 60

# 4. Check / score
ENV_ID=game_15_2d python check.py
cat verdict.txt
cat score.json
```

### Docker (mirrors CI exactly)
```bash
./test_docker.sh <ENV_ID> [num_instances]
./test_docker.sh game_15_2d 10

# Override resource limits (CI defaults: 8 CPUs, 32 GB)
TRAIN_CPUS=4 TRAIN_MEM=8g SOLVE_CPUS=4 SOLVE_MEM=8g ./test_docker.sh toggle_lights 10
TRAIN_TIME_LIMIT=300 SOLVE_TIME_LIMIT=120 ./test_docker.sh cylinder_game 5
```
Results land in `baseline/work_test_ci/`.

### Build image only
```bash
docker build -t rl-participant-local:test baseline/
```

---

## File I/O contract

| Script | Reads | Writes |
|---|---|---|
| `generate_states.py` | `gym.py` | `input_states.jsonl` |
| `train.py` | `gym.py` | `model.pt`, `meta.json` |
| `solve.py` | `gym.py`, `input_states.jsonl`, `model.pt` | `output_actions.csv` |
| `check.py` | `gym.py`, `input_states.jsonl`, `output_actions.csv` | `verdict.txt`, `score.json`, `details.jsonl` |

`output_actions.csv`: header `instance_id,actions`; actions are space-separated strings; empty `actions` = unsolved.

---

## Improved baseline vs original

| Aspect | Original (untouched) | Improved (current) |
|---|---|---|
| `state_key` | `json.dumps(to_jsonable(state))` — slow | MD5 hash of raw numpy `tobytes()` — 10-50× faster |
| `encode_tokens` | Python for-loop per cell type | Vectorized `np.eye()[indices]` broadcasting |
| Model hidden size | 128 → ~74K params | 256 → ~290K params |
| `max_walk` (train) | 60 (misses deep states) | 200 (covers all scramble depths) |
| `num_pairs` (train) | 40,000 | 100,000 |
| LR schedule | Constant 1e-3 | Cosine annealing (1e-3 → 1e-5, 100 epochs) |
| Token tensors | Recreated per batch | Precomputed once before training loop |
| A* weight `w` | 1.0 (unweighted) | 2.0 (weighted — greedier, faster) |
| `max_nodes` (A*) | 50,000 | 200,000 |
| State storage | `to_jsonable` (pure Python) | Raw `env.get_state()` (numpy arrays) |
| Fallback solver | None (unsolved = score 0) | Greedy BFS (`f=V(s)`) on A* timeout |

---

## Scoring

`score = baseline_length / moves` (capped at 2.0). Mean across all instances. Invalid/missing solution = 0. Max allowed moves = `4 × baseline_length + 20`.

---

## Memory limit (ML) safeguards

ML can occur on hidden puzzles with many cells (5000+) because:

1. **Training**: `tokens` array (100K × N_cells × 60 bytes) + `pairs` simultaneously can exceed 32 GB. Fix: `del pairs` after building tokens.
2. **Solve**: heap holds `max_nodes` full numpy state dicts. High branching factor × large states → memory pressure.

Current limits (solve.py `--max_nodes` / `--max_nodes_greedy`):
- A*: 100K nodes (half of original)
- Greedy fallback: 150K nodes

Time split between A* and greedy: 50/50 (vs original 80/20) — greedy needs more room for high-branching puzzles.

**Adaptive capping** (both train and solve auto-adjust):
- `train.py`: caps `num_pairs` so total tensor memory stays ≤ ~1.5 GB (min 5K pairs).
- `solve.py`: caps `max_nodes` so heap memory stays ≤ ~1 GB for A* and ~500 MB for greedy (min 5K nodes).

## Key constraints

- **No GPU** at contest runtime. Torch wheel is CPU-only; `torch.set_num_threads(min(8, os.cpu_count()))` is already set in both `train.py` and `solve.py`.
- **No network** in Docker (`--network none`, `--cap-drop=ALL`).
- **CI resources**: 8 CPU cores, 32 GB RAM, 8192 PID limit.
- **CI time limits**: `train.py` gets 50 min; `solve.py` gets 25 min for 1000 instances.
- **Safety margins**: `train.py` stops 20 s before deadline; `solve.py` stops 10 s before. Time per instance is dynamically apportioned.
- **Independent puzzle runs**: files from one puzzle run are not available to another.

## Environment variables

| Variable | Default | Notes |
|---|---|---|
| `ENV_ID` | `game_15_2d` | Required for all scripts |
| `TRAIN_TIME_LIMIT` | 60 s | Override for local testing |
| `SOLVE_TIME_LIMIT` | 60 s | Override for local testing |
| `TRAIN_CPUS` / `SOLVE_CPUS` | 4 (local), 8 (CI) | Docker resource limits |
| `TRAIN_MEM` / `SOLVE_MEM` | 8g (local), 32g (CI) | Docker memory limits |

---

## No test framework

There are no `pytest`/`unittest` files. Verification = run `check.py` and read `verdict.txt` / `score.json`.

## Gitignored generated files

`*.csv`, `*.pyc`, `*.jsonl` — never commit generated artifacts.

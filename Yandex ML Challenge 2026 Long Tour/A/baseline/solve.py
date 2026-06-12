"""Inference: load model.pt, run A* (with V as heuristic), write CSV."""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

import gym
import common
from common import state_key
from model import ValueNet
from search import solve_astar, solve_greedy


TIME_LIMIT_DEFAULT = 1 * 60
SAFETY_MARGIN = 10
MODEL_PATH = "model.pt"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = ValueNet()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def make_v_fn(env, model):
    if model is None:
        return lambda states: np.zeros(len(states), dtype=np.float32)

    def v_fn(states):
        tokens = np.stack([common.encode_tokens(env, s) for s in states])
        B, N, _ = tokens.shape
        parts = common.split_token_features(tokens.reshape(B * N, -1))
        dense = torch.from_numpy(parts["dense"].reshape(B, N, -1))
        cv = torch.from_numpy(parts["content_value"].reshape(B, N))
        tv = torch.from_numpy(parts["target_value"].reshape(B, N))
        with torch.no_grad():
            return model(dense, cv, tv).cpu().numpy()

    return v_fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="input_states.jsonl")
    parser.add_argument("--output", default="output_actions.csv")
    parser.add_argument("--time_limit", type=int,
                        default=int(os.environ.get("SOLVE_TIME_LIMIT", TIME_LIMIT_DEFAULT)))
    parser.add_argument("--max_nodes", type=int, default=100_000)
    parser.add_argument("--max_nodes_greedy", type=int, default=150_000)
    args = parser.parse_args()

    start = time.time()
    deadline = start + args.time_limit - SAFETY_MARGIN
    torch.set_num_threads(min(8, os.cpu_count() or 1))

    env = gym.make_env()

    # Adaptive max_nodes: cap heap memory to avoid ML on large-cell puzzles.
    env.reset()
    sample = env.get_state()
    if isinstance(sample, dict):
        state_bytes = sum(
            v.nbytes if isinstance(v, np.ndarray) else sys.getsizeof(v)
            for v in sample.values()
        )
    elif isinstance(sample, np.ndarray):
        state_bytes = sample.nbytes
    else:
        state_bytes = sys.getsizeof(sample)
    entry_bytes = state_bytes + 300  # heap entry + Python overhead
    max_by_mem = 1_000_000_000 // max(1, entry_bytes)
    if max_by_mem < args.max_nodes:
        print(f"  capping max_nodes: {args.max_nodes} → {max_by_mem} "
              f"(state ~{state_bytes // 1024} KB, {entry_bytes} B/entry)")
        args.max_nodes = max(5000, max_by_mem)
    max_by_mem_gb = 500_000_000 // max(1, entry_bytes)
    if max_by_mem_gb < args.max_nodes_greedy:
        args.max_nodes_greedy = max(5000, max_by_mem_gb)

    instances = load_jsonl(args.input)
    print(f"loaded {len(instances)} instances")

    model = load_model()
    print(f"model loaded: {model is not None}")

    env.reset()
    solved_state = env.get_state()
    solved_k = state_key(solved_state)
    v_fn = make_v_fn(env, model)

    n = len(instances)
    solved = 0
    greedy_solved = 0

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["instance_id", "actions"])
        writer.writeheader()

        for i, inst in enumerate(instances):
            iid = inst["instance_id"]
            if time.time() >= deadline:
                writer.writerow({"instance_id": iid, "actions": ""})
                continue

            remaining = n - i
            time_left = max(0.0, deadline - time.time())
            inst_budget = max(0.5, time_left / remaining)

            # Convert JSON state to raw env state for fast state_key hashing.
            env.set_state(inst["state"])
            raw_state = env.get_state()

            sol = None
            try:
                inst_deadline = time.time() + 0.5 * inst_budget
                sol = solve_astar(env, raw_state, solved_k, v_fn, inst_deadline,
                                  max_nodes=args.max_nodes)
            except Exception as e:
                print(f"  {iid} astar failed: {repr(e)}")

            if sol is None:
                try:
                    gb_deadline = time.time() + 0.5 * inst_budget
                    sol = solve_greedy(env, raw_state, solved_k, v_fn, gb_deadline,
                                       max_nodes=args.max_nodes_greedy)
                except Exception as e:
                    print(f"  {iid} greedy failed: {repr(e)}")
                if sol is not None:
                    greedy_solved += 1

            actions = sol or []
            writer.writerow({"instance_id": iid, "actions": " ".join(actions)})
            if actions:
                solved += 1

            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{n} solved={solved} (greedy={greedy_solved}) elapsed={time.time()-start:.0f}s")

    print(f"final: solved {solved}/{n} (greedy={greedy_solved}), time {time.time()-start:.1f}s")


if __name__ == "__main__":
    main()

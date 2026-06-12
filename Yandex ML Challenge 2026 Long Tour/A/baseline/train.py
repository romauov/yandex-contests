"""Hidden-game adaptation: fit V(s) on backward random walks; save model.pt."""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import gym
import common
from model import ValueNet


TIME_LIMIT_DEFAULT = 1 * 60
SAFETY_MARGIN = 20
MODEL_PATH = "model.pt"
META_PATH = "meta.json"


def collect_dataset(env, num_pairs, max_walk, seed):
    pairs = common.backward_walks(
        env, num_walks=max(100, num_pairs // max(1, max_walk // 2)),
        min_len=1, max_len=max_walk, seed=seed,
    )
    random.Random(seed + 1).shuffle(pairs)
    pairs = pairs[:num_pairs]
    if not pairs:
        return (
            np.zeros((0, 1, common.TOKEN_FEAT_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    tokens = np.stack([common.encode_tokens(env, s) for s, _ in pairs])
    labels = np.array([d for _, d in pairs], dtype=np.float32)
    del pairs  # free to_jsonable states before training (can be GB for large-cell puzzles)
    return tokens, labels


def precompute_tensors(tokens):
    """Convert full token array to model-ready tensors once."""
    B, N, _ = tokens.shape
    parts = common.split_token_features(tokens.reshape(B * N, -1))
    return (
        torch.from_numpy(parts["dense"].reshape(B, N, -1)),
        torch.from_numpy(parts["content_value"].reshape(B, N)),
        torch.from_numpy(parts["target_value"].reshape(B, N)),
    )


def finetune(model, tokens, labels, deadline, batch_size=256, lr=1e-3, max_epochs=1000):
    n = tokens.shape[0]
    if n == 0:
        return []
    opt = optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=1e-5)
    loss_fn = nn.SmoothL1Loss()
    history = []

    # Precompute tensors once.
    dense_all, cv_all, tv_all = precompute_tensors(tokens)
    labels_t = torch.from_numpy(labels)

    for epoch in range(max_epochs):
        if time.time() >= deadline:
            break
        idx = np.random.permutation(n)
        epoch_loss, steps = 0.0, 0
        for s in range(0, n, batch_size):
            if time.time() >= deadline:
                break
            sel = idx[s:s + batch_size]
            pred = model(dense_all[sel], cv_all[sel], tv_all[sel])
            loss = loss_fn(pred, labels_t[sel])
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg = epoch_loss / max(1, steps)
        history.append(avg)
        print(f"  epoch {epoch}: loss={avg:.4f}  lr={scheduler.get_last_lr()[0]:.2e}")
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--time_limit", type=int,
                        default=int(os.environ.get("TRAIN_TIME_LIMIT", TIME_LIMIT_DEFAULT)))
    parser.add_argument("--seed", type=int, default=239)
    parser.add_argument("--num_pairs", type=int, default=100000)
    parser.add_argument("--max_walk", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))

    start = time.time()
    deadline = start + args.time_limit - SAFETY_MARGIN

    env = gym.make_env()
    env_id = getattr(gym, "ENV_ID", "unknown")
    print(f"env_id={env_id}")

    # Adaptive num_pairs: cap total tensor memory to ~1.5 GB to avoid ML.
    # tokens (B, N, 15) float32 + dense (B, N, 13) float32 + cv/tv (B, N) int64
    sample_state = env.encode_state()
    n_cells = len(sample_state["content_types"])
    bytes_per_cell = (15 + 13) * 4 + 8 + 8  # ≈ 140 bytes/cell/pair
    bytes_per_pair = n_cells * bytes_per_cell
    max_safe_pairs = min(args.num_pairs, 1_500_000_000 // max(1, bytes_per_pair))
    max_safe_pairs = max(5000, max_safe_pairs)  # at least 5k
    if max_safe_pairs < args.num_pairs:
        print(f"  capping num_pairs: {args.num_pairs} → {max_safe_pairs} "
              f"(n_cells={n_cells}, {bytes_per_pair // 1024} KB/pair)")
    args.num_pairs = max_safe_pairs

    print("collecting data...")
    t0 = time.time()
    tokens, labels = collect_dataset(env, args.num_pairs, args.max_walk, args.seed)
    print(f"dataset: {tokens.shape[0]} pairs, {time.time()-t0:.1f}s")

    model = ValueNet()
    if os.path.exists(MODEL_PATH):
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        ckpt_env = ckpt.get("config", {}).get("env_id", None)
        if ckpt_env == env_id:
            model.load_state_dict(ckpt["state_dict"])
            print(f"loaded {MODEL_PATH} (env={ckpt_env}), fine-tuning")
        else:
            print(f"skipping {MODEL_PATH} (env={ckpt_env} != current {env_id}), training from scratch")
    else:
        print("training from scratch")

    print("fitting V...")
    history = finetune(
        model, tokens, labels, deadline,
        batch_size=args.batch_size, lr=args.lr,
    )

    torch.save(
        {"state_dict": model.state_dict(),
         "config": {"env_id": env_id, "history": history}},
        MODEL_PATH,
    )
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "env_id": env_id,
            "num_train_samples": int(tokens.shape[0]),
            "wall_time_sec": time.time() - start,
        }, f, indent=2)

    print(f"train.py done in {time.time()-start:.1f}s")


if __name__ == "__main__":
    main()

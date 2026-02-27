#!/usr/bin/env python3
"""
CIFAR-10 label-skew splitter (Dirichlet) with IID support.

Saves per-client .npz files (NumPy-version-safe, no pickling):
  data/<scenario>/client_{i}.npz
    - train_features: uint8 [N, 3, 32, 32]
    - train_labels:   int64 [N]

Heterogeneity levels:
  iid        -> uniform equal split (no Dirichlet)
  low        -> α = 10.0   (nearly IID)
  medium     -> α = 0.5    (moderate skew)
  high       -> α = 0.1    (severe skew)
"""

import argparse
from pathlib import Path
import numpy as np
from torchvision.datasets import CIFAR10


def level_to_alpha(level: str):
    level = level.lower()
    if level == "iid":
        return None
    if level == "low":
        return 10.0
    if level == "medium":
        return 0.1       # strong skew — clients dominated by 2-3 classes
    if level == "high":
        return 0.02      # extreme skew — each client dominated by 1-2 classes
    if level == "very_high":
        return 0.01
    raise ValueError("non_iid_level must be one of: iid, low, medium, high, very_high")


def iid_partition(y, n_clients, seed):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y))
    rng.shuffle(indices)
    splits = np.array_split(indices, n_clients)
    return [s.tolist() for s in splits]


def dirichlet_partition(y, n_clients, alpha, seed):
    rng = np.random.default_rng(seed)
    n_classes = int(y.max()) + 1
    idx_by_class = [np.where(y == k)[0].tolist() for k in range(n_classes)]
    for k in range(n_classes):
        rng.shuffle(idx_by_class[k])

    client_indices = [[] for _ in range(n_clients)]
    for k in range(n_classes):
        idx_k = idx_by_class[k]
        if len(idx_k) == 0:
            continue
        proportions = rng.dirichlet(alpha=np.full(n_clients, alpha))
        counts = (proportions * len(idx_k)).astype(int)
        diff = len(idx_k) - counts.sum()
        for i in range(abs(diff)):
            counts[i % n_clients] += 1 if diff > 0 else -1
        start = 0
        for cid in range(n_clients):
            c = counts[cid]
            if c > 0:
                client_indices[cid].extend(idx_k[start:start + c])
                start += c

    # ── Guarantee minimum samples per client ──
    # With very low alpha, some clients may get 0 samples.
    # Redistribute from the largest client to empty/tiny clients.
    MIN_SAMPLES = 50  # need at least this many for train/val split
    all_idx = np.concatenate([y_idx for y_idx in idx_by_class if len(y_idx) > 0]).tolist()
    rng.shuffle(all_idx)

    for cid in range(n_clients):
        if len(client_indices[cid]) < MIN_SAMPLES:
            # Find the client with the most samples and take from them
            donor = max(range(n_clients), key=lambda c: len(client_indices[c]))
            needed = MIN_SAMPLES - len(client_indices[cid])
            donated = client_indices[donor][-needed:]
            client_indices[donor] = client_indices[donor][:-needed]
            client_indices[cid].extend(donated)

    for cid in range(n_clients):
        rng.shuffle(client_indices[cid])
    return client_indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="data/cur_datasets")
    ap.add_argument("--num_clients", type=int, default=15)
    ap.add_argument("--non_iid_level", type=str, default="medium",
                    help="iid | low | medium | high | very_high")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    alpha = level_to_alpha(args.non_iid_level)

    ds = CIFAR10(root="data", train=True, download=args.download, transform=None)
    X = ds.data  # uint8 [N, 32, 32, 3]
    y = np.array(ds.targets, dtype=np.int64)

    if alpha is None:
        print(f"[splitter] IID uniform split for {args.num_clients} clients")
        client_idx = iid_partition(y, args.num_clients, seed=args.seed)
    else:
        print(f"[splitter] Dirichlet split alpha={alpha} for {args.num_clients} clients")
        client_idx = dirichlet_partition(y, args.num_clients, alpha=alpha, seed=args.seed)

    print(f"[splitter] Writing {args.num_clients} clients to {out_dir}")
    for cid in range(args.num_clients):
        idx = np.array(client_idx[cid], dtype=np.int64)
        Xc = X[idx]
        yc = y[idx]
        Xc = np.transpose(Xc, (0, 3, 1, 2)).copy()  # -> [Nc, 3, 32, 32]

        # Use np.savez — stores raw arrays, NO pickling, cross-version safe
        np.savez(out_dir / f"client_{cid}.npz",
                 train_features=Xc.astype(np.uint8),
                 train_labels=yc.astype(np.int64))

        binc = np.bincount(yc, minlength=10)
        print(f"  client_{cid}: N={len(yc)} | label_counts={binc.tolist()}")

    print("[splitter] Done.\n")


if __name__ == "__main__":
    main()

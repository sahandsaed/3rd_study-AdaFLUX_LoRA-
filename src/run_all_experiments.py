#!/usr/bin/env python3
"""
Memory-Efficient FL Experiment Runner — Multi-Heterogeneity
============================================================
Usage:
  python src/run_all_experiments.py --rounds 5 --device cuda --het_levels all --methods all
"""

import gc, json, time, argparse, sys
from pathlib import Path
from functools import reduce
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import config as cfg
import utils

from models import (
    build_vit_full, build_vit_lora, build_vit_adalora, build_vit_adaflux,
    collect_exchanged_keys,
)
from generic_client import (
    build_vit_preprocessor, load_client_data, get_params, set_params,
    train_client, eval_client,
)

HET_LEVELS = {
    "iid":    "IID (α=∞)",
    "medium": "Medium (α=0.1)",
    "high":   "High (α=0.02)",
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def fedavg(results: List[Tuple[List[np.ndarray], int]]) -> List[np.ndarray]:
    total = sum(n for _, n in results)
    stacked = [[a * n for a in p] for p, n in results]
    return [reduce(np.add, layer) / max(1, total) for layer in zip(*stacked)]

def blend_params(params_a, params_b, alpha):
    return [alpha * a + (1.0 - alpha) * b for a, b in zip(params_a, params_b)]

def compute_metrics(all_preds, all_labels, n_classes):
    p, l = all_preds.numpy(), all_labels.numpy()
    cm = confusion_matrix(l, p, labels=list(range(n_classes)))
    per_class = [float(cm[c, c] / max(1, cm[c].sum())) for c in range(n_classes)]
    return {
        "accuracy": float((p == l).mean()),
        "f1_macro": float(f1_score(l, p, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(l, p, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(l, p, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(l, p, average="macro", zero_division=0)),
        "per_class_accuracy": per_class,
    }

def bytes_exchanged(params):
    return sum(a.nbytes for a in params)

def make_optimizer(model, lr=None):
    return torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr or float(cfg.lr), weight_decay=float(cfg.weight_decay),
    )

# ═══════════════════════════════════════════════════════════════════════════════
#  FedAvg experiment (Full FT, LoRA, AdaLoRA)
# ═══════════════════════════════════════════════════════════════════════════════

def run_fedavg_experiment(
    method_name, builder_fn, args, device, n_clients, key_method, data_root, het_level,
):
    out_dir = Path("results") / het_level / method_name
    if (out_dir / "history.json").exists():
        print(f"\n  ⏭️  [{het_level}] {method_name} — ALREADY DONE, skipping")
        with open(out_dir / "history.json") as f:
            return json.load(f)

    print(f"\n{'='*60}")
    print(f"  [{het_level.upper()}] {method_name}")
    print(f"{'='*60}\n")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = builder_fn(num_classes=int(cfg.n_classes)).to(device)
    exch_keys = collect_exchanged_keys(model.state_dict().keys(),
                                        method=key_method, include_head=True)
    prep_fn = build_vit_preprocessor(model)
    global_params = get_params(model, exch_keys)

    n_cls = sum(1 for k in exch_keys if "classifier" in k)
    print(f"  [{method_name}] Exchanged: {len(exch_keys)} keys, {n_cls} classifier")

    history = {
        "het_level": het_level, "method": method_name,
        "round": [], "loss": [], "accuracy": [],
        "f1_macro": [], "f1_weighted": [],
        "precision_macro": [], "recall_macro": [],
        "per_class_accuracy": [], "per_client_accuracy": [],
        "comm_bytes_per_round": [], "round_time_sec": [],
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
    }

    total_start = time.time()
    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        fit_ids = np.random.choice(n_clients, size=min(args.fit_clients, n_clients), replace=False)

        updates, comm_bytes = [], 0
        for cid in fit_ids:
            set_params(model, exch_keys, global_params)
            optimizer = make_optimizer(model)
            loader = load_client_data(data_root, cid, args.fold, train=True)
            train_client(model, prep_fn, device, loader, optimizer, args.local_epochs)
            client_params = get_params(model, exch_keys)
            updates.append((client_params, len(loader.dataset)))
            comm_bytes += bytes_exchanged(client_params) * 2
            del optimizer, loader; gc.collect()

        global_params = fedavg(updates)

        all_preds, all_labels = [], []
        losses, accs, per_client_acc = [], [], []
        for cid in range(n_clients):
            set_params(model, exch_keys, global_params)
            val_loader = load_client_data(data_root, cid, args.fold, train=False)
            loss, acc, preds, labels = eval_client(model, prep_fn, device, val_loader)
            losses.append(loss); accs.append(acc); per_client_acc.append(acc)
            all_preds.append(preds); all_labels.append(labels)
            del val_loader

        metrics = compute_metrics(torch.cat(all_preds), torch.cat(all_labels), int(cfg.n_classes))
        avg_loss = float(np.mean(losses))
        round_time = time.time() - t0

        history["round"].append(rnd)
        history["loss"].append(avg_loss)
        history["accuracy"].append(metrics["accuracy"])
        history["f1_macro"].append(metrics["f1_macro"])
        history["f1_weighted"].append(metrics["f1_weighted"])
        history["precision_macro"].append(metrics["precision_macro"])
        history["recall_macro"].append(metrics["recall_macro"])
        history["per_class_accuracy"].append(metrics["per_class_accuracy"])
        history["per_client_accuracy"].append(per_client_acc)
        history["comm_bytes_per_round"].append(comm_bytes)
        history["round_time_sec"].append(round_time)

        print(f"  [{het_level}] Round {rnd:2d} | Loss {avg_loss:.4f} | Acc {metrics['accuracy']:.4f} "
              f"| F1m {metrics['f1_macro']:.4f} | {round_time:.1f}s")
        torch.cuda.empty_cache(); gc.collect()

    history["total_time_sec"] = time.time() - total_start
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    ckpt_dir = Path("checkpoints") / het_level / method_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"keys": exch_keys, "params": global_params}, ckpt_dir / "global_final.pt")

    print(f"\n  ✅ [{het_level}] {method_name} done — {history['total_time_sec']:.1f}s | "
          f"Acc={history['accuracy'][-1]:.4f}  F1={history['f1_macro'][-1]:.4f}\n")
    del model; torch.cuda.empty_cache(); gc.collect()
    return history


# ═══════════════════════════════════════════════════════════════════════════════
#  AdaFLUX-LoRA — Similarity-Weighted Personalized FL
#
#  WHY NOT DBSCAN: With 5 clients per round, DBSCAN cannot reliably find
#  multiple clusters. It always collapses to 1 cluster = plain FedAvg.
#
#  SOLUTION: Soft similarity weighting. Instead of forcing clients into
#  discrete clusters, weight each client's contribution continuously
#  by how similar they are to every other client.
#
#  Under IID:  all similarities ≈ equal → weights ≈ uniform → FedAvg
#  Under het:  cat-client upweights cat-clients → specialization
#
#  Works with ANY number of clients >= 2. No epsilon, no min_samples.
# ═══════════════════════════════════════════════════════════════════════════════

TEMPERATURE = 0.5    # softmax temperature (lower = more personalized)
EVAL_ALPHA  = 0.5    # eval = alpha * personalized + (1-alpha) * global
ANCHOR      = 0.6    # anchor personalized to global each round


def run_adaflux_experiment(args, device, n_clients, data_root, het_level):
    method_name = "FL_AdaFLUX_LoRA"
    out_dir = Path("results") / het_level / method_name

    if (out_dir / "history.json").exists():
        print(f"\n  ⏭️  [{het_level}] {method_name} — ALREADY DONE, skipping")
        with open(out_dir / "history.json") as f:
            return json.load(f)

    print(f"\n{'='*60}")
    print(f"  [{het_level.upper()}] {method_name}  (OURS)")
    print(f"{'='*60}\n")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_vit_adaflux(num_classes=int(cfg.n_classes)).to(device)
    exch_keys = collect_exchanged_keys(model.state_dict().keys(),
                                        method="lora", include_head=True)
    prep_fn = build_vit_preprocessor(model)
    global_params = get_params(model, exch_keys)

    # Classifier key indices for descriptors
    cls_indices = [i for i, k in enumerate(exch_keys) if "classifier" in k]
    assert cls_indices, f"BUG: No classifier keys! First 5: {exch_keys[:5]}"
    cls_dims = sum(global_params[i].size for i in cls_indices)
    print(f"  [AdaFLUX] Exchanged: {len(exch_keys)} keys, "
          f"{len(cls_indices)} classifier ({cls_dims} dims)")

    # Persistent per-client personalized models
    client_models: Dict[int, List[np.ndarray]] = {}

    history = {
        "het_level": het_level, "method": method_name,
        "round": [], "loss": [], "accuracy": [],
        "f1_macro": [], "f1_weighted": [],
        "precision_macro": [], "recall_macro": [],
        "per_class_accuracy": [], "per_client_accuracy": [],
        "comm_bytes_per_round": [], "round_time_sec": [],
        "similarity_info": [],
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
    }

    total_start = time.time()
    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        fit_ids = np.random.choice(n_clients, size=min(args.fit_clients, n_clients), replace=False)

        # ── PHASE 1: TRAIN (identical to FedAvg) ────────────────────
        client_updates = {}
        round_descs = {}
        comm_bytes = 0

        for cid in fit_ids:
            set_params(model, exch_keys, global_params)
            optimizer = make_optimizer(model)
            loader = load_client_data(data_root, cid, args.fold, train=True)
            train_client(model, prep_fn, device, loader, optimizer, args.local_epochs)
            client_params = get_params(model, exch_keys)
            comm_bytes += bytes_exchanged(client_params) * 2

            cls_delta = np.concatenate([
                (client_params[i] - global_params[i]).ravel() for i in cls_indices
            ])
            round_descs[int(cid)] = cls_delta
            client_updates[int(cid)] = (client_params, len(loader.dataset))
            del optimizer, loader; gc.collect()

        # ── PHASE 2: SIMILARITY-WEIGHTED PERSONALIZATION ────────────
        fit_cids = sorted(client_updates.keys())
        n_fit = len(fit_cids)

        # Build normalized descriptor matrix
        X = np.stack([round_descs[c] for c in fit_cids])
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X_norm = X / np.maximum(norms, 1e-8)
        sim = X_norm @ X_norm.T  # cosine similarity [n_fit, n_fit]

        # Log similarity diagnostics
        upper_tri = sim[np.triu_indices(n_fit, k=1)]
        sim_info = {
            "min": float(upper_tri.min()) if len(upper_tri) else 0,
            "max": float(upper_tri.max()) if len(upper_tri) else 0,
            "mean": float(upper_tri.mean()) if len(upper_tri) else 0,
            "personalized_clients": 0,
        }

        for idx_i, ci in enumerate(fit_cids):
            # Softmax weights
            logits = sim[idx_i] / max(TEMPERATURE, 1e-6)
            logits = logits - logits.max()
            exp_l = np.exp(logits)
            w = exp_l / exp_l.sum()

            # Personalized = weighted sum of all participants' params
            personalized = [np.zeros_like(a) for a in global_params]
            for idx_j, cj in enumerate(fit_cids):
                params_j = client_updates[cj][0]
                for k in range(len(personalized)):
                    personalized[k] += w[idx_j] * params_j[k]

            # Momentum: blend with previous personalized model
            if ci in client_models:
                client_models[ci] = blend_params(personalized, client_models[ci], 0.7)
            else:
                client_models[ci] = personalized

        # ── PHASE 3: GLOBAL UPDATE (identical to FedAvg) ────────────
        all_updates = [(p, n) for p, n in client_updates.values()]
        global_params = fedavg(all_updates)

        # ── Anchor all personalized models to global ────────────────
        for ci in client_models:
            client_models[ci] = blend_params(client_models[ci], global_params, ANCHOR)

        sim_info["personalized_clients"] = len(client_models)

        # ── PHASE 4: EVALUATE ───────────────────────────────────────
        all_preds, all_labels = [], []
        losses, accs, per_client_acc = [], [], []
        for cid in range(n_clients):
            if cid in client_models:
                eval_params = blend_params(client_models[cid], global_params, EVAL_ALPHA)
            else:
                eval_params = global_params

            set_params(model, exch_keys, eval_params)
            val_loader = load_client_data(data_root, cid, args.fold, train=False)
            loss, acc, preds, labels = eval_client(model, prep_fn, device, val_loader)
            losses.append(loss); accs.append(acc); per_client_acc.append(acc)
            all_preds.append(preds); all_labels.append(labels)
            del val_loader

        metrics = compute_metrics(torch.cat(all_preds), torch.cat(all_labels), int(cfg.n_classes))
        avg_loss = float(np.mean(losses))
        round_time = time.time() - t0

        history["round"].append(rnd)
        history["loss"].append(avg_loss)
        history["accuracy"].append(metrics["accuracy"])
        history["f1_macro"].append(metrics["f1_macro"])
        history["f1_weighted"].append(metrics["f1_weighted"])
        history["precision_macro"].append(metrics["precision_macro"])
        history["recall_macro"].append(metrics["recall_macro"])
        history["per_class_accuracy"].append(metrics["per_class_accuracy"])
        history["per_client_accuracy"].append(per_client_acc)
        history["comm_bytes_per_round"].append(comm_bytes)
        history["round_time_sec"].append(round_time)
        history["similarity_info"].append(sim_info)

        print(f"  [{het_level}] Round {rnd:2d} | Loss {avg_loss:.4f} | Acc {metrics['accuracy']:.4f} "
              f"| F1m {metrics['f1_macro']:.4f} "
              f"| Sim [{sim_info['min']:.2f},{sim_info['max']:.2f}] "
              f"| Personal {sim_info['personalized_clients']}/{n_clients} "
              f"| {round_time:.1f}s")
        torch.cuda.empty_cache(); gc.collect()

    history["total_time_sec"] = time.time() - total_start
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    ckpt_dir = Path("checkpoints") / het_level / method_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"keys": exch_keys, "params": global_params}, ckpt_dir / "global_final.pt")

    print(f"\n  ✅ [{het_level}] {method_name} done — {history['total_time_sec']:.1f}s | "
          f"Acc={history['accuracy'][-1]:.4f}  F1={history['f1_macro'][-1]:.4f}\n")
    del model; torch.cuda.empty_cache(); gc.collect()
    return history


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds",        type=int, default=5)
    ap.add_argument("--fit_clients",   type=int, default=5)
    ap.add_argument("--local_epochs",  type=int, default=1)
    ap.add_argument("--fold",          type=int, default=0)
    ap.add_argument("--device",        type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--methods",       type=str, default="all",
                    help="Comma-separated: full,lora,adalora,adaflux  or 'all'")
    ap.add_argument("--het_levels",    type=str, default="all",
                    help="Comma-separated: iid,medium,high  or 'all'")
    args = ap.parse_args()

    device = torch.device(args.device)
    n_clients = int(cfg.n_clients)

    methods = (args.methods.lower().split(",") if args.methods != "all"
               else ["full", "lora", "adalora", "adaflux"])
    het_levels = (args.het_levels.lower().split(",") if args.het_levels != "all"
                  else ["iid", "medium", "high"])

    for h in het_levels:
        if h not in HET_LEVELS:
            raise ValueError(f"Unknown '{h}'. Choose from: {list(HET_LEVELS)}")

    grand_summary = {}
    for het in het_levels:
        utils.set_seed(int(cfg.random_seed) + args.fold)
        data_root = str(ROOT_DIR / "data" / het)

        print(f"\n{'#'*60}")
        print(f"#  HETEROGENEITY: {HET_LEVELS[het]}")
        print(f"#  Data dir: {data_root}")
        print(f"{'#'*60}")

        if not Path(data_root).exists() or not (Path(data_root) / "client_0.npz").exists():
            print(f"  ⚠️  Data not found! Run: python tools/make_splits.py --non_iid_level {het} --out_dir data/{het} --download")
            continue

        het_histories = {}
        if "full" in methods:
            het_histories["FL_FullFT"] = run_fedavg_experiment(
                "FL_FullFT", build_vit_full, args, device, n_clients,
                key_method="full", data_root=data_root, het_level=het)
        if "lora" in methods:
            het_histories["FL_LoRA"] = run_fedavg_experiment(
                "FL_LoRA", build_vit_lora, args, device, n_clients,
                key_method="lora", data_root=data_root, het_level=het)
        if "adalora" in methods:
            het_histories["FL_AdaLoRA"] = run_fedavg_experiment(
                "FL_AdaLoRA", build_vit_adalora, args, device, n_clients,
                key_method="lora", data_root=data_root, het_level=het)
        if "adaflux" in methods:
            het_histories["FL_AdaFLUX_LoRA"] = run_adaflux_experiment(
                args, device, n_clients, data_root=data_root, het_level=het)

        grand_summary[het] = {}
        for name, h in het_histories.items():
            grand_summary[het][name] = {
                "final_accuracy":    h["accuracy"][-1]    if h["accuracy"]    else 0,
                "final_f1_macro":    h["f1_macro"][-1]    if h["f1_macro"]    else 0,
                "final_f1_weighted": h["f1_weighted"][-1] if h["f1_weighted"] else 0,
                "final_loss":        h["loss"][-1]        if h["loss"]        else 0,
                "total_time_sec":    h.get("total_time_sec", 0),
                "trainable_params":  h.get("trainable_params", 0),
                "total_params":      h.get("total_params", 0),
                "total_comm_bytes":  sum(h.get("comm_bytes_per_round", [])),
            }

    summary_dir = Path("results"); summary_dir.mkdir(exist_ok=True)
    with open(summary_dir / "grand_summary.json", "w") as f:
        json.dump(grand_summary, f, indent=2)

    print("\n" + "="*80)
    print("  ALL EXPERIMENTS COMPLETE")
    print("="*80)
    print(f"  {'Het':<8} {'Method':<20} {'Acc':>8} {'F1m':>8} {'Params':>12} {'Time':>8}")
    print("-"*70)
    for het, md in grand_summary.items():
        for name, s in md.items():
            print(f"  {het:<8} {name:<20} {s['final_accuracy']:8.4f} "
                  f"{s['final_f1_macro']:8.4f} {s['trainable_params']:>12,} {s['total_time_sec']:7.0f}s")
    print()

if __name__ == "__main__":
    main()

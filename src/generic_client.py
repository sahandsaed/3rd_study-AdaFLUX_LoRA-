"""
Memory-efficient FL client helpers — uses a SINGLE shared model on GPU.

Instead of creating N model copies, one model is reused for all clients.
Each client only differs in which data partition it loads (client_id).
Parameters are swapped in/out as numpy arrays on CPU.
"""

import gc
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
if not hasattr(np, "float_"):
    np.float_ = np.float64

import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import config as cfg


# ── Dataset ──────────────────────────────────────────────────────────────────

class CombinedDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X, self.y = X, y
    def __len__(self):
        return int(self.y.shape[0])
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ── Preprocessing ────────────────────────────────────────────────────────────

def build_vit_preprocessor(model):
    size = int(getattr(model.config, "image_size", 224))
    mean = torch.tensor(getattr(model.config, "image_mean", [0.5]*3)).view(1, 3, 1, 1)
    std  = torch.tensor(getattr(model.config, "image_std",  [0.5]*3)).view(1, 3, 1, 1)

    def _prep(x, device):
        if x.dim() == 3: x = x.unsqueeze(1)
        if x.size(1) == 1: x = x.repeat(1, 3, 1, 1)
        x = x.to(device, dtype=torch.float32)
        if torch.max(x) > 1.5: x = x / 255.0
        try:
            x = F.interpolate(x, size=(size, size), mode="bicubic",
                              align_corners=False, antialias=True)
        except TypeError:
            x = F.interpolate(x, size=(size, size), mode="bicubic",
                              align_corners=False)
        x = (x - mean.to(device)) / std.to(device)
        return {"pixel_values": x}
    return _prep


# ── Descriptor (used by AdaFLUX only) ───────────────────────────────────────

@torch.no_grad()
def vit_descriptor_vector(model, loader, device, max_batches=2, k=64):
    model.eval()
    embs, labels = [], []
    for b, (xb, yb) in enumerate(loader):
        if b >= max_batches: break
        xb = xb.to(device, dtype=torch.float32)
        if xb.dim() == 3: xb = xb.unsqueeze(1)
        if xb.size(1) == 1: xb = xb.repeat(1, 3, 1, 1)
        if torch.max(xb) > 1.5: xb = xb / 255.0
        size = int(getattr(model.config, "image_size", 224))
        try:
            xb = F.interpolate(xb, size=(size, size), mode="bicubic",
                               align_corners=False, antialias=True)
        except TypeError:
            xb = F.interpolate(xb, size=(size, size), mode="bicubic",
                               align_corners=False)
        feats = model.vit(pixel_values=xb).last_hidden_state
        embs.append(feats.mean(dim=1).cpu())
        labels.append(yb.cpu())
    if not embs:
        return np.zeros((2*k + 10,), dtype=np.float32)
    Z = torch.cat(embs); Y = torch.cat(labels).to(torch.int64)
    mu  = Z.mean(0)[:k]; var = Z.var(0)[:k]
    hist = torch.bincount(Y, minlength=10).float()
    hist = hist / hist.sum().clamp_min(1.0)
    return torch.cat([mu, var, hist]).numpy().astype(np.float32)


# ── Data loading ─────────────────────────────────────────────────────────────

def _load_client_arrays(data_root, client_id):
    """Load raw arrays from .npz (preferred) or legacy .npy."""
    data_root = Path(data_root)
    npz = data_root / f"client_{client_id}.npz"
    npy = data_root / f"client_{client_id}.npy"
    if npz.exists():
        d = np.load(npz)
        return d["train_features"], d["train_labels"]
    elif npy.exists():
        d = np.load(npy, allow_pickle=True).item()
        return d["train_features"], d["train_labels"]
    raise FileNotFoundError(f"No data at {npz} or {npy}. Run tools/make_splits.py.")


def load_client_data(data_root, client_id, fold=0, train=True):
    """Returns a DataLoader for one client."""
    features, labels = _load_client_arrays(data_root, client_id)
    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.int64)
    Xtr, Xv, ytr, yv = train_test_split(
        X, y, test_size=float(cfg.client_eval_ratio),
        random_state=int(cfg.random_seed) + fold)
    if train:
        return DataLoader(CombinedDataset(Xtr, ytr),
                          batch_size=int(cfg.batch_size), shuffle=True)
    return DataLoader(CombinedDataset(Xv, yv),
                      batch_size=int(cfg.test_batch_size), shuffle=False)


# ── Parameter exchange helpers ───────────────────────────────────────────────

def get_params(model, keys):
    sd = model.state_dict()
    return [sd[k].detach().cpu().numpy() for k in keys]


def set_params(model, keys, params):
    with torch.no_grad():
        sd = model.state_dict()
        for k, v in zip(keys, params):
            sd[k].copy_(torch.tensor(v))


# ── Single-model train / eval functions ──────────────────────────────────────

def train_client(model, prep_fn, device, loader, optimizer, local_epochs):
    """Train the single shared model on one client's data."""
    for _ in range(local_epochs):
        model.train()
        for xb, yb in loader:
            inp = prep_fn(xb, device)
            inp["labels"] = yb.to(device)
            out = model(**inp)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()


@torch.no_grad()
def eval_client(model, prep_fn, device, loader):
    """Evaluate the single shared model on one client's validation data."""
    model.eval()
    total, correct, running = 0, 0, 0.0
    all_preds, all_labels = [], []
    for xb, yb in loader:
        inp = prep_fn(xb, device)
        inp["labels"] = yb.to(device)
        out = model(**inp)
        preds = out.logits.argmax(-1).cpu()
        total += yb.numel()
        correct += (preds == yb).sum().item()
        running += out.loss.item()
        all_preds.append(preds)
        all_labels.append(yb)
    loss = running / max(1, len(loader))
    acc = correct / max(1, total)
    return loss, acc, torch.cat(all_preds), torch.cat(all_labels)

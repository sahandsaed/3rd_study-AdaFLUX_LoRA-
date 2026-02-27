"""
Model builders for all four federated fine-tuning strategies.

Strategies:
  1. FL + Full Fine-Tuning  (all parameters trainable)
  2. FL + LoRA              (standard LoRA adapters)
  3. FL + AdaLoRA           (AdaLoRA without FLUX clustering)
  4. FL + AdaFLUX-LoRA      (AdaLoRA + FLUX clustering — ours)

All builders return a ViT model ready for training.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import config as cfg

from transformers import ViTForImageClassification
from peft import LoraConfig, AdaLoraConfig, get_peft_model


# ── helpers ──────────────────────────────────────────────────────────────────

def _print_param_stats(model, tag: str):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100 * trainable / total if total else 0
    print(f"[{tag}] Trainable: {trainable:,} / {total:,} ({pct:.2f}%)")
    return trainable, total


def collect_exchanged_keys(state_dict_keys, method: str, include_head: bool = False):
    """Return the keys that are exchanged between clients and server."""
    if method == "full":
        keys = list(state_dict_keys)
    else:
        keys = [k for k in state_dict_keys if "lora_" in k]
    if include_head:
        # PEFT wraps classifier as base_model.model.classifier.modules_to_save...
        keys += [k for k in state_dict_keys if "classifier" in k]
    return sorted(set(keys))


# ── 1. Full Fine-Tuning ─────────────────────────────────────────────────────

def build_vit_full(num_classes: int):
    """All parameters are trainable.  No PEFT wrapper."""
    model = ViTForImageClassification.from_pretrained(
        cfg.hf_model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    for p in model.parameters():
        p.requires_grad = True
    _print_param_stats(model, "Full-FT")
    return model


# ── 2. Standard LoRA ────────────────────────────────────────────────────────

def build_vit_lora(num_classes: int):
    """Standard LoRA (fixed-rank) adapters on Q/K/V projections + classifier."""
    model = ViTForImageClassification.from_pretrained(
        cfg.hf_model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.class_lora_target_modules,
        bias="none",
        modules_to_save=["classifier"],
    )
    model = get_peft_model(model, lora_cfg)
    for n, p in model.named_parameters():
        p.requires_grad = ("lora_" in n) or ("classifier" in n)
    _print_param_stats(model, "LoRA")
    return model


# ── 3. AdaLoRA (no FLUX clustering) ─────────────────────────────────────────

def build_vit_adalora(num_classes: int):
    """AdaLoRA with rank-adaptation schedule.  Same as yours but run *without*
    FLUX clustering on the server side."""
    model = ViTForImageClassification.from_pretrained(
        cfg.hf_model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    # total_step must be > tfinal to allow budgeting phase
    total_step = max(cfg.adalora_tfinal + 100, 1000)
    adalora_cfg = AdaLoraConfig(
        r=cfg.lora_r,
        init_r=cfg.lora_r,
        tinit=cfg.adalora_tinit,
        tfinal=cfg.adalora_tfinal,
        deltaT=cfg.adalora_deltaT,
        beta1=cfg.adalora_beta1,
        beta2=cfg.adalora_beta2,
        orth_reg_weight=cfg.adalora_orth_reg,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.class_lora_target_modules,
        bias="none",
        modules_to_save=["classifier"],
        total_step=total_step,
    )
    model = get_peft_model(model, adalora_cfg)
    for n, p in model.named_parameters():
        p.requires_grad = ("lora_" in n) or ("classifier" in n)
    _print_param_stats(model, "AdaLoRA")
    return model


# ── 4. AdaFLUX-LoRA (ours) ──────────────────────────────────────────────────

def build_vit_adaflux(num_classes: int):
    """Identical model to AdaLoRA — the FLUX clustering difference is on the
    *server* side.  Kept as a separate builder for clarity."""
    model = build_vit_adalora(num_classes)
    # Re-print with correct tag
    _print_param_stats(model, "AdaFLUX-LoRA (ours)")
    return model

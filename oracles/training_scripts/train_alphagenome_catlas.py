"""AlphaGenome CATLAS cross-oracle fine-tuning.
python oracles/training_scripts/train_alphagenome_catlas.py --strategy full --name eval
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.extensions.finetuning.transfer import load_trunk, remove_all_heads
from alphagenome_pytorch.extensions.finetuning.training import create_lr_scheduler

from pathlib import Path
ORACLES_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ORACLES_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from oracles.datasets.loaders import CatlasAccessibilityDataset 
from oracles.evaluation.catlas_oracle_metrics import N_TASKS, IMMUNE_CELL_NAMES, IMMUNE_INDICES  
from oracles.evaluation.catlas_oracle_metrics import per_task_auroc as _shared_per_task_auroc  
from oracles.architectures.alphagenome_head import MPRAHead3 

SPLIT_DIR = ORACLES_DIR / "datasets" / "catlas"
DESIGN_CSV = str(SPLIT_DIR / "catlas_design.csv")
EVAL_CSV = str(SPLIT_DIR / "catlas_eval.csv")
DEFAULT_WEIGHTS = str(ORACLES_DIR / "architectures" / "pretrained_weights" / "model_fold_0.safetensors")
CKPT_DIR = ORACLES_DIR / "checkpoints" / "alphagenome" / "catlas"


CROSS_SPLITS = {
    "design": (DESIGN_CSV, EVAL_CSV),
    "eval": (EVAL_CSV, DESIGN_CSV),
}


def amp_context(device, use_amp):
    if use_amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def encode_nlc(model, seq, device):
    """Run the CNN encoder and return NLC features (B, n_positions, 1536).

    ``encoder_only`` returns NCL (B, 1536, S); MPRAHead3 normalizes over the 1536
    channel dim, so transpose to channels-last here. Do not remove the assert.
    """
    org = torch.zeros(seq.shape[0], dtype=torch.long, device=device)
    enc = model(seq, org, encoder_only=True)["encoder_output"]  # (B, 1536, n_pos)
    assert enc.shape[1] == 1536, (
        f"expected NCL (B, 1536, n_pos) from encoder_only, got {tuple(enc.shape)}; "
        f"the transpose below would be wrong.")
    return enc.transpose(1, 2).contiguous()                     # (B, n_pos, 1536)


def per_task_auroc(logits: torch.Tensor, targets: torch.Tensor) -> np.ndarray:
    """
    AUROC per task. Thin wrapper over the shared implementation so the number logged
    during training is computed identically to the one the evaluator reports.

    Tasks with no positive or no negative example in the epoch are NaN -- unavoidable on
    a 204-track atlas where rare cell types can be all-zero in a slice. Aggregate with
    np.nanmean.
    """
    return _shared_per_task_auroc(logits.numpy(), targets.numpy())


def build_model(weights_path, device, gradient_checkpointing=False):
    model = AlphaGenome(gradient_checkpointing=gradient_checkpointing)
    model = load_trunk(model, weights_path, exclude_heads=True)
    model = remove_all_heads(model)  # accessibility prediction needs no track head
    return model.to(device)


# --------------------------------------------------------------------------- #
# PROBE: precompute frozen-encoder features, then train the head on them.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def precompute_features(model, dataset, device, batch_size, use_amp):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    feats, tgts = [], []
    for seq, target in tqdm(loader, desc=" encode", leave=False):
        seq = seq.to(device)
        with amp_context(device, use_amp):
            enc = encode_nlc(model, seq, device)
        feats.append(enc.float().cpu())
        tgts.append(target)
    return TensorDataset(torch.cat(feats), torch.cat(tgts))


def run_probe(model, train_ds, val_ds, args, device, out_dir):
    print("Precomputing encoder features (frozen backbone)...")
    train_feat = precompute_features(model, train_ds, device, args.encode_batch, args.amp)
    val_feat = precompute_features(model, val_ds, device, args.encode_batch, args.amp)

    head = MPRAHead3(n_positions=args.n_positions, hidden_size=args.hidden_size,
                     dropout=args.dropout, n_tasks=N_TASKS).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.head_lr,
                                 weight_decay=args.weight_decay)

    train_loader = DataLoader(train_feat, batch_size=args.head_batch, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_feat, batch_size=args.head_batch, shuffle=False,
                            num_workers=2, pin_memory=True)

    def head_forward_epoch(loader, train):
        head.train(train)
        total, preds_all, tgts_all, n_batches = 0.0, [], [], 0
        ctx = nullcontext() if train else torch.no_grad()
        with ctx:
            for enc, target in tqdm(loader, desc=(" train" if train else "  val"), leave=False):
                enc, target = enc.to(device), target.to(device)
                logits = head(enc)
                loss = F.binary_cross_entropy_with_logits(logits.float(), target)
                if train:
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                total += loss.item(); n_batches += 1
                preds_all.append(logits.detach().float().cpu()); tgts_all.append(target.cpu())
        p, t = torch.cat(preds_all), torch.cat(tgts_all)
        return total / max(n_batches, 1), per_task_auroc(p, t)

    _train_and_checkpoint(head_forward_epoch, train_loader, val_loader,
                          head, None, args, out_dir, strategy="probe")


# --------------------------------------------------------------------------- #
# FULL: unfreeze the CNN encoder, fine-tune encoder + head end to end.
# --------------------------------------------------------------------------- #
def run_full(model, train_ds, val_ds, args, device, out_dir):
    for p in model.parameters():
        p.requires_grad = False
    model.encoder.requires_grad_(True)  # only the SequenceEncoder is trainable

    head = MPRAHead3(n_positions=args.n_positions, hidden_size=args.hidden_size,
                     dropout=args.dropout, n_tasks=N_TASKS).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.encoder_lr},
        {"params": head.parameters(), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)

    train_loader = DataLoader(train_ds, batch_size=args.full_batch, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.full_batch, shuffle=False,
                            num_workers=4, pin_memory=True)
    steps_per_epoch = max(len(train_loader) // args.grad_accum, 1)
    scheduler = create_lr_scheduler(optimizer, warmup_steps=steps_per_epoch,
                                    total_steps=args.epochs * steps_per_epoch,
                                    schedule="cosine")

    def full_forward_epoch(loader, train):
        model.eval()
        if train:
            model.encoder.train()
        head.train(train)
        total, preds_all, tgts_all, n_batches = 0.0, [], [], 0
        ctx = nullcontext() if train else torch.no_grad()
        if train:
            optimizer.zero_grad()
        with ctx:
            for i, (seq, target) in enumerate(tqdm(loader, desc=(" train" if train else "  val"), leave=False)):
                seq, target = seq.to(device), target.to(device)
                with amp_context(device, args.amp):
                    enc = encode_nlc(model, seq, device)
                    logits = head(enc)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), target)
                if train:
                    (loss / args.grad_accum).backward()
                    if (i + 1) % args.grad_accum == 0:
                        optimizer.step(); optimizer.zero_grad(); scheduler.step()
                total += loss.item(); n_batches += 1
                preds_all.append(logits.detach().float().cpu()); tgts_all.append(target.cpu())
        p, t = torch.cat(preds_all), torch.cat(tgts_all)
        return total / max(n_batches, 1), per_task_auroc(p, t)

    _train_and_checkpoint(full_forward_epoch, train_loader, val_loader,
                          head, model.encoder, args, out_dir, strategy="full")


# --------------------------------------------------------------------------- #
# Shared training loop + checkpointing + metrics CSV.
# --------------------------------------------------------------------------- #
def _train_and_checkpoint(forward_epoch, train_loader, val_loader, head, encoder,
                          args, out_dir, strategy):
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.csv")
    fields = ["epoch", "train_loss", "val_loss", "train_auroc_mean", "val_auroc_mean",
              *[f"val_auroc_{c}" for c in IMMUNE_CELL_NAMES]]
    best_val = float("inf")

    def save_ckpt(tag, epoch, val_loss):
        ckpt = {
            "strategy": strategy, "name": args.name, "epoch": epoch,
            "val_loss": val_loss, "n_positions": args.n_positions,
            "hidden_size": args.hidden_size, "dropout": args.dropout,
            # n_tasks MUST be persisted: load_oracle rebuilds the head from these
            # fields, and the Gosai version's omission of it makes a 204-task head
            # impossible to reload.
            "n_tasks": N_TASKS,
            "task": "binary", "loss": "bce",
            "immune_cell_names": IMMUNE_CELL_NAMES,
            "immune_indices": IMMUNE_INDICES,
            "head": head.state_dict(),
            "encoder": encoder.state_dict() if encoder is not None else None,
        }
        torch.save(ckpt, os.path.join(out_dir, f"{tag}.pt"))

    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            tr_loss, tr_auc = forward_epoch(train_loader, train=True)
            va_loss, va_auc = forward_epoch(val_loader, train=False)
            row = {"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                   "train_auroc_mean": float(np.nanmean(tr_auc)),
                   "val_auroc_mean": float(np.nanmean(va_auc))}
            for name, idx in zip(IMMUNE_CELL_NAMES, IMMUNE_INDICES):
                row[f"val_auroc_{name}"] = float(va_auc[idx])
            writer.writerow(row); f.flush()
            star = " "
            if va_loss < best_val:
                best_val = va_loss; save_ckpt("best", epoch, va_loss); star = "*"
            save_ckpt("last", epoch, va_loss)
            immune_mean = float(np.nanmean([va_auc[i] for i in IMMUNE_INDICES]))
            print(f"[{strategy}/{args.name}] epoch {epoch:2d} {star} | "
                  f"train bce={tr_loss:.4f} auroc={np.nanmean(tr_auc):.4f} | "
                  f"val bce={va_loss:.4f} auroc={np.nanmean(va_auc):.4f} "
                  f"(8 immune: {immune_mean:.4f})")
    print(f"Best val BCE = {best_val:.4f}. Checkpoints + metrics in {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=["probe", "full"], default="full")
    ap.add_argument("--name", choices=["design", "eval"], default="eval",
                    help="'eval' trains on catlas_eval.csv -- the cross-oracle the "
                         "benchmark scores with.")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--n-positions", dest="n_positions", type=int, default=2)
    ap.add_argument("--hidden-size", dest="hidden_size", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--head-lr", dest="head_lr", type=float, default=1e-3)
    ap.add_argument("--encoder-lr", dest="encoder_lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.0)
    ap.add_argument("--head-batch", dest="head_batch", type=int, default=1024)
    ap.add_argument("--encode-batch", dest="encode_batch", type=int, default=1024)
    ap.add_argument("--full-batch", dest="full_batch", type=int, default=512)
    ap.add_argument("--grad-accum", dest="grad_accum", type=int, default=4)
    ap.add_argument("--subset-frac", dest="subset_frac", type=float, default=1.0)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--gradient-checkpointing", dest="grad_ckpt", action="store_true")
    ap.add_argument("--out-root", dest="out_root", default=None,
                    help="Default: oracles/checkpoints/alphagenome/catlas/<name>/new_runs/<strategy>. "
                         "The benchmark uses the pinned best.pt in .../catlas/eval/, so a new run "
                         "never replaces it by itself.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | strategy={args.strategy} | split={args.name} | "
          f"n_tasks={N_TASKS}")

    train_csv, val_csv = CROSS_SPLITS[args.name]
    train_ds = CatlasAccessibilityDataset(train_csv, subset_frac=args.subset_frac)
    val_ds = CatlasAccessibilityDataset(val_csv, subset_frac=args.subset_frac)

    model = build_model(args.weights, device, gradient_checkpointing=args.grad_ckpt)

    if args.out_root is None:
        out_dir = str(CKPT_DIR / args.name / "new_runs" / args.strategy)
    else:
        out_dir = os.path.join(args.out_root,
                               f"outputs_alphagenome_catlas_{args.strategy}_{args.name}")
    if args.strategy == "probe":
        run_probe(model, train_ds, val_ds, args, device, out_dir)
    else:
        run_full(model, train_ds, val_ds, args, device, out_dir)


if __name__ == "__main__":
    main()

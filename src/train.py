#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import time
import argparse
import random
from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import accuracy_score, f1_score
from models import build_model, count_parameters

# --------------------
# Reproducibility
# --------------------
def set_seeds(seed: int = 42):
    import numpy as _np, random as _random, torch as _torch
    _random.seed(seed)
    _np.random.seed(seed)
    _torch.manual_seed(seed)
    if _torch.cuda.is_available():
        _torch.cuda.manual_seed_all(seed)
    _torch.backends.cudnn.deterministic = True
    _torch.backends.cudnn.benchmark = False


# --------------------
# Data loading
# --------------------
def load_npz(split_dir: str, split: str) -> Tuple[np.ndarray, np.ndarray]:
    path = Path(split_dir) / f"{split}.npz"
    d = np.load(path)
    return d["X"], d["y"]


def make_loaders(processed_root: str, seq_len: int, batch_size: int = 32) -> Tuple[DataLoader, DataLoader]:
    split_dir = Path(processed_root) / f"seq_len_{seq_len}"
    Xtr, ytr = load_npz(split_dir, "train")
    Xte, yte = load_npz(split_dir, "test")

    Xtr = torch.from_numpy(Xtr).long()
    ytr = torch.from_numpy(ytr).float().unsqueeze(1)  # [B,1]
    Xte = torch.from_numpy(Xte).long()
    yte = torch.from_numpy(yte).float().unsqueeze(1)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True, drop_last=False)
    test_loader  = DataLoader(TensorDataset(Xte, yte), batch_size=batch_size, shuffle=False, drop_last=False)
    return train_loader, test_loader


# --------------------
# Optimizer factory
# --------------------
def make_optimizer(name: str, params, lr: float):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    raise ValueError(f"Unknown optimizer: {name}")


# --------------------
# Train / Eval
# --------------------
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            out = model(xb)          # [B,1], sigmoid probs
            preds.append((out >= 0.5).float().cpu().numpy())
            gts.append(yb.cpu().numpy())
    y_pred = np.vstack(preds).ravel()
    y_true = np.vstack(gts).ravel()
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro")
    return {"accuracy": acc, "f1_macro": f1}


def train_one(
    processed_root: str,
    vocab_json: str,
    architecture: str,
    activation: str,
    optimizer_name: str,
    seq_len: int,
    grad_clipping: bool,
    clip_value: float = 1.0,
    embed_dim: int = 100,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.5,
    batch_size: int = 32,
    lr: float = 1e-3,
    epochs: int = 5,
    device_str: str = "cpu",
    results_dir: str = "results",
) -> Dict[str, float]:

    device = torch.device(device_str)
    # vocab size
    vocab_size = len(json.load(open(vocab_json)))
    # data
    train_loader, test_loader = make_loaders(processed_root, seq_len, batch_size)

    # model
    model = build_model(
        architecture=architecture,
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        activation=activation,
    ).to(device)

    n_params = count_parameters(model)
    criterion = nn.BCELoss()
    optimizer = make_optimizer(optimizer_name, model.parameters(), lr)

    # logging paths
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    Path(f"{results_dir}/logs").mkdir(parents=True, exist_ok=True)

    run_name = f"{architecture}_act-{activation}_opt-{optimizer_name}_L-{seq_len}_clip-{int(grad_clipping)}"
    log_path = Path(results_dir) / "logs" / f"{run_name}.csv"
    with open(log_path, "w") as f:
        f.write("epoch,train_loss,valid_accuracy,valid_f1,epoch_time_s\n")

    # training loop
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        n_batches = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(xb)              # sigmoid probs
            loss = criterion(out, yb)
            loss.backward()

            if grad_clipping:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_value)

            optimizer.step()
            running += loss.item()
            n_batches += 1

        epoch_time = time.time() - t0
        train_loss = running / max(1, n_batches)

        # validation on test set (IMDb has fixed split)
        metrics = evaluate(model, test_loader, device)
        with open(log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.6f},{metrics['accuracy']:.6f},{metrics['f1_macro']:.6f},{epoch_time:.3f}\n")

        print(f"[{run_name}] epoch {epoch}/{epochs}  "
              f"loss={train_loss:.4f}  acc={metrics['accuracy']:.4f}  f1={metrics['f1_macro']:.4f}  "
              f"time={epoch_time:.1f}s")

    # final metrics after last epoch
    final_metrics = evaluate(model, test_loader, device)

    # append summary row to results/metrics.csv (create header if missing)
    summary_path = Path(results_dir) / "metrics.csv"
    header = "Model,Activation,Optimizer,Seq Length,Grad Clipping,Accuracy,F1,Epoch Time (s)\n"

    # compute mean epoch time from log
    times = []
    with open(log_path, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 5:
                times.append(float(parts[4]))
    mean_epoch_time = float(np.mean(times)) if times else float("nan")

    if not summary_path.exists():
        with open(summary_path, "w") as f:
            f.write(header)
    with open(summary_path, "a") as f:
        f.write(f"{architecture.upper()},{activation.capitalize()},{optimizer_name.upper()},{seq_len},"
                f"{'Yes' if grad_clipping else 'No'},{final_metrics['accuracy']:.4f},{final_metrics['f1_macro']:.4f},"
                f"{mean_epoch_time:.3f}\n")

    # also save the final model (optional; small)
    ckpt_dir = Path(results_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{run_name}.pt")

    # return useful info
    return {
        "accuracy": final_metrics["accuracy"],
        "f1_macro": final_metrics["f1_macro"],
        "mean_epoch_time": mean_epoch_time,
        "params": n_params,
        "run_name": run_name,
        "log_path": str(log_path),
        "ckpt_path": str(ckpt_dir / f"{run_name}.pt"),
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_root", type=str, default="data/processed")
    ap.add_argument("--vocab_json", type=str, default="data/processed/vocab.json")

    ap.add_argument("--architecture", type=str, choices=["rnn", "lstm", "bilstm"], required=True)
    ap.add_argument("--activation", type=str, choices=["relu", "tanh", "sigmoid"], required=True)
    ap.add_argument("--optimizer", type=str, choices=["adam", "sgd", "rmsprop"], required=True)
    ap.add_argument("--seq_len", type=int, choices=[25, 50, 100], required=True)

    ap.add_argument("--grad_clipping", action="store_true")
    ap.add_argument("--clip_value", type=float, default=1.0)

    ap.add_argument("--embed_dim", type=int, default=100)
    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.5)

    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=5)

    ap.add_argument("--device", type=str, default="cpu")  # t3.large = CPU only
    ap.add_argument("--results_dir", type=str, default="results")

    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    set_seeds(args.seed)

    info = train_one(
        processed_root=args.processed_root,
        vocab_json=args.vocab_json,
        architecture=args.architecture,
        activation=args.activation,
        optimizer_name=args.optimizer,
        seq_len=args.seq_len,
        grad_clipping=args.grad_clipping,
        clip_value=args.clip_value,
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        device_str=args.device,
        results_dir=args.results_dir,
    )
    print("\n[SUMMARY]")
    for k, v in info.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()


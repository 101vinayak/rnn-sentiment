#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def norm_bool(s: str) -> str:
    s = str(s).strip().lower()
    if s in ["yes", "y", "1", "true", "t"]:
        return "1"
    return "0"


def runname_from_row(row: pd.Series) -> str:
    # Matches train.py naming:
    # f"{architecture}_act-{activation}_opt-{optimizer_name}_L-{seq_len}_clip-{int(grad_clipping)}"
    arch = str(row["Model"]).lower()
    act = str(row["Activation"]).lower()
    opt = str(row["Optimizer"]).lower()
    L   = int(row["Seq Length"])
    clip = norm_bool(row["Grad Clipping"])
    return f"{arch}_act-{act}_opt-{opt}_L-{L}_clip-{clip}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_csv", type=str, default="results/metrics.csv")
    ap.add_argument("--logs_dir", type=str, default="results/logs")
    ap.add_argument("--plots_dir", type=str, default="results/plots")
    args = ap.parse_args()

    Path(args.plots_dir).mkdir(parents=True, exist_ok=True)

    if not Path(args.metrics_csv).exists():
        raise FileNotFoundError(f"Missing {args.metrics_csv}")

    df = pd.read_csv(args.metrics_csv)
    # clean header spacing if any
    df.columns = [c.strip() for c in df.columns]

    # Coerce types
    df["Seq Length"] = df["Seq Length"].astype(int)
    df["Accuracy"] = pd.to_numeric(df["Accuracy"], errors="coerce")
    df["F1"] = pd.to_numeric(df["F1"], errors="coerce")
    df["Epoch Time (s)"] = pd.to_numeric(df["Epoch Time (s)"], errors="coerce")

    # Leaderboard (sorted by F1 desc, then Accuracy desc)
    leader = df.sort_values(["F1", "Accuracy"], ascending=[False, False]).reset_index(drop=True)
    print("\n===== Leaderboard (top 10 by F1, then Accuracy) =====")
    print(leader.head(10).to_string(index=False))

    # ---------- Plot 1: Accuracy/F1 vs Sequence Length (means with std) ----------
    agg = df.groupby("Seq Length")[["Accuracy", "F1"]].agg(["mean", "std"]).reset_index()
    # Flatten columns
    agg.columns = ["Seq Length", "Accuracy_mean", "Accuracy_std", "F1_mean", "F1_std"]

    plt.figure()
    plt.errorbar(agg["Seq Length"], agg["Accuracy_mean"], yerr=agg["Accuracy_std"], marker="o", label="Accuracy")
    plt.errorbar(agg["Seq Length"], agg["F1_mean"], yerr=agg["F1_std"], marker="s", label="F1")
    plt.title("Accuracy / F1 vs Sequence Length (mean ± std across runs)")
    plt.xlabel("Sequence Length")
    plt.ylabel("Score")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    out1 = Path(args.plots_dir) / "acc_f1_vs_seq_len.png"
    plt.savefig(out1, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[ok] Saved {out1}")

    # Identify best & worst by F1 (break ties by Accuracy)
    best = leader.iloc[0]
    worst = leader.iloc[-1]

    def read_loss_csv(run_name: str) -> pd.DataFrame:
        p = Path(args.logs_dir) / f"{run_name}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing log CSV for {run_name}: {p}")
        d = pd.read_csv(p)
        # expected columns: epoch,train_loss,valid_accuracy,valid_f1,epoch_time_s
        return d

    # ---------- Plot 2: Loss curve (best model) ----------
    best_run = runname_from_row(best)
    best_log = read_loss_csv(best_run)
    plt.figure()
    plt.plot(best_log["epoch"], best_log["train_loss"], marker="o")
    plt.title(f"Training Loss vs Epochs (BEST: {best_run})")
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    out2 = Path(args.plots_dir) / "loss_curve_best.png"
    plt.savefig(out2, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[ok] Saved {out2}")

    # ---------- Plot 3: Loss curve (worst model) ----------
    worst_run = runname_from_row(worst)
    worst_log = read_loss_csv(worst_run)
    plt.figure()
    plt.plot(worst_log["epoch"], worst_log["train_loss"], marker="o")
    plt.title(f"Training Loss vs Epochs (WORST: {worst_run})")
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    out3 = Path(args.plots_dir) / "loss_curve_worst.png"
    plt.savefig(out3, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[ok] Saved {out3}")

    # Also dump a compact summary table as CSV for the report
    out_table = Path(args.plots_dir) / "summary_table.csv"
    leader.to_csv(out_table, index=False)
    print(f"[ok] Exported ranked summary table -> {out_table}")

    # Print best/worst for convenience
    def fmt_row(r):
        return (f"{r['Model']} | act={r['Activation']} | opt={r['Optimizer']} | L={r['Seq Length']} | "
                f"clip={r['Grad Clipping']} | Acc={r['Accuracy']:.4f} | F1={r['F1']:.4f} | "
                f"epoch_time={r['Epoch Time (s)']:.2f}s")

    print("\nBEST:", fmt_row(best))
    print("WORST:", fmt_row(worst))


if __name__ == "__main__":
    main()


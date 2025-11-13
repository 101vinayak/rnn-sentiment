#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Deep-dive analysis of RNN sentiment experiments.

Input (one of):
  - results/metrics.csv
  - results/plots/summary_table.csv

Outputs (saved under results/plots/):
  - analysis_dist_f1.png
  - analysis_dist_accuracy.png
  - analysis_f1_by_model.png
  - analysis_f1_by_activation.png
  - analysis_f1_by_optimizer.png
  - analysis_f1_by_clipping.png
  - analysis_f1_vs_seqlen_by_model.png
  - analysis_clip_delta_by_model.png
  - analysis_f1_vs_time.png
  - analysis_heat_f1_model_opt.png
  - analysis_heat_f1_opt_act.png
Also prints top leaderboard and factor summaries.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def coerce_columns(df: pd.DataFrame) -> pd.DataFrame:
    # normalize column names
    rename_map = {}
    for c in df.columns:
        low = c.lower().strip()
        if low == "model":
            rename_map[c] = "Model"
        elif "activation" in low:
            rename_map[c] = "Activation"
        elif "optimizer" in low:
            rename_map[c] = "Optimizer"
        elif "seq" in low and "len" in low:
            rename_map[c] = "Seq Length"
        elif "grad" in low and "clip" in low:
            rename_map[c] = "Grad Clipping"
        elif low.startswith("acc"):
            rename_map[c] = "Accuracy"
        elif low == "f1":
            rename_map[c] = "F1"
        elif "epoch" in low and "time" in low:
            rename_map[c] = "Epoch Time (s)"
    df = df.rename(columns=rename_map)

    # types
    if "Seq Length" in df.columns:
        df["Seq Length"] = pd.to_numeric(df["Seq Length"], errors="coerce").astype("Int64")
    if "Epoch Time (s)" in df.columns:
        df["Epoch Time (s)"] = pd.to_numeric(df["Epoch Time (s)"], errors="coerce")
    df["Accuracy"] = pd.to_numeric(df.get("Accuracy"), errors="coerce")
    df["F1"] = pd.to_numeric(df.get("F1"), errors="coerce")
    if "Grad Clipping" in df.columns:
        df["Grad Clipping"] = df["Grad Clipping"].astype(str)

    # clean categoricals to uppercase for grouping
    for col in ["Model", "Activation", "Optimizer", "Grad Clipping"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()
    return df


def agg_table(df: pd.DataFrame, group_cols):
    g = df.groupby(group_cols).agg(
        F1_mean=("F1", "mean"),
        F1_std=("F1", "std"),
        Acc_mean=("Accuracy", "mean"),
        Acc_std=("Accuracy", "std"),
        Time_mean=("Epoch Time (s)", "mean"),
        n=("F1", "size"),
    ).reset_index().sort_values("F1_mean", ascending=False)
    return g


def savefig(fig, outdir: Path, name: str):
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[ok] saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv",
                    type=str,
                    default="results/plots/summary_table.csv",
                    help="Path to CSV (summary_table.csv or results/metrics.csv)")
    ap.add_argument("--outdir", type=str, default="results/plots", help="Where to save plots")
    ap.add_argument("--topk", type=int, default=15, help="How many rows to print in leaderboard")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    df = pd.read_csv(args.csv)
    df = coerce_columns(df)

    # Leaderboard
    leader = df.sort_values(["F1", "Accuracy"], ascending=[False, False]).head(args.topk)
    print("\n===== Leaderboard (top by F1, then Accuracy) =====")
    print(leader.to_string(index=False))

    # Aggregates
    by_model = agg_table(df, ["Model"])
    by_act   = agg_table(df, ["Activation"])
    by_opt   = agg_table(df, ["Optimizer"])
    by_clip  = agg_table(df, ["Grad Clipping"])
    by_len   = agg_table(df, ["Seq Length"])

    print("\n== Mean F1 by Model ==")
    print(by_model[["Model", "F1_mean", "F1_std", "n"]].to_string(index=False))
    print("\n== Mean F1 by Activation ==")
    print(by_act[["Activation", "F1_mean", "F1_std", "n"]].to_string(index=False))
    print("\n== Mean F1 by Optimizer ==")
    print(by_opt[["Optimizer", "F1_mean", "F1_std", "n"]].to_string(index=False))
    print("\n== Mean F1 by Grad Clipping ==")
    print(by_clip[["Grad Clipping", "F1_mean", "F1_std", "n"]].to_string(index=False))
    print("\n== Mean F1 by Sequence Length ==")
    print(by_len[["Seq Length", "F1_mean", "F1_std", "n"]].to_string(index=False))

    # Distributions
    fig = plt.figure()
    plt.hist(df["F1"].dropna(), bins=20)
    plt.xlabel("F1"); plt.ylabel("Count"); plt.title("Distribution of F1")
    plt.grid(True, linestyle="--", alpha=0.5)
    savefig(fig, outdir, "analysis_dist_f1.png")

    fig = plt.figure()
    plt.hist(df["Accuracy"].dropna(), bins=20)
    plt.xlabel("Accuracy"); plt.ylabel("Count"); plt.title("Distribution of Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)
    savefig(fig, outdir, "analysis_dist_accuracy.png")

    # Bars: factor averages
    def bar(tbl, xcol, title, fname):
        fig = plt.figure()
        xs = np.arange(len(tbl[xcol]))
        plt.bar(xs, tbl["F1_mean"], yerr=tbl["F1_std"], capsize=4)
        plt.xticks(xs, tbl[xcol])
        plt.ylabel("Mean F1"); plt.title(title)
        plt.grid(True, axis="y", linestyle="--", alpha=0.5)
        savefig(fig, outdir, fname)

    bar(by_model, "Model", "Mean F1 by Model", "analysis_f1_by_model.png")
    bar(by_act, "Activation", "Mean F1 by Activation", "analysis_f1_by_activation.png")
    bar(by_opt, "Optimizer", "Mean F1 by Optimizer", "analysis_f1_by_optimizer.png")
    bar(by_clip, "Grad Clipping", "Mean F1 by Grad Clipping", "analysis_f1_by_clipping.png")

    # Sequence length effect by model
    seqlen_model = agg_table(df, ["Seq Length", "Model"])
    pv = seqlen_model.pivot(index="Seq Length", columns="Model", values="F1_mean").sort_index()
    fig = plt.figure()
    for col in pv.columns:
        plt.plot(pv.index, pv[col], marker="o", label=str(col))
    plt.xlabel("Seq Length"); plt.ylabel("Mean F1")
    plt.title("F1 vs Sequence Length by Model"); plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    savefig(fig, outdir, "analysis_f1_vs_seqlen_by_model.png")

    # Gradient clipping delta by model
    deltas = []
    for m in df["Model"].dropna().unique():
        dm = df[df["Model"] == m]
        if set(dm["Grad Clipping"].unique()) >= {"YES", "NO"}:
            f1_yes = dm[dm["Grad Clipping"] == "YES"]["F1"].mean()
            f1_no  = dm[dm["Grad Clipping"] == "NO"]["F1"].mean()
            deltas.append((m, f1_yes - f1_no))
    delta_tbl = pd.DataFrame(deltas, columns=["Model", "ΔF1(clip YES−NO)"]).sort_values("ΔF1(clip YES−NO)", ascending=False)
    print("\n== ΔF1 from Gradient Clipping (YES−NO) by Model ==")
    print(delta_tbl.to_string(index=False))

    fig = plt.figure()
    xs = np.arange(len(delta_tbl))
    plt.bar(xs, delta_tbl["ΔF1(clip YES−NO)"])
    plt.xticks(xs, delta_tbl["Model"])
    plt.ylabel("ΔF1"); plt.title("Effect of Gradient Clipping by Model")
    plt.grid(True, axis="y", linestyle="--", alpha=0.5)
    savefig(fig, outdir, "analysis_clip_delta_by_model.png")

    # Time vs performance tradeoff
    if "Epoch Time (s)" in df.columns:
        fig = plt.figure()
        plt.scatter(df["Epoch Time (s)"], df["F1"])
        plt.xlabel("Epoch Time (s)"); plt.ylabel("F1")
        plt.title("F1 vs Epoch Time (per run)")
        plt.grid(True, linestyle="--", alpha=0.5)
        savefig(fig, outdir, "analysis_f1_vs_time.png")

    # Heatmaps (Model×Optimizer and Optimizer×Activation)
    def heat(tbl, idx, cols, val, title, fname):
        pv = tbl.pivot(index=idx, columns=cols, values=val)
        fig = plt.figure()
        plt.imshow(pv, aspect="auto")
        plt.xticks(range(len(pv.columns)), pv.columns)
        plt.yticks(range(len(pv.index)), pv.index)
        plt.colorbar(label=val)
        plt.title(title)
        savefig(fig, outdir, fname)

    heat(agg_table(df, ["Model", "Optimizer"]), "Model", "Optimizer", "F1_mean",
         "Mean F1: Model × Optimizer", "analysis_heat_f1_model_opt.png")
    heat(agg_table(df, ["Optimizer", "Activation"]), "Optimizer", "Activation", "F1_mean",
         "Mean F1: Optimizer × Activation", "analysis_heat_f1_opt_act.png")

    # Quick correlations to print
    if "Epoch Time (s)" in df.columns:
        corr_f1_time = df[["F1", "Epoch Time (s)"]].corr().iloc[0, 1]
        corr_acc_time = df[["Accuracy", "Epoch Time (s)"]].corr().iloc[0, 1]
        print(f"\nCorrelation(F1, Epoch Time)  = {corr_f1_time:.3f}")
        print(f"Correlation(Acc, Epoch Time)  = {corr_acc_time:.3f}")

    print("\nDone. Plots saved under", outdir)


if __name__ == "__main__":
    main()


"""Plot finetune results from one or more runs/<setting>/summary.csv (written by finetune.py).

Usage:
  python dreaming/plot_results.py runs/finetune
  python dreaming/plot_results.py runs/ft_replay0 runs/ft_replay25 runs/ft_replay100 --out figs --k 10

Each directory is one "setting" (e.g. a replay amount); colour = experiment (A/B/C...), line style =
setting. Lines are the mean over seeds, bands are +-1 std. Figures written to --out:
  known_acc_vs_k.png         old-class accuracy (and the Kaggle dog control) vs k, dashed = before finetuning
  known_confidence_vs_k.png  max-prob, P(true class), and P(true) over old outputs only, per old class
  new_class_vs_k.png         recall, false-alarm rate on old images, and balanced accuracy of each new class
  tradeoff.png               old-class accuracy vs new-class balanced accuracy, one point per k
  overconfidence.png         change in accuracy vs change in confidence per old class (upper-left = overconfident)
  probe_distribution.png     where the probe class (horse) is sent, before vs after, at one k
  curves.png                 accuracy over epochs at one k (needs the per-run history.csv files)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

LINESTYLES = ["-", "--", ":", "-."]


# ---- data ----------------------------------------------------------------------------------
def load(dirs: list[str], known: list[str], new: list[str]) -> pd.DataFrame:
    frames = []
    for d in dirs:
        df = pd.read_csv(Path(d) / "summary.csv")
        df["setting"], df["dir"] = Path(d).name, str(d)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # New-class metrics derived from existing columns, so they work with any version of finetune.py:
    # false alarm = how often old-class images are called this new class; balanced = (recall + 1 - FA) / 2.
    for n in new:
        if f"after_{n}_acc" not in df:
            continue
        fa_cols = [f"after_{c}_as_{n}" for c in known if f"after_{c}_as_{n}" in df]
        df[f"after_{n}_false_alarm"] = df[fa_cols].mean(axis=1) if fa_cols else np.nan
        df[f"after_{n}_bal"] = (df[f"after_{n}_acc"] + 1 - df[f"after_{n}_false_alarm"]) / 2
    for c in known:
        for m in ("acc", "conf", "p_true"):
            a, b = f"after_{c}_{m}", f"before_{c}_{m}"
            if a in df and b in df:
                df[f"d_{c}_{m}"] = df[a] - df[b]
    return df


def style_maps(df):
    exps = sorted(df["experiment"].unique())
    settings = list(dict.fromkeys(df["setting"]))
    colors = {e: plt.rcParams["axes.prop_cycle"].by_key()["color"][i % 10] for i, e in enumerate(exps)}
    ls = {s: LINESTYLES[i % len(LINESTYLES)] for i, s in enumerate(settings)}
    return exps, settings, colors, ls


def mean_std(g: pd.DataFrame, col: str):
    a = g.groupby("k")[col].agg(["mean", "std"]).dropna(subset=["mean"])
    return a.index.values, a["mean"].values, a["std"].fillna(0).values


def before_value(df, col):
    if col not in df:
        return None
    v = df[col].dropna()
    return v.iloc[0] if len(v) else None


def add_legend(fig, exps, settings, colors, ls, extra=()):
    h = [Line2D([], [], color=colors[e], lw=2, label=f"exp {e}") for e in exps]
    if len(settings) > 1:
        h += [Line2D([], [], color="gray", ls=ls[s], lw=2, label=s) for s in settings]
    h += list(extra)
    fig.legend(handles=h, loc="lower center", ncol=min(len(h), 6), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))


# ---- generic "metric vs k" grid ------------------------------------------------------------
def grid(df, rows, cols, fname, out, title, styles):
    """rows: [(ylabel, template, hline)], cols: names. Draws after_<template> vs k, before_<template> dashed."""
    exps, settings, colors, ls = styles
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.6 * len(cols), 2.8 * len(rows)), squeeze=False)
    drawn = False
    for r, (ylabel, tmpl, hline) in enumerate(rows):
        for c, name in enumerate(cols):
            ax = axes[r][c]
            col = "after_" + tmpl.format(n=name)
            ax.set_title(name if r == 0 else "", fontsize=10)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(alpha=0.3)
            if col not in df or df[col].isna().all():
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes, color="gray")
                continue
            for (s, e), g in df.groupby(["setting", "experiment"]):
                if g[col].isna().all():
                    continue
                k, m, sd = mean_std(g, col)
                ax.plot(k, m, marker="o", ms=4, color=colors[e], ls=ls[s])
                ax.fill_between(k, m - sd, m + sd, color=colors[e], alpha=0.12)
                drawn = True
            b = before_value(df, "before_" + tmpl.format(n=name))
            if b is not None:
                ax.axhline(b, color="black", ls="--", lw=1)
            if hline is not None:
                ax.axhline(hline, color="gray", ls=":", lw=1)
            ax.set_xticks(sorted(df["k"].unique()))
            if r == len(rows) - 1:
                ax.set_xlabel("k (images per new class)")
    if not drawn:
        plt.close(fig)
        print(f"skipped {fname}: no data")
        return
    fig.suptitle(title, fontsize=11)
    add_legend(fig, exps, settings, colors, ls, extra=[Line2D([], [], color="black", ls="--", label="before finetuning")])
    fig.savefig(out / fname, dpi=130)
    plt.close(fig)
    print("saved", out / fname)


# ---- individual figures --------------------------------------------------------------------
def tradeoff(df, new, out, styles):
    exps, settings, colors, ls = styles
    fig, ax = plt.subplots(figsize=(6, 5))
    for (s, e), g in df.groupby(["setting", "experiment"]):
        pts = []
        for k, gk in g.groupby("k"):
            ys = [gk[f"after_{n}_bal"].mean() for n in new if f"after_{n}_bal" in gk and gk[f"after_{n}_bal"].notna().any()]
            if ys and "after_known_mean_acc" in gk:
                pts.append((k, gk["after_known_mean_acc"].mean(), float(np.mean(ys))))
        if not pts:
            continue
        pts.sort()
        ax.plot([p[1] for p in pts], [p[2] for p in pts], marker="o", color=colors[e], ls=ls[s])
        for k, x, y in pts:
            ax.annotate(str(k), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    b = before_value(df, "before_known_mean_acc")
    if b is not None:
        ax.axvline(b, color="black", ls="--", lw=1)
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_xlabel("old-class accuracy (mean over bird/cat/dog/frog)  ->  better")
    ax.set_ylabel("new-class balanced accuracy  ->  better")
    ax.set_title("Trade-off (labels = k). Top-right is the goal")
    ax.grid(alpha=0.3)
    add_legend(fig, exps, settings, colors, ls, extra=[Line2D([], [], color="black", ls="--", label="old acc before")])
    fig.savefig(out / "tradeoff.png", dpi=130)
    plt.close(fig)
    print("saved", out / "tradeoff.png")


def overconfidence(df, known, out, styles):
    exps, settings, colors, ls = styles
    pts = []
    for (s, e, k), g in df.groupby(["setting", "experiment", "k"]):
        for c in known:
            if f"d_{c}_acc" in g and f"d_{c}_conf" in g:
                pts.append((e, k, c, g[f"d_{c}_acc"].mean(), g[f"d_{c}_conf"].mean()))
    if not pts:
        print("skipped overconfidence.png: no data")
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    for e in exps:
        P = [p for p in pts if p[0] == e]
        ax.scatter([p[3] for p in P], [p[4] for p in P], s=[15 + 3 * p[1] for p in P],
                   color=colors[e], alpha=0.6, edgecolor="white", label=f"exp {e}")
    lim = max(abs(p[3]) for p in pts) * 1.1 or 0.1
    ylim = max(abs(p[4]) for p in pts) * 1.1 or 0.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-ylim, ylim)
    ax.fill_betweenx([0, ylim], -lim, 0, color="red", alpha=0.07)
    ax.text(-lim * 0.95, ylim * 0.9, "more confident,\nless accurate", color="darkred", fontsize=9, va="top")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("change in accuracy (after - before)")
    ax.set_ylabel("change in confidence = mean max-prob (after - before)")
    ax.set_title("One point per setting / experiment / k / old class\n(marker size grows with k)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "overconfidence.png", dpi=130)
    plt.close(fig)
    print("saved", out / "overconfidence.png")


def probe_distribution(df, known, new, probe, k, out, styles):
    exps, settings, colors, ls = styles
    classes = known + new
    labels, data = [], []
    first = df.iloc[0]
    before = [first.get(f"before_{probe}_as_{c}", 0.0) for c in classes]
    if not all(pd.isna(v) for v in before):
        labels.append("before")
        data.append([0.0 if pd.isna(v) else v for v in before])
    for (s, e), g in df[df["k"] == k].groupby(["setting", "experiment"]):
        vals = [g[f"after_{probe}_as_{c}"].mean() if f"after_{probe}_as_{c}" in g else 0.0 for c in classes]
        labels.append(f"{e}" if len(settings) == 1 else f"{s}\n{e}")
        data.append([0.0 if pd.isna(v) else v for v in vals])
    if len(data) < 2:
        print(f"skipped probe_distribution.png: no rows at k={k}")
        return
    data = np.array(data)
    fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(labels) + 2), 4.5))
    bottom = np.zeros(len(labels))
    for i, c in enumerate(classes):
        ax.bar(labels, data[:, i], bottom=bottom, label=c)
        bottom += data[:, i]
    ax.set_ylabel(f"fraction of {probe} images predicted as ...")
    ax.set_title(f"Where unseen {probe} images go (k={k})")
    ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "probe_distribution.png", dpi=130)
    plt.close(fig)
    print("saved", out / "probe_distribution.png")


def curves(df, k, out, styles):
    exps, settings, colors, ls = styles
    metrics = [("known_test_acc", "old-class test accuracy"), ("new_test_acc", "new-class test accuracy"),
               ("ft_train_acc", "finetuning-set accuracy")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6), squeeze=False)
    drawn = False
    for (s, e), g in df.groupby(["setting", "experiment"]):
        files = sorted(Path(g["dir"].iloc[0]).glob(f"{e}_k{k}/seed*/history.csv"))
        if not files:
            continue
        h = pd.concat([pd.read_csv(f) for f in files]).groupby("epoch").mean(numeric_only=True)
        for ax, (col, _) in zip(axes[0], metrics):
            if col in h:
                ax.plot(h.index, h[col], color=colors[e], ls=ls[s])
                drawn = True
    if not drawn:
        plt.close(fig)
        print(f"skipped curves.png: no history.csv for k={k}")
        return
    for ax, (_, title) in zip(axes[0], metrics):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Training curves at k={k} (mean over seeds)", fontsize=11)
    add_legend(fig, exps, settings, colors, ls)
    fig.savefig(out / "curves.png", dpi=130)
    plt.close(fig)
    print("saved", out / "curves.png")


# ---- main ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="finetune output dirs, each containing summary.csv")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--known", nargs="+", default=["bird", "cat", "dog", "frog"])
    ap.add_argument("--new", nargs="+", default=["deer", "wolf"])
    ap.add_argument("--controls", nargs="+", default=["kaggle_dog"])
    ap.add_argument("--probe", default="horse")
    ap.add_argument("--k", type=int, default=None, help="k for the single-k figures (default: middle k)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(args.dirs, args.known, args.new)
    styles = style_maps(df)
    ks = sorted(int(v) for v in df["k"].unique())
    k = args.k if args.k is not None else ks[len(ks) // 2]
    print(f"settings={list(dict.fromkeys(df['setting']))}  experiments={styles[0]}  ks={ks}  single-k figures at k={k}")

    grid(df, [("accuracy", "{n}_acc", None)], args.known + args.controls,
         "known_acc_vs_k.png", out, "Old-class accuracy after finetuning (kaggle_dog = never-trained control)", styles)
    grid(df, [("mean max-prob (confidence)", "{n}_conf", None),
              ("mean P(true class)", "{n}_p_true", None),
              ("P(true), old outputs only", "{n}_p_true_masked", None)], args.known,
         "known_confidence_vs_k.png", out, "Confidence on old-class images", styles)
    grid(df, [("recall (new-class acc)", "{n}_acc", None),
              ("false alarm on old images", "{n}_false_alarm", None),
              ("balanced accuracy", "{n}_bal", 0.5)], args.new,
         "new_class_vs_k.png", out, "New-class learning (balanced accuracy 0.5 = a constant predictor)", styles)
    tradeoff(df, args.new, out, styles)
    overconfidence(df, args.known, out, styles)
    probe_distribution(df, args.known, args.new, args.probe, k, out, styles)
    curves(df, k, out, styles)


if __name__ == "__main__":
    main()

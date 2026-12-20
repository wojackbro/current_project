#!/usr/bin/env python3
"""Regenerate the five report figures as vector PDFs from results/*.json.

Usage (from anywhere):
    python report/make_figures.py

Outputs:
    figures/strategy_schedules.pdf
    figures/learning_curves.pdf
    figures/frozen_curves.pdf
    figures/proposed_diagnostics.pdf
    figures/summary_scores.pdf

The figures use a serif font (STIX, close to newtx/Times) to match the LaTeX
report, carry no internal titles (the LaTeX captions do that job), and use a
thin light grid. The untrained-baseline reference (10 wins, 0 draws, 20 losses
in 30 games = 33%) is read from the executed notebook output.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
FIGURES = BASE / "figures"

# (legend label, results json file, group) in the order used throughout the report.
RUNS = [
    ("Step curriculum (proposed)", "Step_curriculum__proposed.json", "main"),
    ("Constant low ($L=1$, $K=3$)", "Constant_low__L_1_K_3.json", "main"),
    ("Constant medium ($L=3$, $K=6$)", "Constant_medium__L_3_K_6.json", "main"),
    ("Linear ramp ($L$: 1$\\to$4, $K$: 3$\\to$8)", "Linear_ramp__L_1__4_K_3__8.json", "main"),
    ("Tuning: early step (0/8/16/26)", "Tuning__early_step__0_8_16_26.json", "tuning"),
    ("Tuning: late step (0/12/24/34)", "Tuning__late_step__0_12_24_34.json", "tuning"),
]

COLORS = plt.cm.tab10.colors  # same colour order as the notebook figures
LINESTYLES = ["-", "-", "-", "-", "--", "--"]
TEXTWIDTH = 6.3  # inches; equals \linewidth of the A4 LaTeX report (16 cm)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.2,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#d6d6d6",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.85,
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.7,
    "axes.labelcolor": "#111111",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "lines.linewidth": 1.4,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def load_runs():
    runs = []
    for label, filename, group in RUNS:
        with open(RESULTS / filename) as fh:
            runs.append({"label": label, "group": group, "data": json.load(fh)})
    return runs


def untrained_win_rate():
    """Read the untrained baseline from the executed notebook (33% = 10/30)."""
    nb = json.loads((BASE / "experiment.ipynb").read_text())
    pattern = re.compile(
        r"Untrained H_true vs positional heuristic:\s*\d+%\s*\(W(\d+)\s+D(\d+)\s+L(\d+)\)"
    )
    for cell in nb.get("cells", []):
        for output in cell.get("outputs", []):
            text = "".join(output.get("text", []))
            match = pattern.search(text)
            if match:
                wins, draws, losses = (int(x) for x in match.groups())
                return (wins + 0.5 * draws) / (wins + draws + losses)
    raise RuntimeError("Untrained baseline not found in experiment.ipynb outputs")


def bottom_legend(fig, handles, labels, ncol, y=0.19):
    """Place the legend below the axes so it can never cover the data."""
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, y),
        ncol=ncol, frameon=False, handlelength=2.2, columnspacing=1.3,
        handletextpad=0.6,
    )


def save(fig, name):
    path = FIGURES / name
    fig.savefig(path, format="pdf")
    plt.close(fig)
    print(f"wrote {path.relative_to(BASE)}")


def fig_schedules(runs):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.45))
    handles = []
    for run, color, style in zip(runs, COLORS, LINESTYLES):
        m = run["data"]["metrics"]
        t = np.arange(len(m["L_values"]))
        line, = axes[0].plot(t, m["L_values"], style, marker=".", markersize=3.5,
                             color=color, label=run["label"])
        axes[1].plot(t, m["K_values"], style, marker=".", markersize=3.5, color=color)
        handles.append(line)
    for ax in axes:
        ax.set_xlabel("Training iteration $t$")
        ax.set_xlim(-0.5, 39.5)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.grid(True)
    axes[0].set_ylabel("Depth cut $L(t)$")
    axes[0].set_ylim(0.5, 4.6)
    axes[0].set_yticks([1, 2, 3, 4])
    axes[1].set_ylabel("Width cut $K(t)$")
    axes[1].set_ylim(2.4, 8.6)
    axes[1].set_yticks([3, 4, 5, 6, 7, 8])
    fig.tight_layout(rect=(0, 0.22, 1, 1), w_pad=1.6)
    bottom_legend(fig, handles, [r["label"] for r in runs], ncol=3, y=0.215)
    save(fig, "strategy_schedules.pdf")


def fig_learning_curves(runs, untrained):
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 3.05))
    handles, labels = [], []
    for run, color, style in zip(runs, COLORS, LINESTYLES):
        m = run["data"]["metrics"]
        line, = ax.plot(m["eval_iters"], np.asarray(m["win_rates"]) * 100.0, style,
                        marker="o", markersize=3.6, color=color, label=run["label"])
        handles.append(line)
        labels.append(run["label"])
    ax.axhline(50, color="#777777", ls=":", lw=1.0)
    ax.axhline(untrained * 100.0, color="#222222", ls=":", lw=1.0)
    handles += [Line2D([], [], color="#777777", ls=":", lw=1.0),
                Line2D([], [], color="#222222", ls=":", lw=1.0)]
    labels += ["Even match (50%)", f"Untrained network ({untrained * 100:.0f}%)"]
    ax.set_xlabel("Training iteration $t$")
    ax.set_ylabel("Score vs positional heuristic (%)")
    ax.set_xlim(3.5, 41.5)
    ax.set_ylim(20, 100)
    ax.set_xticks([5, 10, 15, 20, 25, 30, 35, 40])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True)
    fig.tight_layout(rect=(0, 0.21, 1, 1))
    bottom_legend(fig, handles, labels, ncol=3, y=0.205)
    save(fig, "learning_curves.pdf")


def fig_frozen_curves(runs):
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 3.0))
    handles, labels = [], []
    for run, color, style in zip(runs, COLORS, LINESTYLES):
        m = run["data"]["metrics"]
        if not m["frozen_eval_iters"]:
            continue
        line, = ax.plot(m["frozen_eval_iters"], np.asarray(m["frozen_win_rates"]) * 100.0,
                        style, marker="s", markersize=3.4, color=color, label=run["label"])
        handles.append(line)
        labels.append(run["label"])
    ax.axhline(50, color="#777777", ls=":", lw=1.0)
    handles.append(Line2D([], [], color="#777777", ls=":", lw=1.0))
    labels.append("Even match (50%)")
    ax.set_xlabel("Training iteration $t$")
    ax.set_ylabel("Score vs frozen model from $t-10$ (%)")
    ax.set_xlim(8.5, 41.5)
    ax.set_ylim(25, 90)
    ax.set_xticks([10, 15, 20, 25, 30, 35, 40])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True)
    fig.tight_layout(rect=(0, 0.21, 1, 1))
    bottom_legend(fig, handles, labels, ncol=3, y=0.205)
    save(fig, "frozen_curves.pdf")


def fig_diagnostics(runs):
    run = runs[0]["data"]
    m = run["metrics"]
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.55))

    # Top left: training MSE loss (3-iteration moving average).
    losses = np.asarray(m["losses"], dtype=float)
    w = 3
    smooth = np.convolve(losses, np.ones(w) / w, mode="valid")
    ax = axes[0, 0]
    ax.plot(np.arange(w - 1, len(losses)), smooth, color=COLORS[0], lw=1.5)
    ax.set_xlabel("Training iteration $t$")
    ax.set_ylabel("MSE loss (3-iteration average)")
    ax.set_xlim(0, 40)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_ylim(0.20, 0.47)
    ax.grid(True)

    # Top right: self-play outcomes (20 games per iteration), stacked bars.
    ax = axes[0, 1]
    oc = np.asarray(m["outcome_counts"], dtype=float)
    it = np.arange(len(oc))
    ax.bar(it, oc[:, 0], width=0.8, color="#2ca02c", alpha=0.82, label="Black wins")
    ax.bar(it, oc[:, 1], width=0.8, bottom=oc[:, 0], color="#8c8c8c", alpha=0.82, label="Draws")
    ax.bar(it, oc[:, 2], width=0.8, bottom=oc[:, 0] + oc[:, 1], color="#d62728",
           alpha=0.82, label="White wins")
    ax.set_xlabel("Training iteration $t$")
    ax.set_ylabel("Self-play games")
    ax.set_xlim(-0.8, 39.8)
    ax.set_ylim(0, 26)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.grid(axis="y")
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=6.6,
              handlelength=1.1, handletextpad=0.35, columnspacing=0.9,
              borderaxespad=0.15)

    # Bottom left: average game length per iteration.
    ax = axes[1, 0]
    ax.plot(np.arange(len(m["game_lengths"])), m["game_lengths"], color=COLORS[4], lw=1.5)
    ax.set_xlabel("Training iteration $t$")
    ax.set_ylabel("Average game length (plies)")
    ax.set_xlim(0, 40)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_ylim(31.2, 32.2)
    ax.set_yticks([31.2, 31.4, 31.6, 31.8, 32.0, 32.2])
    ax.grid(True)

    # Bottom right: search-budget schedule L(t), K(t).
    ax = axes[1, 1]
    ax.plot(np.arange(len(m["L_values"])), m["L_values"], color="#ff7f0e", lw=1.5,
            label="$L(t)$")
    ax.plot(np.arange(len(m["K_values"])), m["K_values"], color="#17becf", lw=1.5,
            label="$K(t)$")
    ax.set_xlabel("Training iteration $t$")
    ax.set_ylabel("Cut value")
    ax.set_xlim(0, 40)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_ylim(0.5, 8.8)
    ax.set_yticks([1, 2, 3, 4, 5, 6, 7, 8])
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7, frameon=True, facecolor="white",
              edgecolor="#cccccc", framealpha=0.95, borderaxespad=0.25)

    fig.tight_layout(rect=(0, 0, 1, 1), h_pad=1.1, w_pad=1.4)
    fig.align_ylabels(axes[:, 0])
    save(fig, "proposed_diagnostics.pdf")


def fig_summary(runs, untrained):
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 3.05))
    x = np.arange(len(runs))
    width = 0.36
    final = [r["data"]["final_vs_heuristic"]["win_rate"] * 100.0 for r in runs]
    best = [max(r["data"]["metrics"]["win_rates"]) * 100.0 for r in runs]
    bars_final = ax.bar(x - width / 2, final, width=width, color="#1f77b4", alpha=0.88,
                        label="Final model (30 fresh games)")
    bars_best = ax.bar(x + width / 2, best, width=width, color="#ff7f0e", alpha=0.88,
                       label="Best evaluation during training")
    line_baseline = ax.axhline(untrained * 100.0, color="#222222", ls="--", lw=1.1,
                               label=f"Untrained baseline ({untrained * 100:.0f}%)")
    line_even = ax.axhline(50, color="#777777", ls=":", lw=1.1, label="Even match (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels([
        "Step curriculum\n(proposed)",
        "Constant low\n($L=1$, $K=3$)",
        "Constant medium\n($L=3$, $K=6$)",
        "Linear ramp\n($L$: 1$\\to$4, $K$: 3$\\to$8)",
        "Early step\n(tuning)",
        "Late step\n(tuning)",
    ])
    ax.set_ylabel("Score vs positional heuristic (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y")
    ax.legend([bars_final, bars_best, line_baseline, line_even],
              ["Final model (30 fresh games)",
               "Best evaluation during training",
               f"Untrained baseline ({untrained * 100:.0f}%)",
               "Even match (50%)"],
              loc="upper left", fontsize=7, frameon=True, facecolor="white",
              edgecolor="#cccccc", framealpha=0.95, borderaxespad=0.3)
    fig.tight_layout()
    save(fig, "summary_scores.pdf")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    untrained = untrained_win_rate()
    fig_schedules(runs)
    fig_learning_curves(runs, untrained)
    fig_frozen_curves(runs)
    fig_diagnostics(runs)
    fig_summary(runs, untrained)
    print(f"untrained baseline used in reference lines: {untrained * 100:.1f}%")


if __name__ == "__main__":
    main()

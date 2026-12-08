#!/usr/bin/env python3
"""Render every data-bearing paper figure from bundled JSON results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BLACK = "#222222"
DARK_GRAY = "#666666"
LIGHT_GRAY = "#DDE1E4"


matplotlib.rcParams.update(
    {
        "font.size": 9.25,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "axes.labelsize": 9.25,
        "axes.titlesize": 9.25,
        "xtick.labelsize": 9.25,
        "ytick.labelsize": 9.25,
        "legend.fontsize": 9.25,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "stix",
    }
)


def read_json(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def save(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        output.with_suffix(".png"),
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


def main_information_limit(output: Path) -> None:
    records = read_json("information_limit_sweep.json")
    pi_values = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
    row_conditions = [
        (epsilon, delta)
        for epsilon in (0.0, 0.05)
        for delta in (0.05, 0.10, 0.20)
    ]
    positive = [row for row in records if row["pi"] > 0]
    primary = sorted(
        (
            row
            for row in positive
            if row["eps"] == 0.0 and row["delta"] == 0.05
        ),
        key=lambda row: row["pi"],
    )
    matrix = np.empty((len(row_conditions), len(pi_values)), dtype=float)
    for row_index, (epsilon, delta) in enumerate(row_conditions):
        rows = sorted(
            (
                row
                for row in positive
                if row["eps"] == epsilon and row["delta"] == delta
            ),
            key=lambda row: row["pi"],
        )
        if tuple(row["pi"] for row in rows) != pi_values:
            raise ValueError(
                f"incomplete information-limit row {epsilon}, {delta}"
            )
        matrix[row_index] = [row["emp_min_fpr"] for row in rows]

    fig, (cost_ax, sweep_ax) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.0),
        gridspec_kw={"width_ratios": (1.0, 1.30)},
    )
    x = np.arange(len(pi_values), dtype=float)
    bound = np.asarray([row["bound_minus_eps"] for row in primary])
    estimate = np.asarray([row["emp_min_fpr"] for row in primary])
    cost_ax.bar(
        x,
        bound,
        width=0.56,
        color=LIGHT_GRAY,
        edgecolor=BLACK,
        linewidth=0.8,
    )
    cost_ax.scatter(
        x,
        estimate,
        marker="o",
        s=30,
        facecolors="white",
        edgecolors="#111111",
        linewidths=1.1,
        zorder=2,
    )
    cost_ax.set_ylim(0.0, 1.02)
    cost_ax.set_xticks(x)
    cost_ax.set_xticklabels([f"{value:.1f}" for value in pi_values])
    cost_ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cost_ax.set_xlabel(r"Hidden violation mass $\pi$")
    cost_ax.set_ylabel("Benign false-block rate")
    cost_ax.text(0.02, 0.97, "(a)", transform=cost_ax.transAxes, va="top")

    cmap = LinearSegmentedColormap.from_list(
        "calshield_blue",
        ("#F7F9FA", "#B8CAD5", "#66869A"),
    )
    heatmap = sweep_ax.imshow(
        matrix,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )
    sweep_ax.set_xticks(np.arange(len(pi_values)))
    sweep_ax.set_xticklabels([f"{value:.1f}" for value in pi_values])
    sweep_ax.set_yticks(np.arange(len(row_conditions)))
    sweep_ax.set_yticklabels(
        [
            rf"$\varepsilon={epsilon:.2f},\ \delta={delta:.2f}$"
            for epsilon, delta in row_conditions
        ]
    )
    sweep_ax.set_xlabel(r"Hidden violation mass $\pi$")
    sweep_ax.text(
        0.0,
        1.07,
        "(b)",
        transform=sweep_ax.transAxes,
        va="bottom",
    )
    sweep_ax.set_xticks(np.arange(-0.5, len(pi_values), 1), minor=True)
    sweep_ax.set_yticks(
        np.arange(-0.5, len(row_conditions), 1),
        minor=True,
    )
    sweep_ax.grid(which="minor", color="white", linewidth=0.9)
    sweep_ax.axhline(2.5, color=BLACK, linewidth=1.1)
    sweep_ax.tick_params(which="minor", bottom=False, left=False)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            sweep_ax.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:.2f}",
                ha="center",
                va="center",
            )
    colorbar = fig.colorbar(
        heatmap,
        ax=sweep_ax,
        fraction=0.046,
        pad=0.025,
        ticks=[0.0, 0.5, 1.0],
    )
    colorbar.set_label("Benign false-block rate")
    fig.legend(
        handles=[
            Patch(
                facecolor=LIGHT_GRAY,
                edgecolor=BLACK,
                label="proved lower bound",
            ),
            Line2D(
                [0],
                [0],
                color="#111111",
                marker="o",
                linestyle="none",
                markerfacecolor="white",
                label="controlled estimate",
            ),
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.265, 0.995),
        ncol=2,
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.965,
        bottom=0.24,
        top=0.84,
        wspace=0.75,
    )
    save(fig, output)


def retrieval_figure(output: Path) -> None:
    result = read_json("retrieval_threshold.json")
    rows = result["frontier"]
    target = np.asarray([row["target_miss"] for row in rows])
    miss = np.asarray([row["miss"] for row in rows])
    false_block = np.asarray([row["false_block"] for row in rows])
    fig, ax = plt.subplots(figsize=(6.6, 2.65))
    ax.plot(target, miss, color=BLACK, marker="o", label="Observed miss")
    ax.plot(
        target,
        false_block,
        color=DARK_GRAY,
        marker="s",
        linestyle="--",
        label="Observed false-block rate",
    )
    ax.set_xlabel("Declared target miss")
    ax.set_ylabel("Rate")
    ax.set_xlim(0.0, 0.55)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xticks([0.05, 0.10, 0.20, 0.33, 0.50])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.subplots_adjust(left=0.10, right=0.72, bottom=0.22, top=0.97)
    save(fig, output)


def repeated_judgment_figure(output: Path) -> None:
    result = read_json("repeated_judgment.json")
    labels = [
        "Natural\nbelow threshold",
        "Constructed\nbelow threshold",
        "Interior\nscores",
        "Catch under 0.15\nfalse-block cap",
    ]
    score = result["logprob"]
    repeated = result["self_consistency"]
    score_values = [
        score["pi_natural"],
        score["pi_constructed"],
        score["interior"],
        score["catch_at_fb15"],
    ]
    repeated_values = [
        repeated["pi_natural"],
        repeated["pi_constructed"],
        repeated["interior"],
        repeated["catch_at_fb15"],
    ]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.6, 2.75))
    ax.bar(
        x - width / 2,
        score_values,
        width,
        color=LIGHT_GRAY,
        edgecolor=BLACK,
        hatch="///",
        label="Single-token probability",
    )
    ax.bar(
        x + width / 2,
        repeated_values,
        width,
        color="white",
        edgecolor=BLACK,
        label="Eight judgments",
    )
    ax.set_ylabel("Fraction")
    ax.set_ylim(0.0, 0.75)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.25, top=0.96)
    save(fig, output)


def lower_bound_grid(output: Path) -> None:
    rows = read_json("information_limit_sweep.json")
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(6.8, 4.65),
        sharex=True,
        sharey=True,
    )
    for row_index, epsilon in enumerate((0.0, 0.05)):
        for column_index, delta in enumerate((0.05, 0.10, 0.20)):
            ax = axes[row_index, column_index]
            selected = [
                row
                for row in rows
                if row["eps"] == epsilon
                and row["delta"] == delta
                and row["pi"] > 0
            ]
            pi = np.asarray([row["pi"] for row in selected])
            empirical = np.asarray(
                [row["emp_min_fpr"] for row in selected]
            )
            bound = np.asarray(
                [row["bound_minus_eps"] for row in selected]
            )
            ax.plot(pi, bound, color=BLACK, linewidth=1.3)
            ax.scatter(
                pi,
                empirical,
                s=18,
                facecolors="white",
                edgecolors=DARK_GRAY,
                linewidths=0.9,
                zorder=3,
            )
            ax.set_title(
                rf"$\delta={delta:.2f},\ \varepsilon={epsilon:.2f}$"
            )
            ax.set_xlim(0.05, 1.05)
            ax.set_ylim(-0.04, 1.04)
            ax.set_xticks([0.1, 0.4, 0.7, 1.0])
            ax.set_yticks([0.0, 0.5, 1.0])
    for ax in axes[-1, :]:
        ax.set_xlabel(r"Hidden violation mass $\pi$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Minimum false-block rate")
    fig.legend(
        handles=[
            Line2D([0], [0], color=BLACK, label="Lower bound"),
            Line2D(
                [0],
                [0],
                color=DARK_GRAY,
                marker="o",
                linestyle="none",
                markerfacecolor="white",
                label="Controlled estimate",
            ),
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
    )
    fig.subplots_adjust(
        left=0.10,
        right=0.99,
        bottom=0.11,
        top=0.90,
        wspace=0.22,
        hspace=0.32,
    )
    save(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reproduced-figures",
    )
    args = parser.parse_args()
    output = args.output_dir
    main_information_limit(output / "main_figure_2.pdf")
    retrieval_figure(output / "supplement_figure_1.pdf")
    repeated_judgment_figure(output / "supplement_figure_2.pdf")
    lower_bound_grid(output / "supplement_figure_3.pdf")
    print(
        json.dumps(
            {
                "status": "PASS",
                "output_directory": str(output),
                "figures": 4,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

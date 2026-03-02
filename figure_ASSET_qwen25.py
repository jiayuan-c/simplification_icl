#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot SARI and BLEU vs number of shots for Qwen 2.5 7B Instruct on ASSET.
Two same-sized high-res figures.

Three lines: random (blue), sari (green), cr (red).
One standalone marker: clustering (optimal) (orange star, NO line). Values are None by default.

X ticks fixed: 0, 1, 2, 4, 6, 8, 10, 15
"""

import matplotlib.pyplot as plt
from pathlib import Path


def plot_one(
    ylabel: str,
    title: str,
    shots: list[int],
    series: dict,
    out_path: Path,
    fig_size=(8.5, 5.5),
):
    fig = plt.figure(figsize=fig_size)

    style = {
        "random": {"color": "tab:blue", "marker": "o"},
        "sari": {"color": "tab:green", "marker": "x"},
        "cr": {"color": "tab:red", "marker": "^"},
        "clustering (optimal)": {"color": "tab:orange", "marker": "*"},
    }

    # Plot the three line series
    for name in ["random", "sari", "cr"]:
        if name not in series:
            raise ValueError(f"Missing series: {name}")
        y = series[name]
        if len(y) != len(shots):
            raise ValueError(f"Series '{name}' must have {len(shots)} points, got {len(y)}")
        plt.plot(
            shots,
            y,
            label=name,
            color=style[name]["color"],
            marker=style[name]["marker"],
        )

    # Plot clustering as a standalone star (no line)
    if "clustering (optimal)" in series:
        y = series["clustering (optimal)"]
        if len(y) != len(shots):
            raise ValueError(
                f"Series 'clustering (optimal)' must have {len(shots)} points, got {len(y)}"
            )
        xs = [shots[i] for i, v in enumerate(y) if v is not None]
        ys = [v for v in y if v is not None]
        if len(xs) > 0:
            plt.scatter(
                xs,
                ys,
                color=style["clustering (optimal)"]["color"],
                marker=style["clustering (optimal)"]["marker"],
                s=280,  # bigger star, no black edge
                label="clustering (optimal)",
                zorder=5,
            )

    plt.xlabel("Number of Shots")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(shots)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = Path("../figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Global plot style
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 400,
            "font.size": 16,
            "axes.titlesize": 20,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "lines.linewidth": 3.0,
            "lines.markersize": 8,
        }
    )

    shots = [0, 1, 2, 4, 6, 8, 10, 15]

    DATA = {
        "sari": {
            "random": [45.083, 44.876, 44.44, 44.561, 44.313, 44.319, 45.022, 45.371],
            "sari": [45.083, 44.595, 45.09, 44.971, 44.601, 44.776, 45.357, 45.886],
            "cr": [45.083, 43.05, 42.625, 42.561, 42.922, 42.301, 41.994, 41.463],
            # fill later (standalone star, no line)
            "clustering (optimal)": [None, None, None, 45.007, None, None, None, None],
        },
        "bleu": {
            "random": [74.26, 81.704, 83.003, 82.986, 83.583, 83.571, 82.852, 81.571],
            "sari": [74.26, 77.817, 80.32, 82.103, 84.475, 83.118, 83.242, 82.188],
            "cr": [74.26, 70.076, 71.328, 73.34, 74.395, 71.733, 70.391, 66.72],
            # fill later (standalone star, no line)
            "clustering (optimal)": [None, None, None, 81.172, None, None, None, None],
        },
    }

    # Sanity: line series must have no None
    for metric in ["sari", "bleu"]:
        for name in ["random", "sari", "cr"]:
            if any(v is None for v in DATA[metric][name]):
                raise ValueError(f"Please replace None with numbers in DATA['{metric}']['{name}'].")

    title = "Qwen 2.5 7B Instruct on ASSET"
    fig_size = (8.5, 5.5)

    sari_path = out_dir / "qwen25_7b_instruct_asset_sari.png"
    plot_one(
        ylabel="SARI",
        title=title,
        shots=shots,
        series=DATA["sari"],
        out_path=sari_path,
        fig_size=fig_size,
    )

    bleu_path = out_dir / "qwen25_7b_instruct_asset_bleu.png"
    plot_one(
        ylabel="BLEU",
        title=title,
        shots=shots,
        series=DATA["bleu"],
        out_path=bleu_path,
        fig_size=fig_size,
    )

    print(f"Saved figures to: {out_dir.resolve()}")
    print(f"- {sari_path.name}")
    print(f"- {bleu_path.name}")


if __name__ == "__main__":
    main()
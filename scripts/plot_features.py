"""Plot the distribution of key beat features by AAMI class (training set DS1 only).

Run scripts/build_features.py first.

Usage:
    python scripts/plot_features.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CLASSES = ("N", "S", "V", "F")  # Q has only 8 beats in DS1
CLASS_NAMES = {"N": "Normal", "S": "Supraventr.", "V": "Ventricular", "F": "Fusion"}
# Validated categorical palette (fixed order; identity also given by axis labels).
COLORS = {"N": "#257de0", "S": "#f47230", "V": "#00b894", "F": "#f2a600"}
FEATURES = [
    ("pre_rr_ratio", "Prematurity\n(previous RR / recent average RR)", None),
    ("post_pre_ratio", "Compensatory pause\n(next RR / previous RR)", None),
    ("qrs_width", "QRS width (ms)", 1000.0),
    ("template_corr", "Correlation with the\npatient's median beat", None),
]
TEXT = "#333333"
GRID = "#e5e5e5"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--features", type=Path, default=Path("data/features/mitdb_features.csv.gz")
    )
    parser.add_argument("--out", type=Path, default=Path("docs/figures/feature_distributions.png"))
    args = parser.parse_args()

    table = pd.read_csv(args.features)
    train = table[(table["split"] == "DS1") & table["label"].isin(CLASSES)]
    counts = train["label"].value_counts()

    fig, axes = plt.subplots(1, len(FEATURES), figsize=(14, 4.2))
    for ax, (col, title, scale) in zip(axes, FEATURES, strict=True):
        data = [train.loc[train["label"] == c, col].to_numpy() * (scale or 1.0) for c in CLASSES]
        box = ax.boxplot(
            data,
            whis=(5, 95),
            showfliers=False,
            widths=0.55,
            patch_artist=True,
            medianprops={"color": TEXT, "linewidth": 2},
            whiskerprops={"color": TEXT, "linewidth": 1},
            capprops={"color": TEXT, "linewidth": 1},
            boxprops={"linewidth": 0},
        )
        for patch, cls in zip(box["boxes"], CLASSES, strict=True):
            patch.set_facecolor(COLORS[cls])
        ax.set_xticks(np.arange(1, len(CLASSES) + 1))
        ax.set_xticklabels(
            [f"{c}\n{CLASS_NAMES[c]}\nn={counts[c]:,}" for c in CLASSES], fontsize=8, color=TEXT
        )
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.tick_params(axis="y", labelsize=8, colors=TEXT)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(axis="x", length=0)

    fig.suptitle(
        "Beat features by AAMI class, training set (DS1). Boxes: 25th-75th percentile, "
        "line: median, whiskers: 5th-95th percentile",
        x=0.01,
        ha="left",
        fontsize=10,
        color=TEXT,
    )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

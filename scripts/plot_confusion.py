"""Plot a DS2 confusion matrix written by scripts/train_classifier.py.

Cells are coloured by row percentage (share of each true class) on a
single-hue sequential scale and labelled with the percentage and beat count.

Usage:
    python scripts/plot_confusion.py --config hgb_reference_relative
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Single-hue sequential ramp (light -> dark blue).
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
TEXT_DARK, TEXT_LIGHT = "#222222", "#ffffff"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="hgb_reference_relative")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures/confusion_matrix.png"))
    args = parser.parse_args()

    cm = pd.read_csv(args.results / f"confusion_{args.config}.csv", index_col=0)
    counts = cm.to_numpy()
    pct = 100 * counts / counts.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    image = ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            color = TEXT_LIGHT if pct[i, j] > 55 else TEXT_DARK
            ax.text(
                j,
                i - 0.12,
                f"{pct[i, j]:.1f}%",
                ha="center",
                va="center",
                fontsize=10,
                color=color,
                weight="bold",
            )
            ax.text(
                j, i + 0.2, f"{counts[i, j]:,}", ha="center", va="center", fontsize=8, color=color
            )

    labels = list(cm.columns)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_yticks(
        np.arange(len(labels)),
        [f"{c}  (n={n:,})" for c, n in zip(labels, counts.sum(axis=1), strict=True)],
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Share of true class (%)")
    cbar.outline.set_visible(False)
    ax.set_title(f"DS2 test set (unseen patients)\n{args.config}", loc="left", fontsize=10)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

"""Plot a raw MIT-BIH excerpt next to its preprocessed version.

Usage:
    python scripts/plot_preprocessing.py --record 105 --start 60 --seconds 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ecg_analysis.config import MITBIH_TO_AAMI  # noqa: E402
from ecg_analysis.data import load_record  # noqa: E402
from ecg_analysis.preprocessing import estimate_baseline, preprocess  # noqa: E402

AAMI_COLORS = {"N": "#2a7ab9", "S": "#e08a1e", "V": "#c8312f", "F": "#7a4bb3", "Q": "#6b6b6b"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", default="105")
    parser.add_argument("--start", type=float, default=60.0, help="Start time in seconds")
    parser.add_argument("--seconds", type=float, default=10.0, help="Window length in seconds")
    parser.add_argument("--out", type=Path, default=Path("docs/figures/preprocessing_example.png"))
    args = parser.parse_args()

    rec = load_record(args.record)
    clean = preprocess(rec.signal, rec.fs)  # Filter the full record, then crop: no edge effects.
    baseline = estimate_baseline(rec.signal, rec.fs)

    lo, hi = int(args.start * rec.fs), int((args.start + args.seconds) * rec.fs)
    t = rec.time_s[lo:hi]
    in_window = (rec.beat_samples >= lo) & (rec.beat_samples < hi)
    beats, symbols = rec.beat_samples[in_window], rec.beat_symbols[in_window]

    fig, (ax_raw, ax_clean) = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    ax_raw.plot(t, rec.signal[lo:hi], color="#444", lw=0.8, label="Raw signal")
    ax_raw.plot(t, baseline[lo:hi], color="#e08a1e", lw=1.5, label="Estimated baseline")
    ax_raw.set_title(f"MIT-BIH record {rec.name}, lead {rec.lead}: raw")
    ax_raw.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)

    ax_clean.plot(t, clean[lo:hi], color="#222", lw=0.8)
    for cls in sorted({MITBIH_TO_AAMI[s] for s in symbols}):
        idx = beats[[MITBIH_TO_AAMI[s] == cls for s in symbols]]
        ax_clean.scatter(
            idx / rec.fs, clean[idx], color=AAMI_COLORS[cls], s=25, zorder=3, label=f"{cls} beat"
        )
    ax_clean.set_title("Preprocessed: baseline removed, 60 Hz notch, 0.5-40 Hz band-pass")
    ax_clean.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax_clean.set_xlabel("Time (s)")

    for ax in (ax_raw, ax_clean):
        ax.set_ylabel(f"Amplitude ({rec.metadata['units']})")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out} ({np.sum(in_window)} annotated beats in window)")


if __name__ == "__main__":
    main()

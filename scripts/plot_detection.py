"""Plot the Pan-Tompkins processing stages and detections on a MIT-BIH excerpt.

Usage:
    python scripts/plot_detection.py --record 108 --start 600 --seconds 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ecg_analysis.data import load_record  # noqa: E402
from ecg_analysis.detection import pan_tompkins  # noqa: E402
from ecg_analysis.evaluation import AAMI_MATCH_TOLERANCE_S, match_beats  # noqa: E402
from ecg_analysis.preprocessing import preprocess  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", default="108")
    parser.add_argument("--start", type=float, default=600.0)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--out", type=Path, default=Path("docs/figures/pan_tompkins_stages.png"))
    args = parser.parse_args()

    rec = load_record(args.record)
    res = pan_tompkins(rec.signal, rec.fs)
    clean = preprocess(rec.signal, rec.fs)
    lo, hi = int(args.start * rec.fs), int((args.start + args.seconds) * rec.fs)
    t = rec.time_s[lo:hi]

    ref_idx, det_idx = match_beats(
        rec.beat_samples, res.r_peaks, int(AAMI_MATCH_TOLERANCE_S * rec.fs)
    )
    matched = set(det_idx.tolist())
    tp = [p for i, p in enumerate(res.r_peaks) if i in matched and lo <= p < hi]
    fp = [p for i, p in enumerate(res.r_peaks) if i not in matched and lo <= p < hi]
    missed = sorted(set(range(len(rec.beat_samples))) - set(ref_idx.tolist()))
    fn = [rec.beat_samples[i] for i in missed if lo <= rec.beat_samples[i] < hi]

    panels = [
        ("ECG (0.5-40 Hz)", clean),
        ("Band-pass 5-15 Hz", res.bandpassed),
        ("Derivative", res.derivative),
        ("Squared + moving-window integration (150 ms)", res.integrated),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 8), sharex=True)
    for ax, (title, sig) in zip(axes, panels, strict=True):
        ax.plot(t, sig[lo:hi], color="#333", lw=0.8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)

    ax = axes[0]
    ax.scatter(
        [p / rec.fs for p in tp], clean[tp], color="#2a7ab9", s=30, zorder=3, label="Detected"
    )
    if fp:
        ax.scatter(
            [p / rec.fs for p in fp],
            clean[fp],
            color="#c8312f",
            marker="x",
            s=50,
            zorder=3,
            label="False positive",
        )
    if fn:
        ax.scatter(
            [p / rec.fs for p in fn],
            clean[fn],
            facecolors="none",
            edgecolors="#e08a1e",
            s=80,
            lw=1.5,
            zorder=3,
            label="Missed",
        )
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)

    lobes = [p for p in res.qrs_lobes if lo <= p < hi]
    axes[-1].scatter(
        [p / rec.fs for p in lobes], res.integrated[lobes], color="#2a7ab9", s=20, zorder=3
    )
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(
        f"Pan-Tompkins QRS detection, MIT-BIH record {rec.name} ({rec.lead})", x=0.02, ha="left"
    )

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}: {len(tp)} detected, {len(fp)} false positives, {len(fn)} missed")


if __name__ == "__main__":
    main()

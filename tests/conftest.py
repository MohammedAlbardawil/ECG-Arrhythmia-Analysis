"""Shared fixtures: a synthetic ECG with known R-peak locations."""

from __future__ import annotations

import numpy as np
import pytest
import wfdb

FS = 360.0


def synthetic_ecg(
    duration_s: float = 10.0, fs: float = FS, heart_rate_bpm: float = 72.0
) -> tuple[np.ndarray, np.ndarray]:
    """Build a clean ECG-like signal from Gaussian P, QRS and T waves.

    Returns the signal (mV) and the sample index of each R peak.
    """
    t = np.arange(int(duration_s * fs)) / fs
    rr = 60.0 / heart_rate_bpm
    r_times = np.arange(0.5, duration_s - 0.5, rr)
    waves = [  # (offset from R in s, amplitude in mV, width in s)
        (-0.20, 0.15, 0.025),  # P
        (-0.03, -0.10, 0.008),  # Q
        (0.00, 1.20, 0.010),  # R
        (0.03, -0.25, 0.008),  # S
        (0.25, 0.30, 0.040),  # T
    ]
    x = np.zeros_like(t)
    for r in r_times:
        for offset, amp, width in waves:
            x += amp * np.exp(-((t - r - offset) ** 2) / (2 * width**2))
    return x, np.round(r_times * fs).astype(int)


@pytest.fixture
def clean_ecg() -> tuple[np.ndarray, np.ndarray, float]:
    x, r_peaks = synthetic_ecg()
    return x, r_peaks, FS


@pytest.fixture
def local_record(tmp_path):
    """Write a synthetic two-lead WFDB record with annotations to a temp dir."""
    x, r_peaks = synthetic_ecg(duration_s=10.0)
    signals = np.column_stack([x, 0.5 * x])
    wfdb.wrsamp(
        "999",
        fs=FS,
        units=["mV", "mV"],
        sig_name=["MLII", "V1"],
        p_signal=signals,
        fmt=["212", "212"],
        write_dir=str(tmp_path),
    )
    # Mix of beats plus a non-beat rhythm annotation ("+") that must be dropped.
    symbols = ["N"] * len(r_peaks)
    symbols[3], symbols[5] = "V", "A"
    samples = np.concatenate([[10], r_peaks])
    wfdb.wrann(
        "999",
        "atr",
        sample=samples,
        symbol=["+", *symbols],
        aux_note=["(N", *[""] * len(r_peaks)],
        write_dir=str(tmp_path),
    )
    return tmp_path, x, r_peaks

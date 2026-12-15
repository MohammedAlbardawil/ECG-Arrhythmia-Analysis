# ECG-Arrhythmia-Analysis

Biomedical Engineering project for ECG signal analysis and arrhythmia detection in Python,
built on the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/):
preprocessing, R-peak detection, feature extraction, and machine-learning classification of
heartbeats into the five AAMI EC57 classes, with a dashboard for visualization.

![Raw vs preprocessed ECG, MIT-BIH record 105](docs/figures/preprocessing_example.png)

## Roadmap

| Step | Module | Status |
|---|---|---|
| 1. Data loading and preprocessing | `data.py`, `preprocessing.py` | Done |
| 2. R-peak detection (Pan-Tompkins), validated against reference annotations | | Planned |
| 3. Beat segmentation and feature extraction (RR intervals, morphology, wavelets) | | Planned |
| 4. Classification with an inter-patient split (DS1 train / DS2 test) | | Planned |
| 5. Interactive dashboard (Streamlit) | | Planned |

## Setup

Requires Python 3.11+ (wfdb 6 needs it).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Download the database (48 records, about 90 MB) into `data/mitdb/`:

```bash
ecg-download          # all records
ecg-download 100 105  # or specific ones
```

## Usage

```python
from ecg_analysis.data import load_record
from ecg_analysis.preprocessing import preprocess

rec = load_record("105")  # downloads on first use
clean = preprocess(rec.signal, rec.fs)
print(rec.duration_s, rec.class_counts())
```

Regenerate the figure above:

```bash
python scripts/plot_preprocessing.py --record 105 --start 60 --seconds 10
```

## Methods

### Data

- **Lead:** MLII (modified limb lead II), sampled at 360 Hz. It is present in 46 of the 48
  records; records 102 and 104 have V5 instead.
- **Labels:** MIT-BIH beat symbols are mapped to the AAMI EC57 classes:
  **N** (normal, bundle branch block, escape), **S** (supraventricular ectopic),
  **V** (ventricular ectopic), **F** (fusion), **Q** (paced / unclassifiable).
  Non-beat annotations (rhythm, noise markers) are dropped.
- **Split:** the inter-patient DS1/DS2 split of de Chazal et al. (2004), excluding the four
  paced records (102, 104, 107, 217). No patient appears in both sets, so test results
  reflect performance on unseen patients.

| Set | N | S | V | F | Q |
|---|---:|---:|---:|---:|---:|
| DS1 (train, 22 records) | 45,866 | 944 | 3,788 | 415 | 8 |
| DS2 (test, 22 records) | 44,259 | 1,837 | 3,221 | 388 | 7 |

These counts, produced by this loader, match the published figures.

### Preprocessing

Applied in this order, all zero-phase so R-peak timing is preserved:

1. **Baseline-wander removal:** cascaded 200 ms and 600 ms median filters estimate the
   baseline (removing QRS/P, then T waves), which is subtracted.
2. **Power-line notch:** 60 Hz IIR notch (MIT-BIH was recorded in the USA).
3. **Band-pass:** 3rd-order Butterworth, 0.5-40 Hz.
4. **Normalization:** optional (z-score or min-max); off by default to keep units in mV.

Filters use mirrored padding over about three time constants of the slowest filter
component, which avoids multi-second edge transients with SciPy's short default padding.

## Development

```bash
pytest                    # all tests (one downloads a record from PhysioNet)
pytest -m "not network"   # offline tests only
ruff check . && ruff format --check .
```

Unit tests use a synthetic ECG with known R-peak positions, so they run without the dataset.
CI runs lint and offline tests on every push and pull request.

## Project structure

```
src/ecg_analysis/
    config.py         dataset constants: records, DS1/DS2 split, AAMI mapping
    data.py           download and load records (ecg-download CLI)
    preprocessing.py  filtering, baseline removal, normalization
scripts/              figure-generation scripts
tests/                pytest suite
docs/figures/         figures used in this README
```

## References

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol*
  20(3):45-50, 2001.
- Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*
  101(23):e215-e220, 2000.
- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG
  morphology and heartbeat interval features. *IEEE Trans Biomed Eng* 51(7):1196-1206, 2004.
- ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm and ST segment
  measurement algorithms.

## License

MIT. See [LICENSE](LICENSE).

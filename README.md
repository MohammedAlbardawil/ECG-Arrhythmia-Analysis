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
| 2. R-peak detection (Pan-Tompkins), validated against reference annotations | `detection.py`, `evaluation.py` | Done |
| 3. Beat segmentation and feature extraction (RR intervals, morphology, wavelets) | `features.py` | Done |
| 4. Classification with an inter-patient split (DS1 train / DS2 test) | `classification.py` | Done |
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

Detect R peaks and score them against the reference annotations:

```python
from ecg_analysis.detection import pan_tompkins
from ecg_analysis.evaluation import evaluate_detection

result = pan_tompkins(rec.signal, rec.fs)
metrics = evaluate_detection(
    rec.beat_samples, result.r_peaks, rec.fs, exclude_intervals=rec.vf_intervals
)
print(f"Se {metrics.sensitivity:.2%}, +P {metrics.positive_predictivity:.2%}")
print(result.heart_rate_bpm.mean())
```

Extract beat features (one row per beat, AAMI label included):

```python
from ecg_analysis.features import record_features, feature_columns

table = record_features(rec)
X, y = table[feature_columns(table)], table["label"]
```

Reproduce the results and figures:

```bash
python scripts/evaluate_detection.py   # writes results/detection_mitdb.csv
python scripts/build_features.py       # writes data/features/mitdb_features.csv.gz
python scripts/plot_features.py
python scripts/train_classifier.py     # writes results/classification_metrics.csv, models/
python scripts/plot_confusion.py
python scripts/plot_preprocessing.py --record 105 --start 60 --seconds 10
python scripts/plot_detection.py --record 108 --start 600 --seconds 8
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

### R-peak detection

An offline implementation of Pan & Tompkins (1985): 5-15 Hz band-pass, five-point derivative,
squaring, and 150 ms moving-window integration, followed by adaptive signal/noise thresholds.
The decision rules from the paper are included: a 200 ms refractory period, T-wave
discrimination by slope within 360 ms, search-back at a lower threshold when no beat appears
for 166% of the average RR interval, and halved thresholds during irregular rhythm.
All filters are zero-phase, so no delay compensation is needed. Each detection is then
placed on the largest deflection of the 0.5-40 Hz ECG, which handles negative QRS complexes.

One rule was added beyond the paper: if a detection is followed within 250 ms by a stronger
and steeper complex, the first detection is treated as a P wave and replaced. Without it, the
large P waves in record 108 caused 59% errors in that record.

![Pan-Tompkins stages on record 108](docs/figures/pan_tompkins_stages.png)

**Results on all 48 MIT-BIH records** (109,494 beats), scored per AAMI EC57: a detection
matches a reference beat within 150 ms, and ventricular flutter episodes (record 207) are
excluded.

| | Sensitivity | Positive predictivity | Error rate | FP | FN |
|---|---:|---:|---:|---:|---:|
| This implementation | 99.62% | 99.76% | 0.63% | 265 | 420 |
| Pan & Tompkins (1985), as published\* | 99.75% | 99.54% | 0.68% | 507 | 277 |

\*Reported on 116,137 beats with their own scoring conventions, so the comparison is
indicative rather than exact. Mean timing error of matched detections is 3.6 ms. Per-record results are in
[`results/detection_mitdb.csv`](results/detection_mitdb.csv). The hardest records are 208
(frequent wide, low-energy ventricular beats: Se 96.1%), 203 (multiform ventricular
arrhythmia and noise) and 201. Detector settings were developed while looking at results on
this database, so these figures are not a held-out estimate.

### Beat features

Each annotated beat gets a 0.25 s / 0.40 s window around its R peak on the preprocessed ECG,
and 38 features in four groups:

| Group | Features | Why |
|---|---|---|
| RR intervals (7) | previous and next RR, local (last 10 beats) and 5-minute average RR, prematurity ratio, compensatory-pause ratio, local/global ratio | S and V beats come early; V beats are usually followed by a pause |
| Morphology (13) | R amplitude, QRS max/min/peak-to-peak, estimated QRS width, QRS area and energy, T- and P-wave extremes, skewness, kurtosis | V beats are wide and abnormally shaped |
| Wavelet (15) | Haar level-4 approximation coefficients of the window | compact description of the whole waveform |
| Template similarity (3) | correlation, RMS difference and amplitude ratio against the record's median beat | adapts to each patient's own normal beat without labels |

RR features use only past beats, except the next-RR interval itself. The first and last beat
of each record are skipped because they lack a neighbour. The DS1/DS2 table has 100,645
beats.

![Feature distributions by class](docs/figures/feature_distributions.png)

V beats separate well on prematurity, compensatory pause, QRS width and template
correlation. S beats differ from N mainly in prematurity, and otherwise look like normal beats,
so S is expected to be the hardest class in the inter-patient setting.

### Classification

**Protocol.** Train on DS1, test on DS2, so every test patient is unseen. Model choices were
made with 5-fold cross-validation inside DS1, grouped by patient. DS2 was then used once, for
the final numbers, and no choice was changed after seeing them. Classes N, S, V and F are
used; Q is dropped because DS1 has only 8 Q beats. Models use balanced class weights,
because DS1 has about 50 N beats per S beat.

**Models.** A regularised histogram gradient-boosting classifier (scikit-learn), against a
logistic-regression baseline.

**Patient-relative features.** Absolute RR intervals are dropped, since they describe the
patient's heart rate rather than the beat. Every feature is also added in a per-patient
normalised form, `(x - median) / IQR` over the record, and RR intervals are divided by the
patient's mean RR. No labels are used, but the whole recording is, as in offline Holter
analysis. In DS1 cross-validation this raised macro F1 from 0.48 to 0.60, and S sensitivity
from 21% to 61%, so it was selected.

**Results** (Se = sensitivity, +P = positive predictivity, in %):

| Configuration | Stage | N Se / +P | S Se / +P | V Se / +P | F Se / +P | Macro F1 |
|---|---|---|---|---|---|---:|
| Gradient boosting, patient-relative (selected) | DS1 CV | 97.4 / 97.6 | 61.2 / 60.9 | 80.8 / 83.4 | 0.7 / 0.5 | 0.60 |
| Gradient boosting, patient-relative (selected) | **DS2 test** | **96.8 / 95.8** | **19.9 / 26.6** | **93.1 / 89.1** | **2.1 / 3.7** | **0.53** |
| Gradient boosting, raw features | DS2 test | 92.9 / 96.7 | 33.2 / 21.5 | 97.5 / 88.7 | 27.6 / 13.2 | 0.58 |
| Logistic regression, patient-relative | DS2 test | 90.1 / 96.8 | 36.8 / 21.3 | 89.9 / 88.7 | 3.6 / 0.7 | 0.53 |

![DS2 confusion matrix](docs/figures/confusion_matrix.png)

**Reading the results.**

- **V beats generalise well** to unseen patients: 93% sensitivity, 89% positive predictivity.
- **S beats do not.** The drop from 61% in cross-validation to 20% on DS2 comes almost
  entirely from record 232. It holds 1,381 of DS2's 1,836 S beats, and its S beats outnumber
  its normal beats (1,381 vs 397). Per-patient normalisation assumes the patient's typical beat
  is normal, so in this record it makes S beats look normal, and only 2.5% are caught. On the
  other DS2 records, as a diagnostic only, the selected model finds 73% of S beats with 25%
  positive predictivity.
- **The raw-feature model scores higher on DS2** (macro F1 0.58), but it was worse in DS1
  cross-validation, and choosing it now would mean selecting on the test set. Both are
  reported.
- **F (fusion) beats are rarely recognised.** They are intermediate between N and V, few, and
  concentrated in a couple of records; this is the weakest class in most inter-patient studies.

For context, de Chazal et al. (2004) reported, on the same protocol, S Se 75.9 / +P 38.5 and
V Se 77.7 / +P 81.9. Per-class metrics for every configuration are in
[`results/classification_metrics.csv`](results/classification_metrics.csv).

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
    detection.py      Pan-Tompkins QRS detector
    evaluation.py     beat matching and detection metrics (AAMI EC57)
    features.py       beat segmentation and feature extraction
    classification.py patient-relative features, models, inter-patient evaluation
scripts/              evaluation and figure-generation scripts
results/              evaluation outputs
tests/                pytest suite
docs/figures/         figures used in this README
```

## References

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol*
  20(3):45-50, 2001.
- Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*
  101(23):e215-e220, 2000.
- Pan J, Tompkins WJ. A real-time QRS detection algorithm. *IEEE Trans Biomed Eng*
  BME-32(3):230-236, 1985.
- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG
  morphology and heartbeat interval features. *IEEE Trans Biomed Eng* 51(7):1196-1206, 2004.
- Mondéjar-Guerra V, Novo J, Rouco J, Penedo MG, Ortega M. Heartbeat classification fusing
  temporal and morphological information of ECGs via ensemble of classifiers.
  *Biomed Signal Process Control* 47:41-48, 2019.
- ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm and ST segment
  measurement algorithms.

## License

MIT. See [LICENSE](LICENSE).

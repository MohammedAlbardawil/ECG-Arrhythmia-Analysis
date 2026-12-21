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
| 5. Interactive dashboard (Streamlit) | `pipeline.py`, `app/dashboard.py` | Done |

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

Optionally, the MIT-BIH Supraventricular Arrhythmia Database (78 records, about 55 MB) into
`data/svdb/`, used only for the extra-training-data experiment below:

```bash
ecg-download --database svdb
```

Data goes to `data/<database>/` in the checkout; set `ECG_DATA_ROOT` to use another directory.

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
python scripts/evaluate_end_to_end.py # writes results/end_to_end_ds2*.csv
python scripts/build_features.py --database svdb && python scripts/svdb_experiment.py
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

**Protocol.** Train on DS1, test on DS2, so every test patient is unseen. Model choices are
made with 5-fold cross-validation inside DS1, grouped by patient. Classes N, S, V and F are
used; Q is dropped because DS1 has only 8 Q beats. Models use balanced class weights,
because DS1 has about 50 N beats per S beat.

**Models.** A regularised histogram gradient-boosting classifier (scikit-learn), against a
logistic-regression baseline.

**Features, in two rounds.**

1. *Patient-relative.* Absolute RR intervals are dropped, since they describe the patient's
   heart rate rather than the beat. Every feature is also added in a per-patient normalised
   form, `(x - median) / IQR` over the record, and RR intervals are divided by the patient's
   mean RR. No labels are used, but the whole recording is, as in offline Holter analysis.
   In DS1 cross-validation this raised macro F1 from 0.48 to 0.60. DS2 was then used once:
   this is the only **untouched** test result.
2. *Reference-relative (current default).* The DS2 result showed that normalising over all
   beats fails when ectopic beats are the majority (record 232, below). The median and IQR are
   now taken over each patient's *reference beats* only: the non-premature beats, whose
   previous RR is at or above the patient's median RR. The decision rule was fixed before
   running: choose the quantile (0.25, 0.5 or 0.75) by DS1 cross-validation, and adopt it if
   macro F1 does not drop by more than 0.01. Quantile 0.5 won, with macro F1 0.631 against
   0.603. Because DS2 had already been seen, its result for this round is a **second look**,
   not an independent test.

**Results** (Se = sensitivity, +P = positive predictivity, in %):

| Configuration | Stage | N Se / +P | S Se / +P | V Se / +P | F Se / +P | Macro F1 |
|---|---|---|---|---|---|---:|
| Gradient boosting, patient-relative | DS1 CV | 97.4 / 97.6 | 61.2 / 60.9 | 80.8 / 83.4 | 0.7 / 0.5 | 0.60 |
| Gradient boosting, patient-relative | DS2, untouched | 96.8 / 95.8 | 19.9 / 26.6 | 93.1 / 89.1 | 2.1 / 3.7 | 0.53 |
| **Gradient boosting, reference-relative (default)** | DS1 CV | 96.8 / 98.7 | 57.4 / 35.9 | 91.1 / 88.3 | 26.3 / 17.3 | **0.63** |
| **Gradient boosting, reference-relative (default)** | DS2, second look | **95.7 / 95.9** | **18.0 / 17.9** | **97.1 / 87.9** | **10.1 / 24.2** | **0.55** |
| Gradient boosting, raw features | DS2 | 92.9 / 96.7 | 33.2 / 21.5 | 97.5 / 88.7 | 27.6 / 13.2 | 0.58 |
| Logistic regression, reference-relative | DS2 | 87.8 / 97.6 | 60.7 / 30.1 | 83.8 / 91.1 | 3.9 / 0.5 | 0.55 |

![DS2 confusion matrix](docs/figures/confusion_matrix.png)

**Reading the results.**

- **V beats generalise well** to unseen patients. Reference beats raised V sensitivity on DS2
  from 93% to 97%: patients with very frequent V beats are now scaled against their normal
  beats rather than a normal/V mixture.
- **S beats still do not generalise**, and reference beats did not fix this. Record 232 holds
  1,381 of DS2's 1,836 S beats, and its S beats outnumber its normal beats (1,381 vs 397). With
  the median-RR rule only 41% of its reference beats are normal, so its S beats are still
  scaled to look normal and none are caught. A stricter rule (quantile 0.75) would give 87%
  normal reference beats in this record, but DS1 cross-validation preferred 0.5, and switching
  after seeing DS2 would be selecting on the test set. On the other DS2 records, as a
  diagnostic only, the default model finds 73% of S beats with 18% positive predictivity.
- **The raw-feature model still has the highest DS2 macro F1** (0.58), although it was the
  worst in DS1 cross-validation. Both are reported; the default is not changed on DS2 evidence.
- **F (fusion) beats remain the weakest class**, as in most inter-patient studies; reference
  beats raised F from 2% to 10% sensitivity.

For context, de Chazal et al. (2004) reported, on the same protocol, S Se 75.9 / +P 38.5 and
V Se 77.7 / +P 81.9. Per-class metrics for every configuration are in
[`results/classification_metrics.csv`](results/classification_metrics.csv).

### End-to-end evaluation (detected beats)

The protocol above classifies the cardiologists' beat positions. In real use, and in the
dashboard, the classifier only sees our own Pan-Tompkins detections. Here the DS1-trained
default model is run that way on DS2 ([`scripts/evaluate_end_to_end.py`](scripts/evaluate_end_to_end.py)).
Scoring follows AAMI EC57: a missed reference beat counts against sensitivity for its
class, and an extra detection counts against positive predictivity for the class it is given.
Q beats and VF episodes are left out. The same scoring is applied to the annotated beats, so
the gap is the cost of detection. The annotated macro F1 here (0.550) differs from the table
above (0.551) because 44 beats too close to a record's edge now count as missed.

| Beats | N Se / +P | S Se / +P | V Se / +P | F Se / +P | Macro F1 |
|---|---|---|---|---|---:|
| Annotated positions | 95.6 / 95.9 | 18.0 / 17.9 | 97.0 / 87.7 | 10.1 / 24.4 | 0.550 |
| **Detected (end to end)** | **95.3 / 95.9** | **17.1 / 16.5** | **96.7 / 86.3** | **10.6 / 24.1** | **0.546** |

- **Detection costs little.** Of 49,705 scored reference beats, 132 were missed (0.27%), and
  there were 94 extra detections (0.19%).
- **But the errors land on the abnormal classes.** 91 of the 94 extra detections were called S
  or V, most likely because a noise spike matches no normal-beat template. This
  lowers V +P from 87.7% to 86.3%. Record 105 (heavy noise) produced 40 of the extra detections.
- **Classification remains the bottleneck**, not detection: S sensitivity is 18% either way.
- Records with only a few V beats (123 and 234, 3 each) swing by up to 0.2 in V F1 from a single
  missed beat, so per-record numbers there are not meaningful.

Per-class results and confusion matrices are in
[`results/end_to_end_ds2.csv`](results/end_to_end_ds2.csv), with per-record numbers in
[`results/end_to_end_ds2_records.csv`](results/end_to_end_ds2_records.csv).

### Attempts to improve S-beat detection (negative results)

Each attempt was judged by a rule fixed before running it: DS1 cross-validation (grouped by
patient, default model) must raise macro F1 by at least 0.01 without lowering V F1 by more
than 0.02. Baseline: macro F1 0.631, S F1 0.441, V F1 0.897. None passed, so the default model
is unchanged.

| Attempt | DS1 CV macro F1 | Change | Adopted |
|---|---:|---:|:---:|
| P-wave features (P amplitude, PR interval, P/template correlation) | 0.633 | +0.002 | no |
| Rhythm context (previous RR against the last 1 and 3 beats) | 0.636 | +0.005 | no |
| P-wave and rhythm context together | 0.634 | +0.003 | no |
| RR irregularity (CV and RMSSD of the last 10 beats) | 0.634 | +0.003 | no |
| **Extra training data: all 78 SVDB records** | **0.586** | **-0.045** | no |
| Two-stage rhythm-context model (neighbours' predictions, 3 beats each side) | 0.569 | -0.062 | no |

**Extra training data.** The MIT-BIH Supraventricular Arrhythmia Database (SVDB) has 78
half-hour records with 12,194 S beats, against 943 in DS1. Its records are sampled at 128 Hz
and resampled to 360 Hz with a polyphase filter; lead ECG1 is used and labels map to the
same AAMI classes. SVDB was added to every training fold, and only DS1 patients were scored
([`scripts/svdb_experiment.py`](scripts/svdb_experiment.py),
[`results/svdb_experiment.csv`](results/svdb_experiment.csv)). S sensitivity rose (57% to
64%) but S positive predictivity fell (36% to 24%), and F F1 fell from 0.21 to 0.14. In a
follow-up check, down-weighting SVDB helped steadily (macro F1 0.594 at 25% of the training
weight, 0.610 at 10%) yet stayed below training on DS1 alone, so the extra data hurts here.
Likely causes: SVDB's leads are unspecified (ECG1 is not MLII), and its 128 Hz sampling blurs
QRS morphology, so its beats look different from MIT-BIH beats to a morphology-based model.
As a check only, DS2 macro F1 with SVDB was 0.519, against 0.551 without it.

**Rhythm-context model.** A second model sees the first model's class probabilities and RR
intervals for the 3 beats before and after each beat, aiming at S beats in runs and false S
calls during atrial fibrillation. Its training inputs are out-of-fold, so no patient sees its own
labels ([`scripts/context_experiment.py`](scripts/context_experiment.py)). S sensitivity rose
(57% to 60%) but S positive predictivity fell (36% to 28%), and F beats collapsed (F1 0.21 to
0.02): 372 of DS1's 414 F beats come from one patient (record 208), and the context lets the
model memorise that patient. V F1 rose slightly (0.897 to 0.905).

With 22 training patients, richer features and models learn those patients rather than S beats
in general, so S-beat tuning stops here.

The remaining S errors come from a few patients: S beats in long runs (record 209), aberrant
S beats that look like V (201), junctional beats that are not premature (124), and false S
calls during atrial fibrillation (201, 203, 207). Fixing them needs more varied training patients
than DS1 has, not more modelling.

## Dashboard

An interactive Streamlit app that runs the whole pipeline on any MIT-BIH record:
preprocessing, R-peak detection, feature extraction and classification.

```bash
pip install -e ".[dashboard]"
python scripts/build_features.py && python scripts/train_classifier.py   # once, to train the model
streamlit run app/dashboard.py
```

![Dashboard, record 233](docs/figures/dashboard.png)

### Run with Docker

The image contains everything: the package, the 48 MIT-BIH records and the trained default
model, so it needs no Python setup and runs offline.

```bash
docker build -t ecg-dashboard .
docker run --rm -p 8501:8501 ecg-dashboard
```

Then open http://localhost:8501. The build downloads the database from PhysioNet (about
90 MB) and trains the model on DS1, which takes a few minutes; the trained model reproduces
the results above exactly. The app runs as a non-root user, has a health check
(`/_stcore/health`) and works with networking disabled (`--network none`). CI builds the image and checks that it
starts healthy.

- **Record picker.** Each record is labelled as DS1 (training), DS2 (test) or paced. Training
  records carry a warning that agreement there is optimistic. The default, record 233, is a
  test patient.
- **Beats to classify.** *Detected* runs the full automatic pipeline, starting from the
  Pan-Tompkins detections. *Annotated* uses the reference beat positions, as in the published
  evaluation protocol.
- **Headline numbers.** Beats analysed, median heart rate, number of abnormal (S/V/F) beats,
  detection Se/+P against the annotations, and agreement with the reference labels.
- **ECG view.** The filtered ECG with each beat coloured by predicted class. Red rings mark
  disagreements with the reference label, and open diamonds mark reference beats the detector
  missed. Hovering shows the confidence, reference label and heart rate. *Next S / V / F beat*
  jumps to the next beat of that class.
- **Heart-rate trend.** The whole record, with the current window shaded.
- **Per-record evaluation.** Se/+P per class and the confusion matrix against the
  cardiologists' labels.

The logic lives in `ecg_analysis.pipeline.analyze_record`, which is unit-tested. The app only
displays its output. Streamlit usage statistics are switched off in `.streamlit/config.toml`.
This is a research prototype, not a medical device.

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
    pipeline.py       end-to-end analysis of one record (used by the dashboard)
app/dashboard.py      Streamlit dashboard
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

## AI Assistance & Project Development

This project was developed by Mohammed Albardawil with the assistance of an AI coding tool
(Claude Code).

I was responsible for defining the project objectives, choosing between the technical
approaches proposed, making the development decisions (what to build next, which experiments
to run, which results to adopt and when to stop), reviewing the work and evaluating the
results. Every change was approved by me before it was merged.

Claude Code wrote most of the code, tests and documentation, ran the experiments, and proposed
the methods and evaluation protocol for my approval. Every change went through a pull request
with automated tests (CI), and commits written with AI assistance are marked in the history as
co-authored by Claude.

## License

MIT. See [LICENSE](LICENSE).

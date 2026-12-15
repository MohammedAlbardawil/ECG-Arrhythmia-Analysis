# Changelog

## 1.0.0 (2026-12-15)

First release: an end-to-end ECG arrhythmia analysis pipeline on the MIT-BIH Arrhythmia
Database, evaluated with the AAMI EC57 classes and the inter-patient DS1/DS2 split.

### Pipeline
- **Data** (#1): wfdb 6 loading and download of MIT-BIH records, AAMI class mapping,
  VF-episode intervals; SVDB support with resampling (#7).
- **Preprocessing** (#1): zero-phase 0.5-40 Hz band-pass, 60 Hz notch, median-filter
  baseline removal, normalisation.
- **R-peak detection** (#2): offline Pan-Tompkins with search-back, T-wave and P-wave checks.
  Sensitivity 99.62%, positive predictivity 99.76% on MIT-BIH (150 ms AAMI matching, VF
  episodes excluded).
- **Features** (#3): 38 per-beat features (RR intervals, morphology, wavelets, template
  similarity).
- **Classification** (#4, #5): gradient boosting on reference-relative features, chosen
  by patient-grouped cross-validation on DS1. DS1 CV macro F1 0.63; DS2 macro F1 0.55
  (V Se 97.1% / +P 87.9%; S remains the weak class).
- **Dashboard** (#6): Streamlit app showing per-beat predictions, missed beats, heart-rate
  trend and per-record evaluation.

### Documented negative results
- P-wave, rhythm-context and RR-irregularity features, and SVDB as extra training data (#7),
  did not meet the pre-registered adoption rule; the default model is unchanged.

This is a research prototype, not a medical device.

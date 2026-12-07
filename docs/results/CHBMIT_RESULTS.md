# NeuroDx on CHB-MIT: real-data results

All numbers below come from the CHB-MIT Scalp EEG Database (PhysioNet v1.0.0), run with neurodx 0.7.0 on 7 Dec 2026. Research prototype, not a medical device.

## 1. Seizure detection on all 24 cases (leave-one-patient-out)

**Data:** all 24 cases; every file with a seizure plus 3 seizure-free files per case, and *all* files for chb01, chb03, chb05 and chb08 — 312 files, **400 h of EEG, 183 seizures**. Skipped: chb12_27, chb12_28 and chb12_29 (non-standard montage, 13 seizures) and chb02_16+.edf (not in the S3 mirror).

**Protocol:** each case is held out in turn and the Random Forest is trained on the other 23. The alarm threshold is calibrated on one *other* case (never the test case). The held-out case's full recordings are scored at their natural seizure prevalence. A seizure is detected if any detection overlaps it; a detection overlapping no seizure is a false alarm.

| | seizures detected | false alarms / h | median latency | window AUROC |
|---|---|---|---|---|
| **Random Forest, calibrated threshold** | **91/183 (50%)** | **0.40** | 7 s | 0.881 |
| Random Forest, threshold 0.5 | 107/183 (58%) | 1.40 | 3 s | |

Per held-out case:

| case | hours | threshold | detected | false alarms / h | latency (s) |
|---|---|---|---|---|---|
| chb01 | 40.6 | 0.5 | 6/7 | 0.07 | 4 |
| chb02 | 4.3 | 0.8 | 2/2 | 0.00 | 4 |
| chb03 | 38.0 | 0.8 | 7/7 | 0.03 | 22 |
| chb04 | 22.7 | 0.8 | 3/4 | 0.00 | 13 |
| chb05 | 39.0 | 0.8 | 5/5 | 0.10 | 26 |
| chb06 | 37.9 | 0.8 | 0/10 | 0.18 | – |
| chb07 | 20.4 | 0.5 | 2/2 | 2.55 | 0 |
| chb08 | 20.0 | 0.8 | 5/5 | 0.00 | 23 |
| chb09 | 19.8 | 0.5 | 4/4 | 1.31 | -1 |
| chb10 | 20.0 | 0.5 | 4/7 | 0.00 | 16 |
| chb11 | 5.8 | 0.6 | 3/3 | 0.00 | 3 |
| chb12 | 12.7 | 0.7 | 1/27 | 0.00 | 26 |
| chb13 | 11.0 | 0.5 | 1/12 | 0.27 | 0 |
| chb14 | 10.0 | 0.8 | 0/8 | 0.00 | – |
| chb15 | 17.0 | 0.8 | 3/20 | 0.00 | 23 |
| chb16 | 9.0 | 0.8 | 0/10 | 2.78 | – |
| chb17 | 6.0 | 0.8 | 3/3 | 0.33 | 22 |
| chb18 | 8.6 | 0.7 | 5/6 | 0.93 | 7 |
| chb19 | 5.9 | 0.4 | 3/3 | 0.51 | 24 |
| chb20 | 8.6 | 0.4 | 7/8 | 0.23 | 13 |
| chb21 | 6.8 | 0.6 | 2/4 | 0.00 | 5 |
| chb22 | 6.0 | 0.5 | 3/3 | 0.50 | 1 |
| chb23 | 17.7 | 0.6 | 6/7 | 0.23 | 0 |
| chb24 | 12.0 | 0.4 | 16/16 | 1.42 | 2 |

**Reading this.** Scaling from 5 to 24 cases is a much harder test, and the cross-patient detector only half-holds up. It works well (≥80 % of seizures, ≤0.5 false alarms/h) for 10 of 24 cases (chb01, chb02, chb03, chb05, chb08, chb11, chb17, chb20, chb22, chb23), but sensitivity is below 70 % for chb06, chb10, chb12, chb13, chb14, chb15, chb16, chb21, and false alarms exceed 1/h for chb07, chb09, chb16, chb24. The failing cases are mostly those with many short or atypical seizures (chb12, chb13, chb15 have 12–27 each), and their window AUROC is also low (0.57–0.70), so the issue is the features not transferring, not just the threshold. A negative latency means the detector fired before the annotated onset. Cross-patient detectors are known to trail patient-specific ones: Shoeb & Guttag (ICML 2010), training one detector *per patient* on this database, detected 96 % of 173 test seizures with a median 3 s delay and a median 2 false detections per 24 h (≈0.08/h). Seizure-free time here is a sample (3 files for most cases), so false-alarm rates on full multi-day recordings may differ.

### Earlier 5-case run (all three models)

| model | detected | false alarms / h | latency | window AUROC |
|---|---|---|---|---|
| rf | 25/26 | 0.65 | 6 s | 0.943 |
| svm | 22/26 | 0.55 | 4 s | 0.947 |
| eegnet | 25/26 | 2.10 | 8 s | 0.866 |

chb01/02/03/05/08 with seizure files + 3 seizure-free files each (39.9 h, 26 seizures). Random Forest was the best trade-off; EEGNet matched its sensitivity with ~3× the false alarms at 15 CPU epochs; SVM didn't scale to 24 cases on 2 CPU cores.

## 2. Seizure prediction

### Patient-specific (leave-one-seizure-out) — standard SPH 5 min / SOP 30 min

Each patient's files are placed on one continuous timeline using the wall-clock times in `chbNN-summary.txt`, so the 30-min pre-ictal period can span files. Only *leading* seizures (≥1 h after the previous one) are predicted. Each fold trains on the patient's other seizures and other inter-ictal time, then tests on the held-out seizure's run-up and an unseen inter-ictal chunk. Chance = a random predictor with the same alarm rate (Schelter et al., 2006); p = one-sided binomial test against it.

| patient | seizures predicted | false alarms / h | inter-ictal h | chance sensitivity | p vs chance | window AUROC |
|---|---|---|---|---|---|---|
| chb01 | 5/5 | 0.55 | 29.1 | 0.24 | 0.001 | 0.86 |
| chb03 | 2/5 | 0.20 | 30.4 | 0.09 | 0.073 | 0.65 |
| chb05 | 0/5 | 0.13 | 29.9 | 0.06 | 1.000 | 0.58 |
| chb08 | 3/5 | 0.90 | 11.1 | 0.36 | 0.257 | 0.84 |

**Reading this.** Overall 10/20 leading seizures were predicted. Prediction works clearly for **chb01** (5/5, p = 0.001, warnings 15–35 min ahead), is suggestive for chb08 and chb03 (above chance but not significant with 5 seizures each), and fails for chb05. This is the familiar picture: seizure predictability is patient-specific, and 5 seizures per patient is far too few to make claims. Treat it as a research signal only.

### Cross-patient (for comparison)

Trained on chb02/05/08, tested on chb01/03 (SPH 1 min, SOP 10 min, per-file): window AUROC 0.55, 7/14 seizures predicted vs 41% expected by chance, 3.2 false alarms/h — no better than chance.

## Reproduce

```bash
aws s3 sync --no-sign-request s3://physionet-open/chbmit/1.0.0/ data/chbmit/      # or a subset
neurodx benchmark --source chbmit --data-dir data/chbmit --models rf --workers 2      # resumable
neurodx predict-patient --data-dir data/chbmit --patients chb01 chb03 chb05 chb08
```

Raw outputs in this folder: `chbmit_benchmark_24cases.json`, `chbmit_benchmark_5patients.json`, `chbmit_prediction_patient_specific.json`, `chbmit_prediction_rf.json`.

## Citation

Data: Guttag, J. (2010). *CHB-MIT Scalp EEG Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2K01R — Shoeb, A. (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment.* PhD thesis, MIT. http://hdl.handle.net/1721.1/54669 — Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. https://doi.org/10.1038/s44360-026-00096-z. Licence: Open Data Commons Attribution v1.0.

# NeuroDx on CHB-MIT: first real-data results

Run on 7 Dec 2026 with `neurodx benchmark` / `neurodx train-predictor` (neurodx 0.6.0).

## Data

Subset of the CHB-MIT Scalp EEG Database (PhysioNet, v1.0.0): patients **chb01, chb02, chb03, chb05, chb08**; every file containing a seizure plus the first 3 seizure-free files per patient. 41 files, **39.9 h of EEG, 26 seizures** (chb02_16+.edf, 1 seizure, is not downloadable from the PhysioNet S3 mirror and was skipped). Per patient (files / seizures): chb01 10/7, chb02 5/2, chb03 10/7, chb05 8/5, chb08 8/5.

## Seizure detection: leave-one-patient-out

Each patient is held out in turn; models train on the other four. The decision threshold is calibrated on one *other* (inner validation) patient, never the test patient. The held-out patient's full recordings are scored at natural seizure prevalence. A seizure counts as detected if any detection overlaps it; a detection overlapping no seizure is a false alarm.

| model | seizures detected | false alarms / h | median latency (s) | window AUROC |
|---|---|---|---|---|
| rf | 25/26 (96%) | 0.65 | 6 | 0.943 |
| svm | 22/26 (85%) | 0.55 | 4 | 0.947 |
| eegnet | 25/26 (96%) | 2.10 | 8 | 0.866 |

Per held-out patient (calibrated threshold):

| model | patient | threshold | detected | false alarms / h | latency (s) |
|---|---|---|---|---|---|
| rf | chb01 | 0.6 | 6/7 | 0.10 | 4 |
| rf | chb02 | 0.7 | 2/2 | 0.00 | 6 |
| rf | chb03 | 0.5 | 7/7 | 1.40 | 11 |
| rf | chb05 | 0.5 | 5/5 | 1.37 | 22 |
| rf | chb08 | 0.5 | 5/5 | 0.00 | 6 |
| svm | chb01 | 0.7 | 6/7 | 0.00 | 4 |
| svm | chb02 | 0.6 | 2/2 | 0.00 | 2 |
| svm | chb03 | 0.7 | 4/7 | 0.20 | 36 |
| svm | chb05 | 0.7 | 5/5 | 1.75 | 17 |
| svm | chb08 | 0.5 | 5/5 | 0.75 | 4 |
| eegnet | chb01 | 0.8 | 7/7 | 0.62 | 1 |
| eegnet | chb02 | 0.8 | 1/2 | 1.88 | 8 |
| eegnet | chb03 | 0.8 | 7/7 | 2.30 | 0 |
| eegnet | chb05 | 0.7 | 5/5 | 5.50 | 13 |
| eegnet | chb08 | 0.7 | 5/5 | 0.38 | 10 |

**Reading these numbers.** Random Forest on hand-crafted features is the best trade-off here (25/26 seizures, 0.65 false alarms
per hour, ~6 s latency). EEGNet finds as many seizures but with ~3× the false alarms. With only four training patients and 15 CPU
epochs, the deep models are under-trained. Five patients and ~40 h is a small sample: per-patient results vary a lot (e.g. false
alarms 0–5.5/h), and the false-alarm rate on full multi-day CHB-MIT recordings will differ. Latency is the median of per-patient
medians; negative values would mean detection before the annotated onset.

## Seizure prediction: cross-patient (experimental)

`train-predictor --model rf --sph 60 --sop 600 --gap 1200 --smoothing 120`, trained on chb02/chb05/chb08, tested on chb01 and chb03.
Most files are 1 h long, so a short horizon (SPH 1 min, SOP 10 min) was used instead of the clinical 5/30 min.

| metric | value |
|---|---|
| window AUROC (pre-ictal vs inter-ictal) | 0.55 |
| seizures predicted | 7/14 (50 %) |
| chance-level sensitivity at the same alarm rate | 41 % |
| false alarms per inter-ictal hour | 3.2 |

**Result: not useful.** Trained on other patients, the predictor barely beats a random alarm generator, and the tool flags this
automatically. This matches the literature: seizure prediction is generally patient-specific. Next step: train per patient
(e.g. leave-one-seizure-out within chb01) once more recordings per patient are downloaded.

## Reproduce

```bash
aws s3 sync --no-sign-request s3://physionet-open/chbmit/1.0.0/chb01/ data/chbmit/chb01/   # etc.
neurodx benchmark --source chbmit --data-dir data/chbmit --chb-patients chb01 chb02 chb03 chb05 chb08 \
    --models rf svm eegnet --epochs 15
```

Raw outputs: `chbmit_benchmark_5patients.json`, `chbmit_prediction_rf.json`.

## Citation

Data: Guttag, J. (2010). *CHB-MIT Scalp EEG Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2K01R
— Shoeb, A. (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment.* PhD thesis, MIT.
http://hdl.handle.net/1721.1/54669 — and the standard PhysioNet citation: Pollard, T., Moody, B. E., Lehman, L., Gow, B.,
Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global platform for biomedical research.
*Nature Health*. https://doi.org/10.1038/s44360-026-00096-z
Licence: Open Data Commons Attribution v1.0.

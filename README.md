# 🧠 AI-Powered Neuroscience Research & Diagnostics Platform

![Project Status](https://img.shields.io/badge/status-all%205%20phases%20built-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)

## 🎯 Vision

> A platform that automates neuroscience research and diagnostics using AI agents. It ingests brain data (EEG/MRI) and clinical notes, analyzes them with ML/DL models, connects insights to scientific literature, and produces automated research summaries and diagnostic reports.

## ✨ Key Features

- **Multi-Modal Data Ingestion**: Processes EEG, MRI, and unstructured clinical notes.
- **AI-Powered Analysis**: Utilizes a full spectrum of AI—from classical ML to deep learning and generative AI.
- **Automated Reporting**: Generates clinician-friendly diagnostic reports and research abstracts.
- **Knowledge Integration**: Connects findings with the latest scientific literature using RAG.
- **Adaptive Learning**: Incorporates a reinforcement learning loop for continuous improvement based on user feedback.

## 🏗️ Project Roadmap

The project is designed with a layered scope, allowing for iterative development and delivery.

### Phase 1 – MVP (Core Platform) — ✅ implemented
*Goal: Deliver a working prototype (demo-worthy) using EEG data.*

- **Data Agent (EEG Preprocessing)**:
  - **Dataset**: CHB-MIT Scalp EEG dataset (seizure prediction).
  - **Tasks**: Noise filtering, normalization, and segmentation.
- **Analysis Agent (Seizure Detection)**:
  - **Models**:
    - *Classical ML*: SVM, RandomForest (for baseline).
    - *Deep Learning*: RNN, LSTM, CNN on time-series data.
  - **Output**: Probability of seizure onset.
- **Diagnostics Agent**:
  - **Tasks**: Automated report generation with detection results, confidence scores, and visual EEG heatmaps (Matplotlib).
- **Orchestrator Agent**:
  - **Tasks**: Manages the workflow: `Data Agent` → `Analysis Agent` → `Diagnostics Agent`.
  - **Memory**: Stores patient sessions in DynamoDB.
- **Demo Flow**: Upload EEG → AI detects seizure markers → Generates a diagnostic report.
- **✅ AI Domains Covered**: Classical ML, Deep Learning, Basic MLOps.

### Phase 2 – NLP & Knowledge Integration — ✅ implemented
*Goal: Expand into text analysis and research support.*

- **NLP Agent**:
  - **Tasks**: Ingests clinical notes and uses transformers (e.g., ClinicalBERT) for symptom extraction and summarization.
- **Knowledge Agent**:
  - **Tasks**: Implements a RAG pipeline to query PubMed/arXiv for related research, suggesting hypotheses or findings via embedding search (Bedrock).
- **Demo Flow**: Upload EEG + doctor notes → AI integrates results with recent PubMed studies.
- **✅ AI Domains Covered**: NLP, Embeddings, Information Retrieval.

### Phase 3 – Generative AI Reports — ✅ implemented (diffusion visuals not included)
*Goal: Make the platform human-friendly with Generative AI.*

- **Report Generator Agent**:
  - **Tasks**: Uses an LLM (e.g., Claude, Llama) to draft clinician-friendly reports and research abstracts linking results with literature.
- **Visualization**:
  - **Tasks**: Generates advanced brain heatmaps, interactive plots, and (optionally) diffusion models for anomaly visualization.
- **Demo Flow**: Upload EEG + notes → AI produces a polished, PDF-style report with graphs.
- **✅ AI Domains Covered**: Generative AI (Text & Images).

### Phase 4 – Reinforcement Learning — ✅ implemented (contextual bandit + successive halving)
*Goal: Create an adaptive, personalized assistant.*

- **Treatment RL Agent**:
  - **Tasks**: Learns from feedback (e.g., clinician agreement/disagreement) to adjust future recommendations.
- **Curriculum Optimization**:
  - **Tasks**: An RL agent optimizes feature/model exploration for new research datasets.
- **Demo Flow**: User feedback ("wrong detection") → AI adjusts its analysis strategy for future cases.
- **✅ AI Domains Covered**: Reinforcement Learning, Feedback Loops.

### Phase 5 – Full Deployment (MLOps) — ✅ implemented (not yet deployed to a live AWS account)
*Goal: Build a production-ready, scalable system.*

- **Backend & APIs**: FastAPI endpoints served via AWS Lambda and API Gateway.
- **Model Hosting**: Train and deploy models with Amazon SageMaker, storing artifacts in S3.
- **Data & Memory**: DynamoDB for patient sessions and S3 for raw data storage.
- **Monitoring**: CloudWatch for logging and EvidentlyAI for drift detection.
- **Frontend**: A React dashboard for data upload, results visualization, and report downloads.
- **✅ AI Domains Covered**: MLOps, Cloud-Native Deployment, Observability.

## 📊 Results on real EEG (CHB-MIT)

**Seizure detection, all 24 cases, leave-one-patient-out** (312 files, ~400 h of EEG, 183 seizures; each case is scored
by a Random Forest trained on the other 23, with the alarm threshold set on a different case):

| | seizures detected | false alarms / h | median latency | window AUROC |
|---|---|---|---|---|
| Random Forest, calibrated threshold | **91/183 (50 %)** | **0.40** | 7 s | 0.881 |
| Random Forest, threshold 0.5 | 107/183 (58 %) | 1.40 | 3 s | |

It works well (≥80 % detected, ≤0.5 false alarms/h) for 10 of 24 cases and poorly for cases with many short or atypical
seizures (chb06, chb12, chb13, chb15, chb16). The earlier 5-case run (25/26 detected, 0.65/h) was optimistic.

**Patient-specific seizure prediction** (leave-one-seizure-out, warning 5–35 min ahead): 10/20 leading seizures
predicted over 4 patients. Clearly above chance for chb01 (5/5, 0.55 false alarms/h, p = 0.001), suggestive for chb03 and
chb08, no better than chance for chb05. Cross-patient prediction was at chance.

Per-case tables, caveats, comparison with published work and citations:
[`docs/results/CHBMIT_RESULTS.md`](docs/results/CHBMIT_RESULTS.md). Research prototype, not a medical device.

## 🚀 End Result

A single, comprehensive platform that is:
- **Demo-Ready**: Capable of running an end-to-end flow from EEG data to an automated diagnostic report.
- **Extensible**: Designed to easily integrate new data modalities (MRI, notes) and features (literature search).
- **Holistic**: Covers every major ML/AI domain in one meaningful, real-world application.

## 🛠️ Tech Stack

| Category          | Technologies                                           |
|-------------------|--------------------------------------------------------|
| **Core**          | Python, FastAPI, PyTorch, Scikit-learn, HuggingFace    |
| **Orchestration** | AWS Bedrock, LangChain/AgentCore                       |
| **NLP**           | HuggingFace Transformers                               |
| **Generative AI** | Bedrock LLMs (Claude, Llama), Stable Diffusion         |
| **RL**            | Stable Baselines3                                      |
| **MLOps & Cloud** | SageMaker, DynamoDB, S3, Lambda, API Gateway, CloudWatch |
| **Frontend**      | React, Tailwind CSS                                    |

## 🧪 Suggested Datasets

| Data Type       | Dataset Name                                | Link/Source                               |
|-----------------|---------------------------------------------|-------------------------------------------|
| **EEG**         | CHB-MIT Scalp EEG Database                  | PhysioNet |
| **MRI**         | Alzheimer's Disease Neuroimaging Initiative (ADNI) | ADNI LONI   |
| **Clinical Notes**| MIMIC-III Clinical Database                 | PhysioNet |

## 🏁 Getting Started

> ⚠️ Research prototype. Reports are produced by an ML model, are **not** a medical diagnosis and have not been clinically validated.

### Prerequisites

- Python 3.9+
- (Optional) An AWS account, for DynamoDB session memory
- (Later phases) Node.js and npm for the React frontend

### Installation

```bash
git clone https://github.com/Tapas225/AI-Powered-Neuroscience-Research-Diagnostics-Platform.git
cd AI-Powered-Neuroscience-Research-Diagnostics-Platform
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ,aws for DynamoDB support
pytest                            # 97 tests, ~70 s
```

### Dashboard

```bash
cd frontend && npm ci && npm run build:api && cd ..   # builds into neurodx/api/static
neurodx serve                                         # http://127.0.0.1:8000/app
# or everything in one container:
docker compose up --build                             # http://localhost:8000/app
```

The dashboard covers the full loop: upload a recording (+ notes) → events, narrative,
report / PDF / interactive links → **EEG viewer** (paging, gain, jump to event, probability
shading) → seizure-prediction alarms → clinician feedback → **patient timeline** and learned
setting → model monitoring. On S3 deployments uploads go straight to S3 with live job status
(upload % → queued → analysing → done). Sign in with a Cognito/OIDC token or an API key; the
UI follows your role (viewers can't submit analyses or feedback).

### 60-second demo (no dataset needed)

```bash
neurodx demo                      # trains a Random Forest on synthetic EEG, then runs
                                  # EEG + a sample clinical note + PubMed search
neurodx demo --no-notes --no-literature   # Phase 1 flow only
# -> prints EEG impression, note findings, top papers + path to artifacts/reports/<session>/report.html
```

## 🚀 Usage

### 1. Get the CHB-MIT data

```bash
# one patient (~1 GB) to start; drop chb01/ for the full ~43 GB set
wget -r -N -c -np -nH --cut-dirs=3 https://physionet.org/files/chbmit/1.0.0/chb01/ -P data/chbmit
```

### 2. Train a detector

```bash
# classical baselines
neurodx -v train --source chbmit --data-dir data/chbmit --model rf
neurodx -v train --source chbmit --data-dir data/chbmit --model svm
# deep learning (CNN / LSTM / RNN on raw windows)
neurodx -v train --source chbmit --data-dir data/chbmit --model cnn --epochs 20 \
    --chb-patients chb01 chb02 chb03 --test-patients chb03
```

Evaluation is **patient-wise**: held-out patients never appear in training, so the
reported AUROC / sensitivity / specificity reflect generalisation to new people.
After evaluation the model is refit on all patients and saved to `artifacts/models/<name>/`.

### 3. Analyse a recording

```bash
neurodx analyze data/chbmit/chb01/chb01_03.edf --patient chb01 --model rf
```

### 3b. Benchmark models properly

```bash
neurodx benchmark --models rf svm cnn eegnet --source chbmit --data-dir data/chbmit \
    --chb-patients chb01 chb02 chb03 chb05 chb08          # artifacts/benchmark/benchmark.{json,md}
neurodx benchmark --models rf svm eegnet --hard           # synthetic, amplitude varies by patient
```

Leave-one-patient-out: each patient is held out in turn; the decision threshold is calibrated on
a *different* (inner validation) patient, and the held-out patient's full recordings are scored at
natural seizure prevalence with **event-level** metrics: sensitivity, false alarms per hour,
detection latency (plus window AUROC). `eegnet` is a compact EEGNet (≈1.4 k parameters) that
tends to generalise across patients better than larger CNNs. `neurodx train` now also stores a
calibrated threshold with the model, used as the default analysis setting.

Real CHB-MIT results are in [`docs/results/CHBMIT_RESULTS.md`](docs/results/CHBMIT_RESULTS.md) (summary above).
Recordings are read lazily from disk, so benchmarks over many hour-long EDF files stay within a few GB of RAM.

### 3c. Seizure prediction (experimental)

```bash
neurodx train-predictor --model rf --source chbmit --data-dir data/chbmit --chb-patients chb01 \
    --sph 300 --sop 1800 --gap 3600            # 5 min horizon, 30 min occurrence period
```

A second model is trained on **pre-ictal vs inter-ictal** windows (standard SPH/SOP definitions;
the seizure must start between SPH and SPH+SOP after an alarm; alarms are refractory for one SOP).
The causal risk curve and alarms appear in every report once a predictor exists. Evaluation reports
sensitivity, false alarms per inter-ictal hour, warning time, time-in-warning and the
**chance-level sensitivity** for the same alarm rate. A predictor that doesn't clearly beat chance is
flagged. On synthetic data with an injected pre-ictal signature the predictor learns it (window AUROC
≈0.6–0.7, 3/3 held-out seizures predicted); without one it stays at chance (AUROC ≈0.5, no alarms),
which is the sanity check. Seizure prediction on real EEG is hard and usually patient-specific.

### 4. Add clinical notes and literature (Phase 2)

```bash
neurodx analyze chb01_03.edf --patient chb01 --notes notes.txt   # EEG + notes + PubMed
neurodx literature '"temporal lobe epilepsy" AND EEG' -n 5        # test literature access
```

**NLP Agent** extracts symptoms, history, current medications and EEG/imaging terms from
free text, with negation ("denies fever"), uncertainty ("possible focal slowing"),
family-history and discontinued-medication handling, plus age/sex, seizure frequency and
durations, and an extractive summary. The default backend is an offline neurology lexicon;
set `NEURODX_NLP_BACKEND=transformer` (`pip install -e ".[nlp]"`) to add a HuggingFace
biomedical NER model on top.

**Knowledge Agent** turns the EEG result (incl. rough lobe/side from the most involved
channels) and the note findings into focused PubMed/arXiv queries, de-duplicates the hits,
re-ranks them by embedding similarity to the patient's context, and returns cited evidence
with the most relevant abstract sentence and links from each finding to the papers that
mention it. Responses are cached on disk (`artifacts/literature_cache`, 7 days).

| Variable | Default | |
|---|---|---|
| `NEURODX_LIT_SOURCES` | `pubmed` | comma list of `pubmed`, `arxiv`, `local`; empty disables |
| `NEURODX_LIT_CORPUS` | | JSONL of your own papers (`id,title,abstract,year,journal,authors,url`) for `local` |
| `NEURODX_EMBEDDER` | `tfidf` | `tfidf` (offline) · `sentence-transformer` (`.[embeddings]`) · `bedrock` (Titan v2, `.[aws]`) |
| `NEURODX_EMBEDDER_MODEL` | | override model id |
| `NCBI_EMAIL` / `NCBI_API_KEY` | | recommended by NCBI; a key raises the limit from 3 to 10 req/s |
| `NEURODX_NLP_BACKEND` | `lexicon` | `lexicon` or `transformer` |

If the literature sources can't be reached, the pipeline still completes and the report says
the search was unavailable. Literature results are retrieval for review, not conclusions.

> **MIMIC-III notes:** require PhysioNet credentialing, and the data-use agreement restricts
> sharing with third parties, including online AI services. Run the NLP agent locally
> (default lexicon backend) or through Bedrock inside your own AWS account.

### 5. Generative reports (Phase 3)

```bash
# offline, deterministic writer (default)
neurodx analyze chb01_03.edf --patient chb01 --notes notes.txt
# Anthropic API  (pip install -e ".[llm]"; export ANTHROPIC_API_KEY=... in your shell)
neurodx analyze chb01_03.edf --patient chb01 --notes notes.txt --llm anthropic
# AWS Bedrock    (AWS credentials/profile in your shell; a model enabled in your account)
export NEURODX_BEDROCK_MODEL_ID=<model or inference-profile id>
neurodx analyze chb01_03.edf --patient chb01 --notes notes.txt --llm bedrock
```

Each session folder (`artifacts/reports/<session>/`) now contains:

| File | |
|---|---|
| `report.html` | full report: narrative, notes, events, figures, literature, research abstract |
| `report.pdf` | ReportLab PDF of the same |
| `interactive.html` | zoomable Plotly timeline (probability + per-channel activity) |
| `overlay.png` · `topomap.png` | EEG with red probability overlay · scalp maps per detected event |
| `report.json` | everything machine-readable |

**Report Generator Agent.** The LLM never sees raw EEG or free text beyond the agents'
structured output: it gets a JSON fact sheet (EEG events, confidence, model validation,
approximate localisation, note findings incl. negations, numbered literature) and must
return fixed JSON sections plus a structured abstract. Its answer is then checked
automatically. Citations to evidence that doesn't exist are removed, decimal numbers not in
the fact sheet are flagged, and definitive-diagnosis wording is flagged. All warnings are shown in
the report. If no LLM is configured, or the call or parse fails, a template writer produces the
same sections, so a report is always generated.

| Variable | Default | |
|---|---|---|
| `NEURODX_LLM` | `template` | `template` · `anthropic` · `bedrock` |
| `NEURODX_LLM_MODEL` | `claude-sonnet-5-5` | Anthropic model id |
| `NEURODX_BEDROCK_MODEL_ID` | | required for `bedrock` |
| `NEURODX_PDF` | `1` | set `0` to skip PDF export |

Never commit API keys; keep them in your shell or a git-ignored `.env`.

### 6. Learning from clinician feedback (Phase 4)

```bash
neurodx demo-feedback             # simulated clinician + a patient with subtle seizures
neurodx feedback <session_id> --confirm 1 --false-alarm 2 --missed 300:340 --reviewed-all
neurodx feedback <session_id> --verdict agree
neurodx policy chb01              # learned setting + top alternatives for a patient
neurodx select-model --source chbmit --data-dir data/chbmit --chb-patients chb01 chb02 chb03
```

Example `demo-feedback` run (patient whose seizures are far weaker than the training data):

```
session  setting (model/thr/smooth)    found  false  score  note
      1  rf/0.50/3                    2/2         0  1.00   default settings (no feedback yet)
      2  rf/0.50/3                    2/2         0  1.00   personalised from 1 feedback session(s)
      3  rf/0.50/3                    1/2         0  0.33   personalised from 2 feedback session(s)
      4  rf/0.30/1                    2/2         0  1.00   personalised from 3 feedback session(s)
      5  rf/0.30/1                    2/2         0  1.00   personalised from 4 feedback session(s)
```

**Adaptive policy (the "RL agent").** Each analysis is one decision — pick an *arm*
(model × threshold × smoothing) for this patient — followed by one reward from the
clinician, i.e. a contextual bandit (a multi-step RL library such as Stable-Baselines3
isn't needed for a one-step decision). Clinician feedback (confirmed / false alarm / missed
seizure) is turned into an event-level reward `TP / (TP + 1·FP + 2·FN)`, so a missed
seizure costs twice a false alarm (`NEURODX_REWARD_FP` / `NEURODX_REWARD_FN`). Every
session stores all candidate models' window probabilities, so one piece of feedback scores
**all** arms counterfactually, not just the one used. Each arm keeps Beta posteriors per
patient and globally; patients borrow strength from the global estimate until they have their
own feedback. Selection is greedy and deterministic by default (ties → configured defaults);
`NEURODX_POLICY_MODE=thompson` enables posterior sampling. The report states which
setting was used and why, and every piece of feedback is appended to an audit log
(`artifacts/feedback.jsonl`).

**Curriculum optimiser.** `select-model` runs successive halving (the core of Hyperband):
all candidate configs train on 25 % of the data, the best half continue at 50 %, the best
of those at 100 %, scored on held-out patients. With the 7 default candidates this costs
~0.8× of training each once on all data. Results go to `artifacts/model_selection.json`.

| Variable | Default | |
|---|---|---|
| `NEURODX_ADAPTIVE` | `1` | `0` = always use the fixed defaults |
| `NEURODX_POLICY_MODE` | `greedy` | or `thompson` |
| `NEURODX_POLICY_MODELS` | all trained | candidate models for the policy |
| `NEURODX_REWARD_FP` / `_FN` | `1.0` / `2.0` | false-alarm / missed-seizure cost |

> Safety note: the policy only tunes detection settings within a fixed, pre-defined grid; it
> never changes model weights or recommends treatment. Feedback-driven adaptation of a
> clinical tool needs governance (who may give feedback, review of drift) before real use.

### 7. Deploy (Phase 5)

**Single container (ECS Fargate, a VM, on-prem):** `Dockerfile` builds the dashboard and a
CPU-only PyTorch runtime, runs as a non-root user, has a health check, and keeps all state in
`/data` (mount a volume or EFS). `docker compose up --build` runs it locally.

**Serverless on AWS (SAM):** `deploy/template.yaml` (validated with `cfn-lint`) creates:

```
client ──► API Gateway (HTTP API, throttled) ──► ApiFunction (Lambda, FastAPI via Mangum)
   │                                                 │  POST /uploads → presigned S3 PUT
   └── PUT large EDF directly to S3 ◄────────────────┘  POST /jobs    → async invoke ─┐
                                                                                        ▼
DynamoDB PatientSessions ◄── WorkerFunction (Lambda, 15 min) ── S3 (raw/, reports/, state/, monitoring/)
CloudWatch: JSON logs · EMF metrics · alarms (job errors, failed sessions, drift) ◄── DriftFunction (daily)
```

```bash
cp -r artifacts/models/rf deploy/models/      # or set ModelS3Uri
sam build --template deploy/template.yaml
sam deploy --guided                            # asks for ApiKey, Stage, AlarmEmail, …
```

API Gateway limits bodies to 10 MB and requests to ~30 s, so large recordings use the async
flow: `POST /uploads` → `PUT` the file to the returned URL → `POST /jobs {s3_uri, patient_id}`
→ poll `GET /sessions/{id}` until `completed`. Reports are served from S3 via presigned links.

**Training on SageMaker:** `neurodx/sagemaker_entry.py` is a script-mode entry point
(reads `SM_CHANNEL_TRAINING`, writes `SM_MODEL_DIR`, prints `test_auroc=…` metrics), and
`deploy/sagemaker_train.py --role … --data s3://…/chbmit/ --model cnn --spot` launches it.

**Monitoring:** every session emits CloudWatch EMF metrics (latency per agent, detections,
failures) and saves a sample of window features. `neurodx drift` / `GET /monitoring/drift`
compare recent inputs and predictions with the training reference saved next to each model
(PSI + KS, amplitude features in µV, with a minimum-effect gate) and report the clinician-feedback
score. Each trained model records a version id, timestamp and neurodx version.

**CI:** `.github/workflows/ci.yml` runs the tests on Python 3.10/3.12, builds the dashboard,
lints the SAM template, builds the Docker image and health-checks the container.

| Variable | Default | |
|---|---|---|
| `NEURODX_JWT_ISSUER` / `_AUDIENCE` | | accept Cognito / OIDC bearer tokens; roles from `cognito:groups` (viewer, clinician, admin) |
| `NEURODX_API_KEY_SECRET` | | API key read from AWS Secrets Manager (cached 5 min, rotation-friendly) |
| `NEURODX_API_KEY` | | API key from the environment (dev); grants `NEURODX_API_KEY_ROLE` (default clinician) |
| `NEURODX_RATE_LIMIT` | | per-user POST limit, e.g. `30/minute` |
| `NEURODX_AUDIT_PATH` | `artifacts/audit.jsonl` | audit trail file (always also logged as JSON to `neurodx.audit`) |
| `NEURODX_POLICY_BACKEND` / `_POLICY_TABLE` | `file` | `dynamodb` = atomic per-arm counters, safe across hosts |
| `NEURODX_PREDICTION` / `_PREDICTION_MODEL` | `1` / `rf` | use `<model_dir>/prediction/<name>` if trained |
| `NEURODX_USE_CALIBRATED` | `1` | default threshold = the model's calibrated threshold |
| `NEURODX_CORS_ORIGINS` | | comma list of browser origins allowed to call the API |
| `NEURODX_S3_BUCKET` / `_S3_PREFIX` | | store raw data, reports, policy and monitoring in S3 |
| `NEURODX_WORKER_FUNCTION` | | async jobs go to this Lambda (else run in-process) |
| `NEURODX_LOG_JSON` | `0` (`1` in containers) | JSON logs |
| `NEURODX_METRICS` | `1` | emit EMF metric lines |
| `NEURODX_MONITORING` | `1` | save drift samples per session |

**Security.** The SAM stack creates a Cognito user pool (admin-created users only, strong
passwords, optional MFA) with `viewer` / `clinician` / `admin` groups, a generated API key in
Secrets Manager for service-to-service calls, a DynamoDB policy table with atomic updates, and
per-user rate limits. Every access to patient data (view session / report / EEG, analyse,
feedback, upload, job, denied request) is written to the audit trail with actor, role, IP and
request id. The reviewer on feedback is the authenticated user, not a form field. `GET /audit`
(admin) shows recent entries; the durable trail is the `neurodx.audit` log stream in CloudWatch.

> **Before real patient data:** this is a solid technical baseline, not a compliance programme.
> Sign a BAA with AWS for PHI, de-identify uploads, restrict CORS origins, add WAF in front of the
> API, set up log retention / export for the audit trail, and decide who may give feedback that
> changes the adaptive policy.

### 8. Run the API

```bash
neurodx serve                     # http://127.0.0.1:8000  (upload page)  ·  /docs (OpenAPI)
```

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/analyze` | multipart upload (`file`: .edf/.npz, `patient_id`, optional `notes`, `literature`, `narrative`) → runs the pipeline |
| `GET` | `/sessions/{id}` | session record (status, findings, timings) |
| `POST` | `/api/v1/analyze-eeg?patient_id=…` | `specs.md` endpoint: EEG file → session id, detection result, report path |
| `GET` | `/sessions/{id}/report` | self-contained HTML report |
| `GET` | `/sessions/{id}/report.pdf` | PDF report |
| `GET` | `/sessions/{id}/interactive` | interactive Plotly timeline |
| `GET` | `/sessions/{id}/figures/{timeline\|heatmap\|eeg}` | report figures |
| `GET` | `/patients/{patient_id}/sessions` | patient history from memory |
| `POST` | `/sessions/{id}/feedback` | clinician feedback (JSON: `verdict`, `events`, `missed`, `reviewed_all`, …) → updates the policy |
| `GET` | `/patients/{patient_id}/policy` | learned setting for this patient + top alternatives |
| `GET` | `/health` · `/ready` | liveness · readiness (model loads, memory reachable) |
| `POST` | `/uploads` → `/jobs` | presigned S3 upload + async analysis (serverless / large files) |
| `GET` | `/monitoring/drift` | data / prediction drift vs training + feedback score |
| `GET` | `/sessions/{id}/eeg?start=&duration=` | downsampled EEG window for the viewer |
| `GET` | `/me` · `/audit` | current identity and role · audit trail (admin) |

### Configuration (env vars)

| Variable | Default | |
|---|---|---|
| `NEURODX_MODEL` | `rf` | `rf`, `svm`, `cnn`, `lstm`, `rnn` |
| `NEURODX_MODEL_DIR` | `artifacts/models` | |
| `NEURODX_REPORT_DIR` | `artifacts/reports` | |
| `NEURODX_MEMORY` | `local` | `local` (JSON files) or `dynamodb` |
| `NEURODX_DYNAMODB_TABLE` | `PatientSessions` | PK `patient_id`, SK `session_id`, GSI `session_id-index` |

Preprocessing/analysis knobs (filter band, notch 50/60 Hz, window length, threshold, smoothing) live in `neurodx/config.py`.

## 🧩 Architecture

```
EEG (.edf / .npz)  +  clinical notes (optional)
   │
   ▼
Orchestrator ──────────────────────────────────────► Session memory (JSON / DynamoDB)
   │
   ├─ Adaptive policy   per-patient (model, threshold, smoothing) from clinician feedback
   ├─ Data Agent        montage alignment (18 CHB-MIT bipolar channels) → resample 256 Hz
   │                    → 0.5–40 Hz band-pass + notch → robust z-score → 4 s windows (2 s step)
   │                    → quality flags (flat / railed) · labels: ictal + pre-ictal / ictal / inter-ictal
   ├─ Analysis Agent    SVM · RandomForest (12 features × 18 ch) | CNN · LSTM · RNN (raw windows)
   │                    → P(seizure) per window → smoothing → event detection (merge / min duration)
   ├─ NLP Agent         notes → symptoms / history / meds / EEG terms (+ negation, uncertainty,
   │                    family history), age/sex, frequency, durations, summary
   ├─ Knowledge Agent   findings → PubMed / arXiv / local queries → de-dup → embedding re-rank
   │                    → cited evidence + finding→paper links
   ├─ Report Generator  fact sheet → LLM (Anthropic / Bedrock) or template → narrative + abstract
   │                    → validation (citations, numbers, diagnostic wording)
   └─ Diagnostics Agent impression, narrative, notes panel, events, EEG overlay, scalp maps,
                        timeline, heatmap, literature, abstract → report.html / .pdf / .json
                        + interactive.html
```

```
neurodx/
├── agents/        data · analysis · nlp · knowledge · diagnostics agents + orchestrator
├── nlp/           neurology lexicon, extraction with negation/uncertainty, summariser
├── knowledge/     PubMed / arXiv / local sources (cached), embedders (TF-IDF, ST, Bedrock)
├── data/          EEGRecording, EDF/NPZ loaders, CHB-MIT summary parser, synthetic EEG
├── models/        classical.py (SVM, RF) · deep.py (CNN, LSTM, RNN) · registry
├── memory/        LocalJSONMemory · DynamoDBMemory
├── adaptive/      feedback, reward, contextual-bandit policy, simulated clinician
├── curriculum.py  successive-halving model selection
├── llm/           Anthropic / Bedrock clients
├── viz.py         scalp topomaps, EEG probability overlay, Plotly timeline
├── pdf.py         ReportLab PDF export
├── api/           FastAPI app, security (auth/roles/rate limit/audit), Lambda handlers, dashboard
├── storage.py     local / S3 artifact store (presigned links, shared state)
├── monitoring.py  drift (PSI/KS) + feedback outcome tracking
├── evaluation.py  event-level metrics, threshold calibration, leave-one-patient-out benchmark
├── prediction.py  seizure prediction (SPH/SOP labels, causal risk, alarms, chance level)
├── observability.py JSON logs + CloudWatch EMF metrics
├── sagemaker_entry.py SageMaker script-mode training
├── features.py    line length, band powers, Hjorth, stats
├── training.py    dataset assembly, patient-wise split, metrics
└── cli.py         neurodx train | analyze | demo | literature | feedback | policy |
                   demo-feedback | select-model | benchmark | train-predictor | drift |
                   synth | serve
frontend/          React + Vite + Tailwind dashboard
deploy/            SAM template, Lambda Dockerfile, SageMaker launcher
Dockerfile · docker-compose.yml · .github/workflows/ci.yml
```

**About the synthetic data:** `neurodx demo` and the tests use a generator that mimics CHB-MIT
(18 channels, 256 Hz, 1/f background, alpha, drift, mains hum, evolving spike-and-wave seizures).
It makes the pipeline runnable anywhere, but its seizures are much easier than real ones —
near-perfect scores on it say nothing about clinical performance. Use CHB-MIT for real numbers.

### Next steps
- Patient-specific detectors (or fine-tuning the cross-patient model on a few minutes of each child's EEG) for the cases where cross-patient detection fails
- Score full multi-day recordings for every case (false-alarm rates here use a sample of seizure-free files)
- Patient-specific prediction on more patients with ≥5 leading seizures
- Longer / GPU training for the deep models (EEGNet is under-trained at 15 CPU epochs)
- Run the LLM writer live (Anthropic or Bedrock) and review its output against the template
- Deploy the SAM stack to a dev AWS account and run the async flow end to end
- Evaluate the NLP agent on an annotated note set (precision/recall per concept, negation accuracy)
- MLflow (or SageMaker Experiments) run tracking

## 🤝 Contributing

Contributions are welcome! Please feel free to open an issue or submit a pull request.

1.  Fork the Project
2.  Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the Branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the `LICENSE` file for details.
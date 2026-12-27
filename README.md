# DiaControl — Closed-Loop Seizure & Hypoglycemia Predictive Wristband

Research prototype implementing the Seeed Studio XIAO ESP32-S3 wearable, BLE 5.0 GATT protocol, native Kotlin Android companion/caregiver app, FastAPI backend with PostgreSQL transactional outbox and provider integrations (FCM, Twilio SMS + India DLT, WhatsApp Business, signed allowlisted home webhooks), and offline ML pipelines trained on **My Seizure Gauge (Zenodo 17380899)** and **HUPA-UCM Diabetes Dataset v1 (DOI: 10.17632/3hbcscwz44.1)**.

## Repository Structure
- `protocol/` — Single-source-of-truth BLE v1 packet layout, state machine, feature schemas, OpenAPI 3.1 spec, and `codegen.py`.
- `firmware/` — PlatformIO C++ firmware for `seeed_xiao_esp32s3` (50 Hz MPU6050 + MAX30102 acquisition, causal features, two model runners, 30s monotonic cancel window, NVS journal, encrypted BLE GATT peripheral, USB diagnostics) + host unit tests.
- `android/` — Native Kotlin Jetpack Compose + Room + WorkManager + CompanionDeviceManager + Keystore app with bounded 8s incident location capture and release signing config.
- `backend/` — FastAPI server, SQLAlchemy 2.0 + Alembic migrations, transactional outbox worker, FCM/Twilio SMS/WhatsApp/Home Webhook adapters, callback signature verification, and pytest integration suite.
- `ml/` — Dataset verification/acquisition manifests, participant-aware causal parsers, training & baseline comparisons, signed artifact exports, and model cards.
- `ops/` — Docker Compose, backend Dockerfile, `.env.example` template.
- `docs/` — Wiring & power assembly, deployment & provider provisioning, and clinical/regulatory release gate documentation.

> **Release Policy:** Autonomous patient-facing medical alerts are **disabled by default** (`DISABLED_UNVALIDATED_OFFLINE_ONLY` / `RELEASE_AUTONOMOUS_MEDICAL_ALERTS_ENABLED=false`) until clinical and hardware verification is completed by the release owner. See [docs/CLINICAL_RELEASE_AND_LIMITATIONS.md](docs/CLINICAL_RELEASE_AND_LIMITATIONS.md).

## Train the Bristol models

From the repository root, use Python 3.11 or later in a virtual environment. Download the processed [BrisT1D-Open archive](https://data.bris.ac.uk/data/dataset/33z5jc8fa6tob21ptrugzqog08) separately and pass its path directly to the trainer.

```sh
python -m pip install numpy pandas scikit-learn joblib pytest
python -m ml.train_bristol /path/to/33z5jc8fa6tob21ptrugzqog08.zip
python -m pytest ml/tests -q
```

The trainer writes local model files and an evaluation report under `ml/artifacts/bristol/`. On six held-out participants, the CGM-only model warned 102 of 201 observed overnight lows (50.7%). Wrist heart rate and time alone warned 10 of 201 (5.0%). These research results apply to the study cohort. [Full evaluation](ml/artifacts/bristol/evaluation.json)

## Train the CGM Trajectory Model v3 (Leakage-Free, Manchester T1D-UOM + BrisT1D-Open)

To run the strictly causal, receipt-aware v3 CGM 30-minute hypoglycemia pipeline (`cgm_v3_cgm_hgb`, replacing the historical leaked `ml/train_cgm.py` baseline):

```sh
python -m ml.episode_coverage --cgm-v3-only --delay-sec 60
python -m ml.train_cgm_v3
python -m ml.export_artifacts --v3-cgm
python -m ml.tests.test_v3_pipeline
```

This writes clean v3 artifacts under `ml/artifacts/cgm_v3/` ([report](ml/artifacts/cgm_v3/cgm_v3_report.md), [evaluation](ml/artifacts/cgm_v3/evaluation_v3.json), [signed manifest](ml/artifacts/cgm_v3/cgm_v3_manifest.json), and `episode_ledger_v3.csv`). With future-bin leakage removed and firmware-matched score-only replay across all `37` participants (`4,982` observed episodes, `121,736.95` monitored hours), `cgm_hgb` achieved `ROC-AUC = 0.9507` and `PR-AUC = 0.3617` on `grid_15m`. At the `<= 2.0` FP/24h reference budget, `grid_15m` reached `97.88%` issued accuracy (`97.71%` coverage-adjusted), `57.61%` all-episode recall (`2,870 / 4,982`), and `2.06` false local incidents/24h; `on_receipt` scoring (reusing the `grid_15m` policy) reached `85.61%` recall (`4,265 / 4,982`) at `5.29` false incidents/24h. The strict v3 target (`>90%` accuracy, `100%` all-episode recall, `<=0.25` FP/24h or `<=0.10` FP/9h overnight) is **`TARGET UNMET`**. Requires live CGM input (`DISABLED_UNVALIDATED_OFFLINE_ONLY`).

> **Historical baseline:** The older `ml/train_cgm.py` / [ml/artifacts/cgm/evaluation.json](ml/artifacts/cgm/evaluation.json) outputs are preserved solely for reproducibility; they contained left-labeled 15-minute bin leakage on `465,160 / 474,878` rows (`ewma_diff`, `bg_z24h`, `low_frac_24h`, `low_frac_6h`).

The legacy pipelines use [My Seizure Gauge](https://zenodo.org/records/17380899) and [HUPA-UCM](https://data.mendeley.com/datasets/3hbcscwz44/1). Dataset manifests are in [data/manifests](data/manifests). Raw recordings, training caches and local secrets belong outside Git. The ML tests compile the firmware parity runner when g++ is available. Two integration tests also require the optional legacy data.

See the [hardware guide](docs/HARDWARE_WIRING_AND_POWER.md) and [deployment guide](docs/DEPLOYMENT_AND_PROVIDERS.md) for the band and backend. Use [the environment template](ops/.env.example) for local backend configuration.


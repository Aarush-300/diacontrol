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

## Train the CGM Trajectory Model (Manchester T1D-UOM + BrisT1D-Open)

To train the causal 30-minute CGM hypoglycemia forecasting ensemble (`cgm_hypoglycemia_trajectory_v1`) across the local `ManchesterCSCoordinatedDiabetesStudy-V1.0.4` (`17` participants) and `33z5jc8fa6tob21ptrugzqog08.zip` (`20` participants) cohorts:

```sh
python -m ml.train_cgm
```

This runs 5-fold participant-grouped cross-validation over `474,878` all-day 15-minute windows (`37` participants) and exports the model bundle (`ml/artifacts/cgm/cgm_hypoglycemia_v1.joblib`), [evaluation report](ml/artifacts/cgm/evaluation.json), and [model card](ml/artifacts/cgm/cgm_hypoglycemia_v1.md). At the `balanced` operating point, 5-fold OOF evaluation achieved `98.29%` all-day accuracy (`98.66%` overnight), `0.9752` ROC-AUC, `0.6060` PR-AUC, and warned `4,141 / 4,810` (`86.1%`) eligible episodes before onset at `0.83` false alarms per 24h (`0.23` per 9h overnight). Requires live CGM input (`DISABLED_UNVALIDATED_OFFLINE_ONLY`).

The legacy pipelines use [My Seizure Gauge](https://zenodo.org/records/17380899) and [HUPA-UCM](https://data.mendeley.com/datasets/3hbcscwz44/1). Dataset manifests are in [data/manifests](data/manifests). Raw recordings, training caches and local secrets belong outside Git. The ML tests compile the firmware parity runner when g++ is available. Two integration tests also require the optional legacy data.

See the [hardware guide](docs/HARDWARE_WIRING_AND_POWER.md) and [deployment guide](docs/DEPLOYMENT_AND_PROVIDERS.md) for the band and backend. Use [the environment template](ops/.env.example) for local backend configuration.


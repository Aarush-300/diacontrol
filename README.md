# DiaControl — Closed-Loop Seizure & Hypoglycemia Predictive Wristband

Research prototype implementing the Seeed Studio XIAO ESP32-S3 wearable, BLE 5.0 GATT protocol, native Kotlin Android companion/caregiver app, FastAPI backend with PostgreSQL transactional outbox and provider integrations (FCM, Twilio SMS + India DLT, WhatsApp Business, signed allowlisted home webhooks), and offline ML pipelines trained on **My Seizure Gauge (Zenodo 17380899)** and **HUPA-UCM Diabetes Dataset v1 (DOI: 10.17632/3hbcscwz44.1)**.


## Repository Structure
- `protocol/` — Single-source-of-truth BLE v1 packet layout, state machine, feature schemas, OpenAPI 3.1 spec, and `codegen.py`.
- `firmware/` — PlatformIO C++ firmware for **`seeed_xiao_esp32s3`** (`D0`/`GPIO1`) and **`esp32dev`** (`GPIO4`): duty-cycled 50 Hz MPU6050 + MAX30102 acquisition (`500 ms` warm-up discard → `5 s` burst → `20 s` sleep), `80 MHz` CPU scaling, `400 kHz` I²C enforced post-init/post-wake, direct-I²C **DRV2605** haptic driver (`0x5A`, ERM/LRA selectable) with unbypassable `30,500 ms` monotonic watchdog, `WIFI_OFF` boot policy with on-demand nocturnal emergency fallback, relaxed `100–200 ms` BLE intervals, coexistence-safe two-path sleep manager, NVS journal, USB diagnostics, and host unit tests.
- `android/` — Native Kotlin Jetpack Compose + Room + WorkManager + CompanionDeviceManager + Keystore app with bounded 8s incident location capture and release signing config.
- `backend/` — FastAPI server, SQLAlchemy 2.0 + Alembic migrations, transactional outbox worker, FCM/Twilio SMS/WhatsApp/Home Webhook adapters, callback signature verification, and pytest integration suite.
- `ml/` — Dataset verification/acquisition manifests, participant-aware causal parsers, training & baseline comparisons, signed artifact exports, and model cards.
- `ops/` — Docker Compose, backend Dockerfile, `.env.example` template.
- `docs/` — Wiring & low-power assembly, deployment & provider provisioning, and clinical/regulatory release gate documentation.

> **Release Policy:** Autonomous patient-facing medical alerts are **disabled by default** (`DISABLED_UNVALIDATED_OFFLINE_ONLY` / `RELEASE_AUTONOMOUS_MEDICAL_ALERTS_ENABLED=false`) until clinical and hardware verification is completed by the release owner. See [docs/CLINICAL_RELEASE_AND_LIMITATIONS.md](docs/CLINICAL_RELEASE_AND_LIMITATIONS.md).

## Build the Low-Power Wearable Firmware

Targets both **Seeed Studio XIAO ESP32-S3** (`seeed_xiao_esp32s3`, default) and classic **ESP32 DevKit** (`esp32dev`) via PlatformIO (`espressif32@6.5.0`, Arduino framework). Constants live in [firmware/include/power_config.h](firmware/include/power_config.h) and pin maps in [firmware/include/board_config.h](firmware/include/board_config.h).

```powershell
# Default ERM haptic build (DRV2605 @ 0x5A, ROM library 1)
pio run -d firmware -e seeed_xiao_esp32s3
pio run -d firmware -e esp32dev

# Optional build flags via PLATFORMIO_BUILD_FLAGS:
#   -DDRV2605_USE_LRA=1                 LRA actuator & ROM library 6
#   -DUSE_LEGACY_MOSFET_HAPTIC          Re-enable legacy MOSFET drive on D1 / GPIO2
#   -DDIACONTROL_DISABLE_LIGHT_SLEEP    Keep USB-CDC serial alive during bench debug
```

| Parameter | Configured Value |
| :--- | :--- |
| Duty Cycle | `500 ms` warm-up discard → `5,000 ms` @ `50 Hz` burst (250 clean samples) → `20,000 ms` sleep (configurable `15–30 s`) |
| CPU / I²C Clocks | `80 MHz` active CPU · `400 kHz` I²C (`ensure_fast_i2c()` called after MPU6050, MAX30102 & DRV2605 `.begin()` and post-wake) |
| Sensors | MAX30102 LED PA `0x1F` (~6.2–6.4 mA), shutdown + FIFO clear on sleep/wake; MPU6050 SLEEP bit (`0x40`) + `40 ms` wake settle |
| Haptics & Watchdog | Direct-`Wire` DRV2605 (`0x5A`), standby (`MODE=0x40`) when idle/sleeping, unbypassable `30,500 ms` monotonic (`esp_timer_get_time()`) hard watchdog |
| Cancel Button Wake | `D0`/`GPIO1` (XIAO ESP32-S3) or `GPIO4` (ESP32 DevKit), `INPUT_PULLUP` active LOW, `IRAM_ATTR` falling-edge ISR + `GPIO_INTR_LOW_LEVEL` Light Sleep wake |
| BLE & Wi-Fi | Advertising `100–200 ms` (`160–320`), conn `100–200 ms` (`80–160`, `5 s` timeout); capabilities notify on change/burst; `WiFi.mode(WIFI_OFF)` at boot, `EmergencyWifiFallback` only on unacknowledged nocturnal emergency |

**Implementation notes & caveats:**
- **Zero external sensor deps:** DRV2605, MPU6050, and MAX30102 all use direct `Wire.h` register drivers (avoiding external registry downloads and `Adafruit_BusIO` resets back to `100 kHz`).
- **Auto-PM & BLE coexistence:** Disconnected mode pauses advertising and enters `esp_light_sleep_start()`. BLE-connected mode blocks on `ulTaskNotifyTake()` so links never drop; automatic CPU Light Sleep during active BLE requires `CONFIG_PM_ENABLE=y` and `CONFIG_FREERTOS_USE_TICKLESS_IDLE=y` (template in [firmware/sdkconfig.defaults](firmware/sdkconfig.defaults); precompiled Arduino-ESP32 `espressif32@6.5.0` ships with `CONFIG_PM_ENABLE` disabled, and emits a `#pragma message` at compile time).
- **Duty-cycled feature honesty:** Slept intervals are logged into `CausalFeaturePipeline` via `push_gap_seconds()` as explicit `MISSING_SAMPLES` rather than compressing elapsed wall time. Continuous wrist models keep their `0.70`/`0.65` coverage gates (`UNAVAILABLE` when duty-cycled below threshold) and PPG DC-blocker/peak state resets on every wake.
- **Verified builds & tests (offline):** `seeed_xiao_esp32s3` ERM & LRA (`RAM 23.9%`, `Flash 39.2%`), `esp32dev` (`RAM 21.4%`, `Flash 79.0%`), zero warnings in project source files; Android `BandBleService.kt` confirmed free of `CONNECTION_PRIORITY_HIGH`. Host C++ unit tests (`test_fsm_and_features`, `test_ble_provisioning`) and `python -m pytest -q backend/tests ml/tests` (`23 passed, 2 skipped`) pass. Physical hardware bench tests (current trace, PPG waveform, <50 ms wake, BLE soak, watchdog/Wi-Fi fallback) remain pending in [docs/HARDWARE_WIRING_AND_POWER.md](docs/HARDWARE_WIRING_AND_POWER.md).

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

## Train the CGM Precision Model v4 (Ongoing-Low Gating & Trajectory Recovery)

To run the strictly nested, receipt-aware v4 CGM 30-minute hypoglycemia precision pipeline (`cgm_v4_v4f_uniform_uncal+isotonic`, preserving `ml/artifacts/cgm_v3/` untouched):

```sh
python -m ml.train_cgm_v4
python -m ml.export_artifacts --v4-cgm
python -m ml.tests.test_v4_evaluation
```

V4 extends the `55` causal v3 features with `24` trajectory-recovery features (`79` total), separates ongoing lows (`bg < 3.9 mmol/L`) from stale CGM gaps, and adds hysteresis (`reset_th`), minimum wait (`min_wait_sec`), and optional confirm-on-new-reading / override policy logic in [ml/cgm_v4/](ml/cgm_v4/) (mirrored in [CgmReplayAdapter.kt](android/app/src/main/java/com/diacontrol/wearable/cgm/CgmReplayAdapter.kt); Gradle build not run in this environment).

Outputs written under `ml/artifacts/cgm_v4/`: [report](ml/artifacts/cgm_v4/cgm_v4_report.md), [evaluation](ml/artifacts/cgm_v4/evaluation_v4.json), and [signed manifest](ml/artifacts/cgm_v4/cgm_v4_manifest.json). Participant-level ledgers (`*ledger*.csv`), golden traces (`*trace*.json`), and serialized models (`*.joblib`) stay outside Git via `.gitignore`.

Across all `37` participants (`121,736.95` monitored hours, `4,982` all-day / `1,584` overnight episodes; V3 baseline reproduced exactly: `true`):

| Metric | V3 `grid_15m` | V3 `on_receipt` | V4 strict nested `on_receipt` |
|---|---:|---:|---:|
| Raw `native` TP / FP / FN / TN | 3,043 / 3,808 / 6,236 / 460,986 | 8,434 / 11,009 / 13,752 / 1,128,372 | 9,376 / 13,926 / 12,810 / 1,125,455 |
| Raw `native` Prec / Rec / F1 / Acc | 44.42% / 32.79% / 37.73% / 97.88% | 43.38% / 38.02% / 40.52% / 97.87% | 40.24% / 42.26% / 41.22% / 97.70% |
| Raw `native` ROC-AUC / PR-AUC / ECE | 0.95067 / 0.36174 / 0.001219 | 0.95336 / 0.37463 / 0.001740 | 0.95428 / 0.37241 / 0.000708 |
| Episodes warned / total (Recall) | 2,870 / 4,982 (57.61%) | 4,265 / 4,982 (85.61%) | 3,978 / 4,982 (79.85%) |
| False / 24h · False+Dup / 24h | 2.0568 · 2.1371 | 5.2881 · 6.2379 | 1.3897 · 1.4486 |
| First-hit precision (dup-incl) | 20.93% | 11.88% | 35.12% |
| Overnight False+Dup / 9h (all-day / overnight policy) | — | 2.2938 (84.53%) | 0.4587 (77.90%) / 0.7235 (80.24%) |
| Local lead (p10 / median) | 120 s / 540 s | 240 s / 840 s | 240 s / 840 s |

- **Exported reference policy:** `hyst@0.255/r0.2/w900` (`ongoing_low_mode="inhibit_reset_state"`), reaching `4,081 / 4,982` (`81.92%`) recall at `1.4948` false+dup/24h (`FHP = 34.99%`) under `delay_1m`.
- **Milestones (unrounded):** First Milestone **`UNMET`** · Final Milestone **`UNMET`**.
- **Release status:** **`DISABLED_UNVALIDATED_OFFLINE_ONLY`** (`enabled_for_patient_alerts: false`). See [docs/CGM_PRECISION_PLAN_V4.md](docs/CGM_PRECISION_PLAN_V4.md) for full plan criteria and remaining gaps.

The legacy pipelines use [My Seizure Gauge](https://zenodo.org/records/17380899) and [HUPA-UCM](https://data.mendeley.com/datasets/3hbcscwz44/1). Dataset manifests are in [data/manifests](data/manifests). Raw recordings, training caches and local secrets belong outside Git. The ML tests compile the firmware parity runner when g++ is available. Two integration tests also require the optional legacy data.

See the [hardware guide](docs/HARDWARE_WIRING_AND_POWER.md) and [deployment guide](docs/DEPLOYMENT_AND_PROVIDERS.md) for the band and backend. Use [the environment template](ops/.env.example) for local backend configuration.


# Deployment, Signed Release & Provider Provisioning

## 1. Windows Local Development & Verification

### Protocol Synchronization
Whenever `protocol/*.json` changes, regenerate synchronized C++, Kotlin, and Python files:
```powershell
python protocol/codegen.py
```

### Offline ML Pipeline
1. Verify/manifest official datasets (zero-copy junctions or local archives in `data/raw/`):
   ```powershell
   python -m ml.acquire --quick-hash
   ```
   (Omit `--quick-hash` to compute full SHA-256/MD5 checksums across all 39.1 GB archives.)
2. Train v2 models (manifest-validated caches in `ml/cache/v2/`, nested tie-safe CV, and chronological episode replay) and export firmware header + v2 model cards (`ml/artifacts/v2/`):
   ```powershell
   python -m ml.train_hypoglycemia
   python -m ml.train_seizure
   python -m ml.export_artifacts
   ```
   (Original v1 baseline artifacts remain preserved in `ml/artifacts/` for before/after comparison.)

### Firmware (`firmware/`)
- Toolchain: PlatformIO (`espressif32@6.5.0`, board `seeed_xiao_esp32s3`, Arduino core).
- Compile ESP32-S3 firmware:
  ```powershell
  & "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run -d firmware
  ```
- Flash over USB-C (when hardware is attached):
  ```powershell
  & "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run -d firmware -t upload
  ```
- Host unit tests (30s FSM, button edge rules, reboot recovery, causal features, BLE provisioning state machine, Python/C++ feature parity):
  ```powershell
  $env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
  g++ -std=c++17 -static -Ifirmware/include firmware/src/incident_fsm.cpp firmware/src/feature_pipeline.cpp firmware/test/test_fsm_and_features.cpp -o firmware/test/test_fsm.exe
  g++ -std=c++17 -static -Ifirmware/include firmware/src/provisioning_logic.cpp firmware/test/test_ble_provisioning.cpp -o firmware/test/test_ble_provisioning.exe
  g++ -std=c++17 -static -Ifirmware/include firmware/src/feature_pipeline.cpp firmware/test/parity_runner.cpp -o firmware/test/parity_runner.exe
  .\firmware\test\test_fsm.exe
  .\firmware\test\test_ble_provisioning.exe
  ```

### Backend & Outbox Worker (`backend/`)
- Run test suite:
  ```powershell
  python -m pytest -v backend/tests/test_api_and_outbox.py
  ```
- Production deployment (`ops/docker-compose.yml`):
  1. Copy `ops/.env.example` to `ops/.env` and inject real secrets from your secret manager.
  2. Run `docker compose -f ops/docker-compose.yml up -d --build`.
  3. Migrations (`alembic -c backend/alembic.ini upgrade head`, including `001_initial` -> `002_outbox_leases` backfilling `delivery_id = id` on legacy outbox jobs), FastAPI (`uvicorn backend.app.main:app`), and the separate crash-recoverable transactional outbox worker (`python -m backend.app.worker`) start automatically.
  4. **Provider Idempotency & Duplicate Tradeoffs:**
     - **Home Webhooks:** Receiver deduplicates on stable `event_id = delivery_id`.
     - **Twilio SMS / WhatsApp:** Stable `Idempotency-Key = delivery_id` is reused across retries, and ambiguous timeouts are reconciled via `GET Messages/{sid}.json` and signed `StatusCallback`.
     - **FCM HTTP v1:** Does not support payload-level idempotency keys across retries; ambiguous timeouts are persisted as `DELIVERY_UNKNOWN` without blind automatic retry.

### Native Android Companion (`android/`)
- Requires Android SDK (`compileSdk 35`, `minSdk 29`), JDK 17+, and `google-services.json` (for FCM caregiver push).
- Configure backend URL and operator release keystore via environment variables or `gradle.properties`:
  - `DIACONTROL_API_BASE_URL`
  - `ANDROID_KEYSTORE_PATH`, `ANDROID_KEYSTORE_PASSWORD`, `RELEASE_KEY_ALIAS`, `RELEASE_KEY_PASSWORD`
- Build signed release AAB/APK (never uses debug signing for release):
  ```powershell
  cd android
  .\gradlew assembleRelease bundleRelease
  ```

## 2. Provider Setup Checklist (Required Before Live Family Delivery)
1. **Firebase Cloud Messaging (FCM):** Create Firebase project, generate service account JSON, set `FCM_PROJECT_ID` and `FCM_SERVICE_ACCOUNT_JSON`, and place `google-services.json` in `android/app/`.
2. **SMS (Twilio + India DLT):** Provision `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_SMS_FROM`. For Indian carrier delivery, register Principal Entity ID (`TWILIO_DLT_ENTITY_ID`) and exact SMS template ID (`TWILIO_DLT_TEMPLATE_ID`) on a DLT portal (e.g., Jio/Airtel/Vodafone Idea) prior to live traffic.
3. **WhatsApp Business:** Obtain Meta/Twilio Business approval for medical/alert utility templates (`WHATSAPP_TEMPLATE_SID`) and collect explicit opt-in (`whatsapp_opted_in=true`) per caregiver.
4. **Home Automation Webhooks:** Populate `HOME_WEBHOOK_ALLOWED_HOSTS` (HTTPS only, redirects blocked) and `WEBHOOK_SIGNING_SECRET`. Door unlock webhooks only ever receive `REQUEST_ACCESS_ONLY` automatically; actual unlocking requires fresh authenticated caregiver approval via `POST /v1/home-access/{request_id}/approve`.

## 3. Android OS Limits & Failure Modes
- **Force-stop:** Android stops all background BLE callbacks, `CompanionDeviceService`, and `WorkManager` jobs after user force-stop until the user reopens the app or reboots.
- **OEM background killing / Doze:** Aggressive OEMs (Xiaomi/MIUI, OnePlus, Oppo, Vivo, Samsung) may suspend BLE relays unless the user disables battery optimization (`REQUEST_IGNORE_BATTERY_OPTIMIZATIONS` advisory shown on Patient Home).
- **Bluetooth toggled OFF:** The band continues sensing, running local inference, and vibrating locally; BLE indications queue in NVS (up to 32 records, then explicit `QUEUE_DEGRADED` flag).
- **No phone network:** Phone commits incoming BLE incident to Room DB first, sends BLE `APP_RECEIPT_V1` back to band, shows `WAITING_NETWORK`, and retries via exponential-backoff `WorkManager`.

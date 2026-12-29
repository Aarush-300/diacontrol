# Clinical Release Gate, Dataset Attributions & Known Limitations

## 1. Release Status Summary
Autonomous patient-facing medical alerts are **DISABLED BY DEFAULT** across every layer of this deliverable:
- **Firmware (`firmware/include/model_artifacts.h`, `platformio.ini`):** `enabled_for_patient_alerts = false`, `DC_AUTONOMOUS_ESCALATION_DEFAULT = 0`.
- **Android (`android/app/build.gradle.kts`):** `BuildConfig.AUTONOMOUS_ALERTS_ENABLED = false` (displays persistent safety banner).
- **Backend (`backend/app/config.py`, `ops/.env.example`):** `RELEASE_AUTONOMOUS_MEDICAL_ALERTS_ENABLED = false` (incident intake records events cleanly for audit, but suppresses autonomous caregiver alert fan-out until enabled by the release owner).

## 2. Why Public Datasets Alone Do Not Authorize Patient Use
1. **Cross-device sensor domain shift:**
   - Seizure models were trained on **Empatica E4** (`HR.csv` BVP-derived 1 Hz HR + `ACC.csv` 32 Hz triaxial accelerometer).
   - Nocturnal low-glucose models were trained on **Fitbit Ionic** (1-min HR + steps) and **FreeStyle Libre 2** CGM (`Raw_Data`).
   - Signal transfer to the assembled **ESP32 (`esp32dev`) + MAX30102 + MPU6050** wrist enclosure has **not** been empirically verified.
2. **Short warning budget vs relay delay:**
   - A 1–3 minute seizure forecast minus the mandatory 30-second wearer cancel window and ~15-second BLE/HTTPS/provider relay leaves ~15–135 seconds of usable caregiver warning.
3. **No wrist-only glucose measurement claim:**
   - The nocturnal model outputs a **risk pattern** only. It does **not** measure blood glucose, provide insulin dosing advice, or replace a Continuous Glucose Monitor (see [FDA Safety Communication](https://www.fda.gov/medical-devices/safety-communications/do-not-use-smartwatches-or-smart-rings-measure-blood-glucose-levels-fda-safety-communication)).
4. **Regulatory compliance:**
   - Software intended for seizure or hypoglycemia alerting falls under Medical Device Software rules in target jurisdictions (e.g., [CDSCO Guidance on Medical Device Software under MDR 2017](https://www.cdsco.gov.in/opencms/export/sites/CDSCO_WEB/Pdf-documents/Guidance-document-on-Medical-Device-Software-under-MDR-2017.pdf)). Development completion is not regulatory clearance.

## 3. Prerequisites Before Enabling Any Condition
Before a clinical/product release owner flips `enabled_for_patient_alerts` or `RELEASE_AUTONOMOUS_MEDICAL_ALERTS_ENABLED`:
1. Prospective paired validation on the actual assembled ESP32 (`esp32dev`) + MAX30102 + MPU6050 enclosure in the intended target population.
2. End-to-end latency, BLE reconnect, Doze/background wakeup, and battery life characterization across target Android OEMs and OS versions (Android 10–15).
3. Formal clinical risk analysis (acceptable missed-event rate vs false-alarm burden per night/day) and applicable regulatory clearance/approval.
4. Separate release sign-off per condition (`seizure_forecast` independently of `nocturnal_low_glucose`).

## 4. Official Dataset Attributions
- **My Seizure Gauge (Zenodo Record 17380899):** [Zenodo 17380899](https://zenodo.org/records/17380899) · Study: [PubMed 40411751](https://pubmed.ncbi.nlm.nih.gov/40411751/). Used all 9 listed archives (`SeizureTimesOnly.zip` + 8 Mayo participant archives).
- **HUPA-UCM Diabetes Dataset v1:** [Mendeley Data DOI: 10.17632/3hbcscwz44.1](https://data.mendeley.com/datasets/3hbcscwz44/1) · Collection paper: [PubMed 38948410](https://pubmed.ncbi.nlm.nih.gov/38948410/). Licensed under **CC BY 4.0**.

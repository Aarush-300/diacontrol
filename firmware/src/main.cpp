#include <Arduino.h>
#include <esp_ota_ops.h>
#include "board_config.h"
#include "protocol_v1.h"
#include "model_artifacts.h"
#include "sensors.h"
#include "feature_pipeline.h"
#include "nvs_journal.h"
#include "incident_fsm.h"
#include "ble_service.h"

// Research-only silent inference flag (never drives motor or escalation queue).
#ifndef DC_RESEARCH_INFERENCE_ENABLED
#define DC_RESEARCH_INFERENCE_ENABLED 0
#endif

namespace {
dc_sensors::HardwareSensors g_sensors;
dc_features::CausalFeaturePipeline g_features;
dc_storage::NvsJournal g_journal;
dc_fsm::IncidentController g_fsm(g_journal, dc_models::MODEL_SET_REVISION);
dc_ble::BandBleServer g_ble;

uint64_t g_last_50hz_ms = 0;
uint64_t g_last_1hz_ms = 0;
uint64_t g_last_15m_eval_min = 0;
uint32_t g_sec_counter = 0;
uint64_t g_motor_on_since_ms = 0;
bool g_motor_state = false;

// Research-only telemetry state (strictly isolated from patient alert FSM / motor / BLE outbox)
float g_research_last_seizure_prob = -1.0f;
float g_research_last_hypo_prob = -1.0f;
uint32_t g_research_eval_count = 0;

bool g_btn_stable = false;
bool g_btn_last_raw = false;
uint64_t g_btn_changed_ms = 0;
uint64_t g_btn_hold_start_ms = 0;

void set_motor_safe(bool want_on, uint64_t now_ms) {
    if (want_on) {
        if (!g_motor_state) {
            g_motor_on_since_ms = now_ms;
        }
        // Independent hardware watchdog timeout
        if ((now_ms - g_motor_on_since_ms) > dc_board::MOTOR_HARD_TIMEOUT_MS) {
            want_on = false;
        }
    }
    if (want_on != g_motor_state) {
        digitalWrite(dc_board::PIN_MOTOR_DRV, want_on ? HIGH : LOW);
        g_motor_state = want_on;
    }
}

bool is_in_overnight_window(int hour, int minute, uint16_t start_min, uint16_t end_min) {
    uint16_t cur = static_cast<uint16_t>(hour * 60 + minute);
    if (start_min <= end_min) {
        return cur >= start_min && cur < end_min;
    }
    return cur >= start_min || cur < end_min;
}

void compute_local_hhmm(uint32_t unix_sec, int16_t tz_offset_min, int& out_h, int& out_m) {
    int64_t local = static_cast<int64_t>(unix_sec) + static_cast<int64_t>(tz_offset_min) * 60LL;
    int64_t sec_of_day = ((local % 86400LL) + 86400LL) % 86400LL;
    out_h = static_cast<int>(sec_of_day / 3600LL);
    out_m = static_cast<int>((sec_of_day % 3600LL) / 60LL);
}

void handle_usb_service_diagnostics() {
    if (!Serial.available()) return;
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd == "DIAG STATUS") {
        const auto& st = g_sensors.status();
        Serial.printf(
            "{\"fw_rev\":%u,\"mpu6050\":%d,\"max30102\":%d,\"ble_conn\":%d,\"pending\":%u,"
            "\"seizure_enabled\":%d,\"hypo_enabled\":%d,\"vbat_pct\":%u}\n",
            dc_models::MODEL_SET_REVISION,
            st.mpu6050_ready ? 1 : 0,
            st.max30102_ready ? 1 : 0,
            g_ble.is_connected() ? 1 : 0,
            static_cast<unsigned>(g_journal.pending_count()),
            dc_models::SEIZURE_MODEL.enabled_for_patient_alerts ? 1 : 0,
            dc_models::HYPO_MODEL.enabled_for_patient_alerts ? 1 : 0,
            g_sensors.read_battery_percent()
        );
    } else if (cmd == "DIAG SELFTEST") {
        const auto& st = g_sensors.status();
        Serial.printf(
            "SELFTEST imu=%s(0x%02X) ppg=%s(0x%02X) nvs=OK btn_raw=%d\n",
            st.mpu6050_ready ? "OK" : "MISSING", st.mpu6050_addr,
            st.max30102_ready ? "OK" : "MISSING", st.max30102_addr,
            digitalRead(dc_board::PIN_CANCEL_BTN) == LOW ? 1 : 0
        );
    }
}
}  // namespace

void setup() {
    pinMode(dc_board::PIN_CANCEL_BTN, INPUT_PULLUP);
    pinMode(dc_board::PIN_MOTOR_DRV, OUTPUT);
    digitalWrite(dc_board::PIN_MOTOR_DRV, LOW);

    // USB CDC reserved for flashing & service diagnostics only.
    Serial.begin(115200);

    // Confirm OTA image healthy (supports rollback if boot crashes before reaching here).
    esp_ota_mark_app_valid_cancel_rollback();

    g_journal.begin();
    g_sensors.begin();
    g_ble.begin(&g_journal, &g_fsm);
    g_fsm.recover_on_boot(millis(), 0U, false);
}

void loop() {
    uint64_t now_ms = millis();

    // 1. Debounced physical cancel button & 5-second pairing-window gesture
    bool raw_pressed = (digitalRead(dc_board::PIN_CANCEL_BTN) == LOW);
    if (raw_pressed != g_btn_last_raw) {
        g_btn_last_raw = raw_pressed;
        g_btn_changed_ms = now_ms;
    }
    if ((now_ms - g_btn_changed_ms) >= dc_board::BTN_DEBOUNCE_MS && raw_pressed != g_btn_stable) {
        g_btn_stable = raw_pressed;
        g_fsm.on_button_sample(g_btn_stable, now_ms);
        if (g_btn_stable) {
            g_btn_hold_start_ms = now_ms;
        }
    }
    // Holding cancel button for >= 5s when idle arms a 60s physical enrollment/replace window
    if (g_btn_stable && !g_fsm.is_warning_active() && (now_ms - g_btn_hold_start_ms) >= 5000ULL) {
        g_ble.set_physical_enroll_window(true, now_ms + 60000ULL);
    }

    // 2. Non-blocking 50 Hz sensor acquisition
    if ((now_ms - g_last_50hz_ms) >= 20ULL) {
        g_last_50hz_ms = now_ms;
        g_sensors.poll_50hz(g_motor_state);
    }

    // 3. Monotonic 30s state machine + motor control
    const auto& ts = g_ble.time_state();
    g_fsm.tick(now_ms, ts.current_unix_sec(now_ms), ts.synced);
    set_motor_safe(g_fsm.is_motor_desired(now_ms), now_ms);

    // 4. 1 Hz causal pipeline + 60s / 900s independent model runners
    if ((now_ms - g_last_1hz_ms) >= 1000ULL) {
        g_last_1hz_ms = now_ms;
        ++g_sec_counter;
        g_features.push_1s_sample(g_sensors.flush_1s_sample());

        if ((g_sec_counter % 60U) == 0U) {
            uint8_t qf = 0;
            float sz_feats[13];
            bool sz_ready = g_features.compute_seizure_features(sz_feats, qf);
            if (sz_ready) {
                if (dc_models::SEIZURE_MODEL.enabled_for_patient_alerts) {
                    float prob = dc_models::SEIZURE_MODEL.predict_proba(sz_feats);
                    if (prob >= dc_models::SEIZURE_MODEL.threshold) {
                        uint16_t q15 = static_cast<uint16_t>(prob * 32767.0f);
                        g_fsm.on_threshold_crossed(
                            static_cast<uint8_t>(dc_protocol::ConditionFlags::SEIZURE_RISK),
                            q15, now_ms, ts.current_unix_sec(now_ms), ts.synced
                        );
                    }
                }
#if DC_RESEARCH_INFERENCE_ENABLED
                else {
                    // Silent research-only path: isolated from FSM, haptic motor, and BLE escalation queue.
                    g_research_last_seizure_prob = dc_models::SEIZURE_MODEL.predict_proba(sz_feats);
                    ++g_research_eval_count;
                }
#endif
            }

            // 15-minute cadence for nocturnal low-glucose risk
            uint64_t minute_idx = g_sec_counter / 60U;
            if ((minute_idx % 15U) == 0U && minute_idx != g_last_15m_eval_min) {
                g_last_15m_eval_min = minute_idx;
                int lh = 0, lm = 0;
                if (ts.synced) {
                    compute_local_hhmm(ts.current_unix_sec(now_ms), ts.tz_offset_min, lh, lm);
                }
                bool in_ov = ts.synced && is_in_overnight_window(lh, lm, ts.overnight_start_min, ts.overnight_end_min);
                float hy_feats[9];
                bool hy_ready = g_features.compute_hypo_features(lh, lm, ts.synced, in_ov, hy_feats, qf);
                if (hy_ready) {
                    if (dc_models::HYPO_MODEL.enabled_for_patient_alerts) {
                        float prob = dc_models::HYPO_MODEL.predict_proba(hy_feats);
                        if (prob >= dc_models::HYPO_MODEL.threshold) {
                            uint16_t q15 = static_cast<uint16_t>(prob * 32767.0f);
                            g_fsm.on_threshold_crossed(
                                static_cast<uint8_t>(dc_protocol::ConditionFlags::NOCTURNAL_HYPO_RISK),
                                q15, now_ms, ts.current_unix_sec(now_ms), ts.synced
                            );
                        }
                    }
#if DC_RESEARCH_INFERENCE_ENABLED
                    else {
                        g_research_last_hypo_prob = dc_models::HYPO_MODEL.predict_proba(hy_feats);
                        ++g_research_eval_count;
                    }
#endif
                }
            }
        }

        // Update BLE status & pump pending escalated incidents
        g_ble.update_capabilities_and_notify(
            g_sensors.status(),
            g_sensors.read_battery_percent(),
            dc_models::SEIZURE_MODEL.enabled_for_patient_alerts,
            dc_models::HYPO_MODEL.enabled_for_patient_alerts,
            DC_AUTONOMOUS_ESCALATION_DEFAULT != 0
        );
    }

    g_ble.pump_pending_incidents(now_ms);
    handle_usb_service_diagnostics();
    delay(2);
}

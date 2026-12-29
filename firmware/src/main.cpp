#include <Arduino.h>
#include <esp_ota_ops.h>
#include "board_config.h"
#include "power_config.h"
#include "protocol_v1.h"
#include "model_artifacts.h"
#include "sensors.h"
#include "haptic_drv2605.h"
#include "feature_pipeline.h"
#include "nvs_journal.h"
#include "incident_fsm.h"
#include "ble_service.h"
#include "emergency_wifi.h"
#include "power_manager.h"

// Research-only silent inference flag (never drives motor or escalation queue).
#ifndef DC_RESEARCH_INFERENCE_ENABLED
#define DC_RESEARCH_INFERENCE_ENABLED 0
#endif

// Optional nocturnal emergency Wi-Fi credentials (empty by default; never hardcode secrets).
#ifndef DC_EMERGENCY_WIFI_SSID
#define DC_EMERGENCY_WIFI_SSID ""
#endif
#ifndef DC_EMERGENCY_WIFI_PASS
#define DC_EMERGENCY_WIFI_PASS ""
#endif
#ifndef DC_EMERGENCY_WIFI_URL
#define DC_EMERGENCY_WIFI_URL ""
#endif

namespace {
enum class LoopState : uint8_t {
    WAKE_SENSORS = 0,
    WARMUP_DISCARD = 1,
    BURST_SAMPLE_50HZ = 2,
    RUN_INFERENCE_AND_BLE = 3,
    PREPARE_SLEEP = 4,
    SLEEPING = 5,
    ALERT_ACTIVE = 6,
};

dc_sensors::HardwareSensors g_sensors;
dc_haptic::HapticController g_haptic;
dc_features::CausalFeaturePipeline g_features;
dc_storage::NvsJournal g_journal;
dc_fsm::IncidentController g_fsm(g_journal, dc_models::MODEL_SET_REVISION);
dc_ble::BandBleServer g_ble;
dc_wifi::EmergencyWifiFallback g_wifi_fallback;
dc_power_mgr::PowerManager g_power;

LoopState g_state = LoopState::WAKE_SENSORS;
uint64_t g_state_entered_ms = 0;
uint64_t g_last_50hz_ms = 0;
uint64_t g_last_1s_flush_ms = 0;
uint64_t g_awake_window_start_ms = 0;
uint64_t g_last_60s_eval_bucket = 0;
uint64_t g_last_15m_eval_bucket = 0;
uint64_t g_total_elapsed_sec = 0;

// Research-only telemetry state (strictly isolated from patient alert FSM / haptic / BLE outbox)
float g_research_last_seizure_prob = -1.0f;
float g_research_last_hypo_prob = -1.0f;
uint32_t g_research_eval_count = 0;

bool g_btn_stable = false;
bool g_btn_last_raw = false;
uint64_t g_btn_changed_ms = 0;
uint64_t g_btn_hold_start_ms = 0;
bool g_button_wake_holdoff = false;
bool g_emergency_wifi_sent_for_active = false;
bool g_force_ble_cap_notify = false;

uint64_t monotonic_ms() {
    return dc_power_mgr::PowerManager::monotonic_ms();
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

void service_button(uint64_t now_ms) {
    bool raw_pressed = (digitalRead(dc_board::PIN_CANCEL_BTN) == LOW);
    if (g_power.consume_button_isr_flag()) {
        // Trigger immediate debounce window evaluation after an ISR / GPIO wake.
        g_btn_last_raw = raw_pressed;
        g_btn_changed_ms = (now_ms >= dc_board::BTN_DEBOUNCE_MS) ? (now_ms - dc_board::BTN_DEBOUNCE_MS) : 0ULL;
    }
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
    if (!g_btn_stable && !raw_pressed && (now_ms - g_btn_changed_ms) >= dc_board::BTN_DEBOUNCE_MS) {
        g_button_wake_holdoff = false;
    }
    g_power.service_button_release(raw_pressed);

    // Holding cancel button for >= 5s when idle arms a 60s physical enrollment/replace window
    if (g_btn_stable && !g_fsm.is_warning_active() &&
        (now_ms - g_btn_hold_start_ms) >= dc_power::BUTTON_ENROLL_HOLD_MS) {
        g_ble.set_physical_enroll_window(true, now_ms + dc_power::ENROLL_WINDOW_MS);
    }
}

void trigger_unacknowledged_nocturnal_emergency() {
    if (g_emergency_wifi_sent_for_active || !g_fsm.has_active()) {
        return;
    }
    g_emergency_wifi_sent_for_active = true;
    const auto& rec = g_fsm.active_record();
    const bool is_nocturnal = (rec.condition_flags &
        static_cast<uint8_t>(dc_protocol::ConditionFlags::NOCTURNAL_HYPO_RISK)) != 0;
    if (!is_nocturnal) {
        return;
    }
    if (DC_EMERGENCY_WIFI_SSID[0] == '\0') {
        return;
    }
    char payload[160];
    snprintf(
        payload,
        sizeof(payload),
        "{\"event\":\"UNACKNOWLEDGED_NOCTURNAL_EMERGENCY\",\"seq\":%llu,\"onset\":%u,\"flags\":%u}",
        static_cast<unsigned long long>(rec.incident_seq),
        static_cast<unsigned>(rec.onset_unix_sec),
        static_cast<unsigned>(rec.condition_flags)
    );
    (void)g_wifi_fallback.dispatch_nocturnal_emergency(
        DC_EMERGENCY_WIFI_SSID,
        DC_EMERGENCY_WIFI_PASS,
        DC_EMERGENCY_WIFI_URL,
        payload,
        dc_power::EMERGENCY_WIFI_TIMEOUT_MS,
        dc_power_mgr::PowerManager::acquire_wifi_pm_lock,
        dc_power_mgr::PowerManager::release_wifi_pm_lock
    );
}

void run_models_if_due(uint64_t now_ms) {
    const auto& ts = g_ble.time_state();
    uint64_t min_bucket = g_total_elapsed_sec / 60ULL;
    if (min_bucket == g_last_60s_eval_bucket || min_bucket == 0ULL) {
        return;
    }
    g_last_60s_eval_bucket = min_bucket;

    uint8_t qf = 0;
    float sz_feats[13];
    if (g_features.compute_seizure_features(sz_feats, qf)) {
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
            g_research_last_seizure_prob = dc_models::SEIZURE_MODEL.predict_proba(sz_feats);
            ++g_research_eval_count;
        }
#endif
    }

    uint64_t q15_bucket = min_bucket / 15ULL;
    if (q15_bucket != g_last_15m_eval_bucket && q15_bucket > 0ULL) {
        g_last_15m_eval_bucket = q15_bucket;
        int lh = 0, lm = 0;
        if (ts.synced) {
            compute_local_hhmm(ts.current_unix_sec(now_ms), ts.tz_offset_min, lh, lm);
        }
        bool in_ov = ts.synced && is_in_overnight_window(lh, lm, ts.overnight_start_min, ts.overnight_end_min);
        float hy_feats[9];
        if (g_features.compute_hypo_features(lh, lm, ts.synced, in_ov, hy_feats, qf)) {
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

void handle_usb_service_diagnostics() {
    if (!Serial.available()) return;
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd == "DIAG STATUS") {
        const auto& st = g_sensors.status();
        Serial.printf(
            "{\"fw_rev\":%u,\"cpu_mhz\":%u,\"auto_pm\":%d,\"sleep_pct\":%u,"
            "\"mpu6050\":%d,\"max30102\":%d,\"drv2605\":%d,\"lra\":%d,\"sensors_sleeping\":%d,"
            "\"ble_conn\":%d,\"pending\":%u,\"haptic_wd_trips\":%u,\"wifi_active\":%d,"
            "\"seizure_enabled\":%d,\"hypo_enabled\":%d,\"vbat_pct\":%u}\n",
            dc_models::MODEL_SET_REVISION,
            static_cast<unsigned>(g_power.cpu_freq_mhz()),
            g_power.auto_pm_active() ? 1 : 0,
            static_cast<unsigned>(g_power.sleep_percent()),
            st.mpu6050_ready ? 1 : 0,
            st.max30102_ready ? 1 : 0,
            g_haptic.is_ready() ? 1 : 0,
            g_haptic.is_using_lra() ? 1 : 0,
            st.sensors_sleeping ? 1 : 0,
            g_ble.is_connected() ? 1 : 0,
            static_cast<unsigned>(g_journal.pending_count()),
            static_cast<unsigned>(g_haptic.watchdog_trip_count()),
            g_wifi_fallback.is_radio_active() ? 1 : 0,
            dc_models::SEIZURE_MODEL.enabled_for_patient_alerts ? 1 : 0,
            dc_models::HYPO_MODEL.enabled_for_patient_alerts ? 1 : 0,
            g_sensors.read_battery_percent()
        );
    } else if (cmd == "DIAG SELFTEST") {
        const auto& st = g_sensors.status();
        Serial.printf(
            "SELFTEST cpu=%uMHz imu=%s(0x%02X) ppg=%s(0x%02X) haptic=%s(0x%02X,%s) nvs=OK wifi=OFF btn_raw=%d\n",
            static_cast<unsigned>(g_power.cpu_freq_mhz()),
            st.mpu6050_ready ? "OK" : "MISSING", st.mpu6050_addr,
            st.max30102_ready ? "OK" : "MISSING", st.max30102_addr,
            g_haptic.is_ready() ? "OK" : "MISSING", dc_board::DRV2605_ADDR,
            g_haptic.is_using_lra() ? "LRA" : "ERM",
            digitalRead(dc_board::PIN_CANCEL_BTN) == LOW ? 1 : 0
        );
    }
}
}  // namespace

void setup() {
    // 1. Scale CPU to 80 MHz and configure optional IDF automatic Light Sleep.
    g_power.init_cpu_and_pm();

    // 2. Keep Wi-Fi powered off at boot; only EmergencyWifiFallback may bring it up.
    g_wifi_fallback.force_off_at_boot();

    // 3. USB CDC reserved for flashing & service diagnostics only.
    Serial.begin(115200);

    // 4. Confirm OTA image healthy (supports rollback if boot crashes before here).
    esp_ota_mark_app_valid_cancel_rollback();

    // 5. Configure active-LOW cancel/enroll button with pull-up + IRAM ISR wake.
    g_power.configure_cancel_button_wakeup();

    // 6. Initialize persistent journal, sensors, haptic driver, and enforce 400 kHz I2C LAST.
    g_journal.begin();
    g_sensors.begin();
    g_haptic.begin();
    g_sensors.ensure_fast_i2c();  // Must run AFTER MPU6050, MAX30102, and DRV2605 .begin()

    // 7. Start BLE GATT peripheral with relaxed 100-200 ms intervals and recover FSM.
    g_ble.begin(&g_journal, &g_fsm);
    uint64_t now_ms = monotonic_ms();
    g_fsm.recover_on_boot(now_ms, 0U, false);

    g_awake_window_start_ms = now_ms;
    g_state = g_fsm.is_warning_active() ? LoopState::ALERT_ACTIVE : LoopState::WAKE_SENSORS;
    g_state_entered_ms = now_ms;
}

void loop() {
    uint64_t now_ms = monotonic_ms();
    service_button(now_ms);

    const auto& ts = g_ble.time_state();
    g_fsm.tick(now_ms, ts.current_unix_sec(now_ms), ts.synced);

    const bool alert_active = g_fsm.is_warning_active();
    const bool wd_tripped = g_haptic.update(alert_active, g_fsm.is_motor_desired(now_ms), now_ms);
    if (wd_tripped) {
        Serial.println("{\"event\":\"HAPTIC_WATCHDOG_TRIP\",\"limit_ms\":30500}");
        trigger_unacknowledged_nocturnal_emergency();
    }

    if (alert_active) {
        if (g_state != LoopState::ALERT_ACTIVE) {
            g_state = LoopState::ALERT_ACTIVE;
            g_state_entered_ms = now_ms;
            g_force_ble_cap_notify = true;
        }
    } else {
        g_emergency_wifi_sent_for_active = false;
    }

    switch (g_state) {
        case LoopState::ALERT_ACTIVE: {
            if (!alert_active) {
                g_haptic.stop_and_standby();
                g_force_ble_cap_notify = true;
                g_state = LoopState::RUN_INFERENCE_AND_BLE;
                g_state_entered_ms = now_ms;
                break;
            }
            if ((now_ms - g_last_50hz_ms) >= dc_power::SENSING_SAMPLE_PERIOD_MS) {
                g_last_50hz_ms = now_ms;
                if (!g_sensors.status().sensors_sleeping) {
                    g_sensors.poll_50hz(g_haptic.is_pulsing(), false, now_ms);
                }
            }
            g_ble.pump_pending_incidents(now_ms);
            handle_usb_service_diagnostics();
            delay(5);
            return;
        }

        case LoopState::WAKE_SENSORS: {
            g_sensors.exit_sleep(now_ms);
            g_sensors.ensure_fast_i2c();
            g_last_50hz_ms = now_ms;
            g_last_1s_flush_ms = now_ms;
            g_state = LoopState::WARMUP_DISCARD;
            g_state_entered_ms = now_ms;
            break;
        }

        case LoopState::WARMUP_DISCARD: {
            if ((now_ms - g_last_50hz_ms) >= dc_power::SENSING_SAMPLE_PERIOD_MS) {
                g_last_50hz_ms = now_ms;
                g_sensors.poll_50hz(g_haptic.is_pulsing(), true, now_ms);
            }
            if ((now_ms - g_state_entered_ms) >= dc_power::SENSOR_WARMUP_MS) {
                g_sensors.clear_max30102_fifo();
                g_sensors.reset_optical_tracker();
                g_last_50hz_ms = now_ms;
                g_last_1s_flush_ms = now_ms;
                g_state = LoopState::BURST_SAMPLE_50HZ;
                g_state_entered_ms = now_ms;
            }
            break;
        }

        case LoopState::BURST_SAMPLE_50HZ: {
            if ((now_ms - g_last_50hz_ms) >= dc_power::SENSING_SAMPLE_PERIOD_MS) {
                g_last_50hz_ms = now_ms;
                g_sensors.poll_50hz(g_haptic.is_pulsing(), false, now_ms);
            }
            if ((now_ms - g_last_1s_flush_ms) >= 1000ULL) {
                g_last_1s_flush_ms += 1000ULL;
                g_features.push_1s_sample(g_sensors.flush_1s_sample(now_ms));
                ++g_total_elapsed_sec;
            }
            if ((now_ms - g_state_entered_ms) >= dc_power::SENSING_BURST_MS) {
                g_force_ble_cap_notify = true;
                g_state = LoopState::RUN_INFERENCE_AND_BLE;
                g_state_entered_ms = now_ms;
            }
            break;
        }

        case LoopState::RUN_INFERENCE_AND_BLE: {
            run_models_if_due(now_ms);
            g_ble.update_capabilities_and_notify(
                g_sensors.status(),
                g_sensors.read_battery_percent(),
                g_haptic.is_ready(),
                dc_models::SEIZURE_MODEL.enabled_for_patient_alerts,
                dc_models::HYPO_MODEL.enabled_for_patient_alerts,
                DC_AUTONOMOUS_ESCALATION_DEFAULT != 0,
                now_ms,
                g_force_ble_cap_notify
            );
            g_force_ble_cap_notify = false;
            g_ble.pump_pending_incidents(now_ms);
            handle_usb_service_diagnostics();
            if (!g_fsm.is_warning_active() && !g_btn_stable && !g_button_wake_holdoff) {
                g_state = LoopState::PREPARE_SLEEP;
                g_state_entered_ms = now_ms;
            }
            break;
        }

        case LoopState::PREPARE_SLEEP: {
            g_sensors.enter_sleep();
            g_haptic.enter_sleep();
            const bool ble_conn = g_ble.is_connected();
            if (!ble_conn) {
#if !defined(DIACONTROL_DISABLE_LIGHT_SLEEP)
                g_ble.pause_advertising();
#endif
            }
            uint64_t awake_ms = (now_ms >= g_awake_window_start_ms) ? (now_ms - g_awake_window_start_ms) : 0ULL;
            g_power.record_awake_ms(awake_ms);
            g_state = LoopState::SLEEPING;
            g_state_entered_ms = now_ms;
            break;
        }

        case LoopState::SLEEPING: {
            uint64_t slept_ms = 0;
            const bool ble_conn = g_ble.is_connected();
            dc_power_mgr::WakeReason reason = g_power.sleep_cycle(
                ble_conn,
                g_fsm.is_warning_active(),
                dc_power::SLEEP_INTERVAL_MS,
                slept_ms
            );
            uint64_t wake_ms = monotonic_ms();
            g_awake_window_start_ms = wake_ms;

            uint32_t slept_sec = static_cast<uint32_t>(slept_ms / 1000ULL);
            if (slept_sec > 0U) {
                g_features.push_gap_seconds(slept_sec);
                g_total_elapsed_sec += slept_sec;
            }

            if (!ble_conn) {
#if !defined(DIACONTROL_DISABLE_LIGHT_SLEEP)
                g_ble.resume_advertising();
#endif
            }
            g_sensors.ensure_fast_i2c();

            if (reason == dc_power_mgr::WakeReason::BUTTON_GPIO ||
                reason == dc_power_mgr::WakeReason::SKIPPED_BUTTON_HELD) {
                g_button_wake_holdoff = true;
                g_state = LoopState::RUN_INFERENCE_AND_BLE;
            } else {
                g_state = LoopState::WAKE_SENSORS;
            }
            g_state_entered_ms = wake_ms;
            return;
        }
    }

    handle_usb_service_diagnostics();
    delay(2);
}

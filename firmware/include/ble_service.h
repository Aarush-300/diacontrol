#pragma once
#include <stdint.h>
#include "protocol_v1.h"
#include "incident_fsm.h"
#include "nvs_journal.h"
#include "provisioning_logic.h"
#include "sensors.h"

namespace dc_ble {

struct TimeSyncState {
    bool synced = false;
    uint32_t base_unix_sec = 0;
    uint64_t base_mono_ms = 0;
    int16_t tz_offset_min = 0;
    uint16_t overnight_start_min = 22 * 60;
    uint16_t overnight_end_min = 7 * 60;

    uint32_t current_unix_sec(uint64_t now_mono_ms) const {
        if (!synced || now_mono_ms < base_mono_ms) return synced ? base_unix_sec : 0U;
        return base_unix_sec + static_cast<uint32_t>((now_mono_ms - base_mono_ms) / 1000ULL);
    }
};

class BandBleServer {
public:
    bool begin(dc_storage::NvsJournal* journal, dc_fsm::IncidentController* fsm);

    // Updates capabilities characteristic and notifies only when meaningful fields changed
    // (or when force_notify is true, e.g. end of a sensing burst).
    void update_capabilities_and_notify(
        const dc_sensors::SensorStatus& sensor_status,
        uint8_t battery_pct,
        bool haptic_ready,
        bool seizure_enabled,
        bool hypo_enabled,
        bool autonomous_escalation_enabled,
        uint64_t now_mono_ms,
        bool force_notify = false
    );

    // Indicate oldest pending incident if BLE connected, authenticated, and cooldown elapsed.
    void pump_pending_incidents(uint64_t now_mono_ms);

    // Pause / resume BLE advertising cleanly around manual Light Sleep.
    void pause_advertising();
    void resume_advertising();

    bool is_connected() const { return client_connected_; }
    bool is_session_authenticated() const { return prov_handler_ ? prov_handler_->is_authenticated() : false; }
    const TimeSyncState& time_state() const { return time_state_; }

    // Physical button confirm gate for binding/replacing enrollment
    void set_physical_enroll_window(bool active, uint64_t until_mono_ms);

    // Internal callbacks invoked by ESP32 BLE GATT handlers
    void on_connect_event();
    void on_disconnect_event();
    void on_receipt_write(const uint8_t* data, size_t len);
    void on_provisioning_write(const uint8_t* data, size_t len);

private:
    dc_storage::NvsJournal* journal_ = nullptr;
    dc_fsm::IncidentController* fsm_ = nullptr;
    dc_prov::ProvisioningHandler* prov_handler_ = nullptr;
    TimeSyncState time_state_{};

    bool client_connected_ = false;
    bool advertising_active_ = false;
    uint64_t last_indicate_ms_ = 0;
    uint32_t retry_backoff_ms_ = 2000;

    bool have_cap_snapshot_ = false;
    uint8_t last_cap_payload_[32]{};

    void refresh_challenge();
    void emit_provisioning_result(uint8_t for_op, dc_protocol::ProvisioningResult result, uint32_t epoch);
};

}  // namespace dc_ble

#pragma once
#include <stdint.h>

namespace dc_wifi {

// On-demand Wi-Fi fallback strictly reserved for UNACKNOWLEDGED_NOCTURNAL_EMERGENCY.
// Wi-Fi remains WIFI_OFF at boot and across all normal sensing/BLE operations.
class EmergencyWifiFallback {
public:
    // Ensure Wi-Fi radio is explicitly powered off at boot.
    void force_off_at_boot();

    // Bring up Wi-Fi ONLY for an unacknowledged nocturnal emergency, attempt delivery
    // within timeout_ms, and ALWAYS tear down to WIFI_OFF on success, cancel, or timeout.
    bool dispatch_nocturnal_emergency(
        const char* ssid,
        const char* password,
        const char* endpoint_url,
        const char* json_payload,
        uint32_t timeout_ms,
        void (*acquire_pm_lock)(),
        void (*release_pm_lock)()
    );

    bool is_radio_active() const { return radio_active_; }
    uint32_t dispatch_attempts() const { return dispatch_attempts_; }

private:
    void teardown();

    bool radio_active_ = false;
    uint32_t dispatch_attempts_ = 0;
};

}  // namespace dc_wifi

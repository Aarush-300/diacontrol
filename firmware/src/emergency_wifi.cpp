#include "emergency_wifi.h"
#include "power_config.h"
#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <esp_timer.h>

namespace dc_wifi {

namespace {
uint64_t mono_ms() {
    return static_cast<uint64_t>(esp_timer_get_time() / 1000LL);
}
}  // namespace

void EmergencyWifiFallback::force_off_at_boot() {
    WiFi.persistent(false);
    WiFi.disconnect(true, true);
    WiFi.mode(WIFI_OFF);
    radio_active_ = false;
}

void EmergencyWifiFallback::teardown() {
    WiFi.disconnect(true, true);
    WiFi.mode(WIFI_OFF);
    radio_active_ = false;
}

bool EmergencyWifiFallback::dispatch_nocturnal_emergency(
    const char* ssid,
    const char* password,
    const char* endpoint_url,
    const char* json_payload,
    uint32_t timeout_ms,
    void (*acquire_pm_lock)(),
    void (*release_pm_lock)()
) {
    ++dispatch_attempts_;
    if (timeout_ms == 0) {
        timeout_ms = dc_power::EMERGENCY_WIFI_TIMEOUT_MS;
    }
    if (!ssid || ssid[0] == '\0') {
        teardown();
        return false;
    }

    if (acquire_pm_lock) {
        acquire_pm_lock();
    }

    radio_active_ = true;
    uint64_t start_ms = mono_ms();
    bool delivered = false;

    WiFi.mode(WIFI_STA);
    WiFi.begin(ssid, password ? password : "");

    while (WiFi.status() != WL_CONNECTED && (mono_ms() - start_ms) < timeout_ms) {
        delay(100);
    }

    if (WiFi.status() == WL_CONNECTED && endpoint_url && endpoint_url[0] != '\0') {
        HTTPClient http;
        uint32_t remaining = static_cast<uint32_t>(
            (timeout_ms > (mono_ms() - start_ms)) ? (timeout_ms - (mono_ms() - start_ms)) : 1000ULL
        );
        http.setTimeout(remaining);
        if (http.begin(endpoint_url)) {
            http.addHeader("Content-Type", "application/json");
            int code = http.POST(json_payload ? json_payload : "{}");
            delivered = (code >= 200 && code < 300);
            http.end();
        }
    }

    // Always power Wi-Fi back off regardless of outcome.
    teardown();
    if (release_pm_lock) {
        release_pm_lock();
    }
    return delivered;
}

}  // namespace dc_wifi

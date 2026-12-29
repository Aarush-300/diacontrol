#pragma once
#include <stdint.h>

namespace dc_power_mgr {

enum class WakeReason : uint8_t {
    TIMER = 0,
    BUTTON_GPIO = 1,
    BLE_OR_NOTIFY = 2,
    SKIPPED_ALERT_ACTIVE = 3,
    SKIPPED_BUTTON_HELD = 4,
};

// Coordinates CPU scaling (80 MHz), optional IDF automatic PM (tickless idle),
// instant cancel-button wake-up (ISR + level-triggered Light Sleep), and
// the two-path sleep policy (BLE connected vs disconnected).
class PowerManager {
public:
    static uint64_t monotonic_ms();

    // Scale CPU to 80 MHz and configure esp_pm_configure when SDK supports it.
    void init_cpu_and_pm();

    // Attach active-LOW pull-up input + IRAM_ATTR FALLING ISR for cancel/enroll button.
    void configure_cancel_button_wakeup();

    // Re-arm GPIO wake after button has been released following a Light Sleep GPIO wake.
    void service_button_release(bool button_pressed_now);

    // Clear and return pending ISR event triggered by cancel button edge.
    bool consume_button_isr_flag();

    // Execute one sleep interval using the coexistence-safe two-path policy:
    //  - alert_active == true   : never sleep.
    //  - ble_connected == true  : block task via ulTaskNotifyTake (BLE stays alive;
    //                             auto-PM tickless idle sleeps CPU if SDK supports it).
    //  - ble_connected == false : manual esp_light_sleep_start() with level-triggered
    //                             button wake + timer wake (unless DIACONTROL_DISABLE_LIGHT_SLEEP).
    WakeReason sleep_cycle(bool ble_connected, bool alert_active, uint32_t sleep_ms, uint64_t& slept_ms_out);

    // Track awake time for live sleep-residency telemetry in DIAG STATUS.
    void record_awake_ms(uint64_t awake_ms);
    uint8_t sleep_percent() const;
    bool auto_pm_active() const { return auto_pm_active_; }
    uint32_t cpu_freq_mhz() const { return cpu_freq_mhz_; }

    // PM lock hooks passed to EmergencyWifiFallback (no-op when auto-PM is disabled).
    static void acquire_wifi_pm_lock();
    static void release_wifi_pm_lock();

private:
    bool auto_pm_active_ = false;
    bool gpio_wake_pending_release_ = false;
    uint32_t cpu_freq_mhz_ = 0;
    uint64_t total_awake_ms_ = 0;
    uint64_t total_sleep_ms_ = 0;
};

}  // namespace dc_power_mgr

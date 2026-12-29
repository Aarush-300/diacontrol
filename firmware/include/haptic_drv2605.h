#pragma once
#include <stdint.h>

namespace dc_haptic {

// DRV2605 / DRV2605L haptic controller (default, I2C 0x5A) with optional
// #ifdef USE_LEGACY_MOSFET_HAPTIC bench fallback. Enforces an unbypassable
// 30,500 ms monotonic hard watchdog across an entire alert haptic session.
class HapticController {
public:
    bool begin();

    // Service haptic state machine on every alert tick and prior to any re-trigger.
    // Returns true on the edge when the 30,500 ms hard watchdog trips.
    bool update(bool alert_active, bool want_pulse_on, uint64_t now_mono_ms);

    // Immediately halt output and place DRV2605 into low-power standby (MODE=0x40).
    void stop_and_standby();

    // Pre-sleep hook: guarantees standby / motor-off state.
    void enter_sleep();

    bool is_ready() const { return ready_; }
    bool is_pulsing() const { return pulsing_; }
    bool is_watchdog_tripped() const { return watchdog_tripped_; }
    bool is_using_lra() const { return using_lra_; }
    uint32_t watchdog_trip_count() const { return watchdog_trips_; }

private:
    bool write_reg(uint8_t reg, uint8_t val);
    bool read_reg(uint8_t reg, uint8_t& val);
    bool trigger_waveform(uint8_t effect_id);

    bool ready_ = false;
    bool using_lra_ = false;
    bool pulsing_ = false;
    bool session_active_ = false;
    bool watchdog_tripped_ = false;
    uint64_t session_start_ms_ = 0;
    uint32_t watchdog_trips_ = 0;
};

}  // namespace dc_haptic

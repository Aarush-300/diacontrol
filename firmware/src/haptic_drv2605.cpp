#include "haptic_drv2605.h"
#include "board_config.h"
#include "power_config.h"
#include <Arduino.h>
#include <Wire.h>

namespace dc_haptic {

namespace {
// TI DRV2605 / DRV2605L register map (direct Wire.h to match sensors.cpp & avoid I2C clock resets)
constexpr uint8_t REG_STATUS = 0x00;
constexpr uint8_t REG_MODE = 0x01;
constexpr uint8_t REG_RTPIN = 0x02;
constexpr uint8_t REG_LIBRARY = 0x03;
constexpr uint8_t REG_WAVESEQ1 = 0x04;
constexpr uint8_t REG_WAVESEQ2 = 0x05;
constexpr uint8_t REG_GO = 0x0C;
constexpr uint8_t REG_OVERDRIVE = 0x0D;
constexpr uint8_t REG_SUSTAINPOS = 0x0E;
constexpr uint8_t REG_SUSTAINNEG = 0x0F;
constexpr uint8_t REG_BREAK = 0x10;
constexpr uint8_t REG_AUDIOMAX = 0x13;
constexpr uint8_t REG_FEEDBACK = 0x1A;
constexpr uint8_t REG_CONTROL3 = 0x1D;

constexpr uint8_t MODE_INTTRIG = 0x00;
constexpr uint8_t MODE_STANDBY = 0x40;  // Bit 6: low-power standby (~microamp draw)
constexpr uint8_t EFFECT_BUZZ_100 = 47; // Distinct tactile warning buzz
}  // namespace

bool HapticController::write_reg(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(dc_board::DRV2605_ADDR);
    Wire.write(reg);
    Wire.write(val);
    return Wire.endTransmission(true) == 0;
}

bool HapticController::read_reg(uint8_t reg, uint8_t& val) {
    Wire.beginTransmission(dc_board::DRV2605_ADDR);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0) {
        return false;
    }
    if (Wire.requestFrom(static_cast<int>(dc_board::DRV2605_ADDR), 1, 1) != 1) {
        return false;
    }
    val = static_cast<uint8_t>(Wire.read());
    return true;
}

bool HapticController::begin() {
    pulsing_ = false;
    session_active_ = false;
    watchdog_tripped_ = false;

#ifdef USE_LEGACY_MOSFET_HAPTIC
    pinMode(dc_board::PIN_MOTOR_DRV, OUTPUT);
    digitalWrite(dc_board::PIN_MOTOR_DRV, LOW);
    ready_ = true;
    using_lra_ = false;
    return true;
#else
    using_lra_ = (DRV2605_USE_LRA != 0);

    uint8_t status = 0;
    if (!read_reg(REG_STATUS, status)) {
        ready_ = false;
        return false;
    }

    // Wake from standby into internal-trigger mode for configuration
    if (!write_reg(REG_MODE, MODE_INTTRIG)) {
        ready_ = false;
        return false;
    }
    write_reg(REG_RTPIN, 0x00);
    write_reg(REG_WAVESEQ1, EFFECT_BUZZ_100);
    write_reg(REG_WAVESEQ2, 0x00);  // End of sequence
    write_reg(REG_OVERDRIVE, 0x00);
    write_reg(REG_SUSTAINPOS, 0x00);
    write_reg(REG_SUSTAINNEG, 0x00);
    write_reg(REG_BREAK, 0x00);
    write_reg(REG_AUDIOMAX, 0x64);

    // Select actuator type via FEEDBACK bit 7 (N_ERM_LRA) and matching ROM library
    uint8_t fb = 0;
    read_reg(REG_FEEDBACK, fb);
    uint8_t ctrl3 = 0;
    read_reg(REG_CONTROL3, ctrl3);

    if (using_lra_) {
        write_reg(REG_FEEDBACK, static_cast<uint8_t>(fb | 0x80));   // useLRA()
        write_reg(REG_CONTROL3, static_cast<uint8_t>(ctrl3 & ~0x01));
        write_reg(REG_LIBRARY, 6);                                  // LRA ROM library
    } else {
        write_reg(REG_FEEDBACK, static_cast<uint8_t>(fb & ~0x80));  // useERM()
        write_reg(REG_CONTROL3, static_cast<uint8_t>(ctrl3 | 0x20));// ERM open-loop
        write_reg(REG_LIBRARY, 1);                                  // TS2200 ERM library A
    }

    // Place immediately into standby until an alert actually fires
    write_reg(REG_GO, 0x00);
    write_reg(REG_MODE, MODE_STANDBY);
    ready_ = true;
    return true;
#endif
}

bool HapticController::trigger_waveform(uint8_t effect_id) {
#ifdef USE_LEGACY_MOSFET_HAPTIC
    (void)effect_id;
    digitalWrite(dc_board::PIN_MOTOR_DRV, HIGH);
    pulsing_ = true;
    return true;
#else
    if (!ready_) {
        return false;
    }
    // Exit standby -> load effect + terminator -> GO
    if (!write_reg(REG_MODE, MODE_INTTRIG)) return false;
    if (!write_reg(REG_WAVESEQ1, effect_id)) return false;
    if (!write_reg(REG_WAVESEQ2, 0x00)) return false;
    if (!write_reg(REG_GO, 0x01)) return false;
    pulsing_ = true;
    return true;
#endif
}

void HapticController::stop_and_standby() {
#ifdef USE_LEGACY_MOSFET_HAPTIC
    digitalWrite(dc_board::PIN_MOTOR_DRV, LOW);
#else
    if (ready_) {
        // Attempt stop & standby even after transient I2C errors; latch cleared regardless.
        write_reg(REG_GO, 0x00);
        write_reg(REG_MODE, MODE_STANDBY);
    }
#endif
    pulsing_ = false;
}

void HapticController::enter_sleep() {
    stop_and_standby();
}

bool HapticController::update(bool alert_active, bool want_pulse_on, uint64_t now_mono_ms) {
    if (!alert_active) {
        if (pulsing_) {
            stop_and_standby();
        }
        session_active_ = false;
        watchdog_tripped_ = false;
        return false;
    }

    if (!session_active_) {
        session_active_ = true;
        session_start_ms_ = now_mono_ms;
    }

    // Hard 30,500 ms monotonic watchdog: cannot be bypassed by pulsing gaps or I2C failures.
    uint64_t elapsed_ms = (now_mono_ms >= session_start_ms_) ? (now_mono_ms - session_start_ms_) : 0ULL;
    if (watchdog_tripped_ || elapsed_ms >= dc_power::HAPTIC_HARD_WATCHDOG_MS) {
        stop_and_standby();
        if (!watchdog_tripped_) {
            watchdog_tripped_ = true;
            ++watchdog_trips_;
            return true;
        }
        return false;
    }

    if (want_pulse_on && !pulsing_) {
        trigger_waveform(EFFECT_BUZZ_100);
    } else if (!want_pulse_on && pulsing_) {
        stop_and_standby();
    }
    return false;
}

}  // namespace dc_haptic

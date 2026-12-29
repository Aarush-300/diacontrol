#pragma once
#include <stdint.h>
#include "feature_pipeline.h"

namespace dc_sensors {

struct SensorStatus {
    bool mpu6050_ready;
    uint8_t mpu6050_addr;
    bool max30102_ready;
    uint8_t max30102_addr;
    bool sensors_sleeping;
    uint8_t active_quality_flags;
    uint32_t i2c_errors;
    uint32_t fifo_overruns;
    float last_hr_bpm;
    float last_acc_enmo_g;
};

class HardwareSensors {
public:
    bool begin();

    // Enforce 400 kHz I2C clock AFTER all peripheral .begin() calls (incl. DRV2605) and post-wake.
    void ensure_fast_i2c() const;

    // Power-management lifecycle wrappers for duty-cycled sensing.
    void enter_sleep();
    void exit_sleep(uint64_t now_mono_ms);

    // Individual peripheral controls.
    void ppg_sleep();
    void ppg_wake();
    void clear_max30102_fifo();
    void imu_sleep();
    void imu_wake(uint64_t now_mono_ms);

    // Clear PPG DC blocker, peak tracker, and 1s accumulators so sleep gaps never inject transients.
    void reset_optical_tracker();

    // Poll at 50 Hz (non-blocking). When motor_active is true, optical PPG is flagged
    // HAPTIC_INTERFERENCE and excluded from HR updates. When discard_sample is true
    // (during post-wake SENSOR_WARMUP_MS), FIFO/I2C data is drained and discarded.
    void poll_50hz(bool motor_active, bool discard_sample = false, uint64_t now_mono_ms = 0);

    // Finalize and reset the current 1-second aggregate (called once per 1000 ms during burst).
    dc_features::OneSecSample flush_1s_sample(uint64_t now_mono_ms = 0);

    // Read battery percentage [0..100], or 0xFF if voltage telemetry hardware is absent.
    uint8_t read_battery_percent() const;

    const SensorStatus& status() const { return status_; }

private:
    bool probe_mpu6050(uint8_t addr);
    bool init_mpu6050(uint8_t addr);
    bool read_mpu6050_accel_g(float& ax, float& ay, float& az);

    bool init_max30102();
    bool read_max30102_sample(uint32_t& ir, uint32_t& red, bool& fifo_overflow);

    SensorStatus status_{};

    // Sleep/wake settling state
    bool imu_awake_ = false;
    bool ppg_awake_ = false;
    uint64_t imu_wake_ms_ = 0;

    // 1-second accumulators
    float acc_enmo_sum_ = 0.0f;
    uint16_t acc_cnt_ = 0;
    uint8_t sec_quality_flags_ = 0;

    // Causal PPG peak detector for 50 Hz IR channel
    float dc_ir_ = 0.0f;
    float prev_ac_ = 0.0f;
    float prev2_ac_ = 0.0f;
    uint32_t sample_idx_ = 0;
    uint32_t last_peak_idx_ = 0;
    float hr_sum_1s_ = 0.0f;
    uint16_t hr_cnt_1s_ = 0;
    uint64_t last_valid_beat_ms_ = 0;
    bool prev_slope_pos_ = false;
};

}  // namespace dc_sensors

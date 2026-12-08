#pragma once
#include <stdint.h>
#include "feature_pipeline.h"

namespace dc_sensors {

struct SensorStatus {
    bool mpu6050_ready;
    uint8_t mpu6050_addr;
    bool max30102_ready;
    uint8_t max30102_addr;
    uint8_t active_quality_flags;
    uint32_t i2c_errors;
    uint32_t fifo_overruns;
    float last_hr_bpm;
    float last_acc_enmo_g;
};

class HardwareSensors {
public:
    bool begin();

    // Poll at 50 Hz (non-blocking). When motor_active is true, optical PPG is flagged
    // HAPTIC_INTERFERENCE and excluded from HR updates.
    void poll_50hz(bool motor_active);

    // Finalize and reset the current 1-second aggregate (called once per 1000 ms).
    dc_features::OneSecSample flush_1s_sample();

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

    // 1-second accumulators
    float acc_enmo_sum_ = 0.0f;
    uint16_t acc_cnt_ = 0;
    uint8_t sec_quality_flags_ = 0;

    // Simple causal PPG peak detector for 50 Hz IR channel
    float dc_ir_ = 0.0f;
    float prev_ac_ = 0.0f;
    float prev2_ac_ = 0.0f;
    uint32_t sample_idx_ = 0;
    uint32_t last_peak_idx_ = 0;
    float hr_sum_1s_ = 0.0f;
    uint16_t hr_cnt_1s_ = 0;
    uint32_t last_valid_beat_ms_ = 0;
    bool prev_slope_pos_ = false;
};

}  // namespace dc_sensors

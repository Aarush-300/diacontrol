#include "sensors.h"
#include "board_config.h"
#include "power_config.h"
#include "protocol_v1.h"
#include <Arduino.h>
#include <Wire.h>
#include <math.h>

namespace dc_sensors {

namespace {
// MPU6050 registers
constexpr uint8_t MPU_REG_PWR_MGMT_1 = 0x6B;
constexpr uint8_t MPU_REG_SMPLRT_DIV = 0x19;
constexpr uint8_t MPU_REG_CONFIG = 0x1A;
constexpr uint8_t MPU_REG_ACCEL_CONFIG = 0x1C;
constexpr uint8_t MPU_REG_ACCEL_XOUT_H = 0x3B;
constexpr uint8_t MPU_REG_WHO_AM_I = 0x75;
constexpr uint8_t MPU_PWR_SLEEP = 0x40;      // Bit 6: low-power sleep
constexpr uint8_t MPU_PWR_PLL_X = 0x01;      // Wake, PLL X gyro clock

// MAX30102 registers
constexpr uint8_t MAX_REG_FIFO_WR_PTR = 0x04;
constexpr uint8_t MAX_REG_OVF_COUNTER = 0x05;
constexpr uint8_t MAX_REG_FIFO_RD_PTR = 0x06;
constexpr uint8_t MAX_REG_FIFO_DATA = 0x07;
constexpr uint8_t MAX_REG_FIFO_CONFIG = 0x08;
constexpr uint8_t MAX_REG_MODE_CONFIG = 0x09;
constexpr uint8_t MAX_REG_SPO2_CONFIG = 0x0A;
constexpr uint8_t MAX_REG_LED1_PA = 0x0C;
constexpr uint8_t MAX_REG_LED2_PA = 0x0D;
constexpr uint8_t MAX_REG_PART_ID = 0xFF;
constexpr uint8_t MAX_MODE_SPO2 = 0x03;      // Red + IR
constexpr uint8_t MAX_MODE_SHDN = 0x80;      // Bit 7: power-down

bool i2c_write_reg(uint8_t addr, uint8_t reg, uint8_t val) {
    Wire.beginTransmission(addr);
    Wire.write(reg);
    Wire.write(val);
    return Wire.endTransmission(true) == 0;
}

bool i2c_read_bytes(uint8_t addr, uint8_t reg, uint8_t* buf, size_t len) {
    Wire.beginTransmission(addr);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0) {
        return false;
    }
    size_t got = Wire.requestFrom(static_cast<int>(addr), static_cast<int>(len), static_cast<int>(true));
    if (got != len) {
        return false;
    }
    for (size_t i = 0; i < len; ++i) {
        buf[i] = static_cast<uint8_t>(Wire.read());
    }
    return true;
}
}  // namespace

void HardwareSensors::ensure_fast_i2c() const {
    Wire.setClock(dc_power::I2C_FAST_CLOCK_HZ);
}

bool HardwareSensors::begin() {
    Wire.begin(dc_board::PIN_I2C_SDA, dc_board::PIN_I2C_SCL, dc_power::I2C_FAST_CLOCK_HZ);
    Wire.setTimeOut(20);

    status_ = SensorStatus{};
    if (probe_mpu6050(dc_board::MPU6050_ADDR_PRIMARY)) {
        status_.mpu6050_ready = init_mpu6050(dc_board::MPU6050_ADDR_PRIMARY);
        status_.mpu6050_addr = dc_board::MPU6050_ADDR_PRIMARY;
    } else if (probe_mpu6050(dc_board::MPU6050_ADDR_ALT)) {
        status_.mpu6050_ready = init_mpu6050(dc_board::MPU6050_ADDR_ALT);
        status_.mpu6050_addr = dc_board::MPU6050_ADDR_ALT;
    }
    imu_awake_ = status_.mpu6050_ready;

    status_.max30102_ready = init_max30102();
    if (status_.max30102_ready) {
        status_.max30102_addr = dc_board::MAX30102_ADDR;
    }
    ppg_awake_ = status_.max30102_ready;
    status_.sensors_sleeping = false;
    reset_optical_tracker();
    return status_.mpu6050_ready && status_.max30102_ready;
}

void HardwareSensors::clear_max30102_fifo() {
    if (!status_.max30102_ready) return;
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_FIFO_WR_PTR, 0x00);
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_OVF_COUNTER, 0x00);
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_FIFO_RD_PTR, 0x00);
}

void HardwareSensors::ppg_sleep() {
    if (!status_.max30102_ready) return;
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_MODE_CONFIG, MAX_MODE_SHDN | MAX_MODE_SPO2);
    ppg_awake_ = false;
}

void HardwareSensors::ppg_wake() {
    if (!status_.max30102_ready) return;
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_MODE_CONFIG, MAX_MODE_SPO2);
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_LED1_PA, dc_power::MAX30102_LED_BRIGHTNESS);
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_LED2_PA, dc_power::MAX30102_LED_BRIGHTNESS);
    clear_max30102_fifo();
    ppg_awake_ = true;
}

void HardwareSensors::imu_sleep() {
    if (!status_.mpu6050_ready) return;
    i2c_write_reg(status_.mpu6050_addr, MPU_REG_PWR_MGMT_1, MPU_PWR_SLEEP);
    imu_awake_ = false;
}

void HardwareSensors::imu_wake(uint64_t now_mono_ms) {
    if (!status_.mpu6050_ready) return;
    i2c_write_reg(status_.mpu6050_addr, MPU_REG_PWR_MGMT_1, MPU_PWR_PLL_X);
    imu_wake_ms_ = now_mono_ms;
    imu_awake_ = true;
}

void HardwareSensors::reset_optical_tracker() {
    dc_ir_ = 0.0f;
    prev_ac_ = 0.0f;
    prev2_ac_ = 0.0f;
    sample_idx_ = 0;
    last_peak_idx_ = 0;
    prev_slope_pos_ = false;
    last_valid_beat_ms_ = 0;
    acc_enmo_sum_ = 0.0f;
    acc_cnt_ = 0;
    hr_sum_1s_ = 0.0f;
    hr_cnt_1s_ = 0;
    sec_quality_flags_ = 0;
}

void HardwareSensors::enter_sleep() {
    ppg_sleep();
    imu_sleep();
    status_.sensors_sleeping = true;
}

void HardwareSensors::exit_sleep(uint64_t now_mono_ms) {
    ensure_fast_i2c();
    imu_wake(now_mono_ms);
    ppg_wake();
    reset_optical_tracker();
    status_.sensors_sleeping = false;
}

bool HardwareSensors::probe_mpu6050(uint8_t addr) {
    uint8_t who = 0;
    if (!i2c_read_bytes(addr, MPU_REG_WHO_AM_I, &who, 1)) {
        return false;
    }
    return who == 0x68 || who == 0x70 || who == 0x71;
}

bool HardwareSensors::init_mpu6050(uint8_t addr) {
    if (!i2c_write_reg(addr, MPU_REG_PWR_MGMT_1, MPU_PWR_PLL_X)) return false;
    delay(dc_power::MPU6050_WAKE_SETTLE_MS);
    if (!i2c_write_reg(addr, MPU_REG_SMPLRT_DIV, 19)) return false;    // 1kHz / (1 + 19) = 50 Hz
    if (!i2c_write_reg(addr, MPU_REG_CONFIG, 0x03)) return false;      // ~44 Hz DLPF
    if (!i2c_write_reg(addr, MPU_REG_ACCEL_CONFIG, 0x00)) return false;// +/- 2g (16384 LSB/g)
    return true;
}

bool HardwareSensors::read_mpu6050_accel_g(float& ax, float& ay, float& az) {
    uint8_t buf[6] = {0};
    if (!i2c_read_bytes(status_.mpu6050_addr, MPU_REG_ACCEL_XOUT_H, buf, 6)) {
        ++status_.i2c_errors;
        return false;
    }
    int16_t rx = static_cast<int16_t>((buf[0] << 8) | buf[1]);
    int16_t ry = static_cast<int16_t>((buf[2] << 8) | buf[3]);
    int16_t rz = static_cast<int16_t>((buf[4] << 8) | buf[5]);
    ax = static_cast<float>(rx) / 16384.0f;
    ay = static_cast<float>(ry) / 16384.0f;
    az = static_cast<float>(rz) / 16384.0f;
    return true;
}

bool HardwareSensors::init_max30102() {
    uint8_t part_id = 0;
    if (!i2c_read_bytes(dc_board::MAX30102_ADDR, MAX_REG_PART_ID, &part_id, 1) || part_id != 0x15) {
        return false;
    }
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_MODE_CONFIG, 0x40);  // Reset
    delay(10);
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_FIFO_WR_PTR, 0x00);
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_OVF_COUNTER, 0x00);
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_FIFO_RD_PTR, 0x00);
    // Sample avg=4 (0x40), rollover enabled (0x10), almost-full=17 (0x0F) -> 0x5F
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_FIFO_CONFIG, 0x5F);
    // SpO2 mode (Red + IR): 0x03
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_MODE_CONFIG, MAX_MODE_SPO2);
    // ADC range 4096nA (0x20), 200Hz internal -> 50Hz after 4x avg (0x08), 411us PW (0x03) -> 0x2B
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_SPO2_CONFIG, 0x2B);
    // Low-power LED current (0x1F, ~6.2-6.4 mA) on both Red and IR channels
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_LED1_PA, dc_power::MAX30102_LED_BRIGHTNESS);
    i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_LED2_PA, dc_power::MAX30102_LED_BRIGHTNESS);
    return true;
}

bool HardwareSensors::read_max30102_sample(uint32_t& ir, uint32_t& red, bool& fifo_overflow) {
    uint8_t ovf = 0;
    if (i2c_read_bytes(dc_board::MAX30102_ADDR, MAX_REG_OVF_COUNTER, &ovf, 1) && ovf > 0) {
        fifo_overflow = true;
        ++status_.fifo_overruns;
        i2c_write_reg(dc_board::MAX30102_ADDR, MAX_REG_OVF_COUNTER, 0x00);
    } else {
        fifo_overflow = false;
    }
    uint8_t wr = 0, rd = 0;
    if (!i2c_read_bytes(dc_board::MAX30102_ADDR, MAX_REG_FIFO_WR_PTR, &wr, 1) ||
        !i2c_read_bytes(dc_board::MAX30102_ADDR, MAX_REG_FIFO_RD_PTR, &rd, 1)) {
        ++status_.i2c_errors;
        return false;
    }
    if (wr == rd) {
        return false;  // No new sample yet
    }
    uint8_t buf[6] = {0};
    if (!i2c_read_bytes(dc_board::MAX30102_ADDR, MAX_REG_FIFO_DATA, buf, 6)) {
        ++status_.i2c_errors;
        return false;
    }
    red = (static_cast<uint32_t>(buf[0] & 0x03) << 16) | (static_cast<uint32_t>(buf[1]) << 8) | buf[2];
    ir = (static_cast<uint32_t>(buf[3] & 0x03) << 16) | (static_cast<uint32_t>(buf[4]) << 8) | buf[5];
    return true;
}

void HardwareSensors::poll_50hz(bool motor_active, bool discard_sample, uint64_t now_mono_ms) {
    if (discard_sample) {
        // Drain settling samples from MAX30102 FIFO without feeding trackers or accumulators.
        if (status_.max30102_ready && ppg_awake_) {
            uint32_t ir = 0, red = 0;
            bool ovf = false;
            (void)read_max30102_sample(ir, red, ovf);
        }
        return;
    }

    ++sample_idx_;
    if (status_.mpu6050_ready && imu_awake_) {
        bool settled = (imu_wake_ms_ == 0) || (now_mono_ms >= imu_wake_ms_ + dc_power::MPU6050_WAKE_SETTLE_MS);
        if (settled) {
            float ax, ay, az;
            if (read_mpu6050_accel_g(ax, ay, az)) {
                float vm = sqrtf(ax * ax + ay * ay + az * az);
                float enmo_g = fabsf(vm - 1.0f);
                acc_enmo_sum_ += enmo_g;
                ++acc_cnt_;
                if (enmo_g > 1.25f) {
                    sec_quality_flags_ |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::EXCESSIVE_MOTION);
                }
            } else {
                sec_quality_flags_ |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::SENSOR_OFFLINE);
            }
        }
    } else {
        sec_quality_flags_ |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::SENSOR_OFFLINE);
    }

    if (motor_active) {
        sec_quality_flags_ |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::HAPTIC_INTERFERENCE);
        return;
    }

    if (!status_.max30102_ready || !ppg_awake_) {
        sec_quality_flags_ |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::SENSOR_OFFLINE);
        return;
    }

    uint32_t ir = 0, red = 0;
    bool ovf = false;
    if (read_max30102_sample(ir, red, ovf)) {
        if (ovf) {
            sec_quality_flags_ |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::FIFO_OVERRUN);
        }
        if (ir < 10000U) {
            sec_quality_flags_ |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::POOR_SKIN_CONTACT);
            return;
        }
        if (ir >= 260000U || red >= 260000U) {
            sec_quality_flags_ |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::OPTICAL_SATURATION);
            return;
        }

        // DC blocker + simple causal peak detector on 50 Hz IR photoplethysmogram
        float ir_f = static_cast<float>(ir);
        if (dc_ir_ <= 0.0f) dc_ir_ = ir_f;
        dc_ir_ = 0.95f * dc_ir_ + 0.05f * ir_f;
        float ac = ir_f - dc_ir_;

        bool slope_pos = (ac > prev_ac_);
        if (prev_slope_pos_ && !slope_pos && prev_ac_ > 15.0f) {
            uint32_t delta_samples = sample_idx_ - last_peak_idx_;
            // 30 bpm (100 samples) .. 210 bpm (14 samples) at 50 Hz
            if (last_peak_idx_ > 0 && delta_samples >= 14 && delta_samples <= 100) {
                float bpm = 60.0f * static_cast<float>(dc_board::SENSOR_SAMPLE_HZ) / static_cast<float>(delta_samples);
                if (bpm >= 30.0f && bpm <= 220.0f) {
                    hr_sum_1s_ += bpm;
                    ++hr_cnt_1s_;
                    status_.last_hr_bpm = bpm;
                    last_valid_beat_ms_ = now_mono_ms;
                }
            }
            last_peak_idx_ = sample_idx_;
        }
        prev_slope_pos_ = slope_pos;
        prev2_ac_ = prev_ac_;
        prev_ac_ = ac;
    }
}

dc_features::OneSecSample HardwareSensors::flush_1s_sample(uint64_t now_mono_ms) {
    dc_features::OneSecSample s{};
    if (acc_cnt_ > 0) {
        s.acc_enmo_g = acc_enmo_sum_ / static_cast<float>(acc_cnt_);
        s.acc_valid = true;
        status_.last_acc_enmo_g = s.acc_enmo_g;
    } else {
        s.acc_enmo_g = NAN;
        s.acc_valid = false;
    }

    if (hr_cnt_1s_ > 0) {
        s.hr_bpm = hr_sum_1s_ / static_cast<float>(hr_cnt_1s_);
        s.hr_valid = true;
    } else if (last_valid_beat_ms_ > 0 && now_mono_ms >= last_valid_beat_ms_ &&
               (now_mono_ms - last_valid_beat_ms_) < 2500ULL && sec_quality_flags_ == 0) {
        s.hr_bpm = status_.last_hr_bpm;
        s.hr_valid = true;
    } else {
        s.hr_bpm = NAN;
        s.hr_valid = false;
    }

    s.quality_flags = sec_quality_flags_;
    status_.active_quality_flags = sec_quality_flags_;

    acc_enmo_sum_ = 0.0f;
    acc_cnt_ = 0;
    hr_sum_1s_ = 0.0f;
    hr_cnt_1s_ = 0;
    sec_quality_flags_ = 0;
    return s;
}

uint8_t HardwareSensors::read_battery_percent() const {
    if (dc_board::PIN_VBAT_ADC < 0) {
        return 0xFF;  // Telemetry unavailable -> "unknown"
    }
    uint32_t mv = analogReadMilliVolts(dc_board::PIN_VBAT_ADC) * 2U;
    if (mv <= 3300U) return 0;
    if (mv >= 4200U) return 100;
    return static_cast<uint8_t>(((mv - 3300U) * 100U) / 900U);
}

}  // namespace dc_sensors

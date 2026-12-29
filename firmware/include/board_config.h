#pragma once
#include <stdint.h>
#include "power_config.h"

namespace dc_board {

#if defined(ARDUINO_XIAO_ESP32S3) || defined(CONFIG_IDF_TARGET_ESP32S3)
// Seeed Studio XIAO ESP32-S3 pin assignments
constexpr int PIN_I2C_SDA = 5;       // D4 / GPIO5
constexpr int PIN_I2C_SCL = 6;       // D5 / GPIO6
constexpr int PIN_CANCEL_BTN = 1;    // D0 / GPIO1 -> tactile button to GND with INPUT_PULLUP
#ifdef USE_LEGACY_MOSFET_HAPTIC
constexpr int PIN_MOTOR_DRV = 2;     // D1 / GPIO2 -> legacy MOSFET gate (disabled by default)
#endif
#else
// Classic ESP32 DevKit pin assignments
constexpr int PIN_I2C_SDA = 21;      // Default ESP32 SDA
constexpr int PIN_I2C_SCL = 22;      // Default ESP32 SCL
constexpr int PIN_CANCEL_BTN = 4;    // GPIO4 -> tactile button to GND with INPUT_PULLUP
#ifdef USE_LEGACY_MOSFET_HAPTIC
constexpr int PIN_MOTOR_DRV = 2;     // Optional legacy MOSFET bench pin (disabled by default)
#endif
#endif

constexpr uint32_t I2C_CLOCK_HZ = dc_power::I2C_FAST_CLOCK_HZ;

// Set to an actual ADC GPIO only when a hardware voltage divider is assembled.
// -1 reports "unknown" (0xFF) over BLE capabilities as required.
constexpr int PIN_VBAT_ADC = -1;

// Expected I2C addresses
constexpr uint8_t MPU6050_ADDR_PRIMARY = 0x68;
constexpr uint8_t MPU6050_ADDR_ALT = 0x69;
constexpr uint8_t MAX30102_ADDR = 0x57;
constexpr uint8_t DRV2605_ADDR = dc_power::DRV2605_I2C_ADDR;

// Acquisition and safety constants (re-exported from power_config.h)
constexpr uint16_t SENSOR_SAMPLE_HZ = dc_power::SENSING_SAMPLE_RATE_HZ;
constexpr uint32_t BTN_DEBOUNCE_MS = 35;
constexpr uint32_t MOTOR_PULSE_ON_MS = 450;
constexpr uint32_t MOTOR_PULSE_OFF_MS = 550;
constexpr uint32_t MOTOR_HARD_TIMEOUT_MS = dc_power::HAPTIC_HARD_WATCHDOG_MS;

}  // namespace dc_board

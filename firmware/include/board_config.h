#pragma once
#include <stdint.h>

namespace dc_board {

// Seeed Studio XIAO ESP32-S3 pin assignments (Section 4 specification)
constexpr int PIN_I2C_SDA = 5;       // D4 / GPIO5
constexpr int PIN_I2C_SCL = 6;       // D5 / GPIO6
constexpr uint32_t I2C_CLOCK_HZ = 400000;

constexpr int PIN_CANCEL_BTN = 1;    // D0 / GPIO1 -> tactile button to GND with INPUT_PULLUP
constexpr int PIN_MOTOR_DRV = 2;     // D1 / GPIO2 -> MOSFET/driver gate with pulldown + flyback

// Set to an actual ADC GPIO only when a hardware voltage divider is assembled.
// -1 reports "unknown" (0xFF) over BLE capabilities as required.
constexpr int PIN_VBAT_ADC = -1;

// Expected I2C addresses
constexpr uint8_t MPU6050_ADDR_PRIMARY = 0x68;
constexpr uint8_t MPU6050_ADDR_ALT = 0x69;
constexpr uint8_t MAX30102_ADDR = 0x57;

// Acquisition and safety constants
constexpr uint16_t SENSOR_SAMPLE_HZ = 50;
constexpr uint32_t BTN_DEBOUNCE_MS = 35;
constexpr uint32_t MOTOR_PULSE_ON_MS = 450;
constexpr uint32_t MOTOR_PULSE_OFF_MS = 550;
constexpr uint32_t MOTOR_HARD_TIMEOUT_MS = 30500;  // Independent safety shutoff

}  // namespace dc_board

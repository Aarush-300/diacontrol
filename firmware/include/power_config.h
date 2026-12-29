#pragma once
#include <stdint.h>

#if defined(ARDUINO_ARCH_ESP32)
#include <driver/gpio.h>
#endif

namespace dc_power {

// ---------------------------------------------------------------------------
// Duty-cycled sensing schedule (~5 s active after warm-up every 20 s sleep)
// ---------------------------------------------------------------------------
constexpr uint16_t SENSING_SAMPLE_RATE_HZ = 50;
constexpr uint32_t SENSING_SAMPLE_PERIOD_MS = 1000U / SENSING_SAMPLE_RATE_HZ;  // 20 ms
constexpr uint32_t SENSING_BURST_MS = 5000;    // 250 clean samples per burst
constexpr uint32_t SENSOR_WARMUP_MS = 500;     // Discard initial PPG/gyro settling samples
constexpr uint32_t SLEEP_INTERVAL_MS = 20000;  // Configurable: 15000..30000 ms

// ---------------------------------------------------------------------------
// Clocks, sensor power & haptic actuator constants
// ---------------------------------------------------------------------------
constexpr uint32_t CPU_ACTIVE_FREQ_MHZ = 80;
constexpr uint32_t CPU_MIN_FREQ_MHZ = 40;      // XTAL frequency for ESP32 / ESP32-S3 auto-PM
constexpr uint32_t I2C_FAST_CLOCK_HZ = 400000;

constexpr uint8_t MAX30102_LED_BRIGHTNESS = 0x1F;  // ~6.2-6.4 mA (Red & IR)
constexpr uint32_t MPU6050_WAKE_SETTLE_MS = 40;    // Min settling after sleep exit (35-50 ms)

constexpr uint8_t DRV2605_I2C_ADDR = 0x5A;
constexpr uint32_t HAPTIC_HARD_WATCHDOG_MS = 30500;

// Compile-time actuator selector: 0 = ERM (default), 1 = LRA
#ifndef DRV2605_USE_LRA
#define DRV2605_USE_LRA 0
#endif

// ---------------------------------------------------------------------------
// BLE advertising & connection interval tuning (100-200 ms target)
// ---------------------------------------------------------------------------
constexpr uint16_t BLE_ADV_INTERVAL_MIN = 160;   // 160 * 0.625 ms = 100 ms
constexpr uint16_t BLE_ADV_INTERVAL_MAX = 320;   // 320 * 0.625 ms = 200 ms
constexpr uint16_t BLE_CONN_INTERVAL_MIN = 80;   //  80 * 1.25  ms = 100 ms
constexpr uint16_t BLE_CONN_INTERVAL_MAX = 160;  // 160 * 1.25  ms = 200 ms
constexpr uint16_t BLE_CONN_LATENCY = 0;
constexpr uint16_t BLE_CONN_SUP_TIMEOUT = 500;   // 500 * 10    ms = 5.0 s

// ---------------------------------------------------------------------------
// On-demand nocturnal emergency Wi-Fi fallback bounds
// ---------------------------------------------------------------------------
constexpr uint32_t EMERGENCY_WIFI_TIMEOUT_MS = 15000;
constexpr uint32_t BUTTON_ENROLL_HOLD_MS = 5000;
constexpr uint32_t ENROLL_WINDOW_MS = 60000;

// ---------------------------------------------------------------------------
// Board-conditional cancel button wake pin
// ---------------------------------------------------------------------------
#if defined(ARDUINO_ARCH_ESP32)
#if defined(ARDUINO_XIAO_ESP32S3) || defined(CONFIG_IDF_TARGET_ESP32S3)
constexpr gpio_num_t PIN_CANCEL_BTN_GPIO = GPIO_NUM_1;  // D0 on XIAO ESP32-S3
#else
constexpr gpio_num_t PIN_CANCEL_BTN_GPIO = GPIO_NUM_4;  // GPIO4 on classic ESP32
#endif
#endif

}  // namespace dc_power

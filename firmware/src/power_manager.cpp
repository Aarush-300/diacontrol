#include "power_manager.h"
#include "board_config.h"
#include "power_config.h"
#include <Arduino.h>
#include <driver/gpio.h>
#include <esp_idf_version.h>
#include <esp_pm.h>
#include <esp_sleep.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#if defined(CONFIG_PM_ENABLE) && defined(CONFIG_FREERTOS_USE_TICKLESS_IDLE)
#if ESP_IDF_VERSION_MAJOR < 5
#if defined(CONFIG_IDF_TARGET_ESP32S3)
#include <esp32s3/pm.h>
#elif defined(CONFIG_IDF_TARGET_ESP32)
#include <esp32/pm.h>
#endif
#endif
#define DC_AUTO_PM_AVAILABLE 1
#else
#define DC_AUTO_PM_AVAILABLE 0
#pragma message("DiaControl: CONFIG_PM_ENABLE / CONFIG_FREERTOS_USE_TICKLESS_IDLE disabled in precompiled Arduino-ESP32 SDK; manual Light Sleep handles disconnected mode and BLE-connected mode uses ulTaskNotifyTake without tickless CPU sleep. See firmware/sdkconfig.defaults.")
#endif

namespace dc_power_mgr {

namespace {
TaskHandle_t g_sensing_task = nullptr;
volatile bool g_btn_isr_flag = false;

#if DC_AUTO_PM_AVAILABLE
esp_pm_lock_handle_t g_wifi_pm_lock = nullptr;
#endif

void IRAM_ATTR cancel_btn_isr() {
    g_btn_isr_flag = true;
    BaseType_t hpw = pdFALSE;
    if (g_sensing_task != nullptr) {
        vTaskNotifyGiveFromISR(g_sensing_task, &hpw);
    }
    if (hpw == pdTRUE) {
        portYIELD_FROM_ISR();
    }
}
}  // namespace

uint64_t PowerManager::monotonic_ms() {
    return static_cast<uint64_t>(esp_timer_get_time() / 1000LL);
}

void PowerManager::init_cpu_and_pm() {
    g_sensing_task = xTaskGetCurrentTaskHandle();
    setCpuFrequencyMhz(dc_power::CPU_ACTIVE_FREQ_MHZ);
    cpu_freq_mhz_ = getCpuFrequencyMhz();

#if DC_AUTO_PM_AVAILABLE
#if ESP_IDF_VERSION_MAJOR >= 5
    esp_pm_config_t pm_cfg = {
        .max_freq_mhz = static_cast<int>(dc_power::CPU_ACTIVE_FREQ_MHZ),
        .min_freq_mhz = static_cast<int>(dc_power::CPU_MIN_FREQ_MHZ),
        .light_sleep_enable = true
    };
#elif defined(CONFIG_IDF_TARGET_ESP32S3)
    esp_pm_config_esp32s3_t pm_cfg = {
        .max_freq_mhz = static_cast<int>(dc_power::CPU_ACTIVE_FREQ_MHZ),
        .min_freq_mhz = static_cast<int>(dc_power::CPU_MIN_FREQ_MHZ),
        .light_sleep_enable = true
    };
#else
    esp_pm_config_esp32_t pm_cfg = {
        .max_freq_mhz = static_cast<int>(dc_power::CPU_ACTIVE_FREQ_MHZ),
        .min_freq_mhz = static_cast<int>(dc_power::CPU_MIN_FREQ_MHZ),
        .light_sleep_enable = true
    };
#endif
    if (esp_pm_configure(&pm_cfg) == ESP_OK) {
        auto_pm_active_ = true;
        esp_pm_lock_create(ESP_PM_CPU_FREQ_MAX, 0, "dc_emg_wifi", &g_wifi_pm_lock);
    } else {
        auto_pm_active_ = false;
    }
#else
    auto_pm_active_ = false;
#endif
}

void PowerManager::configure_cancel_button_wakeup() {
    g_sensing_task = xTaskGetCurrentTaskHandle();
    pinMode(dc_board::PIN_CANCEL_BTN, INPUT_PULLUP);
    attachInterrupt(digitalPinToInterrupt(dc_board::PIN_CANCEL_BTN), cancel_btn_isr, FALLING);
}

void PowerManager::service_button_release(bool button_pressed_now) {
    if (gpio_wake_pending_release_ && !button_pressed_now) {
        gpio_wake_pending_release_ = false;
        // Restore falling-edge ISR trigger after Light Sleep level wake was disabled.
        gpio_set_intr_type(dc_power::PIN_CANCEL_BTN_GPIO, GPIO_INTR_NEGEDGE);
    }
}

bool PowerManager::consume_button_isr_flag() {
    if (g_btn_isr_flag) {
        g_btn_isr_flag = false;
        return true;
    }
    return false;
}

WakeReason PowerManager::sleep_cycle(
    bool ble_connected,
    bool alert_active,
    uint32_t sleep_ms,
    uint64_t& slept_ms_out
) {
    slept_ms_out = 0;
    if (alert_active) {
        return WakeReason::SKIPPED_ALERT_ACTIVE;
    }

    // Do not arm low-level wake while button is physically held LOW (avoids wake storm).
    if (digitalRead(dc_board::PIN_CANCEL_BTN) == LOW) {
        return WakeReason::SKIPPED_BUTTON_HELD;
    }

    uint64_t t0 = monotonic_ms();

#if defined(DIACONTROL_DISABLE_LIGHT_SLEEP)
    // Bench debug escape hatch: keeps USB-CDC serial alive on XIAO ESP32-S3.
    (void)ble_connected;
    uint32_t notified = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(sleep_ms));
    slept_ms_out = monotonic_ms() - t0;
    total_sleep_ms_ += slept_ms_out;
    return (notified > 0 || g_btn_isr_flag) ? WakeReason::BUTTON_GPIO : WakeReason::TIMER;
#else
    if (ble_connected) {
        // Coexistence-safe path: keep BLE link alive (never call manual esp_light_sleep_start()
        // while connected). Auto-PM + tickless idle sleeps the CPU between BLE events when enabled.
        uint32_t notified = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(sleep_ms));
        slept_ms_out = monotonic_ms() - t0;
        total_sleep_ms_ += slept_ms_out;
        return (notified > 0 || g_btn_isr_flag) ? WakeReason::BUTTON_GPIO : WakeReason::TIMER;
    }

    // Disconnected / standalone path: manual Light Sleep with level-triggered GPIO wake.
    gpio_sleep_set_direction(dc_power::PIN_CANCEL_BTN_GPIO, GPIO_MODE_INPUT);
    gpio_sleep_set_pull_mode(dc_power::PIN_CANCEL_BTN_GPIO, GPIO_PULLUP_ONLY);
    gpio_wakeup_enable(dc_power::PIN_CANCEL_BTN_GPIO, GPIO_INTR_LOW_LEVEL);
    esp_sleep_enable_gpio_wakeup();
    esp_sleep_enable_timer_wakeup(static_cast<uint64_t>(sleep_ms) * 1000ULL);
    Serial.flush();

    esp_err_t err = esp_light_sleep_start();
    uint64_t t1 = monotonic_ms();
    slept_ms_out = (t1 >= t0) ? (t1 - t0) : 0ULL;
    total_sleep_ms_ += slept_ms_out;

    esp_sleep_wakeup_cause_t cause = esp_sleep_get_wakeup_cause();
    // Always disable Light Sleep level wakeup upon exit and manage edge ISR safely.
    gpio_wakeup_disable(dc_power::PIN_CANCEL_BTN_GPIO);
    if (err == ESP_OK && cause == ESP_SLEEP_WAKEUP_GPIO) {
        // Hold off edge ISR re-arm until button release / debounce completes.
        gpio_wake_pending_release_ = true;
        g_btn_isr_flag = true;
        return WakeReason::BUTTON_GPIO;
    }
    gpio_set_intr_type(dc_power::PIN_CANCEL_BTN_GPIO, GPIO_INTR_NEGEDGE);
    if (g_btn_isr_flag) {
        return WakeReason::BUTTON_GPIO;
    }
    return WakeReason::TIMER;
#endif
}

void PowerManager::record_awake_ms(uint64_t awake_ms) {
    total_awake_ms_ += awake_ms;
}

uint8_t PowerManager::sleep_percent() const {
    uint64_t total = total_awake_ms_ + total_sleep_ms_;
    if (total == 0) return 0;
    return static_cast<uint8_t>((total_sleep_ms_ * 100ULL) / total);
}

void PowerManager::acquire_wifi_pm_lock() {
#if DC_AUTO_PM_AVAILABLE
    if (g_wifi_pm_lock != nullptr) {
        esp_pm_lock_acquire(g_wifi_pm_lock);
    }
#endif
}

void PowerManager::release_wifi_pm_lock() {
#if DC_AUTO_PM_AVAILABLE
    if (g_wifi_pm_lock != nullptr) {
        esp_pm_lock_release(g_wifi_pm_lock);
    }
#endif
}

}  // namespace dc_power_mgr

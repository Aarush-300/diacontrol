# DiaControl Power Optimization & Firmware Cleanup Plan (Antigravity / Helium xHigh)

> **Workspace Discovery Note:** Before applying edits, execute **Phase 0** to map the exact file paths, build system, and libraries in the local clone of `https://github.com/Aarush-300/diacontrol`.

## Objective & Architecture Constraints
Refactor the DiaControl ESP32 / XIAO ESP32-S3 firmware from continuous 50 Hz polling into a duty-cycled, low-power wearable architecture targeting ~75–85% MCU sleep residency without breaking cancel-button responsiveness, PPG/IMU signal quality, `CgmReplayAdapter` BLE streaming, or emergency escalation.

| Parameter | Target Value | Notes / Guardrails |
| :--- | :--- | :--- |
| Sensing Duty Cycle | ~5 s active burst every 15–30 s | Configurable via `config.h` constants; discard sensor warm-up samples before inference |
| Active CPU Clock | `80 MHz` | Minimum safe clock for active BLE/Wi-Fi on ESP32 & ESP32-S3 |
| I²C Bus Clock | `400 kHz` (`400000`) | Must be called **after** all sensor `.begin()` calls |
| MAX30102 LED Current | `0x1F` (~6.2–6.4 mA) | Shut down between bursts; clear FIFO on wake |
| MPU-6050 Idle State | Sleep enabled (`true`) | Wait ~35–50 ms after wake before reading gyro |
| Haptic Driver | DRV2605 @ I²C `0x5A` | Replaces raw MOSFET on `D1`/`GPIO2`; 30,500 ms hard watchdog |
| Cancel Button Wake | `GPIO 4` (ESP32) / `D0` (XIAO ESP32-S3) | Level-triggered wake + retained pull-up during Light Sleep |
| BLE Intervals | `100–200 ms` | Adv: `160–320` (0.625 ms units); Conn: `80–160` (1.25 ms units) |
| Wi-Fi Policy | Off at boot (`WIFI_OFF`) | On-demand bring-up **only** for unacknowledged nocturnal emergency |

---

## Phase 0: Repository Audit & Symbol Mapping (Read-Only)
Before modifying any files, inspect the repository and record the exact answers to these checks:

1. **Build System & Framework:** Inspect `platformio.ini`, `CMakeLists.txt`, `sdkconfig*`, or `.ino` sketch layout. Determine whether the firmware uses pure Arduino-ESP32, ESP-IDF, or PlatformIO hybrid (`arduino` + `espidf`), and whether `CONFIG_PM_ENABLE` and `CONFIG_FREERTOS_USE_TICKLESS_IDLE` are enabled in the active SDK configuration.
2. **Board Targets & Pin Definitions:** Locate board headers / pin configs for standard ESP32 vs. Seeed XIAO ESP32-S3 (confirm `D0` resolves to `GPIO1` and legacy haptic MOSFET was `D1`/`GPIO2`).
3. **Existing Sensor & Radio Libraries:** Identify the exact libraries in use:
   * MAX30102 (e.g., `SparkFun MAX3010x` vs. custom driver)
   * MPU-6050 (e.g., `Adafruit_MPU6050` using `enableSleep()` vs. `I2Cdev` using `setSleepEnabled()`)
   * BLE stack (`NimBLE-Arduino` vs. `ESP32 BLE Arduino` / Bluedroid) and `CgmReplayAdapter` streaming code (including any companion Android app BLE connection priority requests)
   * Haptic alert state machine and existing 30,500 ms watchdog logic
4. **Signal Processing / TinyML Windowing:** Inspect the 50 Hz sampling buffer, PPG/HRV feature extractor, and TinyML model input shape. Verify whether the model expects a continuous sliding window (>5 s) or discrete 5 s windows, and check whether `millis()` vs. `esp_timer_get_time()` is used for timestamps.

---

## Phase 1: Configuration, Board Pinout & Dependency Alignment
1. **Add DRV2605 Dependency:** Add `adafruit/Adafruit DRV2605 Library` (or equivalent pinned version matching the repo's dependency style) to `platformio.ini` / `library.json`.
2. **Centralize Power & Hardware Constants (`power_config.h` or existing `config.h`):**
   * Board-conditional cancel button pin:
     ```cpp
     #if defined(ARDUINO_XIAO_ESP32S3) || defined(CONFIG_IDF_TARGET_ESP32S3)
       constexpr gpio_num_t PIN_CANCEL_BTN = static_cast<gpio_num_t>(D0); // GPIO1 on XIAO ESP32-S3
     #else
       constexpr gpio_num_t PIN_CANCEL_BTN = GPIO_NUM_4;
     #endif
     ```
   * Timing & duty-cycle constants:
     * `SENSING_SAMPLE_RATE_HZ = 50`
     * `SENSING_BURST_MS = 5000` (250 clean samples)
     * `SENSOR_WARMUP_MS = 500` (discard initial PPG/gyro settling samples after wake)
     * `SLEEP_INTERVAL_MS = 20000` (configurable within `15000`–`30000`)
   * Peripheral & power constants:
     * `CPU_ACTIVE_FREQ_MHZ = 80`
     * `I2C_FAST_CLOCK_HZ = 400000`
     * `MAX30102_LED_BRIGHTNESS = 0x1F`
     * `DRV2605_I2C_ADDR = 0x5A`
     * `HAPTIC_HARD_WATCHDOG_MS = 30500`
     * Compile-time actuator selector: `#define DRV2605_USE_LRA 0` (defaults to `useERM()`, switchable to `useLRA()` via build flag).
     * Debug escape hatch: `#ifdef DIACONTROL_DISABLE_LIGHT_SLEEP` to keep USB-CDC serial alive on XIAO ESP32-S3 during bench debugging.
3. **Remove Legacy MOSFET Pin Drive:** Remove direct `pinMode`/`digitalWrite`/`ledcWrite` calls on `D1`/`GPIO2` for haptics (or isolate behind `#ifdef USE_LEGACY_MOSFET_HAPTIC` if backward bench compatibility is needed).

---

## Phase 2: CPU Frequency Scaling & Fast I²C Bus
1. **CPU Scaling in `setup()`:**
   * Call `setCpuFrequencyMhz(CPU_ACTIVE_FREQ_MHZ);` (`80` MHz) early in `setup()`.
   * Confirm any peripherals relying on APB clock (UART baud, timers, PWM if any remain) initialize cleanly at 80 MHz.
2. **Fast-Mode I²C (`400 kHz`):**
   * Initialize `Wire.begin(...)` once with board SDA/SCL pins.
   * Initialize MAX30102, MPU-6050, and DRV2605.
   * **Important ordering:** Call `Wire.setClock(400000);` **after** all three `.begin()` calls complete, because SparkFun/Adafruit sensor `.begin()` routines frequently reset the I²C bus back to 100 kHz.
   * Add a helper `ensureFastI2C()` if any driver re-initializes the bus on wake.

---

## Phase 3: Peripheral Power Management & DRV2605 Migration
Create or update dedicated sensor/actuator wrappers with clean `enterSleep()` / `exitSleep()` lifecycle methods:

1. **MAX30102 Power Control:**
   * Update initialization to use `ledBrightness = 0x1F` (~6.4 mA). Explicitly set Red/IR pulse amplitudes to `0x1F` if configured individually.
   * `ppgSleep()`: Call `particleSensor.shutDown();`.
   * `ppgWake()`: Call `particleSensor.wakeUp();`, wait for optical/TIA settling, and call `particleSensor.clearFIFO();` so stale/saturated samples are discarded before the 5-second sensing burst begins.
2. **MPU-6050 Sleep Control:**
   * `imuSleep()`: Call `mpu.enableSleep(true);` (or `mpu.setSleepEnabled(true);` depending on the repo's MPU library).
   * `imuWake()`: Call `mpu.enableSleep(false);` and enforce a minimum `40 ms` startup settling delay (can overlap with the MAX30102 `SENSOR_WARMUP_MS` window) before reading accelerometer/gyro frames.
3. **DRV2605 Haptic Driver (`0x5A`) & Hard Watchdog:**
   * Replace the raw MOSFET controller with `Adafruit_DRV2605`:
     * On init: `drv.begin()`, select actuator (`drv.useLRA()` + `drv.selectLibrary(6)` if LRA, else `drv.useERM()` + `drv.selectLibrary(1)`), set `drv.setMode(DRV2605_MODE_INTTRIG)`.
     * Before triggering an effect: exit standby (`drv.setMode(DRV2605_MODE_INTTRIG)`), load waveform slot(s) terminated with `0`, call `drv.go()`.
     * On waveform completion, user cancel, or pre-sleep: call `drv.stop()`, then place the IC in low-power standby (`drv.writeRegister8(DRV2605_REG_MODE, 0x40)` — bit 6 standby) to guarantee microamp draw.
   * **Hard Haptic Watchdog (`30,500 ms`):**
     * Track haptic active start time using monotonic `esp_timer_get_time() / 1000` (safe across Light Sleep, unlike `millis()` if tick drift occurs).
     * Check elapsed duration on every alert tick and prior to any re-trigger. If `elapsed >= 30500`, force `drv.stop()`, force DRV2605 standby register `0x40`, clear the active haptic latch, log a watchdog trip event, and transition the alert state machine safely (e.g., escalate or halt without re-arming haptics).

---

## Phase 4: Radio, BLE Interval Tuning & Automatic PM vs. Manual Light Sleep
> **Critical ESP32 Coexistence Rule:** Calling manual `esp_light_sleep_start()` while a BLE connection is active halts the radio baseband and causes BLE supervision timeouts (breaking `CgmReplayAdapter` streaming and Android alerts). Implement the two-path sleep manager below so BLE stays alive when connected and manual Light Sleep engages when disconnected/standalone.

1. **Wi-Fi Off by Default + On-Demand Nocturnal Emergency Path:**
   * Remove all boot-time `WiFi.begin()` / `WiFi.mode(WIFI_STA)` / scan calls.
   * At boot, explicitly ensure Wi-Fi is off (`WiFi.mode(WIFI_OFF)` or omit Wi-Fi initialization entirely so the Wi-Fi driver never powers on).
   * Route standard telemetry, alerts, and GPS requests over BLE 5.0 to the paired Android device.
   * Encapsulate Wi-Fi inside an `EmergencyWifiFallback` module invoked **only** when the state machine enters `UNACKNOWLEDGED_NOCTURNAL_EMERGENCY`:
     1. Temporarily raise/hold PM lock (or pause Light Sleep).
     2. Connect Wi-Fi, dispatch the emergency payload with bounded retry timeout.
     3. Immediately tear down (`WiFi.disconnect(true, true); WiFi.mode(WIFI_OFF);`) on success, cancel, or timeout exhaustion.
2. **Relax BLE Advertising & Connection Intervals (`100–200 ms`):**
   * **Advertising:** Set `minInterval = 160` (100 ms) and `maxInterval = 320` (200 ms) (`0.625 ms` per unit).
   * **Connection Parameters:** On client connect, request parameter update (`minInterval = 80` / 100 ms, `maxInterval = 160` / 200 ms in `1.25 ms` units, `latency = 0` or `2`, `supervisionTimeout = 400`–`600` i.e. 4–6 s).
   * **Android Companion Check:** If the repo includes the Android app, inspect its `BluetoothGatt` code to ensure it does not force `requestConnectionPriority(CONNECTION_PRIORITY_HIGH)` (which overrides the peripheral's 100–200 ms interval back down to 11.25–15 ms). Switch it to `CONNECTION_PRIORITY_BALANCED` or `LOW_POWER` if appropriate.
3. **Automatic Power Management (`esp_pm_configure`) for Live BLE Links:**
   * Guard with `#if CONFIG_PM_ENABLE && CONFIG_FREERTOS_USE_TICKLESS_IDLE` (and enable these flags in `sdkconfig.defaults` / PlatformIO custom build if the project supports IDF config; if pure precompiled Arduino-ESP32 lacks them, log a compile-time `#pragma message` / build instruction rather than silently failing):
     ```cpp
     esp_pm_config_t pm_cfg = {
         .max_freq_mhz = 80,
         .min_freq_mhz = 40, // or XTAL freq (40 MHz on ESP32/ESP32-S3)
         .light_sleep_enable = true
     };
     ESP_ERROR_CHECK(esp_pm_configure(&pm_cfg));
     ```
   * Ensure BLE modem sleep is enabled in SDK config (`CONFIG_BT_LE_SLEEP_ENABLE=y` on ESP32-S3 / `CONFIG_BTDM_CTRL_MODEM_SLEEP=y` on ESP32).

---

## Phase 5: Duty-Cycled Sensing Loop & Instant Cancel-Button Wake-Up
Replace the continuous 50 Hz `loop()` with an explicit finite state machine (`WAKE_SENSORS` -> `WARMUP_DISCARD` -> `BURST_SAMPLE_50HZ` -> `RUN_INFERENCE_AND_BLE` -> `PREPARE_SLEEP` -> `SLEEPING` / `ALERT_ACTIVE`):

1. **Cancel-Button GPIO Wake-Up Setup:**
   * Configure `PIN_CANCEL_BTN` with `INPUT_PULLUP` (assuming active-LOW button; verify against Phase 0 schematic/code).
   * Attach a lightweight `IRAM_ATTR` ISR for active/auto-PM sleep wake that sets a volatile flag + triggers `vTaskNotifyGiveFromISR()` to abort sleep or cancel an active haptic alert immediately.
   * For manual `esp_light_sleep_start()` (when BLE is disconnected/idle):
     * Enable **level-triggered** wake (ESP32 Light Sleep does **not** support edge-triggered GPIO wakeup):
       ```cpp
       gpio_sleep_set_direction(PIN_CANCEL_BTN, GPIO_MODE_INPUT);
       gpio_sleep_set_pull_mode(PIN_CANCEL_BTN, GPIO_PULLUP_ONLY);
       gpio_wakeup_enable(PIN_CANCEL_BTN, GPIO_INTR_LOW_LEVEL);
       esp_sleep_enable_gpio_wakeup();
       ```
     * Set timer wake: `esp_sleep_enable_timer_wakeup((uint64_t)SLEEP_INTERVAL_MS * 1000ULL);`.
     * Flush serial logs before sleep (`Serial.flush()` / `uart_wait_tx_idle_polling`).
     * On wake, inspect `esp_sleep_get_wakeup_cause()`: if `ESP_SLEEP_WAKEUP_GPIO`, temporarily disable GPIO wakeup until button release (debounce) and dispatch the cancel/interaction handler immediately.
2. **Sleep Dispatcher Logic:**
   * **If an alert or haptic waveform is active:** Do **not** enter Light Sleep; service the haptic loop, cancel button, and 30,500 ms hard watchdog continuously until resolved.
   * **If BLE is connected (e.g., `CgmReplayAdapter` streaming) AND `esp_pm_configure` auto-light-sleep is active:** Shut down MAX30102, put MPU-6050 to sleep, ensure DRV2605 is in standby, and block the sensing task with `ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(SLEEP_INTERVAL_MS))`. FreeRTOS tickless idle automatically sleeps the CPU between BLE connection events while waking instantly on cancel-button ISR or incoming BLE/CGM notifications.
   * **If BLE is disconnected (or manual sleep mode is selected):** Shut down MAX30102, MPU-6050, DRV2605, stop/pause BLE advertising if configured for deep duty cycle, and call `esp_light_sleep_start()`.
3. **5-Second 50 Hz Burst & Feature/TinyML Alignment:**
   * Sample at strict 20 ms (`50 Hz`) cadence using `esp_timer_get_time()` or `vTaskDelayUntil()` for exactly `SENSING_BURST_MS` (250 clean samples) after discarding `SENSOR_WARMUP_MS`.
   * Reset or timestamp-gate any DC-removal/bandpass filter and sliding buffer so the 15–30 s sleep gap does not inject artificial step transients or corrupt heart-rate / movement variance calculations.

---

## Phase 6: Verification, Build Matrix & Regression Checklist
Execute and report results for every check before concluding:

1. **Compile Both Targets:** Build cleanly for both standard **ESP32** (`GPIO 4`) and **XIAO ESP32-S3** (`D0`), with zero new compiler warnings, verifying both ERM and LRA build flags.
2. **Static Safety & Logic Audit:**
   * Verify `Wire.setClock(400000)` executes **after** all `.begin()` calls.
   * Verify no code path leaves MAX30102 awake, MPU-6050 awake, or DRV2605 out of standby prior to entering sleep.
   * Verify no `WiFi.begin()` / `WiFi.scanNetworks()` runs outside the unacknowledged nocturnal emergency handler.
   * Verify the `30,500 ms` haptic watchdog is unreachable-to-bypass even if I²C reads fail or an alert loops indefinitely.
   * Verify Light Sleep GPIO wake uses `GPIO_INTR_LOW_LEVEL` (or `HIGH_LEVEL` if active-HIGH) with pull-up retention enabled.
3. **Unit / Bench Test Plan:**
   * **Duty-cycle current trace:** Confirm active ~5 s burst (80 MHz + MAX30102 @ `0x1F` + MPU-6050) vs. 15–30 s sleep valley (target ~75–85% sleep ratio; sub-mA standalone Light Sleep or low-mA BLE-connected auto-PM sleep).
   * **PPG signal check:** Verify clean wrist PPG peaks at `0x1F` after warm-up discard; confirm no FIFO garbage on first frame post-wake.
   * **Interrupt latency:** Press cancel button mid-sleep and mid-haptic-alert; confirm instant wake (<50 ms) and immediate `drv.stop()`.
   * **BLE stability:** Stream via `CgmReplayAdapter` across >=5 consecutive sleep/wake cycles and confirm zero disconnects and 100–200 ms negotiated connection interval.
   * **Watchdog & Emergency Wi-Fi test:** Simulate an unacknowledged nocturnal alert; verify haptics hard-stop at 30,500 ms, Wi-Fi spins up solely for the emergency transmission, and returns to `WIFI_OFF` afterward.
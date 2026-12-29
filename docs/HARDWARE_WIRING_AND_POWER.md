# Hardware Wiring, Power Assembly & Low-Power Firmware Architecture

## Target Hardware Bill of Materials
- **MCU / BLE Peripheral:** Seeed Studio XIAO ESP32-S3 (8 MB Flash, PSRAM, onboard BLE 5.0 antenna) — or classic **ESP32 DevKit** (`esp32dev`, 4 MB Flash) for bench prototyping
- **Motion Sensor:** 3.3 V-compatible MPU6050 3-axis accelerometer/gyro breakout (typical I²C address `0x68` or `0x69`)
- **Optical Pulse Sensor:** 3.3 V-compatible MAX30102 optical PPG breakout (I²C address `0x57`)
- **Haptic Driver & Actuator:** **TI DRV2605 / DRV2605L** haptic driver (`0x5A` on shared 3.3 V I²C bus) driving an ERM (default, `-DDRV2605_USE_LRA=0`, ROM library 1) or LRA (`-DDRV2605_USE_LRA=1`, ROM library 6) actuator. Legacy raw MOSFET drive on `D1 / GPIO2` is disabled by default and isolated behind `-DUSE_LEGACY_MOSFET_HAPTIC`.
- **Physical Cancel Button:** Tactile momentary switch (normally open) wired to `GND` using internal pull-up (`INPUT_PULLUP`, active LOW, level-triggered wake during Light Sleep)
- **Power Assembly:** Single-cell Li-Po with integrated protection circuit module (DW01A/FS8205A or equivalent overcharge/overdischarge/short protection), safe USB-C or dedicated charge IC path, insulated enclosure

## Pin Assignment (`firmware/include/board_config.h` & `power_config.h`)

| Function | XIAO ESP32-S3 (`seeed_xiao_esp32s3`) | Classic ESP32 (`esp32dev`) | Notes |
|---|---|---|---|
| I²C SDA | `D4 / GPIO5` | `GPIO21` | Shared 3.3 V bus (MPU6050, MAX30102, DRV2605); verify external pull-ups (4.7 kΩ) |
| I²C SCL | `D5 / GPIO6` | `GPIO22` | `400 kHz` (`Wire.setClock(400000)` enforced **after** all `.begin()` calls & post-wake) |
| Cancel Button | `D0 / GPIO1` | `GPIO4` | `INPUT_PULLUP`, active LOW; debounced (`35 ms`); `GPIO_INTR_LOW_LEVEL` Light Sleep wake + `IRAM_ATTR` falling-edge ISR |
| Haptic Driver | DRV2605 @ I²C `0x5A` | DRV2605 @ I²C `0x5A` | Default low-power standby (`MODE = 0x40`). Legacy MOSFET `D1 / GPIO2` only with `-DUSE_LEGACY_MOSFET_HAPTIC` |
| Battery ADC | Unset (`-1`) by default | Unset (`-1`) by default | Firmware reports `0xFF` (`unknown`) over BLE unless a voltage divider is fitted |

## Duty-Cycled Low-Power Architecture (`firmware/include/power_config.h`)
- **CPU Clock:** Scaled to `80 MHz` in `setup()` (`setCpuFrequencyMhz(80)`).
- **Duty Cycle:** `500 ms` warm-up discard (drains MAX30102 FIFO; covers `40 ms` MPU6050 wake settling) → `5,000 ms` active `50 Hz` burst (250 clean samples) → `20,000 ms` configurable sleep (`15,000`–`30,000 ms`), targeting ~78% sleep residency.
- **Sensor Power Control:**
  - **MAX30102:** Red/IR LED current set to `0x1F` (~6.2–6.4 mA); `MODE_CONFIG` shutdown bit (`0x80`) set during sleep; FIFO pointers cleared on wake; DC blocker & peak detector reset after sleep gaps.
  - **MPU6050:** `PWR_MGMT_1` SLEEP bit (`0x40`) enabled during sleep; `40 ms` wake settling enforced before accelerometer reads.
  - **DRV2605:** Kept in standby (`MODE = 0x40`) between pulses, on cancel, and before sleep; protected by an unbypassable **`30,500 ms` monotonic hard watchdog** (`esp_timer_get_time()`).
- **Radio & Sleep Coexistence:**
  - **BLE Intervals:** Advertising `100–200 ms` (`160–320` × 0.625 ms); connection `100–200 ms` (`80–160` × 1.25 ms), supervision timeout `5.0 s`; capabilities notify only on meaningful state change or burst completion.
  - **Wi-Fi Off by Default:** `WiFi.mode(WIFI_OFF)` at boot. `EmergencyWifiFallback` powers up Wi-Fi **only** on `UNACKNOWLEDGED_NOCTURNAL_EMERGENCY` and unconditionally returns to `WIFI_OFF` on success, cancel, or timeout.
  - **Two-Path Sleep:** Disconnected mode pauses advertising and calls `esp_light_sleep_start()` with level-triggered button wake and timer wake (disable via `-DDIACONTROL_DISABLE_LIGHT_SLEEP` during USB-CDC bench debugging). BLE-connected mode blocks via `ulTaskNotifyTake()` so the link stays alive without supervision timeouts; full automatic Light Sleep while BLE-connected requires `CONFIG_PM_ENABLE=y` and `CONFIG_FREERTOS_USE_TICKLESS_IDLE=y` (see `firmware/sdkconfig.defaults`, ignored by precompiled Arduino-ESP32 `espressif32@6.5.0` builds).

## Mechanical & Signal Integrity Requirements
1. **Optical contact:** Keep MAX30102 flush against dorsal/volar wrist skin with opaque light barrier to reduce ambient saturation.
2. **Haptic isolation:** Mount the actuator mechanically decoupled from the MAX30102 PCB; firmware additionally blanks PPG HR estimation while pulsing (`HAPTIC_INTERFERENCE`).
3. **Motor safety timeout:** Firmware enforces an independent `30,500 ms` monotonic hard watchdog across the entire alert haptic session even if I²C writes fail.
4. **Battery runtime policy:** Do not quote runtime from nominal mAh capacity alone; measure actual average current on the assembled PCB before stating operating hours.

## Verification via USB Service Diagnostics & Bench Test Plan
USB CDC (`115200` baud) is reserved strictly for flashing and diagnostics (pass `-DDIACONTROL_DISABLE_LIGHT_SLEEP` if keeping serial active during sleep testing):
- `DIAG STATUS`: prints JSON with `fw_rev`, `cpu_mhz`, `auto_pm`, `sleep_pct`, `mpu6050`, `max30102`, `drv2605`, `lra`, `sensors_sleeping`, `ble_conn`, `pending`, `haptic_wd_trips`, `wifi_active`, `seizure_enabled`, `hypo_enabled`, `vbat_pct` (`255` = unknown).
- `DIAG SELFTEST`: verifies I²C sensors (`0x68`/`0x69`, `0x57`), DRV2605 (`0x5A`, ERM/LRA mode), `cpu_mhz`, `wifi=OFF`, and cancel button idle logic level.

### Bench Test Checklist (Hardware Required)
1. **Duty-cycle current trace:** Confirm ~5 s active burst (80 MHz + MAX30102 @ `0x1F` + MPU6050) vs. 15–30 s sleep valley (~75–85% sleep residency).
2. **PPG signal check:** Verify clean wrist PPG peaks at `0x1F` after the `500 ms` warm-up discard with zero FIFO garbage post-wake.
3. **Interrupt latency:** Press cancel button mid-sleep and mid-haptic-alert; confirm <50 ms wake and immediate DRV2605 stop + standby.
4. **BLE stability:** Stream across ≥5 consecutive sleep/wake cycles and confirm zero disconnects and 100–200 ms negotiated interval.
5. **Watchdog & emergency Wi-Fi:** Simulate an unacknowledged nocturnal alert; verify hard-stop at `30,500 ms`, on-demand Wi-Fi bring-up only when configured, and return to `WIFI_OFF`.

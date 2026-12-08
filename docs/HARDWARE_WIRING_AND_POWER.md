# Hardware Wiring, Power Assembly & Physical Design

## Target Hardware Bill of Materials
- **MCU / BLE Peripheral:** Seeed Studio XIAO ESP32-S3 (8 MB Flash, PSRAM, onboard BLE 5.0 antenna)
- **Motion Sensor:** 3.3 V-compatible MPU6050 3-axis accelerometer/gyro breakout (typical I²C address `0x68` or `0x69`)
- **Optical Pulse Sensor:** 3.3 V-compatible MAX30102 optical PPG breakout (I²C address `0x57`)
- **Haptic Actuator:** Coin ERM vibration motor driven via rated logic-level N-MOSFET (e.g., BSS138/AO3400) + 10 kΩ gate pulldown + flyback diode (1N5819/1N4148) across motor leads
- **Physical Cancel Button:** Tactile momentary switch (normally open) wired between `D0 / GPIO1` and `GND` using internal pull-up
- **Power Assembly:** Single-cell Li-Po with integrated protection circuit module (DW01A/FS8205A or equivalent overcharge/overdischarge/short protection), safe USB-C or dedicated charge IC path, insulated enclosure

## Pin Assignment (`firmware/include/board_config.h`)

| Function | XIAO ESP32-S3 Pin | Notes |
|---|---|---|
| I²C SDA | `D4 / GPIO5` | Shared 3.3 V bus to MPU6050 & MAX30102; verify external pull-ups (4.7 kΩ) |
| I²C SCL | `D5 / GPIO6` | 400 kHz I²C |
| Cancel Button | `D0 / GPIO1` | `INPUT_PULLUP`, active LOW; debounced (35 ms); requires new edge after warning onset |
| Haptic Motor Driver | `D1 / GPIO2` | Drives MOSFET gate only; keep motor current strictly off GPIO |
| Battery ADC | Unset (`-1`) by default | Firmware reports `0xFF` (`unknown`) unless a resistor voltage divider is fitted |

## Mechanical & Signal Integrity Requirements
1. **Optical contact:** Keep MAX30102 flush against dorsal/volar wrist skin with opaque light barrier to reduce ambient saturation.
2. **Haptic isolation:** Mount the coin ERM mechanically decoupled from the MAX30102 PCB; firmware additionally blanks PPG HR estimation while the motor pulse is active (`HAPTIC_INTERFERENCE`).
3. **Motor safety timeout:** Firmware enforces an independent 30,500 ms hard motor-off watchdog (`MOTOR_HARD_TIMEOUT_MS`) even if an actuator state sticks.
4. **Battery runtime policy:** Do not quote runtime from nominal mAh capacity alone; measure actual average current on the assembled PCB + BLE advertising/connection interval + MAX30102 LED duty cycle before stating operating hours.

## Verification via USB Service Diagnostics
USB CDC is reserved strictly for flashing and service diagnostics (no continuous raw medical streaming):
- `DIAG STATUS`: prints JSON with `fw_rev`, `mpu6050`, `max30102`, `ble_conn`, `pending`, `seizure_enabled`, `hypo_enabled`, `vbat_pct` (`255` = unknown).
- `DIAG SELFTEST`: verifies I²C WHO_AM_I / PART_ID (`0x68`/`0x69` and `0x57`) and cancel button idle logic level.

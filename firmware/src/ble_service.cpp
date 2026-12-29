#include "ble_service.h"
#include "power_config.h"
#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <BLESecurity.h>
#include <esp_system.h>
#include <esp_timer.h>
#include <mbedtls/md.h>
#include <math.h>
#include <string.h>

namespace dc_ble {

namespace {
BLEServer* g_server = nullptr;
BLECharacteristic* g_char_cap = nullptr;
BLECharacteristic* g_char_inc = nullptr;
BLECharacteristic* g_char_rec = nullptr;
BLECharacteristic* g_char_prov = nullptr;
BandBleServer* g_instance = nullptr;

uint64_t monotonic_ms() {
    return static_cast<uint64_t>(esp_timer_get_time() / 1000LL);
}

class ServerCb : public BLEServerCallbacks {
    void onConnect(BLEServer* server) override {
        if (g_instance) g_instance->on_connect_event();
        (void)server;
    }
    void onConnect(BLEServer* server, esp_ble_gatts_cb_param_t* param) override {
        if (g_instance) g_instance->on_connect_event();
        // Negotiate 100-200 ms connection interval with 5 s supervision timeout
        // to preserve battery while avoiding link drops across sleep cycles.
        if (server && param) {
            server->updateConnParams(
                param->connect.remote_bda,
                dc_power::BLE_CONN_INTERVAL_MIN,
                dc_power::BLE_CONN_INTERVAL_MAX,
                dc_power::BLE_CONN_LATENCY,
                dc_power::BLE_CONN_SUP_TIMEOUT
            );
        }
    }
    void onDisconnect(BLEServer* server) override {
        (void)server;
        if (g_instance) g_instance->on_disconnect_event();
        BLEDevice::startAdvertising();
    }
};

class ReceiptCb : public BLECharacteristicCallbacks {
    void onWrite(BLECharacteristic* pChar) override {
        if (!g_instance) return;
        std::string val = pChar->getValue();
        g_instance->on_receipt_write(reinterpret_cast<const uint8_t*>(val.data()), val.size());
    }
};

class ProvCb : public BLECharacteristicCallbacks {
    void onWrite(BLECharacteristic* pChar) override {
        if (!g_instance) return;
        std::string val = pChar->getValue();
        g_instance->on_provisioning_write(reinterpret_cast<const uint8_t*>(val.data()), val.size());
    }
};

void compute_hmac_sha256(const uint8_t key[32], const uint8_t* msg, size_t msg_len, uint8_t out[32]) {
    mbedtls_md_context_t ctx;
    mbedtls_md_init(&ctx);
    mbedtls_md_setup(&ctx, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 1);
    mbedtls_md_hmac_starts(&ctx, key, 32);
    mbedtls_md_hmac_update(&ctx, msg, msg_len);
    mbedtls_md_hmac_finish(&ctx, out);
    mbedtls_md_free(&ctx);
}
}  // namespace

bool BandBleServer::begin(dc_storage::NvsJournal* journal, dc_fsm::IncidentController* fsm) {
    journal_ = journal;
    fsm_ = fsm;
    prov_handler_ = new dc_prov::ProvisioningHandler(*journal_, compute_hmac_sha256);
    g_instance = this;

    uint16_t ov_s = 0, ov_e = 0;
    int16_t tz_off = 0;
    journal_->get_overnight_window(ov_s, ov_e, tz_off);
    time_state_.overnight_start_min = ov_s;
    time_state_.overnight_end_min = ov_e;
    time_state_.tz_offset_min = tz_off;

    uint8_t mac[6] = {0};
    esp_read_mac(mac, ESP_MAC_BT);
    char dev_name[24];
    snprintf(dev_name, sizeof(dev_name), "%s%02X%02X", dc_protocol::BLE_LOCAL_NAME_PREFIX, mac[4], mac[5]);

    BLEDevice::init(dev_name);
    BLEDevice::setEncryptionLevel(ESP_BLE_SEC_ENCRYPT_MITM);

    BLESecurity* sec = new BLESecurity();
    sec->setAuthenticationMode(ESP_LE_AUTH_REQ_SC_MITM_BOND);
    sec->setCapability(ESP_IO_CAP_NONE);
    sec->setInitEncryptionKey(ESP_BLE_ENC_KEY_MASK | ESP_BLE_ID_KEY_MASK);

    g_server = BLEDevice::createServer();
    g_server->setCallbacks(new ServerCb());

    BLEService* svc = g_server->createService(BLEUUID(dc_protocol::SERVICE_UUID), 20);

    g_char_cap = svc->createCharacteristic(
        dc_protocol::CHAR_CAPABILITIES_UUID,
        BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY
    );
    g_char_cap->setAccessPermissions(ESP_GATT_PERM_READ_ENC_MITM);
    g_char_cap->addDescriptor(new BLE2902());

    g_char_inc = svc->createCharacteristic(
        dc_protocol::CHAR_INCIDENT_UUID,
        BLECharacteristic::PROPERTY_INDICATE
    );
    g_char_inc->setAccessPermissions(ESP_GATT_PERM_READ_ENC_MITM);
    g_char_inc->addDescriptor(new BLE2902());

    g_char_rec = svc->createCharacteristic(
        dc_protocol::CHAR_RECEIPT_UUID,
        BLECharacteristic::PROPERTY_WRITE
    );
    g_char_rec->setAccessPermissions(ESP_GATT_PERM_WRITE_ENC_MITM);
    g_char_rec->setCallbacks(new ReceiptCb());

    g_char_prov = svc->createCharacteristic(
        dc_protocol::CHAR_PROVISIONING_UUID,
        BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_NOTIFY
    );
    g_char_prov->setAccessPermissions(ESP_GATT_PERM_READ_ENC_MITM | ESP_GATT_PERM_WRITE_ENC_MITM);
    g_char_prov->addDescriptor(new BLE2902());
    g_char_prov->setCallbacks(new ProvCb());

    svc->start();

    // Advertising contains ONLY device prefix + private service UUID (zero medical details).
    // Relaxed intervals: 100-200 ms advertising (160-320 * 0.625 ms) and
    // 100-200 ms preferred connection interval (80-160 * 1.25 ms).
    BLEAdvertising* adv = BLEDevice::getAdvertising();
    adv->addServiceUUID(dc_protocol::SERVICE_UUID);
    adv->setScanResponse(true);
    adv->setMinInterval(dc_power::BLE_ADV_INTERVAL_MIN);
    adv->setMaxInterval(dc_power::BLE_ADV_INTERVAL_MAX);
    adv->setMinPreferred(dc_power::BLE_CONN_INTERVAL_MIN);
    adv->setMaxPreferred(dc_power::BLE_CONN_INTERVAL_MAX);
    BLEDevice::startAdvertising();
    advertising_active_ = true;

    refresh_challenge();
    return true;
}

void BandBleServer::pause_advertising() {
    if (!client_connected_ && advertising_active_) {
        BLEDevice::stopAdvertising();
        advertising_active_ = false;
    }
}

void BandBleServer::resume_advertising() {
    if (!client_connected_ && !advertising_active_) {
        BLEDevice::startAdvertising();
        advertising_active_ = true;
    }
}

void BandBleServer::refresh_challenge() {
    uint8_t nonce[16];
    esp_fill_random(nonce, sizeof(nonce));
    if (prov_handler_) {
        prov_handler_->reset_session(nonce);
    }
    if (g_char_prov) {
        g_char_prov->setValue(nonce, sizeof(nonce));
    }
}

void BandBleServer::on_connect_event() {
    client_connected_ = true;
    advertising_active_ = false;
    retry_backoff_ms_ = 2000;
    refresh_challenge();
}

void BandBleServer::on_disconnect_event() {
    client_connected_ = false;
    advertising_active_ = true;  // ServerCb::onDisconnect restarts advertising
    uint8_t nonce[16];
    esp_fill_random(nonce, sizeof(nonce));
    if (prov_handler_) {
        prov_handler_->reset_session(nonce);
    }
}

void BandBleServer::set_physical_enroll_window(bool active, uint64_t until_mono_ms) {
    if (prov_handler_) {
        prov_handler_->set_physical_enroll_window(active, until_mono_ms);
    }
}

void BandBleServer::emit_provisioning_result(uint8_t for_op, dc_protocol::ProvisioningResult result, uint32_t epoch) {
    dc_protocol::ProvisioningResultPacketV2 pkt{};
    pkt.protocol_version = dc_protocol::PROTOCOL_VERSION;
    pkt.op_code = static_cast<uint8_t>(dc_protocol::ProvisioningOp::RESULT_NOTIFY);
    pkt.for_op = for_op;
    pkt.result_code = static_cast<uint8_t>(result);
    pkt.enrollment_epoch = epoch;
    if (prov_handler_) {
        memcpy(pkt.fresh_challenge_nonce, prov_handler_->challenge_nonce(), 16);
    }
    if (g_char_prov) {
        g_char_prov->setValue(reinterpret_cast<uint8_t*>(&pkt), sizeof(pkt));
        if (client_connected_) {
            g_char_prov->notify();
        }
    }
}

void BandBleServer::on_provisioning_write(const uint8_t* data, size_t len) {
    if (!prov_handler_) return;
    uint64_t now_ms = monotonic_ms();
    auto out = prov_handler_->handle_write(data, len, now_ms);
    if (out.rotate_nonce) {
        uint8_t nonce[16];
        esp_fill_random(nonce, sizeof(nonce));
        prov_handler_->reset_session(nonce);
    }
    if (out.sync_time_requested) {
        time_state_.synced = (out.sync_unix_sec > 1700000000ULL);
        time_state_.base_unix_sec = static_cast<uint32_t>(out.sync_unix_sec);
        time_state_.base_mono_ms = now_ms;
        time_state_.tz_offset_min = out.sync_tz_offset_min;
        time_state_.overnight_start_min = out.sync_ov_start_min;
        time_state_.overnight_end_min = out.sync_ov_end_min;
        journal_->set_overnight_window(out.sync_ov_start_min, out.sync_ov_end_min, out.sync_tz_offset_min);
    }
    emit_provisioning_result(out.for_op, out.result, out.epoch);
}

void BandBleServer::on_receipt_write(const uint8_t* data, size_t len) {
    if (!is_session_authenticated() || len != sizeof(dc_protocol::ReceiptPacketV1)) {
        return;
    }
    dc_protocol::ReceiptPacketV1 pkt{};
    memcpy(&pkt, data, sizeof(pkt));
    if (pkt.protocol_version != dc_protocol::PROTOCOL_VERSION ||
        pkt.packet_type != static_cast<uint8_t>(dc_protocol::PacketType::APP_RECEIPT_V1)) {
        return;
    }
    if (pkt.receipt_status == static_cast<uint8_t>(dc_protocol::ReceiptStatus::PERSISTED_NEW) ||
        pkt.receipt_status == static_cast<uint8_t>(dc_protocol::ReceiptStatus::PERSISTED_DUPLICATE)) {
        fsm_->on_phone_receipt(pkt.incident_seq);
        retry_backoff_ms_ = 2000;
    }
}

void BandBleServer::update_capabilities_and_notify(
    const dc_sensors::SensorStatus& sensor_status,
    uint8_t battery_pct,
    bool haptic_ready,
    bool seizure_enabled,
    bool hypo_enabled,
    bool autonomous_escalation_enabled,
    uint64_t now_mono_ms,
    bool force_notify
) {
    if (!g_char_cap) return;
    uint8_t cap_flags = 0;
    if (sensor_status.mpu6050_ready) cap_flags |= static_cast<uint8_t>(dc_protocol::CapabilityFlags::IMU_READY);
    if (sensor_status.max30102_ready) cap_flags |= static_cast<uint8_t>(dc_protocol::CapabilityFlags::PPG_READY);
    if (haptic_ready) cap_flags |= static_cast<uint8_t>(dc_protocol::CapabilityFlags::MOTOR_READY);
    cap_flags |= static_cast<uint8_t>(dc_protocol::CapabilityFlags::BUTTON_READY);
    if (battery_pct != 0xFF) cap_flags |= static_cast<uint8_t>(dc_protocol::CapabilityFlags::BATTERY_TELEMETRY_PRESENT);
    if (seizure_enabled) cap_flags |= static_cast<uint8_t>(dc_protocol::CapabilityFlags::SEIZURE_MODEL_ENABLED);
    if (hypo_enabled) cap_flags |= static_cast<uint8_t>(dc_protocol::CapabilityFlags::HYPO_MODEL_ENABLED);
    if (autonomous_escalation_enabled) cap_flags |= static_cast<uint8_t>(dc_protocol::CapabilityFlags::AUTONOMOUS_ESCALATION_ENABLED);

    uint8_t payload[32] = {0};
    payload[0] = dc_protocol::PROTOCOL_VERSION;
    payload[1] = cap_flags;
    payload[2] = sensor_status.active_quality_flags;
    payload[3] = battery_pct;  // 0xFF = unknown
    payload[4] = static_cast<uint8_t>(journal_->pending_count());
    payload[5] = fsm_->is_warning_active() ? 1 : 0;
    payload[6] = fsm_->is_queue_degraded() ? 1 : 0;
    payload[7] = time_state_.synced ? 1 : 0;
    uint32_t now_u = time_state_.current_unix_sec(now_mono_ms);
    memcpy(payload + 8, &now_u, 4);
    uint16_t hr_x10 = isnan(sensor_status.last_hr_bpm) ? 0 : static_cast<uint16_t>(sensor_status.last_hr_bpm * 10.0f);
    memcpy(payload + 12, &hr_x10, 2);
    // Bytes 14..31 carry truncated seizure/hypo schema hashes for compatibility checks
    memcpy(payload + 14, dc_protocol::SEIZURE_SCHEMA_HASH, 8);
    memcpy(payload + 22, dc_protocol::HYPO_SCHEMA_HASH, 8);

    // Compare meaningful fields (skip bytes 8..11 timestamp) to avoid redundant BLE notifications
    bool changed = !have_cap_snapshot_ ||
                   memcmp(payload, last_cap_payload_, 8) != 0 ||
                   memcmp(payload + 12, last_cap_payload_ + 12, 20) != 0;

    g_char_cap->setValue(payload, sizeof(payload));
    if (client_connected_ && (changed || force_notify)) {
        g_char_cap->notify();
        memcpy(last_cap_payload_, payload, sizeof(payload));
        have_cap_snapshot_ = true;
    } else if (!have_cap_snapshot_) {
        memcpy(last_cap_payload_, payload, sizeof(payload));
        have_cap_snapshot_ = true;
    }
}

void BandBleServer::pump_pending_incidents(uint64_t now_mono_ms) {
    if (!client_connected_ || !is_session_authenticated() || !g_char_inc) {
        return;
    }
    dc_fsm::IncidentRecord rec{};
    if (!journal_->peek_oldest_pending(rec)) {
        return;
    }
    if (last_indicate_ms_ > 0 && (now_mono_ms - last_indicate_ms_) < retry_backoff_ms_) {
        return;
    }

    uint32_t now_u = time_state_.current_unix_sec(now_mono_ms);
    if (rec.onset_unix_sec > 0 && now_u > rec.onset_unix_sec + 45U) {
        rec.clock_delay_flags |= static_cast<uint8_t>(dc_protocol::ClockDelayFlags::DELAYED_RELAY);
    }

    dc_protocol::IncidentPacketV1 pkt{};
    dc_fsm::IncidentController::encode_v1_packet(rec, pkt);
    g_char_inc->setValue(reinterpret_cast<uint8_t*>(&pkt), sizeof(pkt));
    g_char_inc->indicate();

    // Send companion record with offline age, episode_id, and model scores
    dc_protocol::IncidentCompanionPacketV1 comp{};
    dc_fsm::IncidentController::encode_companion_packet(rec, now_u, comp);
    g_char_inc->setValue(reinterpret_cast<uint8_t*>(&comp), sizeof(comp));
    g_char_inc->indicate();

    last_indicate_ms_ = now_mono_ms;
    if (retry_backoff_ms_ < 30000U) {
        retry_backoff_ms_ *= 2U;
    }
}

}  // namespace dc_ble

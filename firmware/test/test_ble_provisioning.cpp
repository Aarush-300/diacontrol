#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "provisioning_logic.h"

class MemStore : public dc_prov::EnrollmentStore {
public:
    bool enrolled = false;
    uint32_t epoch = 0;
    uint8_t secret[32]{};

    void get_enrollment(uint8_t out_secret[32], uint32_t& out_epoch, bool& out_enrolled) const override {
        out_enrolled = enrolled;
        out_epoch = epoch;
        memcpy(out_secret, secret, 32);
    }
    void set_enrollment(const uint8_t s[32], uint32_t ep) override {
        enrolled = true;
        epoch = ep;
        memcpy(secret, s, 32);
    }
};

void mock_hmac(const uint8_t key[32], const uint8_t* msg, size_t msg_len, uint8_t out[32]) {
    for (int i = 0; i < 32; ++i) {
        out[i] = key[i] ^ msg[i % msg_len] ^ static_cast<uint8_t>(i);
    }
}

static void build_bind(uint8_t op, uint32_t epoch, const uint8_t sec[32], uint8_t out[38]) {
    out[0] = dc_protocol::PROTOCOL_VERSION;
    out[1] = op;
    memcpy(out + 2, &epoch, 4);
    memcpy(out + 6, sec, 32);
}

static void build_auth(uint32_t epoch, const uint8_t hmac[32], uint8_t out[38]) {
    out[0] = dc_protocol::PROTOCOL_VERSION;
    out[1] = static_cast<uint8_t>(dc_protocol::ProvisioningOp::AUTH_SESSION);
    memcpy(out + 2, &epoch, 4);
    memcpy(out + 6, hmac, 32);
}

int main() {
    MemStore store;
    dc_prov::ProvisioningHandler prov(store, mock_hmac);
    uint8_t nonce1[16];
    memset(nonce1, 0x11, 16);
    prov.reset_session(nonce1);

    uint8_t sec1[32];
    memset(sec1, 0xAA, 32);

    // 1. Fresh bind succeeds but does NOT auto-authenticate (requires fresh challenge-response)
    uint8_t pkt_bind[38];
    build_bind(static_cast<uint8_t>(dc_protocol::ProvisioningOp::BIND_FIRST), 1, sec1, pkt_bind);
    auto r1 = prov.handle_write(pkt_bind, 38, 1000);
    assert(r1.result == dc_protocol::ProvisioningResult::OK);
    assert(r1.rotate_nonce);
    assert(!prov.is_authenticated());
    assert(store.enrolled && store.epoch == 1);

    // Rotate nonce as ble_service does
    uint8_t nonce2[16];
    memset(nonce2, 0x22, 16);
    prov.reset_session(nonce2);

    // 2. Wrong HMAC fails authentication
    uint8_t bad_hmac[32];
    memset(bad_hmac, 0xFF, 32);
    uint8_t pkt_auth[38];
    build_auth(1, bad_hmac, pkt_auth);
    auto r2 = prov.handle_write(pkt_auth, 38, 1100);
    assert(r2.result == dc_protocol::ProvisioningResult::ERR_AUTH_FAILED);
    assert(!prov.is_authenticated());

    // 3. Correct HMAC authenticates session
    uint8_t good_hmac[32];
    mock_hmac(sec1, prov.challenge_nonce(), 16, good_hmac);
    build_auth(1, good_hmac, pkt_auth);
    auto r3 = prov.handle_write(pkt_auth, 38, 1200);
    assert(r3.result == dc_protocol::ProvisioningResult::OK);
    assert(prov.is_authenticated());

    // 4. Second BIND_FIRST rejected with ERR_ALREADY_ENROLLED
    auto r4 = prov.handle_write(pkt_bind, 38, 1300);
    assert(r4.result == dc_protocol::ProvisioningResult::ERR_ALREADY_ENROLLED);

    // 5. Replacement without physical confirm rejected; with physical confirm succeeds
    uint8_t sec2[32];
    memset(sec2, 0xBB, 32);
    uint8_t pkt_rep[38];
    build_bind(static_cast<uint8_t>(dc_protocol::ProvisioningOp::REPLACE_ENROLLMENT), 2, sec2, pkt_rep);
    auto r5 = prov.handle_write(pkt_rep, 38, 1400);
    assert(r5.result == dc_protocol::ProvisioningResult::ERR_PHYSICAL_CONFIRM_REQUIRED);
    assert(store.epoch == 1);

    prov.set_physical_enroll_window(true, 60000);
    auto r6 = prov.handle_write(pkt_rep, 38, 1500);
    assert(r6.result == dc_protocol::ProvisioningResult::OK);
    assert(store.epoch == 2);
    assert(!prov.is_authenticated());

    // 6. Unsupported version rejected cleanly
    pkt_bind[0] = 99;
    auto r7 = prov.handle_write(pkt_bind, 38, 1600);
    assert(r7.result == dc_protocol::ProvisioningResult::ERR_UNSUPPORTED_VERSION);

    printf("ALL BLE PROVISIONING TESTS PASSED\n");
    return 0;
}

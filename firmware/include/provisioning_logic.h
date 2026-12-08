#pragma once
#include <stdint.h>
#include <stddef.h>
#include "protocol_v1.h"

namespace dc_prov {

struct EnrollmentStore {
    virtual ~EnrollmentStore() = default;
    virtual void get_enrollment(uint8_t out_secret[32], uint32_t& out_epoch, bool& out_enrolled) const = 0;
    virtual void set_enrollment(const uint8_t secret[32], uint32_t epoch) = 0;
};

using HmacFn = void (*)(const uint8_t key[32], const uint8_t* msg, size_t msg_len, uint8_t out[32]);

struct ProvisioningOutcome {
    uint8_t for_op;
    dc_protocol::ProvisioningResult result;
    uint32_t epoch;
    bool rotate_nonce;
    bool sync_time_requested;
    uint64_t sync_unix_sec;
    int16_t sync_tz_offset_min;
    uint16_t sync_ov_start_min;
    uint16_t sync_ov_end_min;
};

class ProvisioningHandler {
public:
    ProvisioningHandler(EnrollmentStore& store, HmacFn hmac_fn);

    void reset_session(const uint8_t new_nonce[16]);
    void set_physical_enroll_window(bool active, uint64_t until_mono_ms);

    ProvisioningOutcome handle_write(const uint8_t* data, size_t len, uint64_t now_mono_ms);

    bool is_authenticated() const { return session_authenticated_; }
    const uint8_t* challenge_nonce() const { return challenge_nonce_; }

private:
    EnrollmentStore& store_;
    HmacFn hmac_fn_;
    bool session_authenticated_ = false;
    uint8_t challenge_nonce_[16]{};
    bool physical_enroll_armed_ = false;
    uint64_t physical_enroll_until_ms_ = 0;
};

}  // namespace dc_prov

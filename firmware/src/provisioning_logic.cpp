#include "provisioning_logic.h"
#include <string.h>

namespace dc_prov {

ProvisioningHandler::ProvisioningHandler(EnrollmentStore& store, HmacFn hmac_fn)
    : store_(store), hmac_fn_(hmac_fn) {}

void ProvisioningHandler::reset_session(const uint8_t new_nonce[16]) {
    session_authenticated_ = false;
    memcpy(challenge_nonce_, new_nonce, 16);
}

void ProvisioningHandler::set_physical_enroll_window(bool active, uint64_t until_mono_ms) {
    physical_enroll_armed_ = active;
    physical_enroll_until_ms_ = until_mono_ms;
}

ProvisioningOutcome ProvisioningHandler::handle_write(const uint8_t* data, size_t len, uint64_t now_mono_ms) {
    ProvisioningOutcome out{};
    uint8_t op = (len >= 2) ? data[1] : 0;
    out.for_op = op;

    if (len < 2 || data[0] != dc_protocol::PROTOCOL_VERSION) {
        out.result = dc_protocol::ProvisioningResult::ERR_UNSUPPORTED_VERSION;
        return out;
    }

    if (op == static_cast<uint8_t>(dc_protocol::ProvisioningOp::BIND_FIRST) ||
        op == static_cast<uint8_t>(dc_protocol::ProvisioningOp::REPLACE_ENROLLMENT)) {
        if (len != 38) {
            out.result = dc_protocol::ProvisioningResult::ERR_MALFORMED;
            return out;
        }
        uint8_t existing_secret[32];
        uint32_t existing_epoch = 0;
        bool enrolled = false;
        store_.get_enrollment(existing_secret, existing_epoch, enrolled);

        if (op == static_cast<uint8_t>(dc_protocol::ProvisioningOp::BIND_FIRST) && enrolled) {
            out.result = dc_protocol::ProvisioningResult::ERR_ALREADY_ENROLLED;
            out.epoch = existing_epoch;
            return out;
        }
        if (op == static_cast<uint8_t>(dc_protocol::ProvisioningOp::REPLACE_ENROLLMENT) && enrolled) {
            if (!(physical_enroll_armed_ && now_mono_ms <= physical_enroll_until_ms_)) {
                out.result = dc_protocol::ProvisioningResult::ERR_PHYSICAL_CONFIRM_REQUIRED;
                out.epoch = existing_epoch;
                return out;
            }
        }

        uint32_t epoch = 0;
        memcpy(&epoch, data + 2, 4);
        store_.set_enrollment(data + 6, epoch);
        // Require explicit AUTH_SESSION challenge-response after bind/replace
        session_authenticated_ = false;
        physical_enroll_armed_ = false;
        out.result = dc_protocol::ProvisioningResult::OK;
        out.epoch = epoch;
        out.rotate_nonce = true;
        return out;
    }

    if (op == static_cast<uint8_t>(dc_protocol::ProvisioningOp::AUTH_SESSION)) {
        if (len != 38) {
            out.result = dc_protocol::ProvisioningResult::ERR_MALFORMED;
            return out;
        }
        uint8_t secret[32];
        uint32_t stored_epoch = 0;
        bool enrolled = false;
        store_.get_enrollment(secret, stored_epoch, enrolled);
        if (!enrolled) {
            out.result = dc_protocol::ProvisioningResult::ERR_NOT_ENROLLED;
            return out;
        }
        uint32_t req_epoch = 0;
        memcpy(&req_epoch, data + 2, 4);
        if (req_epoch != stored_epoch) {
            session_authenticated_ = false;
            out.result = dc_protocol::ProvisioningResult::ERR_EPOCH_MISMATCH;
            out.epoch = stored_epoch;
            out.rotate_nonce = true;
            return out;
        }
        uint8_t expected[32];
        hmac_fn_(secret, challenge_nonce_, 16, expected);
        // Constant-time comparison
        uint8_t diff = 0;
        for (int i = 0; i < 32; ++i) {
            diff |= (expected[i] ^ data[6 + i]);
        }
        if (diff == 0) {
            session_authenticated_ = true;
            out.result = dc_protocol::ProvisioningResult::OK;
            out.epoch = stored_epoch;
        } else {
            session_authenticated_ = false;
            out.result = dc_protocol::ProvisioningResult::ERR_AUTH_FAILED;
            out.epoch = stored_epoch;
            out.rotate_nonce = true;
        }
        return out;
    }

    if (op == static_cast<uint8_t>(dc_protocol::ProvisioningOp::SYNC_TIME_SCHEDULE)) {
        if (len != 16) {
            out.result = dc_protocol::ProvisioningResult::ERR_MALFORMED;
            return out;
        }
        if (!session_authenticated_) {
            out.result = dc_protocol::ProvisioningResult::ERR_AUTH_FAILED;
            return out;
        }
        out.sync_time_requested = true;
        memcpy(&out.sync_unix_sec, data + 2, 8);
        memcpy(&out.sync_tz_offset_min, data + 10, 2);
        memcpy(&out.sync_ov_start_min, data + 12, 2);
        memcpy(&out.sync_ov_end_min, data + 14, 2);
        out.result = dc_protocol::ProvisioningResult::OK;
        return out;
    }

    out.result = dc_protocol::ProvisioningResult::ERR_MALFORMED;
    return out;
}

}  // namespace dc_prov

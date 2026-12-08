#include "nvs_journal.h"
#include <stdio.h>
#include <string.h>

namespace dc_storage {

bool NvsJournal::begin() {
    if (!prefs_.begin("diacontrol", false)) {
        return false;
    }
    head_ = prefs_.getUInt("p_head", 0);
    count_ = prefs_.getUInt("p_cnt", 0);
    if (count_ > dc_fsm::IncidentController::MAX_PENDING_SLOTS) {
        count_ = 0;
        head_ = 0;
    }
    for (size_t i = 0; i < count_; ++i) {
        size_t slot = (head_ + i) % dc_fsm::IncidentController::MAX_PENDING_SLOTS;
        char key[16];
        snprintf(key, sizeof(key), "p_%u", static_cast<unsigned>(slot));
        prefs_.getBytes(key, &ring_[slot], sizeof(dc_fsm::IncidentRecord));
    }
    return true;
}

void NvsJournal::persist_ring() {
    prefs_.putUInt("p_head", static_cast<uint32_t>(head_));
    prefs_.putUInt("p_cnt", static_cast<uint32_t>(count_));
}

bool NvsJournal::save_active(const dc_fsm::IncidentRecord& rec) {
    prefs_.putBool("act_has", true);
    return prefs_.putBytes("act_rec", &rec, sizeof(rec)) == sizeof(rec);
}

bool NvsJournal::clear_active() {
    return prefs_.putBool("act_has", false);
}

bool NvsJournal::load_active(dc_fsm::IncidentRecord& out) {
    if (!prefs_.getBool("act_has", false)) {
        return false;
    }
    return prefs_.getBytes("act_rec", &out, sizeof(out)) == sizeof(out);
}

bool NvsJournal::enqueue_pending(const dc_fsm::IncidentRecord& rec) {
    if (count_ >= dc_fsm::IncidentController::MAX_PENDING_SLOTS) {
        // Explicit degraded state: never silently overwrite old unacknowledged incidents
        return false;
    }
    size_t slot = (head_ + count_) % dc_fsm::IncidentController::MAX_PENDING_SLOTS;
    ring_[slot] = rec;
    char key[16];
    snprintf(key, sizeof(key), "p_%u", static_cast<unsigned>(slot));
    prefs_.putBytes(key, &rec, sizeof(rec));
    ++count_;
    persist_ring();
    return true;
}

bool NvsJournal::update_pending(const dc_fsm::IncidentRecord& rec) {
    for (size_t i = 0; i < count_; ++i) {
        size_t slot = (head_ + i) % dc_fsm::IncidentController::MAX_PENDING_SLOTS;
        if (ring_[slot].incident_seq == rec.incident_seq) {
            ring_[slot] = rec;
            char key[16];
            snprintf(key, sizeof(key), "p_%u", static_cast<unsigned>(slot));
            prefs_.putBytes(key, &rec, sizeof(rec));
            return true;
        }
    }
    return false;
}

size_t NvsJournal::pending_count() const {
    return count_;
}

bool NvsJournal::peek_oldest_pending(dc_fsm::IncidentRecord& out) const {
    if (count_ == 0) return false;
    out = ring_[head_];
    return true;
}

bool NvsJournal::mark_confirmed(uint64_t incident_seq) {
    if (count_ == 0) return false;
    if (ring_[head_].incident_seq == incident_seq) {
        head_ = (head_ + 1) % dc_fsm::IncidentController::MAX_PENDING_SLOTS;
        --count_;
        persist_ring();
        return true;
    }
    return false;
}

uint64_t NvsJournal::next_seq() {
    uint64_t seq = prefs_.getULong64("inc_seq", 0ULL) + 1ULL;
    prefs_.putULong64("inc_seq", seq);
    return seq;
}

uint32_t NvsJournal::next_episode_id() {
    uint32_t ep = prefs_.getUInt("ep_seq", 0U) + 1U;
    prefs_.putUInt("ep_seq", ep);
    return ep;
}

void NvsJournal::get_enrollment(uint8_t out_secret[32], uint32_t& out_epoch, bool& out_enrolled) const {
    // Preferences::isKey/getBytes are non-const in Arduino ESP32
    auto* self = const_cast<NvsJournal*>(this);
    out_enrolled = self->prefs_.getBool("enrolled", false);
    out_epoch = self->prefs_.getUInt("enr_epoch", 0U);
    if (out_enrolled) {
        self->prefs_.getBytes("enr_sec", out_secret, 32);
    } else {
        memset(out_secret, 0, 32);
    }
}

void NvsJournal::set_enrollment(const uint8_t secret[32], uint32_t epoch) {
    prefs_.putBytes("enr_sec", secret, 32);
    prefs_.putUInt("enr_epoch", epoch);
    prefs_.putBool("enrolled", true);
}

void NvsJournal::clear_enrollment() {
    uint8_t zero[32] = {0};
    prefs_.putBytes("enr_sec", zero, 32);
    prefs_.putBool("enrolled", false);
}

void NvsJournal::get_overnight_window(uint16_t& start_min, uint16_t& end_min, int16_t& tz_offset_min) const {
    auto* self = const_cast<NvsJournal*>(this);
    start_min = self->prefs_.getUShort("ov_start", 22U * 60U);
    end_min = self->prefs_.getUShort("ov_end", 7U * 60U);
    tz_offset_min = self->prefs_.getShort("tz_off", 0);
}

void NvsJournal::set_overnight_window(uint16_t start_min, uint16_t end_min, int16_t tz_offset_min) {
    prefs_.putUShort("ov_start", start_min);
    prefs_.putUShort("ov_end", end_min);
    prefs_.putShort("tz_off", tz_offset_min);
}

}  // namespace dc_storage

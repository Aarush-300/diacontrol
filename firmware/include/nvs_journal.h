#pragma once
#include "incident_fsm.h"
#include "provisioning_logic.h"
#include <Preferences.h>

namespace dc_storage {

// Durable NVS journal storing active warning, pending outbox (up to 32 slots),
// persistent monotonic incident_seq, enrollment identity/secret, and release gate.
class NvsJournal : public dc_fsm::JournalStorage, public dc_prov::EnrollmentStore {
public:
    bool begin();

    bool save_active(const dc_fsm::IncidentRecord& rec) override;
    bool clear_active() override;
    bool load_active(dc_fsm::IncidentRecord& out) override;

    bool enqueue_pending(const dc_fsm::IncidentRecord& rec) override;
    bool update_pending(const dc_fsm::IncidentRecord& rec) override;
    size_t pending_count() const override;
    bool peek_oldest_pending(dc_fsm::IncidentRecord& out) const override;
    bool mark_confirmed(uint64_t incident_seq) override;

    uint64_t next_seq() override;
    uint32_t next_episode_id() override;

    // Provisioning & enrollment credentials persisted on band
    void get_enrollment(uint8_t out_secret[32], uint32_t& out_epoch, bool& out_enrolled) const override;
    void set_enrollment(const uint8_t secret[32], uint32_t epoch) override;
    void clear_enrollment();

    void get_overnight_window(uint16_t& start_min, uint16_t& end_min, int16_t& tz_offset_min) const;
    void set_overnight_window(uint16_t start_min, uint16_t end_min, int16_t tz_offset_min);

private:
    Preferences prefs_;
    dc_fsm::IncidentRecord ring_[dc_fsm::IncidentController::MAX_PENDING_SLOTS]{};
    size_t head_ = 0;
    size_t count_ = 0;
    void persist_ring();
};

}  // namespace dc_storage

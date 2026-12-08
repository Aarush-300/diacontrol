#pragma once
#include <stdint.h>
#include <stddef.h>
#include "protocol_v1.h"

namespace dc_fsm {

enum class IncidentState : uint8_t {
    IDLE = 0,
    WARNING_ACTIVE = 1,
    CANCELLED_LOCAL = 2,
    ESCALATED_PENDING_PHONE = 3,
    PHONE_RECEIPT_CONFIRMED = 4,
    INTERRUPTED_TIME_UNCERTAIN = 5,
};

struct IncidentRecord {
    uint64_t incident_seq;
    uint32_t episode_id;
    uint32_t onset_unix_sec;
    uint64_t onset_mono_ms;
    uint64_t deadline_mono_ms;
    uint8_t condition_flags;
    uint8_t clock_delay_flags;
    int16_t seizure_offset_sec;
    int16_t hypo_offset_sec;
    uint16_t seizure_score_q15;
    uint16_t hypo_score_q15;
    uint16_t model_set_revision;
    IncidentState state;
};

struct JournalStorage {
    virtual ~JournalStorage() = default;
    virtual bool save_active(const IncidentRecord& rec) = 0;
    virtual bool clear_active() = 0;
    virtual bool load_active(IncidentRecord& out) = 0;
    virtual bool enqueue_pending(const IncidentRecord& rec) = 0;
    virtual bool update_pending(const IncidentRecord& rec) = 0;
    virtual size_t pending_count() const = 0;
    virtual bool peek_oldest_pending(IncidentRecord& out) const = 0;
    virtual bool mark_confirmed(uint64_t incident_seq) = 0;
    virtual uint64_t next_seq() = 0;
    virtual uint32_t next_episode_id() = 0;
};

class IncidentController {
public:
    static constexpr size_t MAX_PENDING_SLOTS = 32;

    explicit IncidentController(JournalStorage& storage, uint16_t model_set_rev);

    // Recover incomplete active warnings after reboot.
    void recover_on_boot(uint64_t now_mono_ms, uint32_t now_unix_sec, bool clock_trusted);

    // Trigger threshold crossing for seizure or hypoglycemia.
    // Returns true if a new warning started or a second reason joined an active episode.
    bool on_threshold_crossed(
        uint8_t single_condition_flag,
        uint16_t score_q15,
        uint64_t now_mono_ms,
        uint32_t now_unix_sec,
        bool clock_trusted
    );

    // Update raw debounced button state. Cancellation requires a NEW press edge
    // (transition from released -> pressed) captured strictly after warning start.
    void on_button_sample(bool is_pressed_now, uint64_t sample_mono_ms);

    // Periodic tick (runs monotonic deadline check and serializes edge vs timer).
    void tick(uint64_t now_mono_ms, uint32_t now_unix_sec, bool clock_trusted);

    // Called when phone writes APP_RECEIPT_V1 over BLE.
    bool on_phone_receipt(uint64_t incident_seq);

    bool is_warning_active() const { return has_active_ && active_.state == IncidentState::WARNING_ACTIVE; }
    bool is_motor_desired(uint64_t now_mono_ms) const;
    bool is_queue_degraded() const { return queue_degraded_; }
    const IncidentRecord& active_record() const { return active_; }
    bool has_active() const { return has_active_; }
    uint32_t last_cancel_mono_ms() const { return last_cancel_mono_ms_; }

    // Serialize 20-byte v1 packet and 28-byte companion packet.
    static void encode_v1_packet(const IncidentRecord& rec, dc_protocol::IncidentPacketV1& out);
    static void encode_companion_packet(const IncidentRecord& rec, uint32_t now_unix_sec, dc_protocol::IncidentCompanionPacketV1& out);

private:
    void escalate_active(uint32_t now_unix_sec, bool clock_trusted);

    JournalStorage& storage_;
    uint16_t model_set_rev_;
    bool has_active_ = false;
    IncidentRecord active_{};
    bool prev_button_pressed_ = false;
    bool button_press_edge_pending_ = false;
    uint64_t button_press_edge_ms_ = 0;
    uint64_t last_cancel_mono_ms_ = 0;
    uint64_t seizure_trigger_ms_ = 0;
    uint64_t hypo_trigger_ms_ = 0;
    bool queue_degraded_ = false;
};

}  // namespace dc_fsm

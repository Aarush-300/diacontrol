#include "incident_fsm.h"
#include <string.h>

namespace dc_fsm {

IncidentController::IncidentController(JournalStorage& storage, uint16_t model_set_rev)
    : storage_(storage), model_set_rev_(model_set_rev) {}

void IncidentController::recover_on_boot(uint64_t now_mono_ms, uint32_t now_unix_sec, bool clock_trusted) {
    IncidentRecord saved{};
    if (!storage_.load_active(saved)) {
        return;
    }
    if (saved.state == IncidentState::WARNING_ACTIVE) {
        // After reset, monotonic uptime restarted; elapsed time cannot be trusted unless
        // both onset_unix_sec and now_unix_sec are valid and clock_trusted is true.
        bool can_measure_wall = clock_trusted && saved.onset_unix_sec > 0 && now_unix_sec >= saved.onset_unix_sec;
        if (can_measure_wall && (now_unix_sec - saved.onset_unix_sec) < 30U) {
            uint64_t elapsed_ms = static_cast<uint64_t>(now_unix_sec - saved.onset_unix_sec) * 1000ULL;
            saved.onset_mono_ms = now_mono_ms;
            saved.deadline_mono_ms = now_mono_ms + (dc_protocol::CANCEL_WINDOW_MS - elapsed_ms);
            active_ = saved;
            has_active_ = true;
            return;
        }
        saved.state = IncidentState::INTERRUPTED_TIME_UNCERTAIN;
        saved.clock_delay_flags |= static_cast<uint8_t>(dc_protocol::ClockDelayFlags::TIME_UNCERTAIN_RECOVERY);
        saved.clock_delay_flags |= static_cast<uint8_t>(dc_protocol::ClockDelayFlags::DELAYED_RELAY);
        if (!storage_.enqueue_pending(saved)) {
            queue_degraded_ = true;
        }
        storage_.clear_active();
    }
}

bool IncidentController::on_threshold_crossed(
    uint8_t single_condition_flag,
    uint16_t score_q15,
    uint64_t now_mono_ms,
    uint32_t now_unix_sec,
    bool clock_trusted
) {
    if (has_active_ && active_.state == IncidentState::WARNING_ACTIVE) {
        // Section 6.1 & 6.4: repeated high scores NEVER extend/restart the 30s timer.
        // If the second model joins an active uncancelled warning, record separate reason & offset.
        if ((active_.condition_flags & single_condition_flag) == 0) {
            active_.condition_flags |= single_condition_flag;
            active_.condition_flags |= static_cast<uint8_t>(dc_protocol::ConditionFlags::DUAL_EPISODE_MERGED);
            int16_t delta_sec = static_cast<int16_t>((now_mono_ms - active_.onset_mono_ms) / 1000ULL);
            if (single_condition_flag == static_cast<uint8_t>(dc_protocol::ConditionFlags::SEIZURE_RISK)) {
                seizure_trigger_ms_ = now_mono_ms;
                active_.seizure_offset_sec = delta_sec;
                active_.seizure_score_q15 = score_q15;
            } else {
                hypo_trigger_ms_ = now_mono_ms;
                active_.hypo_offset_sec = delta_sec;
                active_.hypo_score_q15 = score_q15;
            }
            storage_.save_active(active_);
            return true;
        }
        return false;
    }

    // Cooldown / rearm: ignore immediate retrigger within 60s of a local cancel
    if (last_cancel_mono_ms_ > 0 && (now_mono_ms - last_cancel_mono_ms_) < 60000ULL) {
        return false;
    }

    memset(&active_, 0, sizeof(active_));
    active_.incident_seq = storage_.next_seq();
    active_.episode_id = storage_.next_episode_id();
    active_.onset_unix_sec = clock_trusted ? now_unix_sec : 0U;
    active_.onset_mono_ms = now_mono_ms;
    active_.deadline_mono_ms = now_mono_ms + dc_protocol::CANCEL_WINDOW_MS;
    active_.condition_flags = single_condition_flag;
    active_.clock_delay_flags = clock_trusted ? static_cast<uint8_t>(dc_protocol::ClockDelayFlags::CLOCK_TRUSTED) : 0;
    if (queue_degraded_) {
        active_.clock_delay_flags |= static_cast<uint8_t>(dc_protocol::ClockDelayFlags::QUEUE_DEGRADED);
    }
    active_.model_set_revision = model_set_rev_;
    active_.state = IncidentState::WARNING_ACTIVE;

    if (single_condition_flag == static_cast<uint8_t>(dc_protocol::ConditionFlags::SEIZURE_RISK)) {
        seizure_trigger_ms_ = now_mono_ms;
        active_.seizure_offset_sec = 0;
        active_.seizure_score_q15 = score_q15;
    } else {
        hypo_trigger_ms_ = now_mono_ms;
        active_.hypo_offset_sec = 0;
        active_.hypo_score_q15 = score_q15;
    }

    has_active_ = true;
    button_press_edge_pending_ = false;
    storage_.save_active(active_);
    return true;
}

void IncidentController::on_button_sample(bool is_pressed_now, uint64_t sample_mono_ms) {
    // Require a NEW deliberate press edge (false -> true). A button held before onset cannot cancel.
    if (is_pressed_now && !prev_button_pressed_) {
        button_press_edge_pending_ = true;
        button_press_edge_ms_ = sample_mono_ms;
    }
    prev_button_pressed_ = is_pressed_now;
}

void IncidentController::tick(uint64_t now_mono_ms, uint32_t now_unix_sec, bool clock_trusted) {
    if (!has_active_) {
        // Check if a late button press occurred after escalation for the most recent pending incident
        if (button_press_edge_pending_) {
            button_press_edge_pending_ = false;
            IncidentRecord oldest{};
            if (storage_.peek_oldest_pending(oldest)) {
                oldest.clock_delay_flags |= static_cast<uint8_t>(
                    dc_protocol::ClockDelayFlags::LATE_WEARER_CANCEL_AFTER_DEADLINE
                );
                storage_.update_pending(oldest);
            }
        }
        return;
    }

    if (active_.state != IncidentState::WARNING_ACTIVE) {
        button_press_edge_pending_ = false;
        return;
    }

    // Serialize button edge timestamp vs monotonic deadline
    if (button_press_edge_pending_) {
        button_press_edge_pending_ = false;
        if (button_press_edge_ms_ >= active_.onset_mono_ms && button_press_edge_ms_ < active_.deadline_mono_ms) {
            // Section 6.2: captured strictly before deadline -> CANCELLED_LOCAL
            active_.state = IncidentState::CANCELLED_LOCAL;
            last_cancel_mono_ms_ = button_press_edge_ms_;
            has_active_ = false;
            storage_.clear_active();
            return;
        }
        // Edge occurred at or after deadline: escalate first, then mark late wearer update
        escalate_active(now_unix_sec, clock_trusted);
        IncidentRecord pending{};
        if (storage_.peek_oldest_pending(pending) && pending.incident_seq == active_.incident_seq) {
            pending.clock_delay_flags |= static_cast<uint8_t>(
                dc_protocol::ClockDelayFlags::LATE_WEARER_CANCEL_AFTER_DEADLINE
            );
            storage_.update_pending(pending);
        }
        return;
    }

    if (now_mono_ms >= active_.deadline_mono_ms) {
        escalate_active(now_unix_sec, clock_trusted);
    }
}

void IncidentController::escalate_active(uint32_t now_unix_sec, bool clock_trusted) {
    active_.state = IncidentState::ESCALATED_PENDING_PHONE;
    if (clock_trusted && active_.onset_unix_sec == 0 && now_unix_sec >= 30) {
        active_.onset_unix_sec = now_unix_sec - 30U;
        active_.clock_delay_flags |= static_cast<uint8_t>(dc_protocol::ClockDelayFlags::CLOCK_TRUSTED);
    }
    // Persist BEFORE attempting BLE transmission
    if (!storage_.enqueue_pending(active_)) {
        queue_degraded_ = true;
    }
    storage_.clear_active();
    has_active_ = false;
}

bool IncidentController::on_phone_receipt(uint64_t incident_seq) {
    bool ok = storage_.mark_confirmed(incident_seq);
    if (ok && storage_.pending_count() < MAX_PENDING_SLOTS) {
        queue_degraded_ = false;
    }
    return ok;
}

bool IncidentController::is_motor_desired(uint64_t now_mono_ms) const {
    if (!has_active_ || active_.state != IncidentState::WARNING_ACTIVE) {
        return false;
    }
    if (now_mono_ms >= active_.deadline_mono_ms) {
        return false;
    }
    uint64_t elapsed = now_mono_ms - active_.onset_mono_ms;
    // Bounded intermittent pulse: 450ms ON, 550ms OFF over 30s
    return (elapsed % 1000ULL) < 450ULL;
}

void IncidentController::encode_v1_packet(const IncidentRecord& rec, dc_protocol::IncidentPacketV1& out) {
    out.protocol_version = dc_protocol::PROTOCOL_VERSION;
    out.packet_type = static_cast<uint8_t>(dc_protocol::PacketType::INCIDENT_V1);
    out.incident_seq = rec.incident_seq;
    out.onset_unix_sec = rec.onset_unix_sec;
    out.condition_flags = rec.condition_flags;
    out.clock_delay_flags = rec.clock_delay_flags;
    out.model_set_revision = rec.model_set_revision;
    out.reserved = 0;
}

void IncidentController::encode_companion_packet(
    const IncidentRecord& rec,
    uint32_t now_unix_sec,
    dc_protocol::IncidentCompanionPacketV1& out
) {
    out.protocol_version = dc_protocol::PROTOCOL_VERSION;
    out.packet_type = static_cast<uint8_t>(dc_protocol::PacketType::INCIDENT_COMPANION_V1);
    out.incident_seq = rec.incident_seq;
    out.offline_age_sec = (rec.onset_unix_sec > 0 && now_unix_sec >= rec.onset_unix_sec)
        ? (now_unix_sec - rec.onset_unix_sec)
        : 0U;
    out.episode_id = rec.episode_id;
    out.seizure_offset_sec = rec.seizure_offset_sec;
    out.hypo_offset_sec = rec.hypo_offset_sec;
    out.seizure_score_q15 = rec.seizure_score_q15;
    out.hypo_score_q15 = rec.hypo_score_q15;
    out.reserved = 0;
}

}  // namespace dc_fsm

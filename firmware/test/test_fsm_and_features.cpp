#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#include "incident_fsm.h"
#include "feature_pipeline.h"

class MemoryJournal : public dc_fsm::JournalStorage {
public:
    bool has_act = false;
    dc_fsm::IncidentRecord act{};
    std::vector<dc_fsm::IncidentRecord> pending;
    uint64_t seq = 0;
    uint32_t ep = 0;

    bool save_active(const dc_fsm::IncidentRecord& rec) override { has_act = true; act = rec; return true; }
    bool clear_active() override { has_act = false; return true; }
    bool load_active(dc_fsm::IncidentRecord& out) override { if (!has_act) return false; out = act; return true; }
    bool enqueue_pending(const dc_fsm::IncidentRecord& rec) override {
        if (pending.size() >= dc_fsm::IncidentController::MAX_PENDING_SLOTS) return false;
        pending.push_back(rec);
        return true;
    }
    bool update_pending(const dc_fsm::IncidentRecord& rec) override {
        for (auto& p : pending) {
            if (p.incident_seq == rec.incident_seq) { p = rec; return true; }
        }
        return false;
    }
    size_t pending_count() const override { return pending.size(); }
    bool peek_oldest_pending(dc_fsm::IncidentRecord& out) const override {
        if (pending.empty()) return false;
        out = pending.front();
        return true;
    }
    bool mark_confirmed(uint64_t incident_seq) override {
        if (!pending.empty() && pending.front().incident_seq == incident_seq) {
            pending.erase(pending.begin());
            return true;
        }
        return false;
    }
    uint64_t next_seq() override { return ++seq; }
    uint32_t next_episode_id() override { return ++ep; }
};

int main() {
    // 1. Test held button BEFORE onset cannot cancel new incident, and new press cancels
    {
        MemoryJournal j;
        dc_fsm::IncidentController fsm(j, 1);
        fsm.on_button_sample(true, 100);  // Held before onset
        assert(fsm.on_threshold_crossed(1, 28000, 1000, 1700001000, true));
        fsm.tick(5000, 1700001004, true);
        assert(fsm.is_warning_active());
        assert(j.pending.empty());

        // Release then deliberate press before 31000ms deadline
        fsm.on_button_sample(false, 6000);
        fsm.on_button_sample(true, 10000);
        fsm.tick(10010, 1700001009, true);
        assert(!fsm.is_warning_active());
        assert(j.pending.empty());
    }

    // 2. Test repeated high scores NEVER extend 30s deadline; escalation persists before BLE
    {
        MemoryJournal j;
        dc_fsm::IncidentController fsm(j, 1);
        assert(fsm.on_threshold_crossed(1, 25000, 1000, 1700002000, true));
        // Repeated trigger at t=25000 must NOT extend deadline beyond 31000
        assert(!fsm.on_threshold_crossed(1, 30000, 25000, 1700002024, true));
        // Second reason joins without extending 31000 deadline
        assert(fsm.on_threshold_crossed(2, 26000, 26000, 1700002025, true));
        fsm.tick(30999, 1700002029, true);
        assert(fsm.is_warning_active());
        fsm.tick(31000, 1700002030, true);
        assert(!fsm.is_warning_active());
        assert(j.pending.size() == 1);
        assert((j.pending[0].condition_flags & 0x07) == 0x07);  // seizure + hypo + dual merged

        // Verify exact 20-byte packet size and little-endian encoding
        dc_protocol::IncidentPacketV1 pkt{};
        dc_fsm::IncidentController::encode_v1_packet(j.pending[0], pkt);
        assert(sizeof(pkt) == 20);
        assert(pkt.protocol_version == dc_protocol::PROTOCOL_VERSION);
        assert(pkt.incident_seq == 1);
        assert(fsm.on_phone_receipt(1));
        assert(j.pending.empty());
    }

    // 3. Test press AFTER deadline does not erase escalation and marks late wearer update
    {
        MemoryJournal j;
        dc_fsm::IncidentController fsm(j, 1);
        assert(fsm.on_threshold_crossed(1, 25000, 1000, 1700003000, true));
        fsm.on_button_sample(true, 31005);  // Edge at 31005 >= 31000 deadline
        fsm.tick(31010, 1700003030, true);
        assert(j.pending.size() == 1);
        assert((j.pending[0].clock_delay_flags &
                static_cast<uint8_t>(dc_protocol::ClockDelayFlags::LATE_WEARER_CANCEL_AFTER_DEADLINE)) != 0);
    }

    // 4. Test reboot recovery with untrusted clock -> INTERRUPTED_TIME_UNCERTAIN
    {
        MemoryJournal j;
        dc_fsm::IncidentRecord saved{};
        saved.incident_seq = 9;
        saved.state = dc_fsm::IncidentState::WARNING_ACTIVE;
        j.save_active(saved);
        dc_fsm::IncidentController fsm(j, 1);
        fsm.recover_on_boot(50, 0, false);
        assert(j.pending.size() == 1);
        assert(j.pending[0].state == dc_fsm::IncidentState::INTERRUPTED_TIME_UNCERTAIN);
    }

    // 5. Test causal feature pipeline rejects insufficient coverage (UNAVAILABLE) and accepts valid data
    {
        dc_features::CausalFeaturePipeline pipe;
        float sz[13];
        uint8_t qf = 0;
        assert(!pipe.compute_seizure_features(sz, qf));  // < 900s -> unavailable
        for (int i = 0; i < 900; ++i) {
            dc_features::OneSecSample s{72.0f + (i % 5), 0.02f, 0, true, true};
            pipe.push_1s_sample(s);
        }
        assert(pipe.compute_seizure_features(sz, qf));
        assert(sz[12] >= 0.99f);
    }

    // 6. Test 60s cooldown applies ONLY after local cancellation, NOT after uncancelled escalation
    {
        MemoryJournal j;
        dc_fsm::IncidentController fsm(j, 3);
        assert(fsm.on_threshold_crossed(2, 24000, 1000, 1700010000, true));
        fsm.on_button_sample(true, 10000);
        fsm.tick(10000, 1700010009, true);  // Cancelled at t=10s -> cooldown until t=70s
        assert(!fsm.on_threshold_crossed(2, 24000, 69000, 1700010068, true));
        assert(fsm.on_threshold_crossed(2, 24000, 70000, 1700010069, true));  // Allowed at +60s
        fsm.tick(100000, 1700010099, true);  // Escalates at deadline=100s (no cancel!)
        assert(j.pending.size() == 1);
        // Immediate trigger at 100s (0s after escalation) must be ALLOWED
        assert(fsm.on_threshold_crossed(2, 24000, 100000, 1700010099, true));
    }

    // 7. Test reboot recovery with trusted clock < 30s resumes remaining window
    {
        MemoryJournal j;
        dc_fsm::IncidentRecord saved{};
        saved.incident_seq = 12;
        saved.onset_unix_sec = 1700020000;
        saved.state = dc_fsm::IncidentState::WARNING_ACTIVE;
        j.save_active(saved);
        dc_fsm::IncidentController fsm(j, 3);
        fsm.recover_on_boot(500, 1700020020, true);  // 20s elapsed < 30s
        assert(fsm.is_warning_active());
        assert(j.pending.empty());
        fsm.tick(10499, 1700020029, true);
        assert(fsm.is_warning_active());
        fsm.tick(10500, 1700020030, true);
        assert(j.pending.size() == 1);
    }

    // 8. Test queue full sets queue_degraded flag
    {
        MemoryJournal j;
        dc_fsm::IncidentController fsm(j, 3);
        uint64_t t = 1000;
        for (size_t i = 0; i < dc_fsm::IncidentController::MAX_PENDING_SLOTS + 1; ++i) {
            assert(fsm.on_threshold_crossed(2, 20000, t, 1700030000 + (uint32_t)(t / 1000), true));
            fsm.tick(t + 30000, 1700030000 + (uint32_t)((t + 30000) / 1000), true);
            t += 35000;
        }
        assert(fsm.is_queue_degraded());
        assert(j.pending.size() == dc_fsm::IncidentController::MAX_PENDING_SLOTS);
    }

    printf("ALL FIRMWARE HOST UNIT TESTS PASSED\n");
    return 0;
}

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include "incident_fsm.h"

class TraceJournal : public dc_fsm::JournalStorage {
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
    TraceJournal j;
    dc_fsm::IncidentController fsm(j, 3);
    char op[32];
    while (scanf("%31s", op) == 1) {
        if (strcmp(op, "TRIG") == 0) {
            unsigned long long t = 0;
            unsigned flag = 0, q15 = 0, trusted = 1;
            if (scanf("%llu %u %u %u", &t, &flag, &q15, &trusted) == 4) {
                uint64_t ms = t * 1000ULL;
                fsm.tick(ms, (uint32_t)t, trusted != 0);
                bool started = fsm.on_threshold_crossed((uint8_t)flag, (uint16_t)q15, ms, (uint32_t)t, trusted != 0);
                if (started) {
                    const auto& a = fsm.active_record();
                    printf("EVENT seq=%llu onset=%llu flags=%u sz_off=%d hy_off=%d\n",
                           (unsigned long long)a.incident_seq,
                           (unsigned long long)(a.onset_mono_ms / 1000ULL),
                           (unsigned)a.condition_flags,
                           (int)a.seizure_offset_sec,
                           (int)a.hypo_offset_sec);
                }
            }
        } else if (strcmp(op, "BTN") == 0) {
            unsigned long long t = 0;
            unsigned pressed = 0;
            if (scanf("%llu %u", &t, &pressed) == 2) {
                uint64_t ms = t * 1000ULL;
                fsm.on_button_sample(pressed != 0, ms);
                fsm.tick(ms, (uint32_t)t, true);
            }
        } else if (strcmp(op, "TICK") == 0) {
            unsigned long long t = 0;
            unsigned trusted = 1;
            if (scanf("%llu %u", &t, &trusted) == 2) {
                fsm.tick(t * 1000ULL, (uint32_t)t, trusted != 0);
            }
        } else if (strcmp(op, "REBOOT") == 0) {
            unsigned long long t = 0;
            unsigned trusted = 0;
            if (scanf("%llu %u", &t, &trusted) == 2) {
                fsm.recover_on_boot(t * 1000ULL, (uint32_t)t, trusted != 0);
            }
        } else if (strcmp(op, "RECEIPT") == 0) {
            unsigned long long t = 0, seq_id = 0;
            if (scanf("%llu %llu", &t, &seq_id) == 2) {
                fsm.tick(t * 1000ULL, (uint32_t)t, true);
                fsm.on_phone_receipt((uint64_t)seq_id);
            }
        }
    }
    printf("PENDING count=%u\n", (unsigned)j.pending.size());
    for (const auto& p : j.pending) {
        printf("PEND seq=%llu state=%u flags=%u clk=%u sz_off=%d hy_off=%d\n",
               (unsigned long long)p.incident_seq,
               (unsigned)p.state,
               (unsigned)p.condition_flags,
               (unsigned)p.clock_delay_flags,
               (int)p.seizure_offset_sec,
               (int)p.hypo_offset_sec);
    }
    return 0;
}

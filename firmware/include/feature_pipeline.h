#pragma once
#include <stdint.h>
#include "protocol_v1.h"

namespace dc_features {

struct OneSecSample {
    float hr_bpm;         // NaN or <= 0 if invalid
    float acc_enmo_g;     // | ||a|| - 1g | in g; NaN if invalid
    uint8_t quality_flags;
    bool hr_valid;
    bool acc_valid;
};

struct OneMinBin {
    float hr_mean;
    float acc_enmo_mean;
    float hr_valid_ratio;
    bool hr_valid;
    bool acc_valid;
};

struct ModelEvalResult {
    bool available;
    float probability;
    uint16_t quality_flags;
};

class CausalFeaturePipeline {
public:
    CausalFeaturePipeline();

    // Push one 1-second aggregate (reduced from 50 Hz IMU + PPG acquisition).
    void push_1s_sample(const OneSecSample& sample);

    // Record elapsed sleep gap as explicit MISSING_SAMPLES so wall-time windows remain honest
    // under duty-cycled sensing (never compresses sleeping intervals into fake continuous minutes).
    void push_gap_seconds(uint32_t gap_sec);

    // Compute 13 causal seizure features using trailing 1/5/15 min windows.
    // Returns false if coverage < 0.70 or required quality checks fail -> UNAVAILABLE.
    bool compute_seizure_features(float out_features[13], uint8_t& out_quality_flags) const;

    // Compute 9 causal nocturnal low-glucose features (HR + configured schedule, decoupled from ACC).
    // Requires trusted local clock for overnight schedule. Returns false if unavailable.
    bool compute_hypo_features(
        int local_hour,
        int local_minute,
        bool clock_trusted,
        bool in_overnight_schedule,
        float out_features[9],
        uint8_t& out_quality_flags
    ) const;

private:
    static constexpr int SEC_RING_LEN = 900;   // 15 minutes of 1-second samples
    static constexpr int MIN_RING_LEN = 60;    // 60 minutes of 1-minute bins

    OneSecSample sec_ring_[SEC_RING_LEN]{};
    int sec_head_ = 0;
    int sec_count_ = 0;

    // Accumulator for current 60-second bin
    float cur_min_hr_sum_ = 0.0f;
    int cur_min_hr_cnt_ = 0;
    float cur_min_acc_sum_ = 0.0f;
    int cur_min_acc_cnt_ = 0;
    int cur_min_total_ = 0;

    OneMinBin min_ring_[MIN_RING_LEN]{};
    int min_head_ = 0;
    int min_count_ = 0;

    const OneSecSample& sec_ago(int ago) const;
    const OneMinBin& min_ago(int ago) const;
};

}  // namespace dc_features

#include "feature_pipeline.h"
#include <math.h>

namespace dc_features {

namespace {
constexpr float kPi = 3.14159265358979323846f;

bool valid_hr_val(float hr, uint8_t qf) {
    return (qf == 0) && isfinite(hr) && hr >= 30.0f && hr <= 220.0f;
}
}  // namespace

CausalFeaturePipeline::CausalFeaturePipeline() = default;

const OneSecSample& CausalFeaturePipeline::sec_ago(int ago) const {
    int idx = (sec_head_ - 1 - ago + SEC_RING_LEN) % SEC_RING_LEN;
    return sec_ring_[idx];
}

const OneMinBin& CausalFeaturePipeline::min_ago(int ago) const {
    int idx = (min_head_ - 1 - ago + MIN_RING_LEN) % MIN_RING_LEN;
    return min_ring_[idx];
}

void CausalFeaturePipeline::push_1s_sample(const OneSecSample& sample) {
    sec_ring_[sec_head_] = sample;
    sec_head_ = (sec_head_ + 1) % SEC_RING_LEN;
    if (sec_count_ < SEC_RING_LEN) {
        ++sec_count_;
    }

    if (sample.hr_valid && valid_hr_val(sample.hr_bpm, sample.quality_flags)) {
        cur_min_hr_sum_ += sample.hr_bpm;
        ++cur_min_hr_cnt_;
    }
    if (sample.acc_valid && isfinite(sample.acc_enmo_g)) {
        cur_min_acc_sum_ += sample.acc_enmo_g;
        ++cur_min_acc_cnt_;
    }
    ++cur_min_total_;

    if (cur_min_total_ >= 60) {
        OneMinBin bin{};
        bin.hr_valid_ratio = static_cast<float>(cur_min_hr_cnt_) / 60.0f;
        // Decouple HR minute validity from accelerometer coverage (Step 4)
        bin.hr_valid = (cur_min_hr_cnt_ >= 20);
        bin.acc_valid = (cur_min_acc_cnt_ >= 20);
        bin.hr_mean = (cur_min_hr_cnt_ > 0) ? (cur_min_hr_sum_ / cur_min_hr_cnt_) : 0.0f;
        bin.acc_enmo_mean = (cur_min_acc_cnt_ > 0) ? (cur_min_acc_sum_ / cur_min_acc_cnt_) : 0.0f;

        min_ring_[min_head_] = bin;
        min_head_ = (min_head_ + 1) % MIN_RING_LEN;
        if (min_count_ < MIN_RING_LEN) {
            ++min_count_;
        }

        cur_min_hr_sum_ = 0.0f;
        cur_min_hr_cnt_ = 0;
        cur_min_acc_sum_ = 0.0f;
        cur_min_acc_cnt_ = 0;
        cur_min_total_ = 0;
    }
}

void CausalFeaturePipeline::push_gap_seconds(uint32_t gap_sec) {
    // Clamp to the longest retained horizon (60 min) so long sleeps cannot spin unnecessarily.
    const uint32_t max_gap = static_cast<uint32_t>(MIN_RING_LEN * 60);
    const uint32_t n = (gap_sec > max_gap) ? max_gap : gap_sec;
    OneSecSample missing{};
    missing.hr_bpm = NAN;
    missing.acc_enmo_g = NAN;
    missing.quality_flags = static_cast<uint8_t>(dc_protocol::SensorQualityFlags::MISSING_SAMPLES);
    missing.hr_valid = false;
    missing.acc_valid = false;
    for (uint32_t i = 0; i < n; ++i) {
        push_1s_sample(missing);
    }
}

static void window_stats(
    int count_sec,
    const OneSecSample* ring,
    int head,
    int ring_len,
    float& hr_mean,
    float& hr_std,
    int& hr_cnt,
    float& acc_mean,
    float& acc_std,
    int& acc_cnt,
    uint8_t& qflags_or
) {
    float hr_s = 0.0f, hr_sq = 0.0f;
    float ac_s = 0.0f, ac_sq = 0.0f;
    hr_cnt = 0;
    acc_cnt = 0;
    qflags_or = 0;

    for (int ago = 0; ago < count_sec; ++ago) {
        int idx = (head - 1 - ago + ring_len) % ring_len;
        const OneSecSample& s = ring[idx];
        qflags_or |= s.quality_flags;
        if (s.hr_valid && valid_hr_val(s.hr_bpm, s.quality_flags)) {
            hr_s += s.hr_bpm;
            hr_sq += s.hr_bpm * s.hr_bpm;
            ++hr_cnt;
        }
        if (s.acc_valid && isfinite(s.acc_enmo_g)) {
            ac_s += s.acc_enmo_g;
            ac_sq += s.acc_enmo_g * s.acc_enmo_g;
            ++acc_cnt;
        }
    }

    hr_mean = (hr_cnt > 0) ? (hr_s / hr_cnt) : 0.0f;
    acc_mean = (acc_cnt > 0) ? (ac_s / acc_cnt) : 0.0f;

    float hr_var_sum = 0.0f, ac_var_sum = 0.0f;
    for (int ago = 0; ago < count_sec; ++ago) {
        int idx = (head - 1 - ago + ring_len) % ring_len;
        const OneSecSample& s = ring[idx];
        if (s.hr_valid && valid_hr_val(s.hr_bpm, s.quality_flags)) {
            float d = s.hr_bpm - hr_mean;
            hr_var_sum += d * d;
        }
        if (s.acc_valid && isfinite(s.acc_enmo_g)) {
            float d = s.acc_enmo_g - acc_mean;
            ac_var_sum += d * d;
        }
    }
    hr_std = (hr_cnt > 0) ? sqrtf(hr_var_sum / hr_cnt) : 0.0f;
    acc_std = (acc_cnt > 0) ? sqrtf(ac_var_sum / acc_cnt) : 0.0f;
}

bool CausalFeaturePipeline::compute_seizure_features(float out_features[13], uint8_t& out_quality_flags) const {
    if (sec_count_ < 900) {
        out_quality_flags = static_cast<uint8_t>(dc_protocol::SensorQualityFlags::MISSING_SAMPLES);
        return false;
    }

    float hr_m1, hr_s1, ac_m1, ac_s1;
    float hr_m5, hr_s5, ac_m5, ac_s5;
    float hr_m15, hr_s15, ac_m15, ac_s15;
    int hrc1, acc1, hrc5, acc5, hrc15, acc15;
    uint8_t q1 = 0, q5 = 0, q15 = 0;

    window_stats(60, sec_ring_, sec_head_, SEC_RING_LEN, hr_m1, hr_s1, hrc1, ac_m1, ac_s1, acc1, q1);
    window_stats(300, sec_ring_, sec_head_, SEC_RING_LEN, hr_m5, hr_s5, hrc5, ac_m5, ac_s5, acc5, q5);
    window_stats(900, sec_ring_, sec_head_, SEC_RING_LEN, hr_m15, hr_s15, hrc15, ac_m15, ac_s15, acc15, q15);
    out_quality_flags = q15;

    float coverage_15m = static_cast<float>(hrc15) / 900.0f;
    if (coverage_15m < 0.70f || hrc1 < 30 || hrc5 < 150 || acc1 < 30 || acc5 < 150) {
        out_quality_flags |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::MISSING_SAMPLES);
        return false;
    }

    // 5-minute linear HR slope (bpm/min)
    float t_sum = 0.0f, y_sum = 0.0f;
    for (int ago = 0; ago < 300; ++ago) {
        const OneSecSample& s = sec_ago(ago);
        if (s.hr_valid && valid_hr_val(s.hr_bpm, s.quality_flags)) {
            t_sum += static_cast<float>(299 - ago);
            y_sum += s.hr_bpm;
        }
    }
    float t_mean = t_sum / static_cast<float>(hrc5);
    float y_mean = y_sum / static_cast<float>(hrc5);
    float num = 0.0f, den = 0.0f;
    for (int ago = 0; ago < 300; ++ago) {
        const OneSecSample& s = sec_ago(ago);
        if (s.hr_valid && valid_hr_val(s.hr_bpm, s.quality_flags)) {
            float dt_min = (static_cast<float>(299 - ago) - t_mean) / 60.0f;
            num += dt_min * (s.hr_bpm - y_mean);
            den += dt_min * dt_min;
        }
    }
    float hr_trend_5m = (den > 1e-6f) ? (num / den) : 0.0f;

    out_features[0] = hr_m1;
    out_features[1] = hr_s1;
    out_features[2] = hr_m5;
    out_features[3] = hr_s5;
    out_features[4] = hr_trend_5m;
    out_features[5] = hr_m15;
    out_features[6] = hr_s15;
    out_features[7] = hr_m1 - hr_m15;
    out_features[8] = ac_m1;
    out_features[9] = ac_m5;
    out_features[10] = ac_s5;
    out_features[11] = ac_m1 - ac_m5;
    out_features[12] = coverage_15m;
    return true;
}

bool CausalFeaturePipeline::compute_hypo_features(
    int local_hour,
    int local_minute,
    bool clock_trusted,
    bool in_overnight_schedule,
    float out_features[9],
    uint8_t& out_quality_flags
) const {
    out_quality_flags = 0;
    if (!clock_trusted) {
        out_quality_flags |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::STALE_CLOCK);
        return false;
    }
    if (!in_overnight_schedule || min_count_ < 60) {
        out_quality_flags |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::MISSING_SAMPLES);
        return false;
    }

    float s15 = 0.0f, sq15 = 0.0f, s30 = 0.0f, s60 = 0.0f, early15 = 0.0f;
    int c15 = 0, c30 = 0, c60 = 0, c_early = 0;

    for (int ago = 0; ago < 60; ++ago) {
        const OneMinBin& b = min_ago(ago);
        if (b.hr_valid && isfinite(b.hr_mean)) {
            s60 += b.hr_mean;
            ++c60;
            if (ago < 30) {
                s30 += b.hr_mean;
                ++c30;
            }
            if (ago < 15) {
                s15 += b.hr_mean;
                sq15 += b.hr_mean * b.hr_mean;
                ++c15;
            } else if (ago < 30) {
                early15 += b.hr_mean;
                ++c_early;
            }
        }
    }

    float cov_60 = static_cast<float>(c60) / 60.0f;
    if (cov_60 < 0.65f || c15 < 5 || c30 < 10) {
        out_quality_flags |= static_cast<uint8_t>(dc_protocol::SensorQualityFlags::MISSING_SAMPLES);
        return false;
    }

    float m15 = s15 / c15;
    float var15_sum = 0.0f;
    for (int ago = 0; ago < 15; ++ago) {
        const OneMinBin& b = min_ago(ago);
        if (b.hr_valid && isfinite(b.hr_mean)) {
            float d = b.hr_mean - m15;
            var15_sum += d * d;
        }
    }
    float std15 = sqrtf(var15_sum / c15);
    float m30 = s30 / c30;
    float m60 = s60 / c60;
    float trend30 = (c_early > 0) ? (m15 - (early15 / c_early)) : 0.0f;

    float hour_frac = static_cast<float>(local_hour) + static_cast<float>(local_minute) / 60.0f;
    float angle = 2.0f * kPi * (hour_frac / 24.0f);

    out_features[0] = m15;
    out_features[1] = std15;
    out_features[2] = m30;
    out_features[3] = m60;
    out_features[4] = trend30;
    out_features[5] = m15 - m60;
    out_features[6] = cov_60;
    out_features[7] = sinf(angle);
    out_features[8] = cosf(angle);
    return true;
}

}  // namespace dc_features

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "feature_pipeline.h"

// Reads stdin lines:
//   HYPO <hour> <min> <clock_trusted 0|1> <in_overnight 0|1>
//   followed by 60 lines: <hr_valid 0|1> <hr_bpm> <acc_valid 0|1> <acc_enmo>
// OR:
//   SEIZURE
//   followed by 900 lines: <hr_valid 0|1> <hr_bpm> <acc_valid 0|1> <acc_enmo> <qflags>
int main() {
    char mode[32] = {0};
    if (scanf("%31s", mode) != 1) return 2;

    dc_features::CausalFeaturePipeline pipe;
    if (mode[0] == 'H') {
        int lh = 0, lm = 0, ct = 0, ov = 0;
        if (scanf("%d %d %d %d", &lh, &lm, &ct, &ov) != 4) return 2;
        for (int m = 0; m < 60; ++m) {
            int hv = 0, av = 0;
            float hr = 0.0f, acc = 0.0f;
            if (scanf("%d %f %d %f", &hv, &hr, &av, &acc) != 4) return 2;
            for (int s = 0; s < 60; ++s) {
                dc_features::OneSecSample sample{
                    hv ? hr : NAN,
                    av ? acc : NAN,
                    0,
                    hv != 0,
                    av != 0
                };
                pipe.push_1s_sample(sample);
            }
        }
        float out[9] = {0};
        uint8_t qf = 0;
        bool ok = pipe.compute_hypo_features(lh, lm, ct != 0, ov != 0, out, qf);
        printf("%d %u", ok ? 1 : 0, static_cast<unsigned>(qf));
        for (int i = 0; i < 9; ++i) printf(" %.6f", out[i]);
        printf("\n");
        return 0;
    } else if (mode[0] == 'S') {
        for (int s = 0; s < 900; ++s) {
            int hv = 0, av = 0;
            unsigned qf_in = 0;
            float hr = 0.0f, acc = 0.0f;
            if (scanf("%d %f %d %f %u", &hv, &hr, &av, &acc, &qf_in) != 5) return 2;
            dc_features::OneSecSample sample{
                hv ? hr : NAN,
                av ? acc : NAN,
                static_cast<uint8_t>(qf_in),
                hv != 0,
                av != 0
            };
            pipe.push_1s_sample(sample);
        }
        float out[13] = {0};
        uint8_t qf = 0;
        bool ok = pipe.compute_seizure_features(out, qf);
        printf("%d %u", ok ? 1 : 0, static_cast<unsigned>(qf));
        for (int i = 0; i < 13; ++i) printf(" %.6f", out[i]);
        printf("\n");
        return 0;
    }
    return 2;
}

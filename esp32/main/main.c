// Parity test (C vs the Python int8 reference) and timing on the ESP32-S3.
#include <stdio.h>
#include "esp_timer.h"
#include "esp_private/esp_clk.h"
#include "policy.h"
#include "test_data.h"

#define REPS 20

void app_main(void) {
    int32_t logits[N_ACTIONS];
    printf("cpu: %d MHz\n", esp_clk_cpu_freq() / 1000000);

    // 1. Every logit must equal Python's exactly.
    int exact = 0;
    for (int n = 0; n < N_TEST; n++) {
        policy_act(&TEST_IN[n * IN_SIZE], logits);
        int same = 1;
        for (int k = 0; k < N_ACTIONS; k++)
            if (logits[k] != TEST_LOGITS[n * N_ACTIONS + k]) same = 0;
        if (!same) printf("mismatch at state %d\n", n);
        exact += same;
    }
    printf("parity: %d/%d states bit-exact\n", exact, N_TEST);

    // 2. Average time per inference.
    volatile int sink = 0;
    int64_t t0 = esp_timer_get_time();
    for (int r = 0; r < REPS; r++) sink += policy_act(&TEST_IN[(r % N_TEST) * IN_SIZE], logits);
    int64_t t1 = esp_timer_get_time();
    printf("time per inference: %lld us (%d runs)\n", (t1 - t0) / REPS, REPS);
    printf("done\n");
}

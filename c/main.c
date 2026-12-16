// Parity test (C vs the Python int8 reference) and timing.
#include <stdio.h>
#include <time.h>
#include "policy.h"
#include "test_data.h"

#ifndef REPS
#define REPS 1000
#endif

int main(void) {
    int32_t logits[N_ACTIONS];

    // 1. Every logit must equal Python's exactly: same integer maths, so no tolerance.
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
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < REPS; r++) sink += policy_act(&TEST_IN[(r % N_TEST) * IN_SIZE], logits);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / REPS;
    printf("time per inference: %.1f us (%d runs)\n", us, REPS);
    return exact != N_TEST;
}

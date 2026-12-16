// Integer-only int8 inference for the TraceCNN actor.
// Layout is PyTorch's: activations [channel][row][col], conv weights [out][in][ky][kx],
// dense weights [out][in]. No floating point anywhere.
#include "policy.h"
#include "weights.h"

#define GRID 10

// Rescale an int32 accumulator to the next layer's int8 range, then ReLU.
// acc * M / 2^shift, rounded, clamped to [0, 127].
static int8_t requant_relu(int32_t acc, int32_t m, int shift) {
    int64_t v = ((int64_t)acc * m + ((int64_t)1 << (shift - 1))) >> shift;
    return (int8_t)(v < 0 ? 0 : v > 127 ? 127 : v);
}

// 3x3 convolution with padding 1, followed by requant + ReLU.
// The input is first copied into a zero-bordered 12x12 buffer, so the inner loop has no bounds checks.
#define P (GRID + 2)
static void conv3x3(const int8_t *x, int cin, int8_t *y, int cout,
                    const int8_t *w, const int32_t *b, int32_t m, int shift) {
    static int8_t xp[64 * P * P];
    for (int k = 0; k < cin * P * P; k++) xp[k] = 0;
    for (int i = 0; i < cin; i++)
        for (int r = 0; r < GRID; r++)
            for (int c = 0; c < GRID; c++)
                xp[(i * P + r + 1) * P + c + 1] = x[(i * GRID + r) * GRID + c];

    for (int o = 0; o < cout; o++)
        for (int r = 0; r < GRID; r++)
            for (int c = 0; c < GRID; c++) {
                int32_t acc = b[o];
                for (int i = 0; i < cin; i++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++)
                            acc += w[((o * cin + i) * 3 + ky) * 3 + kx] * xp[(i * P + r + ky) * P + c + kx];
                y[(o * GRID + r) * GRID + c] = requant_relu(acc, m, shift);
            }
}

// Fully connected layer: acc[o] = b[o] + sum_i w[o][i] * x[i]
static void dense(const int8_t *x, int n_in, int32_t *acc, int n_out,
                  const int8_t *w, const int32_t *b) {
    for (int o = 0; o < n_out; o++) {
        int32_t s = b[o];
        for (int i = 0; i < n_in; i++) s += w[o * n_in + i] * x[i];
        acc[o] = s;
    }
}

int policy_act(const int8_t *obs, int32_t logits[N_ACTIONS]) {
    static int8_t a1[32 * GRID * GRID], a2[64 * GRID * GRID], a3[256];
    static int32_t acc[256];

    conv3x3(obs, 9, a1, 32, W0, B0, M0, SHIFT0);     // 9 -> 32 channels
    conv3x3(a1, 32, a2, 64, W1, B1, M1, SHIFT1);     // 32 -> 64 channels
    dense(a2, 64 * GRID * GRID, acc, 256, W2, B2);    // flatten 6400 -> 256
    for (int i = 0; i < 256; i++) a3[i] = requant_relu(acc[i], M2, SHIFT2);
    dense(a3, 256, logits, N_ACTIONS, W3, B3);        // 256 -> 5 logits

    int best = 0;                                     // first max, like numpy argmax
    for (int i = 1; i < N_ACTIONS; i++)
        if (logits[i] > logits[best]) best = i;
    return best;
}

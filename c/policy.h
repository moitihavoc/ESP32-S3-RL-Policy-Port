#pragma once
#include <stdint.h>

#define IN_SIZE (9 * 10 * 10)   // observation: 9 channels x 10 x 10 grid, int8
#define N_ACTIONS 5

// Runs the int8 actor on one quantized observation.
// Writes the 5 int32 logits and returns the chosen action (argmax).
int policy_act(const int8_t *obs, int32_t logits[N_ACTIONS]);

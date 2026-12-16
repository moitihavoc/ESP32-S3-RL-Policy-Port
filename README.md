# rl-int8-port

My reinforcement-learning research policy (a small CNN actor-critic), quantized to **int8** and run as **integer-only C** on three targets: an x86 laptop, **RISC-V** (rv64gc, in QEMU) and a real **ESP32-S3** board.

The question this project answers: *can a trained PyTorch policy run on a small core with no floating-point unit, and still choose the same actions?*

## Key results

- **Bit-exact on three targets:** the C port matches the Python int8 reference on 200/200 states on x86, RISC-V (QEMU) and a real ESP32-S3.
- **98.1% action agreement with fp32** on 1,000 recorded states; every miss is a near-tie.
- **4.0× smaller:** 6.64 MB fp32 → 1.66 MB int8.
- **Integer-only:** 0 floating-point instructions in the RISC-V build, 33.9 M RISC-V instructions per decision; **256 ms per decision** on a 240 MHz ESP32-S3.

Raw output for every number is in [`results/results.md`](results/results.md).

## The model

The policy comes from my undergraduate research project (UROP). Only the actor is ported: the value head is used during training, not when acting.

| Layer | Shape | Parameters | Ported |
| --- | --- | --- | --- |
| Conv2d + ReLU | 9 → 32 channels, 3×3 | 2,624 | yes |
| Conv2d + ReLU | 32 → 64 channels, 3×3 | 18,496 | yes |
| Flatten → Linear + ReLU | 6,400 → 256 | 1,638,656 | yes |
| Policy head | 256 → 5 actions | 1,285 | yes |
| Value head | 256 → 1 | 257 | no |

Input: 9 channels × 10 × 10 observation grid (agents, tasks, obstacles, 5 trace channels, visibility mask). Both convs use padding 1. Output: 5 discrete actions (argmax).

**Size:** the actor has 1,661,061 parameters. In fp32 that is 6.64 MB; in int8 (int32 biases) it is 1.66 MB, a 4.0× reduction. 98.6% of the weights sit in the single 6,400 → 256 dense layer, so that layer dominates memory traffic on every target.

## Pipeline

```text
PyTorch checkpoint ──export──> fp32 weights + 1,000 recorded observations
        │
        └──quantize──> int8 weights, int32 biases, integer requant (M0, shift)
                          │
                          ├── Python int8 reference  ──┐
                          └── codegen → weights.h      │  bit-exact parity test
                                         │             │
                                     policy.c ─────────┘
                                         ├── x86 laptop (gcc)
                                         ├── RISC-V rv64gc (cross-gcc, QEMU)
                                         └── ESP32-S3 board (ESP-IDF)
```

### How the quantization works

Every tensor is stored as int8 values times one float scale (symmetric, per tensor):

- weights: `s_w = max|W| / 127`, `W_q = round(W / s_w)`
- activations: `s_x` from the 99.9th percentile of recorded activations
- biases: `b_q = round(b / (s_x · s_w))`, stored as int32
- each layer accumulates `int8 × int8` products in int32, then rescales to the next layer's int8 range with an **integer multiplier and a bit shift** (`M ≈ M0 · 2^-shift`), so inference needs **no floating point at all**. Clamping to `[0, 127]` applies the ReLU for free.
- the last layer skips rescaling: the argmax of the int32 outputs is already the action.

## Results

All 19 int8/fp32 disagreements are near-ties: fp32's top two logits were within 0.34 of each other (typical gap 3.26). On x86, PyTorch's tuned SIMD kernels beat the plain C; the C version exists to run where PyTorch cannot (no-FPU RISC-V, ESP32-S3).

| Version | Platform | Model size | Same action as fp32 (1,000 states) | Bit-exact vs Python int8 (200 states) | Time per inference |
| --- | --- | --- | --- | --- | --- |
| fp32 | PyTorch, x86 laptop, 1 thread | 6.64 MB | 100% (reference) | n/a | ~220 µs |
| int8 | Python reference | 1.66 MB | 98.1% | reference | n/a |
| int8 C | x86 laptop (i7-12700H, 1 thread) | 1.66 MB | 98.1% | 200 / 200 | ~1,200 µs |
| int8 C | RISC-V rv64gc, QEMU | 1.66 MB | 98.1% | 200 / 200 | 33.9 M instructions (emulated, so no timing) |
| int8 C | ESP32-S3 @ 240 MHz (plain C, weights in flash) | 1.66 MB | 98.1% | 200 / 200 | 255,750 µs |

**RISC-V inner loop.** One inference executes 33.9 M RISC-V instructions for 3.74 M multiply-accumulates (9.1 per MAC, measured with QEMU's execution log). The dense layer's loop, as compiled by `riscv64-linux-gnu-gcc -O2`, spends 7 instructions per multiply-accumulate and only 1 of them is the multiply:

```asm
.L26:
  lb    a5, 0(a2)      # load int8 weight
  lb    a0, 0(a3)      # load int8 activation
  addi  a3, a3, 1      # next activation
  addi  a2, a2, 1      # next weight
  mulw  a5, a5, a0     # multiply
  addw  a1, a1, a5     # accumulate (int32)
  bne   a3, a6, .L26   # loop
```

The model code contains no floating-point instructions (0 floating-point instructions in `objdump -d policy_rv.o`), so it would run on an integer-only RISC-V core. A fused multiply-accumulate or packed-SIMD instruction would remove most of the loop overhead, which is exactly the kind of trade-off a custom core can make.

**ESP32-S3.** The same `policy.c`, built with ESP-IDF v6.1.1 at `-O2`, is bit-exact on the real board (200/200) and takes 256 ms per decision at 240 MHz: 14.6 M multiply-accumulates per second, about 16 CPU cycles each. The 1.66 MB of weights live in external flash and stream through a 32 KB cache on every inference, and the plain C loop uses none of the S3's SIMD instructions, so this is the baseline for the ESP-NN comparison.

## Repository layout

```text
python/export.py      dump checkpoint weights + record test observations
python/quantize.py    int8 quantization, Python integer reference, C header generation
c/policy.c, policy.h  integer-only inference (conv, dense, requant, argmax)
c/main.c              parity test + timing (x86 and RISC-V)
c/weights.h, test_data.h   generated by quantize.py
esp32/main/main.c     parity test + timing on the board (builds the same c/policy.c)
esp32/sdkconfig.defaults, partitions.csv   16 MB flash, 3 MB app slot, 240 MHz, -O2
results/results.md    raw output of every run
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python python/export.py        # → artifacts/weights_fp32.npz, artifacts/obs.npy
python python/quantize.py      # → agreement %, c/weights.h, c/test_data.h

# x86
gcc -O2 -Wall -o c/policy_x86 c/main.c c/policy.c && ./c/policy_x86

# RISC-V (Ubuntu: sudo apt install gcc-riscv64-linux-gnu qemu-user)
riscv64-linux-gnu-gcc -O2 -static -o c/policy_rv c/main.c c/policy.c
qemu-riscv64 ./c/policy_rv

# ESP32-S3 (ESP-IDF v6.1.1 installed; board on /dev/ttyACM0)
. ~/esp/esp-idf/export.sh
cd esp32 && idf.py build && idf.py -p /dev/ttyACM0 flash monitor   # Ctrl+] to exit
```

## Limits, stated plainly

- **The policy itself is weak.** It was trained with a heuristic teacher and will be retrained. This project is about deployment fidelity (does the int8 port choose the same actions?), not about how well the policy plays.
- **QEMU timing is not hardware timing.** QEMU translates RISC-V instructions into x86 ones, so RISC-V performance is reported as instruction counts, not seconds.
- Quantization is per-tensor and calibrated on 1,000 recorded states; other states may quantize less well.

## Next steps

- Compare the plain-C kernels against Espressif's **ESP-NN** SIMD kernels on the same ESP32-S3.
- Try RISC-V vector auto-vectorization (`-march=rv64gcv`) and compare inner-loop instruction counts.
- Build bare-metal for a 32-bit, no-FPU target (`rv32im`) to match a small tapeout core.
- Retrain the policy without the heuristic teacher and re-run the same pipeline.

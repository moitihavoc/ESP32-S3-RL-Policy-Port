# Raw results

Every number in the README comes from one of the runs below. All runs on 2026-12-16 unless marked.

## Step 2: quantization (`python python/quantize.py`)

Laptop, repo `.venv` (numpy 2.5.5). Re-running it left `c/weights.h` and `c/test_data.h` byte-identical (`git diff --stat c/` empty).

```text
same action as fp32:   98.1% of 1000 states
logit error:           mean 0.1264, max 0.7723 (fp32 logits span -30.84 to 20.10)
model size:            fp32 6,644,244 B, int8 1,662,132 B
largest accumulator:   64,684 (int32 limit 2,147,483,647)
conv.0       requant M0=1178949826, shift=37
conv.2       requant M0=2126632230, shift=39
conv.5       requant M0=2103275783, shift=41
wrote c/weights.h and c/test_data.h (200 test states)
```

## Step 3: x86 laptop

CPU: 12th Gen Intel Core i7-12700H (1 thread). Compiler: gcc 13.3.0, `-O2`.

```text
$ cd c && gcc -O2 -Wall -o policy_x86 main.c policy.c && ./policy_x86
parity: 200/200 states bit-exact
time per inference: 1276.4 us (1000 runs)
$ ./policy_x86   # two more runs, timing line only
time per inference: 1239.1 us (1000 runs)
time per inference: 1185.2 us (1000 runs)
```

Reference, same laptop: PyTorch 2.15 fp32, `torch.set_num_threads(1)`, batch 1, same weights (logits checked against `artifacts/logits_fp32.npy`), 100 warm-up runs, then 3 × 1,000 runs:

```text
pytorch fp32, 1 thread, batch 1: 220.6 us/inference (1000 runs)
pytorch fp32, 1 thread, batch 1: 217.4 us/inference (1000 runs)
pytorch fp32, 1 thread, batch 1: 296.1 us/inference (1000 runs)
```

## Step 4: RISC-V rv64gc in QEMU

Laptop, riscv64-linux-gnu-gcc 13.3.0, qemu-riscv64 8.2.

```text
$ riscv64-linux-gnu-gcc -O2 -static -o policy_rv main.c policy.c && qemu-riscv64 ./policy_rv
parity: 200/200 states bit-exact
time per inference: 6776.3 us (1000 runs)        # emulated, not a hardware time

$ riscv64-linux-gnu-gcc -O2 -c policy.c -o policy_rv.o && riscv64-linux-gnu-size policy_rv.o
   text    data     bss     dec     hex filename
1663214       0   20096 1683310  19af6e policy_rv.o

$ riscv64-linux-gnu-objdump -d policy_rv.o | awk -F'\t' 'NF>=3{print $3}' | grep -c '^f'
0
```

Instruction count (measured earlier in a cloud sandbox with the same compiler and QEMU versions): QEMU's per-instruction exec log (`-one-insn-per-tb -d exec,nochain`) for a program running N inferences:

| N inferences | Instructions executed |
| --- | --- |
| 0 | 203,014 |
| 1 | 34,106,088 |
| 2 | 68,009,353 |

→ 33,903,074 instructions per inference; 3,742,080 MACs per inference → 9.1 instructions per MAC.

## Step 4b: ESP32-S3 board (2026-12-16)

Board: ESP32-S3 (QFN56) rev v0.2, 16 MB flash (DIO, 80 MHz), 8 MB PSRAM (unused). ESP-IDF v6.1.1, `-O2` (CONFIG_COMPILER_OPTIMIZATION_PERF), app image 2.0 MB.
Run: `cd esp32 && idf.py -p /dev/ttyACM0 flash monitor`; output captured over serial after a reset (boot log lines trimmed).

```text
ESP-ROM:esp32s3-20210327
rst:0x1 (POWERON),boot:0x8 (SPI_FAST_FLASH_BOOT)
mode:DIO, clock div:1
cpu: 240 MHz
parity: 200/200 states bit-exact
time per inference: 255750 us (20 runs)
done
```

Derived: 3,742,080 MACs / 0.25575 s = 14.6 M MAC/s; 240 MHz × 0.25575 s / 3,742,080 = 16.4 cycles per MAC.

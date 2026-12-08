# Validation: roofline vs llama.cpp

Model: Llama-3.2-3B-Instruct Q4_K_M, 2.01 GB of weights read per decode step, 112 KiB of KV-cache per token (F16).  
Hardware: Apple M2 (10-core GPU, 8 GB): 100 GB/s, 3.6 TFLOPS, ridge 36.0 FLOPs/byte, GPU memory cap 5.73 GB.

## Calibration (2 parameters, each fitted on 1 point)

- **eta_bw = 0.74**: llama.cpp reaches 74% of datasheet bandwidth at batch 1, empty context.
- **eta_compute = 0.47**: the heaviest batch run reached 1701 GFLOP/s, 47% of datasheet FP16 peak.
- Held-out points: 34. Mean absolute error: ideal roofline 71%, calibrated roofline 22%.

## Batch 1, context sweep

| KV-cache | Context | Status | Measured tok/s | Ideal | Calibrated | Calibrated error | Achieved GB/s | Model: memory GB |
|---|---|---|---|---|---|---|---|---|
| f16 | 0 | ok | 36.9 | 49.6 | 36.9 | +0% | 74 | 2.52 |
| f16 | 512 | ok | 35.7 | 48.2 | 35.9 | +0% | 74 | 2.57 |
| f16 | 1024 | ok | 34.8 | 46.9 | 34.9 | +0% | 74 | 2.63 |
| f16 | 2048 | ok | 32.4 | 44.4 | 33.1 | +2% | 73 | 2.75 |
| f16 | 4096 | ok | 26.2 | 40.2 | 29.9 | +14% | 65 | 2.99 |
| f16 | 6144 | ok | 26.3 | 36.8 | 27.4 | +4% | 72 | 3.22 |
| f16 | 8192 | ok | 25.5 | 33.8 | 25.2 | -1% | 75 | 3.45 |
| f16 | 12288 | ok | 18.4 | 29.2 | 21.7 | +18% | 63 | 3.92 |
| f16 | 16384 | skipped_mem_guard | — | — | — | — | — | 4.39 |
| q8_0 | 0 | ok | 37.4 | 49.7 | 36.9 | -1% | 75 | 2.51 |
| q8_0 | 512 | ok | 36.4 | 48.9 | 36.4 | -0% | 75 | 2.54 |
| q8_0 | 1024 | ok | 34.7 | 48.2 | 35.8 | +3% | 72 | 2.58 |
| q8_0 | 2048 | ok | 31.6 | 46.8 | 34.8 | +10% | 68 | 2.64 |
| q8_0 | 4096 | ok | 27.9 | 44.2 | 32.9 | +18% | 63 | 2.76 |
| q8_0 | 6144 | ok | 27.2 | 41.9 | 31.2 | +14% | 65 | 2.89 |
| q8_0 | 8192 | ok | 25.9 | 39.8 | 29.6 | +14% | 65 | 3.01 |
| q8_0 | 12288 | ok | 22.8 | 36.2 | 26.9 | +18% | 63 | 3.26 |
| q8_0 | 16384 | ok | 19.9 | 33.2 | 24.7 | +24% | 60 | 3.51 |


## Batch sweep

| Prompt | Batch | Status | Measured tok/s | Ideal | Calibrated | Calibrated error | FLOPs/byte | Achieved GFLOP/s | Model says |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | ok | 39.6 | 49.3 | 36.7 | -7% | 3.2 | 256 | memory |
| 128 | 2 | ok | 51.5 | 97.6 | 72.6 | +41% | 6.3 | 334 | memory |
| 128 | 4 | ok | 90.1 | 191.8 | 142.7 | +58% | 12.4 | 584 | memory |
| 128 | 8 | ok | 167.0 | 370.5 | 262.5 | +57% | 24.0 | 1082 | compute |
| 128 | 16 | ok | 199.1 | 555.5 | 262.5 | +32% | 44.9 | 1290 | compute |
| 128 | 32 | ok | 276.4 | 555.5 | 262.5 | -5% | 79.7 | 1791 | compute |
| 128 | 64 | ok | 262.5 | 555.5 | 262.5 | +0% | 129.9 | 1701 | compute |
| 512 | 1 | ok | 34.2 | 48.2 | 35.9 | +5% | 3.2 | 226 | memory |
| 512 | 2 | ok | 50.1 | 93.6 | 69.6 | +39% | 6.2 | 331 | memory |
| 512 | 4 | ok | 85.0 | 176.9 | 131.6 | +55% | 11.7 | 562 | memory |
| 512 | 8 | ok | 154.8 | 318.5 | 237.0 | +53% | 21.1 | 1024 | memory |
| 512 | 16 | ok | 190.9 | 531.3 | 257.3 | +35% | 35.1 | 1263 | compute |
| 512 | 32 | skipped_mem_guard | — | — | — | — | — | — | — |
| 512 | 64 | skipped_mem_guard | — | — | — | — | — | — | — |
| 1024 | 1 | ok | 35.6 | 46.9 | 34.9 | -2% | 3.2 | 242 | memory |
| 1024 | 2 | ok | 45.5 | 88.7 | 66.0 | +45% | 6.0 | 309 | memory |
| 1024 | 4 | ok | 77.3 | 160.2 | 119.2 | +54% | 10.9 | 525 | memory |
| 1024 | 8 | ok | 138.8 | 268.3 | 199.6 | +44% | 18.2 | 942 | memory |
| 1024 | 16 | skipped_mem_guard | — | — | — | — | — | — | — |
| 1024 | 32 | skipped_mem_guard | — | — | — | — | — | — | — |
| 1024 | 64 | skipped_mem_guard | — | — | — | — | — | — | — |
| 2048 | 1 | ok | 33.5 | 44.4 | 33.1 | -1% | 3.2 | 240 | memory |
| 2048 | 2 | ok | 43.7 | 80.4 | 59.8 | +37% | 5.7 | 312 | memory |
| 2048 | 4 | ok | 74.3 | 134.9 | 100.3 | +35% | 9.6 | 531 | memory |
| 2048 | 8 | skipped_mem_guard | — | — | — | — | — | — | — |
| 2048 | 16 | skipped_mem_guard | — | — | — | — | — | — | — |
| 2048 | 32 | skipped_mem_guard | — | — | — | — | — | — | — |
| 2048 | 64 | skipped_mem_guard | — | — | — | — | — | — | — |


Positive error = model over-predicts. Errors exclude the 2 points used for fitting.

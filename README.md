# LLM Inference Roofline Model

Predicts how fast an LLM generates tokens on a given piece of hardware before you run it, checks
those predictions against llama.cpp measurements, and includes a Claude-powered agent that sweeps
hardware and batch configurations to find where inference is memory-bound.

**Stack:** Python, llama.cpp (Metal), LangChain + Claude (tool calling), pandas, matplotlib

## Highlights

- **Validated against real measurements.** The model has two fitted constants, each fitted on a
  single run. It predicts batch-1 decode speed within a median 7% (at most 24%) from 0 to 16K
  context, and within 22% on average over 34 held-out runs. Using datasheet numbers alone gives a
  71% average error.
- **Explains where it misses.** As KV-cache reads grow with context, effective bandwidth falls from
  75 GB/s to 60–63 GB/s, which points to the attention kernels. At batch 2–8, llama.cpp switches
  to kernels that move weights at about 50 GB/s instead of 80.
- **Answers design questions with an agent.** Claude, through LangChain tools, sweeps hardware
  (Apple M2 to H100), batch size and context length, and reports the memory-bound regimes. One
  analysis costs about $0.03.

![Roofline](results/llama-3.2-3b-q4_k_m/figures/roofline.png)

## The idea

Each decode step generates one token for each of `B` sequences. It must:

- **read every weight once.** This is shared by the whole batch.
- **read each sequence's KV-cache.** This is not shared and grows with context length `L`.
- **do about 2 FLOPs per weight per token**, plus attention.

The step can't finish faster than the slower of two limits:

```
t_mem     = (weight bytes + B · L · KV bytes per token) / memory bandwidth
t_compute = B · (2 · params + attention FLOPs(L))     / peak FLOP/s
t_step    = max(t_mem, t_compute)        throughput = B / t_step
```

At batch 1, decode reads several gigabytes to do a few GFLOPs, so it is memory-bound. Batching
raises the FLOPs done per byte read until the step crosses the hardware's *ridge point* and turns
compute-bound. Long contexts work against this: KV-cache traffic grows with the batch, so it can
keep the step memory-bound however large the batch gets.

## Results (Apple M2, 8 GB, llama.cpp Metal)

Main model: **Llama-3.2-3B-Instruct Q4_K_M** (2.01 GB of weights, 112 KiB of KV-cache per token).
A partial run on **Llama-3.1-8B-Instruct Q4_K_M** is included as a spot check (see Limitations).

| | |
|---|---|
| Configurations measured | 36 (batch 1–64, context 0–16K, F16 and Q8_0 KV-cache) |
| Ideal roofline (datasheet numbers, no fitting) | over-predicts by 71% on average |
| Calibrated roofline (2 efficiency factors, each fitted on 1 point) | **22% mean error on 34 held-out points** |
| Batch 1, context 0–16K | **0–24% error**, median 7% |
| Bandwidth llama.cpp reaches at batch 1 | 74 GB/s, 74% of the 100 GB/s datasheet figure |
| Peak compute reached (batch 32) | 1.79 TFLOPS, 50% of the 3.6 TFLOPS FP16 datasheet figure |
| Memory-bound to compute-bound crossover, 128-token prompt | throughput levels off between batch 16 and 32 |

With only two fitted constants, the remaining error follows a pattern rather than looking like
noise. The next section explains where it comes from.

![Decode speed vs context](results/llama-3.2-3b-q4_k_m/figures/context_sweep.png)
![Throughput vs batch size](results/llama-3.2-3b-q4_k_m/figures/batch_sweep.png)

### Where prediction and measurement diverge

1. **Long contexts: attention reads the KV-cache less efficiently than matmuls read weights.**
   At batch 1, achieved bandwidth falls from 74–75 GB/s at short context to 60–63 GB/s at
   12–16K tokens. The calibrated model fits one bandwidth efficiency for all bytes, so its error
   grows with context (up to +24% beyond 4K). Q8_0 KV-cache halves the KV bytes and narrows
   the long-context slowdown: at 12K context it runs 22.8 tok/s against 18.4 for F16. That is a
   1.24× speedup, and the model predicts 1.24×.
   ![Achieved bandwidth](results/llama-3.2-3b-q4_k_m/figures/achieved_bandwidth.png)

2. **Batches of 2–8: llama.cpp switches kernels.** The roofline expects batch 2 to nearly double
   throughput, because weights are read once for both sequences. Measured, batch 2 is only 1.3×
   batch 1. The step time jumps from 25 ms (batch 1) to 39 ms (batch 2), then stays nearly flat
   up to batch 8 (48 ms). So the memory-bound regime is still there, but the multi-row kernels
   move weights at about 45–53 GB/s instead of 80 GB/s. This accounts for the model's
   +35–58% over-prediction at batch 2–8.

3. **The crossover lands near the ideal ridge point, not the calibrated one.** Bandwidth and
   compute efficiency both drop in the batched kernels, so the measured knee (batch 16–32) sits
   closer to the datasheet ridge (36 FLOPs/byte, about batch 11) than to the calibrated model's
   batch 8.

4. **Memory capacity is the binding limit on an 8 GB machine.** Metal caps a process at 5.73 GB.
   For the 8B model, llama.cpp ran at 3K context and ran out of GPU memory at 4K. With the
   scratch-buffer size llama.cpp reported (0.28 GB), the model puts the limit at 3.8K. With its
   default 0.5 GB estimate it says 2.4K, which errs on the safe side. For the 3B sweeps, the runner uses the model
   to skip configurations predicted to need more than 4.2 GB (hollow circles in the charts), so
   the machine stays usable.

### 8B spot check (batch 1, partial run)

| Context | 0 | 256 | 512 | 3072 | 4096 |
|---|---|---|---|---|---|
| Measured tok/s | 17.3 | 16.6 | 15.8 | 15.2 | out of GPU memory |
| Ideal roofline | 21.6 | 21.5 | 21.3 | 19.9 | 19.4 (exceeds memory) |

The 8B model reaches 80% of datasheet bandwidth at batch 1, in line with the 3B's 74%. The 1K and
2K points were lost to system swapping and are left out.

## Design-space agent

`agent/` wraps the roofline model as five LangChain tools and gives them to Claude (Sonnet 5.5 by
default):

| Tool | What it does |
|---|---|
| `list_options` | Lists hardware (M2 to H100), models (Llama 1B–70B), quantizations and KV-cache types |
| `predict_decode` | Predicts one configuration: tok/s, which limit binds, arithmetic intensity, memory fit |
| `sweep_design_space` | Grid over models × hardware × batch × context (capped at 60 rows) |
| `find_bottleneck_regimes` | Per context length: crossover batch, largest batch that fits, KV share of traffic |
| `get_measured_efficiency` | The efficiency factors measured in this project, to make predictions realistic |

```bash
python -m agent.agent "Llama-3.1-70B at 8K context: which hardware, and is batching worth it?"
```

Every run is capped at 8 LLM calls, 15 tool calls and 4,000 output tokens per call, and prints
its token usage and cost. Tool results stay compact, and the system prompt and tool definitions
are cached between steps.

Example run ([full report](results/agent_reports/20261207_203859.md)): asked about Llama-3.1-70B at
8K context with realistic efficiency, the agent called `list_options`, `get_measured_efficiency`,
one `sweep_design_space` (5 machines × 3 batch sizes) and `find_bottleneck_regimes`. It found:

- the model is memory-bound on every machine where it fits
- the RTX 4090 cannot hold it, and a 64 GB Mac fits only batch 1 (about 6.6 tok/s)
- an H100 fits at most batch 12, where batch 8 already gives 5.6× the throughput of batch 1

It also noted that the efficiency factors were measured on Apple M2. The run took 3 Claude Sonnet
5.5 calls and cost $0.028.

One result the model surfaces (via `find_bottleneck_regimes`): **Llama-3.1-70B on an H100 never becomes compute-bound at 2K
context or longer.** Each extra sequence adds 0.20 ms of KV-cache reads but only 0.14 ms of
compute, so a bigger batch raises throughput without escaping the bandwidth limit.

## Repository layout

```
roofline/   hardware.py  models.py (incl. exact GGUF byte counts)  roofline.py (decode-step model)
bench/      run_bench.py: llama-bench / llama-batched-bench sweeps, one process per run,
            out-of-memory runs recorded, memory guard, reruns of single noisy points
analysis/   validate.py: calibration, held-out error, charts, validation_summary.md
agent/      tools.py, agent.py: LangChain tool-calling agent
tests/      unit tests for the roofline math
results/    raw CSVs, validated CSVs, figures, summaries (per model)
```

## Reproduce

```bash
brew install llama.cpp
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# put a GGUF at models/llama-3.2-3b-q4_k_m.gguf (e.g. `ollama pull llama3.2:3b` and link the blob)
.venv/bin/python -m pytest tests                    # roofline math
.venv/bin/python -m bench.run_bench --exp all       # ~30 min on an M2; close heavy apps first
.venv/bin/python -m analysis.validate               # charts + summary
echo "ANTHROPIC_API_KEY=..." > .env                 # for the agent only
.venv/bin/python -m agent.agent --list-tools
```

## Limitations

- Measurements come from one machine (M2, 8 GB) and one engine (llama.cpp). Hardware entries for
  other machines use datasheet peaks, and the measured efficiencies may not carry over to them.
- The 8 GB memory cap limited the sweeps: batch ≥ 16 only at short prompts, context ≤ 16K.
- The model covers decode only. It does not cover prefill, speculative decoding or multi-GPU
  communication.
- Benchmarks ran on a machine in normal use. Free memory and swap are logged for every run; runs
  hit by swapping were identified from those logs and rerun (`rerun` column in the CSVs).

## License

MIT. See [LICENSE](LICENSE).

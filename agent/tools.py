"""Tools the design-space agent can call. All are local roofline math: no LLM,
no network. Outputs are kept compact because every byte returned is billed
as input tokens on the agent's next turn.
"""
import json
from pathlib import Path

from langchain.tools import tool

from roofline.hardware import HARDWARE, get_hardware
from roofline.models import BITS_PER_WEIGHT, KV_BYTES, MODELS, get_model
from roofline.roofline import crossover_batch, decode_step, max_batch_that_fits

ROOT = Path(__file__).resolve().parent.parent
MAX_ROWS = 60  # cap sweep output so one tool call cannot blow up the bill


def _r(x, n=1):
    return None if x is None else round(float(x), n)


@tool
def list_options() -> str:
    """List the hardware, models, weight quantizations and KV-cache types the
    roofline model knows about, with their key specs. Call this first."""
    hw = {k: {"name": h.name, "bw_gbs": h.mem_bw_gbs, "tflops": h.peak_tflops,
              "mem_gb": h.mem_gb, "usable_gb": _r(h.usable_bytes / 1e9, 1),
              "ridge_flops_per_byte": _r(h.ridge)} for k, h in HARDWARE.items()}
    models = {k: {"params_b": _r(m.total_params / 1e9, 2), "layers": m.n_layers,
                  "kv_heads": m.n_kv_heads, "kv_kib_per_token_f16": _r(m.kv_bytes_per_token() / 1024, 0)}
              for k, m in MODELS.items()}
    return json.dumps({"hardware": hw, "models": models, "weight_quants": list(BITS_PER_WEIGHT),
                       "kv_dtypes": list(KV_BYTES)})


@tool
def predict_decode(model: str, hardware: str, batch: int = 1, context: int = 0,
                   quant: str = "q4_k_m", kv_dtype: str = "f16",
                   bw_efficiency: float = 1.0, compute_efficiency: float = 1.0) -> str:
    """Predict one decode step for a single configuration.

    batch: parallel sequences. context: tokens already in each sequence's KV-cache.
    bw_efficiency / compute_efficiency: fraction of datasheet peak that is
    achievable (1.0 = ideal roofline). get_measured_efficiency gives real values.
    Returns throughput, which limit binds, arithmetic intensity, memory need and fit.
    """
    m, hw = get_model(model, quant), get_hardware(hardware)
    e = decode_step(m, hw, batch, context, kv_dtype, bw_efficiency, compute_efficiency)
    return json.dumps({
        "model": model, "quant": quant, "hardware": hardware, "batch": batch, "context": context,
        "tokens_per_s": _r(e.tokens_per_s), "tokens_per_s_per_seq": _r(e.tokens_per_s_per_seq),
        "bound": e.bound, "t_mem_ms": _r(e.t_mem_s * 1e3, 2), "t_compute_ms": _r(e.t_compute_s * 1e3, 2),
        "intensity_flops_per_byte": _r(e.intensity), "ridge": _r(e.ridge),
        "weights_gb_per_step": _r(e.bytes_weights / 1e9, 2), "kv_gb_per_step": _r(e.bytes_kv / 1e9, 2),
        "mem_required_gb": _r(e.mem_required_gb, 2), "usable_gb": _r(hw.usable_bytes / 1e9, 1),
        "fits": e.fits,
    })


@tool
def sweep_design_space(models: list[str], hardware: list[str], batches: list[int],
                       contexts: list[int], quant: str = "q4_k_m", kv_dtype: str = "f16",
                       bw_efficiency: float = 1.0, compute_efficiency: float = 1.0) -> str:
    """Predict every combination of models x hardware x batches x contexts.

    Returns one compact row per configuration (at most 60; narrow the grid if
    it is larger) plus counts of memory-bound, compute-bound and
    does-not-fit configurations. Row fields: model, hw, B (batch), L (context),
    tps (aggregate tokens/s), tps_seq (tokens/s per sequence), bound, mem_gb, fits.
    """
    n = len(models) * len(hardware) * len(batches) * len(contexts)
    if n > MAX_ROWS:
        return json.dumps({"error": f"grid has {n} configurations; max is {MAX_ROWS}. "
                                    "Use fewer values or split into several calls."})
    rows, counts = [], {"memory": 0, "compute": 0, "does_not_fit": 0}
    for mk in models:
        m = get_model(mk, quant)
        for hk in hardware:
            hw = get_hardware(hk)
            for b in batches:
                for c in contexts:
                    e = decode_step(m, hw, b, c, kv_dtype, bw_efficiency, compute_efficiency)
                    counts[e.bound] += 1
                    counts["does_not_fit"] += not e.fits
                    rows.append({"model": mk, "hw": hk, "B": b, "L": c, "tps": _r(e.tokens_per_s),
                                 "tps_seq": _r(e.tokens_per_s_per_seq), "bound": e.bound[:3],
                                 "mem_gb": _r(e.mem_required_gb), "fits": e.fits})
    return json.dumps({"counts": counts, "rows": rows}, separators=(",", ":"))


@tool
def find_bottleneck_regimes(model: str, hardware: str, contexts: list[int],
                            quant: str = "q4_k_m", kv_dtype: str = "f16",
                            bw_efficiency: float = 1.0, compute_efficiency: float = 1.0) -> str:
    """For each context length, find where the bottleneck shifts.

    Returns the batch size at which decode turns compute-bound (null if it
    never does, because per-sequence KV-cache reads keep it memory-bound), the
    largest batch that fits in memory, whether the compute-bound regime is
    reachable before memory runs out, and the share of bytes per step that is
    KV-cache (rather than weights) at batch 1 and at the largest batch.
    """
    m, hw = get_model(model, quant), get_hardware(hardware)
    out = []
    for c in contexts:
        xb = crossover_batch(m, hw, c, kv_dtype, bw_efficiency, compute_efficiency)
        bmax = max_batch_that_fits(m, hw, c, kv_dtype)
        row = {"L": c, "crossover_batch": None if xb == float("inf") else _r(xb),
               "max_batch_fits": bmax,
               "compute_bound_reachable": bool(bmax >= 1 and xb != float("inf") and xb <= bmax)}
        for label, b in (("b1", 1), ("bmax", bmax)):
            if b >= 1:
                e = decode_step(m, hw, b, c, kv_dtype, bw_efficiency, compute_efficiency)
                row[f"kv_share_{label}"] = _r(e.bytes_kv / (e.bytes_kv + e.bytes_weights), 2)
                row[f"tps_{label}"] = _r(e.tokens_per_s)
        out.append(row)
    return json.dumps({"model": model, "hardware": hardware, "quant": quant, "kv_dtype": kv_dtype,
                       "weights_gb": _r(m.weight_bytes_resident / 1e9, 2), "regimes": out},
                      separators=(",", ":"))


@tool
def get_measured_efficiency() -> str:
    """Efficiency factors measured by benchmarking llama.cpp on the Apple M2
    (8 GB) in this project: the fraction of datasheet bandwidth and FLOPs that
    real kernels reached. Use them to turn ideal roofline numbers into
    realistic ones. They are measured on Apple M2 + llama.cpp only; applying
    them to other hardware or inference engines is an assumption, so say so.
    """
    found = {}
    for p in sorted((ROOT / "results").glob("*/validation.json")):
        found[p.parent.name] = json.loads(p.read_text())
    if not found:
        return json.dumps({"error": "no validation results yet; run python -m analysis.validate"})
    return json.dumps(found)


TOOLS = [list_options, predict_decode, sweep_design_space, find_bottleneck_regimes, get_measured_efficiency]

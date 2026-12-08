"""Roofline model for the decode phase of LLM inference.

One decode step generates one token for each of `batch` sequences, each of
which already has `context` tokens in its KV-cache. The step must

  * read every weight once (shared by the whole batch), and
  * read each sequence's KV-cache (not shared),

and do 2 FLOPs per weight per token plus the attention math. Its time is
bounded below by whichever is slower:

  t_mem     = bytes / (bandwidth * eta_bw)
  t_compute = FLOPs / (peak FLOPs * eta_compute)

eta_bw and eta_compute default to 1.0 (the ideal roofline). The validation
step fits them from measurements.
"""
from dataclasses import dataclass, asdict
import math

from .hardware import Hardware
from .models import ModelSpec

DEFAULT_COMPUTE_BUFFER_GB = 0.5  # llama.cpp scratch buffers, roughly


@dataclass
class DecodeEstimate:
    batch: int
    context: int
    bytes_weights: float
    bytes_kv: float
    flops: float
    intensity: float          # FLOPs per byte for this step
    ridge: float              # hardware FLOPs per byte at the knee
    t_mem_s: float
    t_compute_s: float
    t_step_s: float
    bound: str                # "memory" or "compute"
    tokens_per_s: float       # aggregate over the batch
    tokens_per_s_per_seq: float
    mem_required_gb: float
    fits: bool

    def as_dict(self) -> dict:
        return asdict(self)


def attention_flops_per_token(m: ModelSpec, context: int) -> float:
    """QK^T and softmax(QK^T)V: 2 matmuls of 2*d_attn FLOPs per cached token, per layer."""
    return 4 * m.n_layers * m.d_attn * (context + 1)


def flops_per_token(m: ModelSpec, context: int) -> float:
    return 2 * m.matmul_params + attention_flops_per_token(m, context)


def memory_required_bytes(m: ModelSpec, batch: int, context: int, kv_dtype: str = "f16",
                          compute_buffer_gb: float = DEFAULT_COMPUTE_BUFFER_GB) -> float:
    return (m.weight_bytes_resident
            + batch * (context + 1) * m.kv_bytes_per_token(kv_dtype)
            + compute_buffer_gb * 1e9)


def decode_step(m: ModelSpec, hw: Hardware, batch: int = 1, context: int = 0,
                kv_dtype: str = "f16", eta_bw: float = 1.0, eta_compute: float = 1.0,
                compute_buffer_gb: float = DEFAULT_COMPUTE_BUFFER_GB) -> DecodeEstimate:
    if batch < 1 or context < 0:
        raise ValueError("batch must be >= 1 and context >= 0")
    kv_tok = m.kv_bytes_per_token(kv_dtype)
    bytes_w = m.weight_bytes_read
    bytes_kv = batch * (context + 1) * kv_tok  # read the cache, write the new token
    flops = batch * flops_per_token(m, context)
    total_bytes = bytes_w + bytes_kv

    t_mem = total_bytes / (hw.bw * eta_bw)
    t_comp = flops / (hw.flops * eta_compute)
    t = max(t_mem, t_comp)
    mem_req = memory_required_bytes(m, batch, context, kv_dtype, compute_buffer_gb)
    return DecodeEstimate(
        batch=batch,
        context=context,
        bytes_weights=bytes_w,
        bytes_kv=bytes_kv,
        flops=flops,
        intensity=flops / total_bytes,
        ridge=hw.ridge * eta_compute / eta_bw,
        t_mem_s=t_mem,
        t_compute_s=t_comp,
        t_step_s=t,
        bound="memory" if t_mem >= t_comp else "compute",
        tokens_per_s=batch / t,
        tokens_per_s_per_seq=1 / t,
        mem_required_gb=mem_req / 1e9,
        fits=mem_req <= hw.usable_bytes,
    )


def crossover_batch(m: ModelSpec, hw: Hardware, context: int = 0, kv_dtype: str = "f16",
                    eta_bw: float = 1.0, eta_compute: float = 1.0) -> float:
    """Smallest batch at which decode becomes compute-bound at this context.

    Solves B * f / F = (W + B * k) / BW for B, where f is FLOPs per token,
    W the weight bytes and k the KV bytes per sequence. Returns math.inf when
    the per-sequence KV traffic alone keeps the step memory-bound: then
    batching never reaches the compute roof.
    """
    bw = hw.bw * eta_bw
    fl = hw.flops * eta_compute
    f = flops_per_token(m, context)
    k = (context + 1) * m.kv_bytes_per_token(kv_dtype)
    denom = f / fl - k / bw
    if denom <= 0:
        return math.inf
    return (m.weight_bytes_read / bw) / denom


def max_batch_that_fits(m: ModelSpec, hw: Hardware, context: int, kv_dtype: str = "f16",
                        compute_buffer_gb: float = DEFAULT_COMPUTE_BUFFER_GB) -> int:
    free = hw.usable_bytes - m.weight_bytes_resident - compute_buffer_gb * 1e9
    if free <= 0:
        return 0
    return int(free // ((context + 1) * m.kv_bytes_per_token(kv_dtype)))


def sweep(m: ModelSpec, hw: Hardware, batches, contexts, **kw):
    """Grid of decode estimates as a pandas DataFrame."""
    import pandas as pd

    rows = [decode_step(m, hw, b, c, **kw).as_dict() for b in batches for c in contexts]
    return pd.DataFrame(rows)

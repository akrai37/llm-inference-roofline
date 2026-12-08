"""Hardware specs used by the roofline model.

Numbers are vendor datasheet peaks (dense, no sparsity). Real kernels reach
only a fraction of these; that gap is measured in the validation step, not
hidden in these numbers.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Hardware:
    name: str
    mem_bw_gbs: float        # peak memory bandwidth, GB/s
    peak_tflops: float       # peak FP16 matmul throughput, TFLOPS (dense)
    mem_gb: float            # total memory available to the accelerator, GB
    usable_frac: float = 0.95  # share of mem_gb a single process can use

    @property
    def bw(self) -> float:
        """Bandwidth in bytes/s."""
        return self.mem_bw_gbs * 1e9

    @property
    def flops(self) -> float:
        """Peak FLOP/s."""
        return self.peak_tflops * 1e12

    @property
    def ridge(self) -> float:
        """Ridge point: FLOPs per byte needed to become compute-bound."""
        return self.flops / self.bw

    @property
    def usable_bytes(self) -> float:
        return self.mem_gb * self.usable_frac * 1e9


# Apple GPUs share system RAM; Metal caps one process at
# recommendedMaxWorkingSetSize. On the 8 GB M2 used here llama.cpp reports
# 5726.63 MB, so usable_frac = 5.727 / 8.0 = 0.716.
HARDWARE = {
    "m2_8gb": Hardware("Apple M2 (10-core GPU, 8 GB)", 100, 3.6, 8, 0.716),
    "m2_pro_32gb": Hardware("Apple M2 Pro (19-core GPU, 32 GB)", 200, 6.8, 32, 0.75),
    "m2_max_64gb": Hardware("Apple M2 Max (38-core GPU, 64 GB)", 400, 13.6, 64, 0.75),
    "m3_max_64gb": Hardware("Apple M3 Max (40-core GPU, 64 GB)", 400, 16.4, 64, 0.75),
    "rtx_4090": Hardware("NVIDIA RTX 4090 (24 GB)", 1008, 165.2, 24),
    "l4": Hardware("NVIDIA L4 (24 GB)", 300, 121, 24),
    "a100_80gb": Hardware("NVIDIA A100 SXM (80 GB)", 2039, 312, 80),
    "h100_sxm": Hardware("NVIDIA H100 SXM (80 GB)", 3350, 989, 80),
}


def get_hardware(key: str) -> Hardware:
    try:
        return HARDWARE[key]
    except KeyError:
        raise KeyError(f"unknown hardware '{key}'. Options: {sorted(HARDWARE)}") from None

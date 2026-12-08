import math
from pathlib import Path

import pytest

from roofline.hardware import get_hardware
from roofline.models import get_model, load_gguf
from roofline.roofline import crossover_batch, decode_step, max_batch_that_fits

ROOT = Path(__file__).resolve().parent.parent
M2 = get_hardware("m2_8gb")
H100 = get_hardware("h100_sxm")


def test_param_counts_match_published_sizes():
    assert get_model("llama-3.1-8b").total_params == pytest.approx(8.03e9, rel=0.01)
    assert get_model("llama-3.2-3b").total_params == pytest.approx(3.21e9, rel=0.01)
    assert get_model("llama-3.1-70b").total_params == pytest.approx(70.6e9, rel=0.01)


def test_kv_bytes_per_token_llama_8b():
    # 32 layers * 8 KV heads * 128 dims * (K and V) * 2 bytes
    assert get_model("llama-3.1-8b").kv_bytes_per_token("f16") == 32 * 8 * 128 * 2 * 2


def test_batch1_is_memory_bound_and_matches_bandwidth_over_bytes():
    m = get_model("llama-3.1-8b")
    e = decode_step(m, M2, batch=1, context=0)
    assert e.bound == "memory"
    assert e.tokens_per_s == pytest.approx(M2.bw / (e.bytes_weights + e.bytes_kv))


def test_large_batch_short_context_turns_compute_bound():
    e = decode_step(get_model("llama-3.1-8b"), M2, batch=64, context=0)
    assert e.bound == "compute"


def test_crossover_batch_is_where_the_two_times_meet():
    m = get_model("llama-3.1-8b")
    xb = crossover_batch(m, M2, context=512)
    e = decode_step(m, M2, batch=1, context=512)
    # at the crossover batch the memory and compute times are equal
    t_mem = (e.bytes_weights + xb * e.bytes_kv) / M2.bw
    t_comp = xb * e.flops / M2.flops
    assert t_mem == pytest.approx(t_comp, rel=1e-9)
    assert decode_step(m, M2, math.floor(xb), 512).bound == "memory"
    assert decode_step(m, M2, math.ceil(xb), 512).bound == "compute"


def test_long_context_never_compute_bound_on_h100():
    # per-sequence KV reads cost more time than per-sequence FLOPs
    assert crossover_batch(get_model("llama-3.1-70b"), H100, context=2048) == math.inf


def test_more_context_is_slower():
    m = get_model("llama-3.1-8b")
    speeds = [decode_step(m, M2, 1, c).tokens_per_s for c in (0, 1024, 4096, 16384)]
    assert speeds == sorted(speeds, reverse=True)


def test_q8_kv_cache_is_faster_than_f16_at_long_context():
    m = get_model("llama-3.1-8b")
    assert decode_step(m, M2, 1, 8192, "q8_0").tokens_per_s > decode_step(m, M2, 1, 8192, "f16").tokens_per_s


def test_8b_does_not_fit_8gb_m2_at_long_context():
    m = get_model("llama-3.1-8b")
    assert max_batch_that_fits(m, M2, 8192) == 0
    assert not decode_step(m, M2, 1, 8192).fits


@pytest.mark.parametrize("name,key", [("llama-3.1-8b-q4_k_m", "llama-3.1-8b"),
                                      ("llama-3.2-3b-q4_k_m", "llama-3.2-3b")])
def test_analytic_bytes_close_to_gguf_file(name, key):
    path = ROOT / "models" / f"{name}.gguf"
    if not path.exists():
        pytest.skip(f"{path} not present")
    exact = load_gguf(str(path))
    assert get_model(key).weight_bytes_read == pytest.approx(exact.weight_bytes_read, rel=0.03)
    assert exact.kv_bytes_per_token() == get_model(key).kv_bytes_per_token()

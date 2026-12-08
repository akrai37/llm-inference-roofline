"""Measure decode throughput with llama.cpp and save it as CSV.

Two experiments:

  context  llama-bench, batch 1, KV-cache depth swept (tokens already in context)
  batch    llama-batched-bench, number of parallel sequences swept at several
           prompt lengths

Every configuration runs in its own process, so a GPU out-of-memory error is
recorded as a result (status="oom") instead of ending the sweep.

Usage:
  python -m bench.run_bench --exp context
  python -m bench.run_bench --exp batch
  python -m bench.run_bench --exp all --quick
  python -m bench.run_bench --model llama-3.1-8b-q4_k_m --depths 0,512,1024,2048,3072
"""
import argparse
import csv
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DEFAULT_MODEL = "llama-3.2-3b-q4_k_m"
RESULTS = ROOT / "results"

# On an 8 GB M2 the default 512-token ubatch runs the GPU out of memory while
# processing the prompt. 128 avoids that; it does not change decode, which
# processes one token per sequence per step.
UBATCH = 128
TIMEOUT_S = 600
# Skip any run the roofline model predicts needs more than this much memory,
# so the Mac stays usable while benchmarks run (8 GB machine).
DEFAULT_MAX_MEM_GB = 4.2


def predicted_mem_gb(spec, batch: int, tokens_per_seq: int, kv: str) -> float:
    from roofline.roofline import memory_required_bytes
    return memory_required_bytes(spec, batch, tokens_per_seq, kv) / 1e9


def system_state() -> dict:
    """Free memory and swap at run time, since background apps skew results."""
    state = {}
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
        m = re.search(r"free percentage: (\d+)%", out)
        state["mem_free_pct"] = int(m.group(1)) if m else None
    except FileNotFoundError:
        state["mem_free_pct"] = None
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    state["swap_used_mb"] = float(m.group(1)) if m else None
    return state


def run(cmd: list[str]) -> tuple[str, str, int]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
        return p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        return "", "timeout", -1


def classify_failure(stderr: str) -> str:
    if "OutOfMemory" in stderr or "Insufficient Memory" in stderr or "failed to allocate" in stderr:
        return "oom"
    if stderr == "timeout":
        return "timeout"
    return "error"


def merge_rows(path: Path, rows: list[dict]) -> list[dict]:
    """Rows from an existing results file, with any configuration that was
    just re-measured replaced by the new run. Lets a few noisy points be rerun
    without redoing the whole sweep."""
    if not path.exists():
        return rows
    key = lambda r: (r["exp"], r["kv_type"], int(float(r["batch"])), int(float(r["depth"])))
    new_keys = {key(r) for r in rows}
    with open(path, newline="") as f:
        old = [r for r in csv.DictReader(f) if key(r) not in new_keys]
    for r in rows:
        r["rerun"] = True
    return old + rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def context_sweep(model, spec, max_mem_gb, depths, n_gen, reps, kv_types) -> list[dict]:
    rows = []
    for kv in kv_types:
        for d in depths:
            need = predicted_mem_gb(spec, 1, d + n_gen, kv)
            if need > max_mem_gb:
                rows.append({"exp": "context", "kv_type": kv, "batch": 1, "depth": d, "n_gen": n_gen,
                             "mean_context": d + n_gen / 2, "status": "skipped_mem_guard",
                             "predicted_mem_gb": round(need, 2)})
                print(f"[context] kv={kv:5} depth={d:6}  skipped (needs ~{need:.1f} GB)", flush=True)
                continue
            cmd = ["llama-bench", "-m", str(model), "-ngl", "99", "-p", "0",
                   "-n", str(n_gen), "-d", str(d), "-r", str(reps),
                   "-ub", str(UBATCH), "-ctk", kv, "-ctv", kv, "-o", "jsonl"]
            if kv != "f16":
                cmd += ["-fa", "on"]  # quantized V cache needs flash attention
            state = system_state()
            t0 = time.time()
            out, err, code = run(cmd)
            row = {"exp": "context", "kv_type": kv, "batch": 1, "depth": d,
                   "n_gen": n_gen, "mean_context": d + n_gen / 2, **state,
                   "wall_s": round(time.time() - t0, 1)}
            recs = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
            if code == 0 and recs:
                r = recs[-1]
                row.update(status="ok", tok_s=r["avg_ts"], tok_s_std=r["stddev_ts"],
                           flash_attn=r.get("flash_attn"))
            else:
                row.update(status=classify_failure(err))
            print(f"[context] kv={kv:5} depth={d:6}  {row.get('tok_s', row['status'])}", flush=True)
            rows.append(row)
    return rows


def batch_sweep(model, spec, max_mem_gb, prompt_lens, batches, n_gen) -> list[dict]:
    rows = []
    for npp in prompt_lens:
        stop = False
        for b in batches:
            if stop:  # a smaller batch already ran out of memory at this length
                rows.append({"exp": "batch", "kv_type": "f16", "batch": b, "depth": npp,
                             "n_gen": n_gen, "mean_context": npp + n_gen / 2,
                             "status": "skipped_after_oom"})
                continue
            need = predicted_mem_gb(spec, b, npp + n_gen, "f16")
            if need > max_mem_gb:
                rows.append({"exp": "batch", "kv_type": "f16", "batch": b, "depth": npp, "n_gen": n_gen,
                             "mean_context": npp + n_gen / 2, "status": "skipped_mem_guard",
                             "predicted_mem_gb": round(need, 2)})
                print(f"[batch] prompt={npp:5} batch={b:3}  skipped (needs ~{need:.1f} GB)", flush=True)
                continue
            ctx = b * (npp + n_gen)
            cmd = ["llama-batched-bench", "-m", str(model), "-ngl", "99",
                   "-c", str(ctx), "-b", "512", "-ub", str(UBATCH),
                   "-npp", str(npp), "-ntg", str(n_gen), "-npl", str(b),
                   "--output-format", "jsonl"]
            state = system_state()
            t0 = time.time()
            out, err, code = run(cmd)
            row = {"exp": "batch", "kv_type": "f16", "batch": b, "depth": npp,
                   "n_gen": n_gen, "mean_context": npp + n_gen / 2, **state,
                   "wall_s": round(time.time() - t0, 1)}
            recs = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
            if code == 0 and recs:
                r = recs[-1]
                row.update(status="ok", tok_s=r["speed_tg"], t_tg_s=r["t_tg"],
                           prefill_tok_s=r["speed_pp"])
            else:
                row.update(status=classify_failure(err))
                stop = row["status"] == "oom"
            print(f"[batch] prompt={npp:5} batch={b:3}  {row.get('tok_s', row['status'])}", flush=True)
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=["context", "batch", "all"], default="all")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="GGUF file name in models/ (without .gguf); results go to results/<model>/")
    ap.add_argument("--max-mem-gb", type=float, default=DEFAULT_MAX_MEM_GB,
                    help="skip runs predicted to need more memory than this")
    ap.add_argument("--quick", action="store_true", help="small grid for a smoke test")
    ap.add_argument("--depths", type=lambda s: [int(x) for x in s.split(",")],
                    help="context depths for the context sweep, comma-separated")
    ap.add_argument("--prompts", type=lambda s: [int(x) for x in s.split(",")],
                    help="prompt lengths for the batch sweep, comma-separated")
    ap.add_argument("--batches", type=lambda s: [int(x) for x in s.split(",")],
                    help="batch sizes for the batch sweep, comma-separated")
    args = ap.parse_args()

    model = MODELS_DIR / f"{args.model}.gguf"
    if not model.exists():
        raise SystemExit(f"model not found: {model}")
    out = RESULTS / args.model
    from roofline.models import load_gguf
    spec = load_gguf(str(model))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if args.exp in ("context", "all"):
        depths = args.depths or ([0, 1024] if args.quick else
                                 [0, 512, 1024, 2048, 4096, 6144, 8192, 12288, 16384])
        kv_types = ["f16"] if args.quick else ["f16", "q8_0"]
        rows = context_sweep(model, spec, args.max_mem_gb, depths, n_gen=32 if args.quick else 64, reps=1 if args.quick else 3,
                             kv_types=kv_types)
        write_csv(out / f"context_sweep_{stamp}.csv", rows)
        write_csv(out / "context_sweep.csv", merge_rows(out / "context_sweep.csv", rows))

    if args.exp in ("batch", "all"):
        prompt_lens = args.prompts or ([128] if args.quick else [128, 512, 1024, 2048])
        batches = args.batches or ([1, 2, 4] if args.quick else [1, 2, 4, 8, 16, 32, 64])
        rows = batch_sweep(model, spec, args.max_mem_gb, prompt_lens, batches, n_gen=32 if args.quick else 64)
        write_csv(out / f"batch_sweep_{stamp}.csv", rows)
        write_csv(out / "batch_sweep.csv", merge_rows(out / "batch_sweep.csv", rows))


if __name__ == "__main__":
    main()

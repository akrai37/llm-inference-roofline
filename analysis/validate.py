"""Compare roofline predictions with llama.cpp measurements.

Method
  1. Ideal roofline: datasheet bandwidth and FLOPs, no fitting.
  2. Calibrated roofline: two efficiency factors, each fitted on ONE point.
       eta_bw      from batch 1, empty context (the purest memory-bound point)
       eta_compute from the largest batch at the shortest prompt that ran
     Every other measurement is held out and used to judge the model.
  3. For each measurement, back out what the hardware actually achieved:
       achieved bandwidth = bytes moved per step / measured step time
       achieved FLOP/s    = FLOPs per step      / measured step time

Writes PNG charts and results/validation_summary.md.

Usage: python -m analysis.validate [--model llama-3.2-3b-q4_k_m]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from roofline.hardware import get_hardware
from roofline.models import load_gguf
from roofline.roofline import decode_step, crossover_batch, max_batch_that_fits

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"  # reset per model in main()
FIGS = RESULTS / "figures"
MODEL_NAMES = {
    "llama-3.2-3b-q4_k_m": "Llama-3.2-3B-Instruct Q4_K_M",
    "llama-3.1-8b-q4_k_m": "Llama-3.1-8B-Instruct Q4_K_M",
}

# Colors: validated categorical slots 1-3 (blue, orange, aqua); text and grid
# stay neutral. Orange and aqua sit under 3:1 on white, so every series is
# direct-labeled and the summary carries the numbers as tables.
MEASURED = "#257de0"
PREDICTED = "#f47230"
MEASURED_ALT = "#00b894"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "lines.markersize": 7,
})


def predict(m, hw, batch, context, kv, eta_bw=1.0, eta_c=1.0):
    return decode_step(m, hw, int(batch), int(round(context)), kv_dtype=kv,
                       eta_bw=eta_bw, eta_compute=eta_c)


def add_achieved(df, m, hw):
    """Achieved bandwidth and FLOP/s implied by each measurement."""
    out = []
    for _, r in df.iterrows():
        e = predict(m, hw, r.batch, r.mean_context, r.kv_type)
        t_step = r.batch / r.tok_s
        out.append({
            "t_step_ms": t_step * 1e3,
            "achieved_gbs": (e.bytes_weights + e.bytes_kv) / t_step / 1e9,
            "achieved_gflops": e.flops / t_step / 1e9,
            "intensity": e.intensity,
            "ideal_tok_s": e.tokens_per_s,
            "ideal_bound": e.bound,
            "predicted_fits": e.fits,
            "mem_required_gb": e.mem_required_gb,
        })
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def fit_efficiencies(ctx, bat, m, hw):
    base = ctx[(ctx.kv_type == "f16") & (ctx.depth == 0)].iloc[0]
    eta_bw = base.tok_s / predict(m, hw, 1, base.mean_context, "f16").tokens_per_s
    shortest = bat.depth.min()
    big = bat[bat.depth == shortest].sort_values("batch").iloc[-1]
    e = predict(m, hw, big.batch, big.mean_context, "f16")
    achieved_flops = e.flops / (big.batch / big.tok_s)
    eta_c = achieved_flops / hw.flops
    fit_points = {("context", "f16", 1, int(base.depth)), ("batch", "f16", int(big.batch), int(big.depth))}
    return eta_bw, eta_c, fit_points


def add_calibrated(df, m, hw, eta_bw, eta_c, fit_points):
    cal, bound, used = [], [], []
    for _, r in df.iterrows():
        e = predict(m, hw, r.batch, r.mean_context, r.kv_type, eta_bw, eta_c)
        cal.append(e.tokens_per_s)
        bound.append(e.bound)
        used.append((r.exp, r.kv_type, int(r.batch), int(r.depth)) in fit_points)
    df = df.copy()
    df["calibrated_tok_s"] = cal
    df["calibrated_bound"] = bound
    df["used_for_fit"] = used
    df["ideal_err_pct"] = 100 * (df.ideal_tok_s - df.tok_s) / df.tok_s
    df["calibrated_err_pct"] = 100 * (df.calibrated_tok_s - df.tok_s) / df.tok_s
    return df


NOT_RUN_NOTE = "x = GPU out of memory    ○ = not run: predicted to need more than the 4.2 GB memory guard"


def mark_not_run(ax, x, y, status, color):
    if status == "oom":
        ax.plot(x, y, marker="x", color=color, ms=8, mew=2, clip_on=False)
    else:  # skipped by the memory guard (never attempted)
        ax.plot(x, y, marker="o", mfc="none", mec=TEXT_2, ms=7, mew=1.5, clip_on=False)


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points",
                color=TEXT, fontsize=9, va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.plot([], [], color=color)  # keeps legend handles in sync


# ---------------------------------------------------------------- charts
def chart_context(ctx_all, m, hw, eta_bw, eta_c):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs = np.linspace(0, ctx_all.mean_context.max() * 1.05, 200)
    ideal = [predict(m, hw, 1, x, "f16").tokens_per_s for x in xs]
    cal = [predict(m, hw, 1, x, "f16", eta_bw, eta_c).tokens_per_s for x in xs]
    ax.plot(xs, ideal, color=PREDICTED, ls="--", lw=1.5, label="Roofline, ideal (datasheet)")
    ax.plot(xs, cal, color=PREDICTED, label=f"Roofline, calibrated (eta_bw={eta_bw:.2f})")
    for kv, color, name in [("f16", MEASURED, "Measured, F16 KV-cache"),
                            ("q8_0", MEASURED_ALT, "Measured, Q8_0 KV-cache")]:
        d = ctx_all[(ctx_all.kv_type == kv) & (ctx_all.status == "ok")].sort_values("mean_context")
        if d.empty:
            continue
        ax.errorbar(d.mean_context, d.tok_s, yerr=d.tok_s_std, color=color, marker="o",
                    ms=6, capsize=0, label=name, mec="white", mew=1.5)
        failed = ctx_all[(ctx_all.kv_type == kv) & (ctx_all.status != "ok")]
        for _, r in failed.iterrows():
            mark_not_run(ax, r.mean_context, 0.5, r.status, color)
    # Where the model says weights + KV-cache stop fitting in GPU memory
    limit = max_batch_and_ctx_limit(m, hw)
    ax.axvline(limit, color=TEXT_2, lw=1, ls=":")
    ax.text(limit, ax.get_ylim()[1] * 0.97, " predicted GPU\n memory limit (F16)", color=TEXT_2,
            fontsize=8.5, va="top")
    ax.set_xlabel("Tokens already in context")
    ax.set_ylabel("Decode speed (tokens/s)")
    ax.set_title(f"Batch 1: decode speed vs context length\n{m.name} on {hw.name}", loc="left")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.text(1.0, -0.16, NOT_RUN_NOTE, transform=ax.transAxes, ha="right", fontsize=8, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(FIGS / "context_sweep.png")
    plt.close(fig)


def max_batch_and_ctx_limit(m, hw):
    """Largest batch-1 context that fits, from the model."""
    lo, hi = 0, 200_000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if max_batch_that_fits(m, hw, mid) >= 1:
            lo = mid
        else:
            hi = mid - 1
    return lo


def chart_batch(bat, m, hw, eta_bw, eta_c):
    prompts = sorted(bat.depth.unique())
    fig, axes = plt.subplots(1, len(prompts), figsize=(3.1 * len(prompts), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, npp in zip(axes, prompts):
        d = bat[bat.depth == npp]
        ok = d[d.status == "ok"].sort_values("batch")
        bmax = int(d.batch.max())
        bs = np.unique(np.geomspace(1, bmax, 60).round().astype(int))
        ctx = npp + d.n_gen.iloc[0] / 2
        ax.plot(bs, [predict(m, hw, b, ctx, "f16").tokens_per_s for b in bs],
                color=PREDICTED, ls="--", lw=1.5, label="Roofline, ideal")
        ax.plot(bs, [predict(m, hw, b, ctx, "f16", eta_bw, eta_c).tokens_per_s for b in bs],
                color=PREDICTED, label="Roofline, calibrated")
        ax.plot(ok.batch, ok.tok_s, color=MEASURED, marker="o", mec="white", mew=1.5, label="Measured")
        for _, r in d[d.status != "ok"].iterrows():
            mark_not_run(ax, r.batch, 0, r.status, MEASURED)
        xb = crossover_batch(m, hw, int(ctx), eta_bw=eta_bw, eta_compute=eta_c)
        if np.isfinite(xb) and xb <= bmax:
            ax.axvline(xb, color=TEXT_2, lw=1, ls=":")
            ax.text(xb, 0.02, f" compute-bound\n from B≈{xb:.0f}", transform=ax.get_xaxis_transform(),
                    fontsize=8, color=TEXT_2, va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_xticks([b for b in sorted(d.batch.unique())])
        ax.set_xticklabels([str(int(b)) for b in sorted(d.batch.unique())])
        ax.set_title(f"Prompt {npp} tokens", loc="left", fontsize=10)
        ax.set_xlabel("Batch size (parallel sequences)")
    axes[0].set_ylabel("Aggregate decode speed (tokens/s)")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, fontsize=8.5)
    fig.suptitle(f"Decode throughput vs batch size: {m.name} on Apple M2", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.text(0.99, 0.01, NOT_RUN_NOTE, ha="right", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(FIGS / "batch_sweep.png")
    plt.close(fig)


def chart_roofline(ctx_all, bat, m, hw, eta_bw, eta_c):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ai = np.geomspace(0.5, 400, 300)
    ax.plot(ai, np.minimum(ai * hw.bw, hw.flops) / 1e9, color=TEXT_2, lw=1.5)
    ax.plot(ai, np.minimum(ai * hw.bw * eta_bw, hw.flops * eta_c) / 1e9, color=PREDICTED, lw=1.5)
    ax.text(0.6, 0.6 * hw.bw / 1e9 * 1.25, f"{hw.mem_bw_gbs:.0f} GB/s datasheet", color=TEXT_2,
            fontsize=8.5, rotation=0)
    ax.text(300, hw.flops / 1e9 * 1.08, f"{hw.peak_tflops} TFLOPS datasheet", color=TEXT_2,
            fontsize=8.5, ha="right")
    ax.text(300, hw.flops * eta_c / 1e9 * 1.08, "calibrated roof", color=TEXT, fontsize=8.5, ha="right")
    ax.axvline(hw.ridge, color=GRID, lw=1)
    ok = bat[bat.status == "ok"]
    ax.scatter(ok.intensity, ok.achieved_gflops, s=36, color=MEASURED, ec="white", lw=1, zorder=3,
               label="Measured, batch sweep")
    for _, r in ok[ok.depth == ok.depth.min()].iterrows():
        ax.annotate(f"B={int(r.batch)}", (r.intensity, r.achieved_gflops), xytext=(5, -10),
                    textcoords="offset points", fontsize=8, color=TEXT_2)
    c = ctx_all[(ctx_all.status == "ok") & (ctx_all.kv_type == "f16")]
    ax.scatter(c.intensity, c.achieved_gflops, s=36, color=MEASURED_ALT, ec="white", lw=1, zorder=3,
               marker="s", label="Measured, batch 1 context sweep")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOPs per byte moved)")
    ax.set_ylabel("Achieved GFLOP/s")
    ax.set_title(f"Roofline: {m.name} decode on Apple M2\nridge at {hw.ridge:.0f} FLOPs/byte (datasheet)", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGS / "roofline.png")
    plt.close(fig)


def chart_bandwidth(ctx_all, hw):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for kv, color, name in [("f16", MEASURED, "F16 KV-cache"), ("q8_0", MEASURED_ALT, "Q8_0 KV-cache")]:
        d = ctx_all[(ctx_all.kv_type == kv) & (ctx_all.status == "ok")].sort_values("mean_context")
        if d.empty:
            continue
        ax.plot(d.mean_context, d.achieved_gbs, color=color, marker="o", mec="white", mew=1.5)
        last = d.iloc[-1]
        ax.annotate(name, (last.mean_context, last.achieved_gbs), xytext=(6, 0),
                    textcoords="offset points", fontsize=9, color=TEXT, va="center")
    ax.axhline(hw.mem_bw_gbs, color=TEXT_2, lw=1, ls="--")
    ax.text(0, hw.mem_bw_gbs * 1.01, "datasheet peak", color=TEXT_2, fontsize=8.5, va="bottom")
    ax.set_ylim(0, hw.mem_bw_gbs * 1.1)
    ax.set_xlim(left=0)
    ax.set_xlabel("Tokens already in context")
    ax.set_ylabel("Achieved bandwidth (GB/s)")
    ax.set_title("Batch 1: memory bandwidth llama.cpp actually achieves", loc="left")
    fig.tight_layout()
    fig.savefig(FIGS / "achieved_bandwidth.png")
    plt.close(fig)


# ---------------------------------------------------------------- summary
def md_table(df, cols, fmt):
    head = "| " + " | ".join(cols.values()) + " |\n|" + "---|" * len(cols) + "\n"
    lines = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt.get(c, "{}").format(v) if pd.notna(v) else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def write_summary(ctx_all, bat, m, hw, eta_bw, eta_c):
    fmt = {"tok_s": "{:.1f}", "ideal_tok_s": "{:.1f}", "calibrated_tok_s": "{:.1f}",
           "ideal_err_pct": "{:+.0f}%", "calibrated_err_pct": "{:+.0f}%", "achieved_gbs": "{:.0f}",
           "achieved_gflops": "{:.0f}", "mean_context": "{:.0f}", "batch": "{:.0f}", "depth": "{:.0f}",
           "mem_required_gb": "{:.2f}", "intensity": "{:.1f}"}
    held_ctx = ctx_all[(ctx_all.status == "ok") & ~ctx_all.used_for_fit]
    held_bat = bat[(bat.status == "ok") & ~bat.used_for_fit]
    held = pd.concat([held_ctx, held_bat])

    def mape(col):
        return held[col].abs().mean() if not held.empty else float("nan")

    s = [f"# Validation: roofline vs llama.cpp\n",
         f"Model: {m.name}, {m.weight_bytes_read / 1e9:.2f} GB of weights read per decode step, "
         f"{m.kv_bytes_per_token() / 1024:.0f} KiB of KV-cache per token (F16).  ",
         f"Hardware: {hw.name}: {hw.mem_bw_gbs:.0f} GB/s, {hw.peak_tflops} TFLOPS, "
         f"ridge {hw.ridge:.1f} FLOPs/byte, GPU memory cap {hw.usable_bytes / 1e9:.2f} GB.\n",
         "## Calibration (2 parameters, each fitted on 1 point)\n",
         f"- **eta_bw = {eta_bw:.2f}**: llama.cpp reaches {eta_bw * 100:.0f}% of datasheet bandwidth at batch 1, empty context.",
         f"- **eta_compute = {eta_c:.2f}**: the heaviest batch run reached {eta_c * hw.peak_tflops * 1000:.0f} "
         f"GFLOP/s, {eta_c * 100:.0f}% of datasheet FP16 peak.",
         f"- Held-out points: {len(held)}. Mean absolute error: ideal roofline "
         f"{mape('ideal_err_pct'):.0f}%, calibrated roofline {mape('calibrated_err_pct'):.0f}%.\n",
         "## Batch 1, context sweep\n",
         md_table(ctx_all.sort_values(["kv_type", "depth"]),
                  {"kv_type": "KV-cache", "depth": "Context", "status": "Status", "tok_s": "Measured tok/s",
                   "ideal_tok_s": "Ideal", "calibrated_tok_s": "Calibrated",
                   "calibrated_err_pct": "Calibrated error", "achieved_gbs": "Achieved GB/s",
                   "mem_required_gb": "Model: memory GB"}, fmt),
         "\n## Batch sweep\n",
         md_table(bat.sort_values(["depth", "batch"]),
                  {"depth": "Prompt", "batch": "Batch", "status": "Status", "tok_s": "Measured tok/s",
                   "ideal_tok_s": "Ideal", "calibrated_tok_s": "Calibrated",
                   "calibrated_err_pct": "Calibrated error", "intensity": "FLOPs/byte",
                   "achieved_gflops": "Achieved GFLOP/s", "calibrated_bound": "Model says"}, fmt),
         "\nPositive error = model over-predicts. Errors exclude the 2 points used for fitting.\n"]
    (RESULTS / "validation_summary.md").write_text("\n".join(s))


def main():
    global RESULTS, FIGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-3.2-3b-q4_k_m")
    args = ap.parse_args()
    RESULTS = ROOT / "results" / args.model
    FIGS = RESULTS / "figures"
    FIGS.mkdir(parents=True, exist_ok=True)
    hw = get_hardware("m2_8gb")
    m = load_gguf(str(ROOT / "models" / f"{args.model}.gguf"), MODEL_NAMES.get(args.model))
    ctx = pd.read_csv(RESULTS / "context_sweep.csv")
    bat = pd.read_csv(RESULTS / "batch_sweep.csv")
    ctx_ok, bat_ok = ctx[ctx.status == "ok"], bat[bat.status == "ok"]

    ctx_ok = add_achieved(ctx_ok, m, hw)
    bat_ok = add_achieved(bat_ok, m, hw)
    eta_bw, eta_c, fit_points = fit_efficiencies(ctx_ok, bat_ok, m, hw)
    ctx_ok = add_calibrated(ctx_ok, m, hw, eta_bw, eta_c, fit_points)
    bat_ok = add_calibrated(bat_ok, m, hw, eta_bw, eta_c, fit_points)
    # put failed runs back so charts and tables show them
    ctx_all = pd.concat([ctx_ok, ctx[ctx.status != "ok"]], ignore_index=True)
    bat_all = pd.concat([bat_ok, bat[bat.status != "ok"]], ignore_index=True)
    for df in (ctx_all, bat_all):
        df["used_for_fit"] = df["used_for_fit"].fillna(False).astype(bool)
        miss = df.mem_required_gb.isna()
        df.loc[miss, "mem_required_gb"] = [
            predict(m, hw, r.batch, r.mean_context, r.kv_type).mem_required_gb for _, r in df[miss].iterrows()]

    chart_context(ctx_all, m, hw, eta_bw, eta_c)
    chart_batch(bat_all, m, hw, eta_bw, eta_c)
    chart_roofline(ctx_ok, bat_ok, m, hw, eta_bw, eta_c)
    chart_bandwidth(ctx_ok, hw)
    write_summary(ctx_all, bat_all, m, hw, eta_bw, eta_c)
    held = pd.concat([d[(d.status == "ok") & ~d.used_for_fit] for d in (ctx_all, bat_all)])
    (RESULTS / "validation.json").write_text(json.dumps({
        "model": m.name, "hardware": hw.name, "engine": "llama.cpp (Metal)",
        "bw_efficiency": round(eta_bw, 3), "compute_efficiency": round(eta_c, 3),
        "held_out_points": int(len(held)),
        "mean_abs_error_pct_ideal": round(float(held.ideal_err_pct.abs().mean()), 1),
        "mean_abs_error_pct_calibrated": round(float(held.calibrated_err_pct.abs().mean()), 1),
    }, indent=2))
    ctx_all.to_csv(RESULTS / "context_validated.csv", index=False)
    bat_all.to_csv(RESULTS / "batch_validated.csv", index=False)
    print(f"eta_bw={eta_bw:.3f} eta_compute={eta_c:.3f}")
    print(f"wrote {FIGS}/*.png and {RESULTS / 'validation_summary.md'}")


if __name__ == "__main__":
    main()

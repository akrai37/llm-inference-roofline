"""Design-space exploration agent: Claude + LangChain tool calling over the
roofline model.

The agent sweeps hardware and batch/context configurations, finds the
memory-bound regimes and reports the bottlenecks. Every run prints its token
usage and cost, and hard limits cap how much one run can spend.

Usage:
  python -m agent.agent "Which hardware serves Llama-3.1-70B at 8K context best?"
  python -m agent.agent --list-tools            # show the tools, no API call
  python -m agent.agent --model claude-opus-5-5 "..."

Needs ANTHROPIC_API_KEY in .env (or `ant auth login`).
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware

from agent.tools import TOOLS

ROOT = Path(__file__).resolve().parent.parent

# USD per million tokens: (input, output, cache read, 5-minute cache write).
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}

# Spending guards for one run.
MAX_MODEL_CALLS = 8      # LLM requests
MAX_TOOL_CALLS = 15      # tool executions
MAX_OUTPUT_TOKENS = 4000  # per LLM request

SYSTEM_PROMPT = """You are an LLM inference performance analyst. You answer questions about \
decode-phase speed of LLMs on hardware using a roofline model, exposed through tools.

How the model works: each decode step reads all weights once (shared by the batch) and each \
sequence's KV-cache (not shared), and does ~2 FLOPs per weight per token plus attention. \
Step time = max(bytes / bandwidth, FLOPs / peak compute). Batching raises arithmetic \
intensity until the step turns compute-bound; long contexts add KV-cache traffic that grows \
with batch and can keep it memory-bound.

Rules:
- Get every number from a tool. Never estimate figures yourself.
- Plan the grid, then use as few tool calls as you can: one sweep_design_space call covers many \
configurations, and find_bottleneck_regimes gives crossover points directly.
- Tool results are ideal-roofline unless you pass efficiencies. When the user asks for \
realistic numbers, call get_measured_efficiency and say that those factors were measured on \
Apple M2 with llama.cpp, so applying them elsewhere is an assumption.
- Flag configurations that do not fit in memory.

Final answer: a short markdown report (under 350 words): a table of the key configurations, \
which regime each is in (memory-bound, compute-bound, does not fit), the main bottleneck, and \
one or two concrete recommendations."""


def build_agent(model: str, effort: str):
    llm = ChatAnthropic(
        model=model,
        max_tokens=MAX_OUTPUT_TOKENS,
        reasoning_effort=effort,
        max_retries=2,
        # Server-side fallback: if a safety classifier declines, the API retries
        # on a fallback model instead of returning a refusal.
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    )
    return create_agent(
        llm,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            AnthropicPromptCachingMiddleware(),
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="end"),
        ],
    )


def usage_and_cost(messages, model: str) -> dict:
    tot = {"calls": 0, "input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    for msg in messages:
        u = getattr(msg, "usage_metadata", None)
        if not u:
            continue
        details = u.get("input_token_details") or {}
        tot["calls"] += 1
        tot["output"] += u.get("output_tokens", 0)
        tot["cache_read"] += details.get("cache_read", 0) or 0
        tot["cache_write"] += details.get("cache_creation", 0) or 0
        # LangChain's input_tokens includes cached tokens; bill them separately.
        tot["input"] += u.get("input_tokens", 0) - (details.get("cache_read", 0) or 0) \
            - (details.get("cache_creation", 0) or 0)
    p_in, p_out, p_cr, p_cw = PRICES.get(model, PRICES["claude-opus-5-5"])
    tot["cost_usd"] = (tot["input"] * p_in + tot["output"] * p_out
                       + tot["cache_read"] * p_cr + tot["cache_write"] * p_cw) / 1e6
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", help="what to analyze")
    ap.add_argument("--model", default="claude-sonnet-5-5", choices=sorted(PRICES))
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"],
                    help="reasoning effort; lower is cheaper")
    ap.add_argument("--list-tools", action="store_true", help="print the tools and exit (no API call)")
    ap.add_argument("--save", action="store_true", help="also save the report to results/agent_reports/")
    args = ap.parse_args()

    if args.list_tools:
        for t in TOOLS:
            print(f"- {t.name}: {t.description.splitlines()[0]}")
        return
    if not args.question:
        ap.error("give a question, or --list-tools")

    load_dotenv(ROOT / ".env")
    agent = build_agent(args.model, args.effort)
    print(f"[agent] {args.model}, effort={args.effort}, limits: {MAX_MODEL_CALLS} LLM calls, "
          f"{MAX_TOOL_CALLS} tool calls, {MAX_OUTPUT_TOKENS} output tokens per call\n", file=sys.stderr)

    result = agent.invoke({"messages": [{"role": "user", "content": args.question}]})
    messages = result["messages"]
    for msg in messages:
        for call in getattr(msg, "tool_calls", None) or []:
            print(f"[tool] {call['name']}({', '.join(f'{k}={v}' for k, v in call['args'].items())})",
                  file=sys.stderr)

    final = messages[-1]
    report = final.text if hasattr(final, "text") else str(final.content)
    print("\n" + report)

    u = usage_and_cost(messages, args.model)
    print(f"\n[usage] {u['calls']} LLM calls, input {u['input']:,} + cache read {u['cache_read']:,} "
          f"+ cache write {u['cache_write']:,} tokens, output {u['output']:,} tokens, "
          f"cost ≈ ${u['cost_usd']:.4f}", file=sys.stderr)

    if args.save:
        out = ROOT / "results" / "agent_reports"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d_%H%M%S}.md"
        path.write_text(f"# Question\n\n{args.question}\n\n# Report ({args.model})\n\n{report}\n\n"
                        f"_Cost ≈ ${u['cost_usd']:.4f}, {u['calls']} LLM calls._\n")
        print(f"[saved] {path}", file=sys.stderr)


if __name__ == "__main__":
    main()

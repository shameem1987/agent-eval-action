"""From raw spans to per-run summaries and fleet-level metrics."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .model import Span, read_spans


@dataclass
class Run:
    root: Span
    spans: list[Span] = field(default_factory=list)      # children, in start order

    @property
    def trace_id(self) -> str:
        return self.root.trace_id


def load_runs(path: str | Path) -> list[Run]:
    by_trace: dict[str, list[Span]] = defaultdict(list)
    for s in read_spans(path):
        by_trace[s.trace_id].append(s)
    runs = []
    for tid, spans in by_trace.items():
        roots = [s for s in spans if s.kind == "run"]
        if len(roots) != 1:
            continue                                      # incomplete trace (crash before the run span closed)
        kids = sorted((s for s in spans if s.kind != "run"), key=lambda s: (s.start, s.span_id))
        runs.append(Run(roots[0], kids))
    return sorted(runs, key=lambda r: r.root.start)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


@dataclass
class Loop:
    tool: str
    repeats: int
    span_ids: list


def detect_loops(spans: list[Span], min_repeat: int = 3) -> list[Loop]:
    """Same tool called with the same arguments `min_repeat`+ times in a row: the agent is going in circles."""
    loops, streak = [], []
    for s in [x for x in spans if x.kind == "tool"] + [None]:
        key = (s.name, s.attrs.get("args_hash")) if s else None
        if streak and (s is None or key != (streak[0].name, streak[0].attrs.get("args_hash"))):
            if len(streak) >= min_repeat:
                loops.append(Loop(streak[0].name, len(streak), [x.span_id for x in streak]))
            streak = []
        if s:
            streak.append(s)
    return loops


def summarize_run(run: Run, min_loop: int = 3) -> dict:
    kids = run.spans
    tools = [s for s in kids if s.kind == "tool"]
    llms = [s for s in kids if s.kind == "llm"]
    loops = detect_loops(kids, min_loop)
    success = run.root.attrs.get("success")
    return {
        "trace_id": run.trace_id, "name": run.root.name, "start": run.root.start,
        "success": None if success is None else bool(success),
        "errored": run.root.status == "error",
        "duration": run.root.duration, "cost": run.root.cost,
        "tokens_in": run.root.tokens_in, "tokens_out": run.root.tokens_out,
        "steps": len(kids), "llm_calls": len(llms), "tool_calls": len(tools),
        "tool_errors": sum(t.status == "error" for t in tools),
        "loops": [{"tool": l.tool, "repeats": l.repeats} for l in loops],
    }


def aggregate(summaries: list[dict]) -> dict:
    n = len(summaries)
    if n == 0:
        return {"n": 0}
    labelled = [s for s in summaries if s["success"] is not None]
    tool_calls = sum(s["tool_calls"] for s in summaries)
    tool_errors = sum(s["tool_errors"] for s in summaries)
    dur, cost = [s["duration"] for s in summaries], [s["cost"] for s in summaries]
    mean = lambda xs: sum(xs) / len(xs)
    return {
        "n": n,
        "n_labelled": len(labelled),
        "successes": sum(s["success"] for s in labelled),
        "success_rate": (sum(s["success"] for s in labelled) / len(labelled)) if labelled else None,
        "mean_cost": mean(cost), "p95_cost": percentile(cost, 95),
        "mean_duration": mean(dur), "p95_duration": percentile(dur, 95),
        "mean_steps": mean([s["steps"] for s in summaries]),
        "mean_tokens": mean([s["tokens_in"] + s["tokens_out"] for s in summaries]),
        "tool_calls": tool_calls, "tool_errors": tool_errors,
        "tool_error_rate": (tool_errors / tool_calls) if tool_calls else 0.0,
        "runs_with_loops": sum(bool(s["loops"]) for s in summaries),
        "loop_rate": sum(bool(s["loops"]) for s in summaries) / n,
        "cost_values": cost, "steps_values": [s["steps"] for s in summaries],
    }


def runaway(summaries: list[dict], max_steps: int = 25, max_cost: float | None = None) -> list[dict]:
    """Runs that blew a step or cost budget: the ones to look at first."""
    out = []
    for s in summaries:
        why = []
        if s["steps"] > max_steps:
            why.append(f"{s['steps']} steps (limit {max_steps})")
        if max_cost is not None and s["cost"] > max_cost:
            why.append(f"cost {s['cost']:.4f} (limit {max_cost})")
        if why:
            out.append({"trace_id": s["trace_id"], "reasons": why})
    return out

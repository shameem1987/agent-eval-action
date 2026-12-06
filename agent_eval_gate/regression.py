"""Compare a candidate set of runs against a baseline and decide: pass / warn / fail / inconclusive.

Rules designed to avoid crying wolf:
  * proportions (success, tool errors, loops) use a two-proportion z-test; a big but non-significant change is a WARN
  * mean metrics (cost, steps) use a seeded bootstrap CI; a FAIL needs the CI to exclude zero
  * too few samples never silently passes: the check is reported as 'insufficient_data'
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from .analysis import aggregate

DEFAULTS = {
    "min_runs": 20,
    "success_rate": {"warn": 0.03, "fail": 0.05},          # absolute drop (percentage points / 100)
    "tool_error_rate": {"warn": 0.02, "fail": 0.05},       # absolute rise
    "loop_rate": {"warn": 0.02, "fail": 0.05},             # absolute rise
    "mean_cost": {"warn": 0.15, "fail": 0.30},             # relative rise
    "mean_steps": {"warn": 0.15, "fail": 0.30},
    "p95_duration": {"warn": 0.20, "fail": 0.40},          # relative rise, no significance test (percentile)
    "alpha": 0.05,
}


def two_proportion_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided p-value for H0: equal proportions."""
    if n1 == 0 or n2 == 0:
        return 1.0
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (k2 / n2 - k1 / n1) / se
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))


def bootstrap_diff_ci(a: list[float], b: list[float], iters: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = random.Random(seed)
    diffs = []
    for _ in range(iters):
        ma = sum(rng.choice(a) for _ in a) / len(a)
        mb = sum(rng.choice(b) for _ in b) / len(b)
        diffs.append(mb - ma)
    diffs.sort()
    return diffs[int(iters * alpha / 2)], diffs[int(iters * (1 - alpha / 2)) - 1]


@dataclass
class Check:
    metric: str
    baseline: float | None
    candidate: float | None
    status: str                 # pass | warn | fail | insufficient_data
    note: str = ""


def _proportion_check(metric, kb, nb, kc, nc, worse_if, th, alpha) -> Check:
    if not nb or not nc:
        return Check(metric, None, None, "insufficient_data", "no labelled data")
    pb, pc = kb / nb, kc / nc
    delta = (pc - pb) if worse_if == "higher" else (pb - pc)          # positive = worse
    p = two_proportion_p(kb, nb, kc, nc)
    if delta >= th["fail"]:
        return Check(metric, pb, pc, "fail" if p < alpha else "warn",
                     f"{'worse' if p < alpha else 'worse but not statistically significant'} by {delta:.1%} (p={p:.3f})")
    if delta >= th["warn"]:
        return Check(metric, pb, pc, "warn", f"worse by {delta:.1%} (p={p:.3f})")
    return Check(metric, pb, pc, "pass", f"change {delta:+.1%} within tolerance")


def _mean_check(metric, a_vals, b_vals, th, alpha) -> Check:
    ma, mb = sum(a_vals) / len(a_vals), sum(b_vals) / len(b_vals)
    if ma == 0:
        return Check(metric, ma, mb, "pass", "baseline is zero; no relative comparison")
    rel = (mb - ma) / ma
    lo, hi = bootstrap_diff_ci(a_vals, b_vals, alpha=alpha)
    excludes_zero = lo > 0
    if rel >= th["fail"]:
        return Check(metric, ma, mb, "fail" if excludes_zero else "warn",
                     f"up {rel:.0%}" + ("" if excludes_zero else " but within sampling noise (CI includes 0)"))
    if rel >= th["warn"]:
        return Check(metric, ma, mb, "warn", f"up {rel:.0%}")
    return Check(metric, ma, mb, "pass", f"change {rel:+.0%} within tolerance")


def compare(baseline: list[dict], candidate: list[dict], thresholds: dict | None = None) -> dict:
    th = {**DEFAULTS, **(thresholds or {})}
    A, B = aggregate(baseline), aggregate(candidate)
    checks: list[Check] = []
    if A["n"] < th["min_runs"] or B["n"] < th["min_runs"]:
        checks.append(Check("sample_size", A["n"], B["n"], "insufficient_data",
                            f"need at least {th['min_runs']} runs on each side"))
        return _result(A, B, checks)
    checks.append(_proportion_check("success_rate", A["successes"], A["n_labelled"], B["successes"], B["n_labelled"],
                                    "lower", th["success_rate"], th["alpha"]))
    checks.append(_proportion_check("tool_error_rate", A["tool_errors"], A["tool_calls"], B["tool_errors"], B["tool_calls"],
                                    "higher", th["tool_error_rate"], th["alpha"]))
    checks.append(_proportion_check("loop_rate", A["runs_with_loops"], A["n"], B["runs_with_loops"], B["n"],
                                    "higher", th["loop_rate"], th["alpha"]))
    checks.append(_mean_check("mean_cost", A["cost_values"], B["cost_values"], th["mean_cost"], th["alpha"]))
    checks.append(_mean_check("mean_steps", A["steps_values"], B["steps_values"], th["mean_steps"], th["alpha"]))
    pa, pb = A["p95_duration"], B["p95_duration"]
    if pa and pb:
        rel = (pb - pa) / pa
        t = th["p95_duration"]
        checks.append(Check("p95_duration", pa, pb, "fail" if rel >= t["fail"] else "warn" if rel >= t["warn"] else "pass",
                            f"change {rel:+.0%} (percentile; no significance test)"))
    return _result(A, B, checks)


def _result(A: dict, B: dict, checks: list[Check]) -> dict:
    statuses = {c.status for c in checks}
    overall = ("fail" if "fail" in statuses else "warn" if "warn" in statuses
               else "inconclusive" if "insufficient_data" in statuses else "pass")
    strip = lambda d: {k: v for k, v in d.items() if not k.endswith("_values")}
    return {"overall": overall, "checks": [asdict(c) for c in checks], "baseline": strip(A), "candidate": strip(B)}

"""agent-eval-gate traces BASELINE CANDIDATE | evals DATASET OUTPUTS   (exit 0 pass, 1 gate failed, 2 bad input)"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .analysis import aggregate, load_runs, summarize_run
from .graders import grade
from .regression import compare, two_proportion_p

ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌", "inconclusive": "❔", "insufficient_data": "❔"}


def traces_markdown(res: dict) -> str:
    L = [f"## {ICON[res['overall']]} Agent regression gate: **{res['overall'].upper()}**", "", "| Metric | Baseline | Candidate | Status | Detail |", "|---|---|---|---|---|"]
    f = lambda v: "n/a" if v is None else f"{v:.4g}"
    for c in res["checks"]:
        L.append(f"| {c['metric']} | {f(c['baseline'])} | {f(c['candidate'])} | {ICON[c['status']]} {c['status']} | {c['note']} |")
    L += ["", f"Runs: baseline {res['baseline']['n']}, candidate {res['candidate']['n']}. A failure needs both a large enough change **and** statistical evidence; "
          "small samples are reported as inconclusive, never as a pass."]
    return "\n".join(L) + "\n"


def evals_markdown(r: dict) -> str:
    L = [f"## {ICON['pass' if r['passed_gate'] else 'fail']} Eval gate: **{'PASS' if r['passed_gate'] else 'FAIL'}**", "",
         f"Pass rate **{r['pass_rate']:.1%}** ({r['passed']}/{r['total']}); required at least {r['min_pass_rate']:.1%}."]
    if r.get("baseline_pass_rate") is not None:
        L.append(f"Baseline {r['baseline_pass_rate']:.1%}; allowed drop {r['max_drop']:.1%}; observed change {r['pass_rate'] - r['baseline_pass_rate']:+.1%}.")
    if r["by_tag"]:
        L += ["", "| Tag | Pass rate |", "|---|---|"] + [f"| {t} | {v:.0%} |" for t, v in sorted(r["by_tag"].items())]
    if r["failures"]:
        L += ["", "Failing cases: " + ", ".join(f"`{x}`" for x in r["failures"][:20])]
    return "\n".join(L) + "\n"


def run_evals(dataset: Path, outputs: Path, min_pass: float, baseline: float | None, max_drop: float) -> dict:
    cases = [json.loads(l) for l in dataset.read_text().splitlines() if l.strip()]
    outs = {}
    for l in outputs.read_text().splitlines():
        if l.strip():
            o = json.loads(l); outs[str(o["id"])] = o["output"]
    passed, failures, tags = 0, [], {}
    for c in cases:
        ok = str(c["id"]) in outs and _safe_grade(outs[str(c["id"])], c)           # a missing output is a failure, never a skip
        passed += ok
        if not ok:
            failures.append(str(c["id"]))
        for t in c.get("tags", []) or ["untagged"]:
            tags.setdefault(t, []).append(ok)
    n = len(cases)
    rate = passed / n if n else 0.0
    gate = n > 0 and rate >= min_pass
    if baseline is not None:
        gate = gate and rate >= baseline - max_drop
    return {"total": n, "passed": passed, "pass_rate": rate, "min_pass_rate": min_pass, "baseline_pass_rate": baseline, "max_drop": max_drop,
            "by_tag": {t: sum(v) / len(v) for t, v in tags.items()}, "failures": failures, "passed_gate": gate}


def _safe_grade(output: str, case: dict) -> bool:
    try:
        return bool(grade(output, case))
    except Exception:  # noqa: BLE001  a crashing grader is a failing case
        return False


def _emit(md: str, summary: str | None) -> None:
    print(md)
    target = summary or os.getenv("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as f:
            f.write(md + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="agent-eval-gate")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("traces"); t.add_argument("baseline"); t.add_argument("candidate")
    t.add_argument("--thresholds"); t.add_argument("--fail-on-warn", action="store_true"); t.add_argument("--fail-on-inconclusive", action="store_true"); t.add_argument("--summary")
    e = sub.add_parser("evals"); e.add_argument("dataset"); e.add_argument("outputs")
    e.add_argument("--min-pass-rate", type=float, default=0.8); e.add_argument("--baseline-pass-rate", type=float); e.add_argument("--max-drop", type=float, default=0.03); e.add_argument("--summary")
    a = p.parse_args(argv)
    try:
        if a.cmd == "traces":
            base = [summarize_run(r) for r in load_runs(a.baseline)]
            cand = [summarize_run(r) for r in load_runs(a.candidate)]
            res = compare(base, cand, json.loads(Path(a.thresholds).read_text()) if a.thresholds else None)
            _emit(traces_markdown(res), a.summary)
            bad = res["overall"] == "fail" or (a.fail_on_warn and res["overall"] == "warn") or (a.fail_on_inconclusive and res["overall"] == "inconclusive")
            return 1 if bad else 0
        r = run_evals(Path(a.dataset), Path(a.outputs), a.min_pass_rate, a.baseline_pass_rate, a.max_drop)
        _emit(evals_markdown(r), a.summary)
        return 0 if r["passed_gate"] else 1
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

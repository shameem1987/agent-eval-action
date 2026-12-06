# agent-eval-action

**A GitHub Action that fails a pull request when your AI agent gets measurably worse, and stays quiet when the difference is noise.** It gates two things: agent *traces* (success rate, cost, steps, tool errors, loops, latency) and *eval pass rates*.

Failures need both a large enough change **and** statistical evidence (two-proportion z-test for rates, seeded bootstrap interval for costs and steps). Too few runs is reported as **inconclusive**, never as a pass. Results are written to the job summary as a table.

## Use it
```yaml
- uses: shameem1987/agent-eval-action@v1
  with:
    mode: traces
    baseline: baseline/traces.jsonl      # from main
    candidate: candidate/traces.jsonl    # from this PR
    # fail-on-warn: "true"
- uses: shameem1987/agent-eval-action@v1
  with:
    mode: evals
    dataset: evals/cases.jsonl           # {"id","input","grader","expected","tags"}
    outputs: out/outputs.jsonl           # {"id","output"} written by your agent run
    min-pass-rate: "0.9"
    baseline-pass-rate: "0.93"           # fail if it drops more than max-drop (default 0.03)
```
Exit code 1 fails the job; 2 means bad input (missing file, malformed JSON).

## Produce traces (a few lines)
```python
from agent_eval_gate import Tracer, JsonlExporter, PriceTable
tracer = Tracer(JsonlExporter("candidate/traces.jsonl"), prices=PriceTable({"my-model": (3.0, 15.0)}))
with tracer.run("agent", task="T-1") as run:
    with run.llm("plan", model="my-model") as s: ...; s.usage(tokens_in=800, tokens_out=120)
    run.call_tool("search", search_fn, query="refund policy")      # args are hashed, never stored
    run.outcome(success=True)
```
Graders for evals: `exact_match`, `contains`, `not_contains`, `regex`, `json_valid`, `llm_judge` (needs your own key). A missing output counts as a failure, and a crashing grader counts as a failing case.

## Also a CLI
```bash
pip install .
agent-eval-gate traces baseline.jsonl candidate.jsonl --summary summary.md
agent-eval-gate evals cases.jsonl outputs.jsonl --min-pass-rate 0.9
```

## Limits
Compare runs on the **same task set**; different task mixes are not comparable. Statistical tests help but do not replace reading the report. Costs use the price table you supply. Built from the tested analysis code of `agentops-lite` and the grader code of `ai-evals-starter-kit`.

## Tests
`python -m pytest -q`: 5 tests (identical populations pass, a real regression fails with a written summary, too few runs is inconclusive, eval thresholds and baseline drop, bad input), plus a CI self-test of the action itself.

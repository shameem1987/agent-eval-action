import json
import random

from agent_eval_gate.cli import main
from agent_eval_gate import Tracer, JsonlExporter, PriceTable

D = "tests/data/"


def make_traces(path, n, success_rate, cost_in, seed, loop_rate=0.0):
    rng = random.Random(seed)
    clock = [0.0]
    tr = Tracer(JsonlExporter(path), prices=PriceTable({"m": (1.0, 1.0)}), clock=lambda: clock[0])
    for i in range(n):
        with tr.run("agent") as run:
            with run.llm("plan", model="m") as s:
                clock[0] += rng.uniform(1, 2); s.usage(int(cost_in * 1000), 100)
            reps = 4 if rng.random() < loop_rate else 1
            for _ in range(reps):
                run.call_tool("search", lambda **k: "ok", q="same")
            run.outcome(rng.random() < success_rate)
        clock[0] += 1


def test_identical_populations_pass(tmp_path):
    make_traces(tmp_path / "a.jsonl", 60, 0.9, 1.0, 1); make_traces(tmp_path / "b.jsonl", 60, 0.9, 1.0, 2)
    assert main(["traces", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--summary", str(tmp_path / "s.md")]) == 0
    assert "Agent regression gate" in (tmp_path / "s.md").read_text()


def test_clear_regression_fails_and_writes_a_summary(tmp_path):
    make_traces(tmp_path / "a.jsonl", 80, 0.95, 1.0, 1); make_traces(tmp_path / "b.jsonl", 80, 0.7, 2.5, 2, loop_rate=0.25)
    assert main(["traces", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--summary", str(tmp_path / "s.md")]) == 1
    md = (tmp_path / "s.md").read_text()
    assert "FAIL" in md and "loop_rate" in md and "mean_cost" in md


def test_too_few_runs_is_inconclusive_not_a_pass(tmp_path):
    make_traces(tmp_path / "a.jsonl", 5, 0.9, 1.0, 1); make_traces(tmp_path / "b.jsonl", 5, 0.9, 1.0, 2)
    assert main(["traces", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]) == 0
    assert main(["traces", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--fail-on-inconclusive"]) == 1


def test_eval_gate_threshold_baseline_and_missing_outputs(tmp_path):
    assert main(["evals", D + "cases.jsonl", D + "good_outputs.jsonl", "--min-pass-rate", "0.9"]) == 0
    bad = tmp_path / "bad.jsonl"
    rows = [json.loads(l) for l in open(D + "good_outputs.jsonl")]
    rows[0]["output"] = "nope"; rows[1]["output"] = "nope"
    bad.write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert main(["evals", D + "cases.jsonl", str(bad), "--min-pass-rate", "0.9"]) == 1               # 80% < 90%
    assert main(["evals", D + "cases.jsonl", str(bad), "--min-pass-rate", "0.5", "--baseline-pass-rate", "1.0", "--max-drop", "0.1"]) == 1   # dropped 20 points
    assert main(["evals", D + "cases.jsonl", str(bad), "--min-pass-rate", "0.5", "--baseline-pass-rate", "1.0", "--max-drop", "0.25"]) == 0
    missing = tmp_path / "m.jsonl"; missing.write_text(json.dumps(rows[2]) + "\n")
    assert main(["evals", D + "cases.jsonl", str(missing), "--min-pass-rate", "0.5"]) == 1             # absent outputs count as failures


def test_bad_input_returns_error_code(tmp_path):
    assert main(["traces", str(tmp_path / "x"), str(tmp_path / "y")]) == 2
    (tmp_path / "bad.jsonl").write_text("not json\n")
    assert main(["evals", D + "cases.jsonl", str(tmp_path / "bad.jsonl")]) == 2

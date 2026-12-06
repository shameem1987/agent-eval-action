"""Instrument an agent in a few lines.

    tracer = Tracer(JsonlExporter("traces.jsonl"), prices=PriceTable({"my-model": (3.0, 15.0)}))
    with tracer.run("support-agent", task_id="T-1") as run:
        with run.llm("plan", model="my-model") as s:
            reply = call_model(...)
            s.usage(tokens_in=812, tokens_out=140)
        result = run.call_tool("search_kb", search_kb, query="refund policy")     # timed, error-safe
        run.outcome(success=True)

Privacy: tool arguments are stored only as a hash (enough to detect loops), never as raw text.
Thread-safety: one Run per thread/task; a Tracer can be shared.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from .model import Span
from .pricing import PriceTable


def args_hash(args: dict) -> str:
    return hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode()).hexdigest()[:12]


class MemoryExporter:
    def __init__(self) -> None:
        self.spans: list[Span] = []

    def export(self, span: Span) -> None:
        self.spans.append(span)


class JsonlExporter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, span: Span) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(span.to_dict(), default=str) + "\n")


class SpanHandle:
    def __init__(self, span: Span, prices: PriceTable | None) -> None:
        self._span, self._prices = span, prices

    def set(self, **attrs) -> None:
        self._span.attrs.update(attrs)

    def usage(self, tokens_in: int, tokens_out: int, model: str | None = None) -> None:
        s = self._span
        s.tokens_in, s.tokens_out = tokens_in, tokens_out
        model = model or s.attrs.get("model")
        if model:
            s.attrs["model"] = model
        if self._prices:
            s.cost = self._prices.cost(model, tokens_in, tokens_out)

    def fail(self, error: str) -> None:
        self._span.status = "error"
        self._span.attrs["error"] = error


class Tracer:
    def __init__(self, exporter=None, prices: PriceTable | None = None, clock: Callable[[], float] = time.time,
                 id_factory: Callable[[], str] | None = None) -> None:
        self.exporter = exporter or MemoryExporter()
        self.prices, self.clock = prices, clock
        counter = itertools.count(1)
        self._id = id_factory or (lambda: f"{next(counter):08x}")

    @contextmanager
    def run(self, name: str, **attrs):
        root = Span(self._id(), self._id(), None, "run", name, self.clock(), self.clock(), attrs=dict(attrs))
        handle = RunHandle(self, root)
        try:
            yield handle
        except Exception as e:  # noqa: BLE001
            root.status = "error"
            root.attrs.setdefault("error", f"{type(e).__name__}: {e}")
            root.attrs.setdefault("success", False)
            raise
        finally:
            root.end = self.clock()
            self.exporter.export(root)


class RunHandle:
    def __init__(self, tracer: Tracer, root: Span) -> None:
        self.tracer, self.root, self._stack = tracer, root, [root]

    @property
    def trace_id(self) -> str:
        return self.root.trace_id

    def outcome(self, success: bool, **attrs) -> None:
        self.root.attrs["success"] = bool(success)
        self.root.attrs.update(attrs)

    @contextmanager
    def span(self, kind: str, name: str, **attrs):
        t = self.tracer
        s = Span(self.trace_id, t._id(), self._stack[-1].span_id, kind, name, t.clock(), t.clock(), attrs=dict(attrs))
        self._stack.append(s)
        try:
            yield SpanHandle(s, t.prices)
        except Exception as e:  # noqa: BLE001
            s.status = "error"
            s.attrs["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            s.end = t.clock()
            self._stack.pop()
            t.exporter.export(s)
            self.root.tokens_in += s.tokens_in
            self.root.tokens_out += s.tokens_out
            self.root.cost += s.cost

    def llm(self, name: str, model: str | None = None, **attrs):
        return self.span("llm", name, **({"model": model} if model else {}), **attrs)

    def step(self, name: str, **attrs):
        return self.span("step", name, **attrs)

    def call_tool(self, name: str, fn: Callable, *args, **kwargs):
        """Run a tool with timing, error capture and an args hash (for loop detection). Exceptions propagate."""
        with self.span("tool", name, args_hash=args_hash({"args": args, "kwargs": kwargs})):
            return fn(*args, **kwargs)

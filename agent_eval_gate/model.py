"""Span model (OpenTelemetry-inspired: trace_id / span_id / parent_id), one JSON object per line on disk."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    kind: str                       # run | llm | tool | step
    name: str
    start: float
    end: float
    status: str = "ok"              # ok | error
    attrs: dict = field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Span":
        return cls(**d)


def read_spans(path: str | Path) -> list[Span]:
    spans = []
    for i, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            spans.append(Span.from_dict(json.loads(line)))
        except (json.JSONDecodeError, TypeError) as e:
            raise ValueError(f"{path} line {i}: not a valid span ({e})") from e
    return spans

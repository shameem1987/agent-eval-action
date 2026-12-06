from __future__ import annotations


class PriceTable:
    """{model: (price_in_per_million_tokens, price_out_per_million_tokens)}. Prices are YOURS to supply."""

    def __init__(self, prices: dict[str, tuple[float, float]] | None = None) -> None:
        self.prices = dict(prices or {})
        self.unknown: set[str] = set()

    def cost(self, model: str | None, tokens_in: int, tokens_out: int) -> float:
        if model not in self.prices:
            if model:
                self.unknown.add(model)          # reported, never silently priced as free forever
            return 0.0
        pin, pout = self.prices[model]
        return (tokens_in * pin + tokens_out * pout) / 1_000_000

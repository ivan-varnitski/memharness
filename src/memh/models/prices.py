"""The price table: what the use of a model costs, where that is known."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memh.config import parse_yaml
from memh.schema import UsageRecord

_TOKENS_PER_PRICE = 1e6
_KEYS = ("input", "output", "gpu_s")


class PriceError(ValueError):
    """The price file cannot be used; one line per problem, each naming the file and the key."""


@dataclass(frozen=True)
class _TokenPrice:
    """USD per 1M tokens."""

    input: float
    output: float


@dataclass(frozen=True)
class _GpuPrice:
    """USD per GPU-second."""

    gpu_s: float


class PriceTable:
    """The known prices, by exact model name."""

    def __init__(self, prices: dict[str, _TokenPrice | _GpuPrice]) -> None:
        self._prices = prices

    @classmethod
    def load(cls, path: Path) -> PriceTable:
        """Read a price file.

        Raises:
            PriceError: the file cannot be read or parsed, or its content is invalid.
        """
        try:
            data = parse_yaml(path.read_text(encoding="utf-8"))
        except Exception as error:  # PyYAML raises many types on bad input, e.g. KeyError
            reason = " ".join(str(error).split())  # a YAML error has several lines
            raise PriceError(f"cannot read {path}: {reason}") from error
        if not isinstance(data, dict):
            raise PriceError(f"{path}: the top level must be a mapping with the key 'models'")

        problems = [f"{key!r}: unknown key" for key in data if key != "models"]
        prices: dict[str, _TokenPrice | _GpuPrice] = {}
        models = data.get("models")
        if isinstance(models, dict):
            for model, entry in models.items():
                found = _entry_problems(model, entry)
                problems.extend(f"models: {model!r}: {problem}" for problem in found)
                if not found:
                    prices[model] = _GpuPrice(**entry) if "gpu_s" in entry else _TokenPrice(**entry)
        else:
            problems.append("'models': must be a mapping of model names to prices")
        if problems:
            raise PriceError("\n".join(f"{path}: {problem}" for problem in problems))
        return cls(prices)

    def cost_usd(self, usage: UsageRecord) -> float | None:
        """Return the cost of the usage, or None if it is not known; never zero for unknown."""
        price = self._prices.get(usage.model)
        if price is None:
            return None
        if isinstance(price, _GpuPrice):
            return None if usage.gpu_s is None else usage.gpu_s * price.gpu_s
        return (usage.tokens_in * price.input + usage.tokens_out * price.output) / _TOKENS_PER_PRICE


def _entry_problems(model: Any, entry: Any) -> list[str]:
    """What is wrong with the entry of one model."""
    if not isinstance(model, str):
        return ["a model name must be a string; put it in quotes"]
    if not isinstance(entry, dict):
        return ["must be a mapping with 'input' and 'output', or with 'gpu_s'"]
    problems = [f"{key!r}: unknown key" for key in entry if key not in _KEYS]
    known = {key for key in _KEYS if key in entry}
    if known not in ({"input", "output"}, {"gpu_s"}):
        problems.append("needs either both 'input' and 'output', or only 'gpu_s'")
    problems.extend(
        f"{key!r}: must be a finite number of 0 or more, not {entry[key]!r}"
        for key in _KEYS
        if key in entry and not _is_price(entry[key])
    )
    return problems


def _is_price(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:  # an integer too large for a float
        return False

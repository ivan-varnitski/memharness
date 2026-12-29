"""What an environment is: a small world that the agent acts in, step by step."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from memh.agent.loop import Terminal, ToolHost
from memh.schema import Answer, Probe


class Observation(BaseModel):
    """What the agent is shown at one step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    unit: str | None  # the unit that the step belongs to, if any
    segment: int = 0  # such as the simulated day


class UnitOutcome(BaseModel):
    """How one unit ended: an answer for the judge, scores of the environment, or both."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: Answer | None = None
    scores: dict[str, float] = {}


class Environment(ToolHost, Protocol):
    """One episode; its tools are what the agent can use besides its memory."""

    def prompt_section(self) -> str:
        """The environment section of the system prompt."""
        ...

    def terminal(self) -> Terminal:
        """The call that ends a step; asked for before every step."""
        ...

    def reset(self) -> Observation:
        """Start the episode."""
        ...

    def step(self, action: dict[str, Any] | None) -> Observation | None:
        """Take the action, None if there was no valid one; None means the episode is over."""
        ...

    def outcomes(self) -> dict[str, UnitOutcome]:
        """The outcome of every unit, after the last step."""
        ...

    def close(self) -> None:
        """End the episode and free what it holds."""
        ...


@dataclass(frozen=True)
class EnvInstance:
    """One instance of an environment benchmark."""

    units: list[Probe]
    make_env: Callable[[], Environment]
    context_reset: str  # "day", "n_steps:<k>" or "none"

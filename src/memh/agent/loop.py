"""The one tool-calling loop that every arm and benchmark uses."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from memh.memory.base import MemorySystem
from memh.models.base import ModelClient
from memh.schema import (
    Message,
    Phase,
    StepContext,
    ToolCall,
    ToolResult,
    ToolSpec,
    estimate_tokens,
)
from memh.trace import Recorder

Stop = Literal["terminal", "no_tool_call", "max_steps", "max_tokens"]


class ToolHost(Protocol):
    """Anything that offers tools and runs them."""

    def tools(self) -> list[ToolSpec]:
        """Tools exposed to the agent."""
        ...

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Run one tool."""
        ...


@dataclass(frozen=True)
class Terminal:
    """The tool that ends a run. `validate` raises `ValueError` to reject its arguments."""

    spec: ToolSpec
    validate: Callable[[dict[str, Any]], object]


class LoopResult(BaseModel):
    """What one run of the loop did."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    terminal_args: dict[str, Any] | None
    turns: int
    tokens_in: int
    tokens_out: int
    memory_injected_tokens: int
    memory_tool_ms: float
    wall_ms: float
    retrieved_source_ids: list[str] | None
    stop: Stop
    messages: list[Message]  # the whole conversation when the loop stopped


class AgentLoop:
    """Lets a model use a memory and other tools until it finishes or reaches a limit."""

    def __init__(
        self,
        client: ModelClient,
        recorder: Recorder,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._client = client
        self._recorder = recorder
        self._clock = clock

    def run(
        self,
        *,
        memory: MemorySystem,
        messages: list[Message],
        phase: Phase,
        max_steps: int,
        seed: int,
        extra_tools: ToolHost | None = None,
        terminal: Terminal | None = None,
        max_tokens: int | None = None,
        max_reply_tokens: int | None = None,
    ) -> LoopResult:
        """Run the loop on a copy of `messages`.

        `max_tokens` limits all replies together, and `max_reply_tokens` each of them.

        Raises `ValueError` if two tools share a name.
        """
        started = self._clock()
        run = _Run(
            client=self._client,
            recorder=self._recorder,
            memory=memory,
            messages=list(messages),
            phase=phase,
            seed=seed,
            terminal=terminal,
            max_tokens=max_tokens,
            max_reply_tokens=max_reply_tokens,
        )
        run.collect_tools(extra_tools)
        stop = run.steps(max_steps)
        return LoopResult(
            terminal_args=run.terminal_args,
            turns=run.turns,
            tokens_in=run.tokens_in,
            tokens_out=run.tokens_out,
            memory_injected_tokens=run.memory_tokens,
            memory_tool_ms=run.memory_ms,
            wall_ms=(self._clock() - started) * 1000,
            retrieved_source_ids=None if run.source_ids is None else list(run.source_ids),
            stop=stop,
            messages=run.messages,
        )


class _Run:
    """The conversation and counters of one run."""

    def __init__(
        self,
        *,
        client: ModelClient,
        recorder: Recorder,
        memory: MemorySystem,
        messages: list[Message],
        phase: Phase,
        seed: int,
        terminal: Terminal | None,
        max_tokens: int | None,
        max_reply_tokens: int | None,
    ) -> None:
        self.client = client
        self.recorder = recorder
        self.memory = memory
        self.messages = messages
        self.phase: Phase = phase
        self.seed = seed
        self.terminal = terminal
        self.max_tokens = max_tokens
        self.max_reply_tokens = max_reply_tokens
        self.specs: list[ToolSpec] = []
        self.hosts: dict[str, ToolHost] = {}
        self.terminal_args: dict[str, Any] | None = None
        self.reminded = False
        self.turns = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.memory_tokens = 0
        self.memory_ms = 0.0
        # A dict serves as an ordered set. None until a memory result reports source IDs.
        self.source_ids: dict[str, None] | None = None

    def collect_tools(self, extra_tools: ToolHost | None) -> None:
        """Gather the tool specs and remember which host runs each tool."""
        hosts: list[ToolHost] = [self.memory]
        if extra_tools is not None:
            hosts.append(extra_tools)
        for host in hosts:
            for spec in host.tools():
                self._add_spec(spec)
                self.hosts[spec.name] = host
        if self.terminal is not None:
            self._add_spec(self.terminal.spec)

    def _add_spec(self, spec: ToolSpec) -> None:
        if any(spec.name == known.name for known in self.specs):
            raise ValueError(f"tool name used twice: {spec.name!r}")
        self.specs.append(spec)

    def steps(self, max_steps: int) -> Stop:
        """Run steps until something stops the run, and say what did."""
        for step in range(1, max_steps + 1):
            self._inject(step)
            reply = self._ask(step)
            for position, call in enumerate(reply.tool_calls, start=1):
                self._handle(step, call)
                if self.terminal_args is not None:
                    self._leave(reply.tool_calls[position:])
                    return "terminal"
            if not reply.tool_calls:
                if self.terminal is None or self.reminded:
                    return "no_tool_call"
                self._remind(self.terminal)
            if self.max_tokens is not None and self.tokens_out >= self.max_tokens:
                return "max_tokens"
        return "max_steps"

    def _inject(self, step: int) -> None:
        context = StepContext(phase=self.phase, step=step, messages=self.messages)
        for message in self.memory.context_injection(context):
            self.messages.append(message)
            self.memory_tokens += estimate_tokens(message.content)

    def _ask(self, step: int) -> Message:
        """Call the model, record the call and append the reply."""
        remaining = None if self.max_tokens is None else self.max_tokens - self.tokens_out
        limits = [limit for limit in (remaining, self.max_reply_tokens) if limit is not None]
        reply = self.client.chat(
            self.messages, self.specs, seed=self.seed, max_tokens=min(limits, default=None)
        )
        self.recorder.model_call(
            phase=self.phase,
            step=step,
            model=self.client.model,
            messages=self.messages,
            tools=self.specs,
            reply=reply,
        )
        self.turns += 1
        self.tokens_in += reply.tokens_in
        self.tokens_out += reply.tokens_out
        self.messages.append(reply.message)
        return reply.message

    def _remind(self, terminal: Terminal) -> None:
        self.reminded = True
        text = f"Finish by calling {terminal.spec.name}."
        self.messages.append(Message(role="user", content=text))

    def _handle(self, step: int, call: ToolCall) -> None:
        """Run one tool call, record it and append its tool message."""
        terminal = self.terminal
        is_terminal = terminal is not None and call.name == terminal.spec.name
        host = self.hosts.get(call.name)
        from_memory = False
        if host is None and not is_terminal:
            result = _error(f"unknown tool '{call.name}'")
        elif "_invalid" in call.args:
            result = _error("arguments were not a valid JSON object")
        elif host is None:
            assert terminal is not None
            result = self._finish(terminal, call.args)
        else:
            result = host.call(call.name, call.args)
            from_memory = host is self.memory
        self.recorder.tool_call(phase=self.phase, step=step, call=call, result=result)
        shown = f"ERROR: {result.content}" if result.is_error else result.content
        self.messages.append(Message(role="tool", content=shown, tool_call_id=call.id))
        if from_memory:
            self._count_memory_result(result, shown)

    def _leave(self, calls: list[ToolCall]) -> None:
        """Answer calls that are not run: a conversation may go on only if each has its answer."""
        for call in calls:
            text = "not run: the step had ended"
            self.messages.append(Message(role="tool", content=text, tool_call_id=call.id))

    def _finish(self, terminal: Terminal, args: dict[str, Any]) -> ToolResult:
        """Validate a terminal call and keep its arguments if they pass."""
        try:
            terminal.validate(args)
        except ValueError as error:
            # Not hidden: the message goes back to the model so that it can try again.
            return _error(str(error))
        self.terminal_args = args
        return ToolResult(content="")

    def _count_memory_result(self, result: ToolResult, shown: str) -> None:
        self.memory_tokens += estimate_tokens(shown)
        self.memory_ms += result.duration_ms
        if result.source_ids is not None:
            self.source_ids = (self.source_ids or {}) | dict.fromkeys(result.source_ids)


def _error(text: str) -> ToolResult:
    return ToolResult(content=text, is_error=True)

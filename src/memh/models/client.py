"""Model client for OpenAI-compatible endpoints."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx2
import openai
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall

from memh.config import ModelEndpoint
from memh.livefile import LiveFile
from memh.models.base import ModelError, ModelReply
from memh.schema import Message, ToolCall, ToolSpec, estimate_tokens

_BACKOFF_S = (1, 2, 4, 8)
_SURROGATE = re.compile("[\ud800-\udfff]")
# Pydantic writes fewer levels to JSON on Windows, and those of the reply around it count too.
_MAX_DEPTH = 90 if sys.platform == "win32" else 100


class OpenAIClient:
    """A `ModelClient` for any OpenAI-compatible endpoint; safe to share between threads."""

    model: str

    def __init__(
        self,
        endpoint: ModelEndpoint,
        sdk: openai.OpenAI | None = None,
        sleep: Callable[[float], None] = time.sleep,
        live: LiveFile | None = None,
    ) -> None:
        """Use `sdk`, or build one from the endpoint and its API key variable.

        With `live` the replies are streamed and shown there while they come.
        """
        self.model = endpoint.model
        self._temperature = endpoint.temperature
        self._sdk = sdk if sdk is not None else _build_sdk(endpoint)
        self._sleep = sleep
        self._live = live
        self._streams = True  # until a request without streaming works better

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        seed: int,
        max_tokens: int | None = None,
    ) -> ModelReply:
        """Send the conversation and tool specs to the model and return its reply.

        Raises `ModelError` if the request fails or the reply cannot be read.
        """
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [_to_openai(message) for message in messages],
            "temperature": self._temperature,
            "seed": seed,
        }
        if tools:
            request["tools"] = [{"type": "function", "function": t.model_dump()} for t in tools]
        if max_tokens is not None:
            request["max_tokens"] = max_tokens
        try:
            response, latency_ms = self._send(request)
            reply = _to_reply(response, messages, latency_ms)
            if reply.usage_estimated:
                self._streams = False  # without streaming the server may count the tokens
            return reply
        except ModelError:
            raise
        except Exception as error:
            # The SDK and our mapping fail in many ways on a malformed response. The original
            # may quote the response or the key, so only its class name is kept.
            raise ModelError(
                f"could not read a reply from model {self.model!r}: {type(error).__name__}"
            ) from None

    def _send(self, request: dict[str, Any]) -> tuple[ChatCompletion, float]:
        """Return the response and the duration of the successful request, retrying failures.

        Streaming must not cost a reply: the request is sent without it after a refusal and as
        the last retry. If that works, nothing is streamed any more.
        """
        live = self._live if self._streams else None  # None: the next request is not streamed
        delays = list(_BACKOFF_S)
        while True:
            try:
                if live is not None:
                    return self._ask_streamed(request, live)
                answered = self._ask(request)
                self._streams = False
                return answered
            except (openai.APIConnectionError, openai.APIStatusError, IncompleteReply) as error:
                status = error.status_code if isinstance(error, openai.APIStatusError) else None
                if live is not None and status in (400, 422):
                    live = None  # the streaming may be the reason
                    continue
                # The SDK's error text may echo the API key, so it never enters our message.
                failure = f"request to model {self.model!r} failed: {type(error).__name__}"
                if status is not None:
                    failure += f" (HTTP {status})"
                    if status != 429 and status < 500:
                        # `from None` keeps that text out of tracebacks too.
                        raise ModelError(failure) from None
                if not delays:
                    raise ModelError(f"{failure}, after {len(_BACKOFF_S)} retries") from error
            self._sleep(delays.pop(0))
            if not delays:
                live = None

    def _ask(self, request: dict[str, Any]) -> tuple[ChatCompletion, float]:
        """Send the request once; return the response and its duration."""
        start = time.perf_counter()
        response = self._sdk.chat.completions.create(**request)
        return response, (time.perf_counter() - start) * 1000

    def _ask_streamed(
        self, request: dict[str, Any], live: LiveFile
    ) -> tuple[ChatCompletion, float]:
        """Do the same with a streamed reply, shown in the live file while it comes.

        Raises `IncompleteReply` if the stream breaks off.
        """
        start = last = time.perf_counter()
        try:
            stream = self._sdk.chat.completions.create(
                **request, stream=True, stream_options={"include_usage": True}
            )
            with stream:
                if "json" in stream.response.headers.get("content-type", ""):
                    # The server does not stream; the SDK finds no pieces in a whole reply.
                    stream.response.read()
                    whole = ChatCompletion.construct(**stream.response.json())
                    return whole, (time.perf_counter() - start) * 1000
                pieces = _Pieces()
                for piece in stream:
                    last = time.perf_counter()
                    pieces.add(piece)
                    live.wrote(*pieces.shown())
                return pieces.joined(), (last - start) * 1000
        except openai.APIStatusError:
            raise  # the request was refused, so there is no stream
        except (
            openai.APIError,  # also what the server reports within the stream
            httpx2.TransportError,
            json.JSONDecodeError,  # the last piece was cut in half
            UnicodeDecodeError,  # the same, within a character
        ) as error:
            raise IncompleteReply("the stream broke off") from error
        finally:
            live.done()


class IncompleteReply(Exception):
    """A streamed reply broke off or has no end."""


@dataclass
class _Call:
    """What has come of one tool call."""

    id: str | None = None
    name: str | None = None
    arguments: str = ""


class _Pieces:
    """Puts the pieces of a streamed reply together."""

    def __init__(self) -> None:
        self._content = ""
        self._calls: list[_Call] = []
        self._present: dict[int, _Call] = {}  # the last call that began at each index
        self._latest: _Call | None = None
        self._finish_reason: str | None = None
        self._usage: CompletionUsage | None = None

    def add(self, piece: ChatCompletionChunk) -> None:
        """Take the next piece."""
        self._usage = piece.usage or self._usage
        if not piece.choices:
            return
        choice = piece.choices[0]
        self._finish_reason = choice.finish_reason or self._finish_reason
        if not choice.delta:
            return
        self._content += choice.delta.content or ""
        for part in choice.delta.tool_calls or []:
            call = self._latest = self._call_of(part)
            call.id = call.id or part.id
            if part.function:
                call.name = call.name or part.function.name
                call.arguments += _raw_arguments(part.function.arguments)

    def _call_of(self, part: ChoiceDeltaToolCall) -> _Call:
        """Return the call that a piece belongs to, a new one if it begins one.

        Some servers give every call the index 0, or none; then only the IDs tell them apart.
        """
        index = getattr(part, "index", None) or 0
        call = self._present.get(index)
        if call is None or (call.id and part.id and call.id != part.id):
            call = self._present[index] = _Call()
            self._calls.append(call)
        return call

    def shown(self) -> tuple[str, str | None]:
        """Return what the live file shows: the content, or the arguments and name of a call."""
        if self._latest is None:
            return self._content, None
        return self._latest.arguments, self._latest.name or ""

    def joined(self) -> ChatCompletion:
        """Return the reply as the server would have sent it in one piece.

        Raises `IncompleteReply` if no piece had a finish reason.
        """
        if self._finish_reason is None:
            raise IncompleteReply("no finish reason")
        calls = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": _paired(call.arguments)},
            }
            for call in self._calls
        ]
        message = {"role": "assistant", "content": _paired(self._content), "tool_calls": calls}
        choice: Any = {"index": 0, "message": message, "finish_reason": self._finish_reason}
        return ChatCompletion.construct(choices=[choice], usage=self._usage)


def _build_sdk(endpoint: ModelEndpoint) -> openai.OpenAI:
    """Return an SDK for the endpoint, with its own retries off."""
    key = "none"
    if endpoint.api_key_env != "NONE":
        key = os.environ.get(endpoint.api_key_env, "").strip()
        if not key:
            raise ModelError(f"environment variable {endpoint.api_key_env!r} is unset or empty")
        # Anything else fails later inside the HTTP library, whose error would quote the key.
        if not (key.isascii() and key.isprintable()) or " " in key:
            raise ModelError(
                f"environment variable {endpoint.api_key_env!r} holds whitespace, control or "
                "non-ASCII characters"
            )
    return openai.OpenAI(base_url=endpoint.base_url, api_key=key, max_retries=0, timeout=600)


def _to_openai(message: Message) -> dict[str, Any]:
    """Return `message` in the OpenAI format."""
    sent: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.role == "tool":
        sent["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        sent["content"] = message.content or None
        sent["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": _arguments_text(call.args)},
            }
            for call in message.tool_calls
        ]
    return sent


def _arguments_text(args: dict[str, Any]) -> str:
    """Return the JSON text of `args`, or the raw text kept under `_invalid`."""
    raw = args.get("_invalid")
    if len(args) == 1 and isinstance(raw, str):
        return raw
    return json.dumps(args, ensure_ascii=False)


def _clean(text: str) -> str:
    """Replace lone surrogates, which cannot be encoded as UTF-8, with U+FFFD."""
    return _SURROGATE.sub("\ufffd", text)


def _paired(text: str) -> str:
    """Join the halves of surrogate pairs that came in two pieces."""
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")


def _raw_arguments(given: object) -> str:
    """Return the arguments of a call as text; some servers send a JSON object instead."""
    if given is None:
        return ""
    return given if isinstance(given, str) else json.dumps(given, ensure_ascii=False)


def _checked(value: Any, depth: int = 1) -> Any:
    """Return the parsed JSON `value` with its text cleaned.

    Raises `ValueError` on a non-finite number or nesting beyond `_MAX_DEPTH` levels.
    """
    if isinstance(value, str):
        return _clean(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite number")
    if not isinstance(value, dict | list):
        return value
    if depth > _MAX_DEPTH:
        raise ValueError("nested too deeply")
    if isinstance(value, list):
        return [_checked(item, depth + 1) for item in value]
    return {_clean(key): _checked(item, depth + 1) for key, item in value.items()}


def _parse_arguments(raw: str) -> dict[str, Any]:
    """Return the arguments as a dict; anything but a storable JSON object goes under `_invalid`."""
    if not raw:
        return {}
    try:
        args = json.loads(raw)
        if isinstance(args, dict):
            cleaned: dict[str, Any] = _checked(args)
            return cleaned
    except (ValueError, RecursionError):  # RecursionError: nested too deeply to parse
        pass
    return {"_invalid": _clean(raw)}


def _to_reply(response: ChatCompletion, messages: list[Message], latency_ms: float) -> ModelReply:
    """Map the first choice of `response` to a `ModelReply`."""
    # A server that does not answer with a completion gives an object without `choices`.
    if not getattr(response, "choices", None):
        raise ModelError("the model reply has no choices")
    choice = response.choices[0]
    text = choice.message.content
    content = _clean("" if text is None else text)  # list content fails here, even when empty
    calls: list[ToolCall] = []
    arguments: list[str] = []
    for number, call in enumerate(choice.message.tool_calls or [], start=1):
        # Only function tools are offered, so every call is a function call.
        function = call.function  # type: ignore[union-attr]
        raw = _raw_arguments(function.arguments)
        arguments.append(raw)
        calls.append(
            ToolCall(
                id=_clean(call.id or f"call-{number}"),
                name=_clean(function.name),
                args=_parse_arguments(raw),
            )
        )
    usage = response.usage
    tokens_in: int | None = getattr(usage, "prompt_tokens", None)
    tokens_out: int | None = getattr(usage, "completion_tokens", None)
    estimated = False
    if tokens_in is None or tokens_out is None:
        estimated = True
        tokens_in = sum(estimate_tokens(message.content) for message in messages)
        tokens_out = sum(estimate_tokens(text) for text in (content, *arguments))
    return ModelReply(
        message=Message(role="assistant", content=content, tool_calls=calls),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=latency_ms,
        finish_reason=choice.finish_reason or "stop",
        usage_estimated=estimated,
    )

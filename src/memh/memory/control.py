"""Client for the HTTP control plane of an external memory system."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from memh.memory.base import RunContext
from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    StepContext,
    UsageRecord,
)

_MAX_QUIESCE_S = 86_400.0
_EXCERPT = 200  # characters of an unexpected body that an error shows
_MAX_MISFIT = 500  # characters about the fields that do not fit


class ControlError(RuntimeError):
    """A call to the control plane failed; the text names the call and the reason."""


class _Answer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Opened(_Answer):
    """What the memory system answers when a session is opened."""

    session_id: str
    version: str
    prompt_section: str


class _Quiesced(QuiesceStatus):
    pending: int = Field(ge=0)


class _Pending(_Answer):
    pending: int = Field(ge=0)


class _Usage(_Answer):
    records: list[UsageRecord]


class _Injection(_Answer):
    messages: list[Message]


class ControlClient:
    """Calls one control plane. It holds no session and can be used from several threads at once."""

    def __init__(
        self,
        url: str,
        http: httpx.Client | None = None,
        *,
        timeout_s: float = 60.0,
        copy_timeout_s: float = 600.0,
    ) -> None:
        """Raises ValueError if ``url`` is not a plain http or https URL."""
        # Errors show only what follows the credentials. httpx's own text may quote a part of them.
        _, at, rest = url.rpartition("@")
        shown = repr(f"...@{rest}" if at else url)
        try:
            parsed = httpx.URL(url)
        except httpx.InvalidURL as error:
            raise ValueError(f"cannot parse url {shown}") from error
        if parsed.scheme not in ("http", "https") or not parsed.raw_host:
            raise ValueError(f"url must be http or https and have a host: {shown}")
        # The text and not its parts: these are decoded, and an empty query looks like none.
        root = str(parsed)
        if "?" in root or "#" in root:
            raise ValueError(f"url must not have a query or fragment: {shown}")

        self._url = root.rstrip("/")
        # The password as the URL has it and decoded; the longer first, as it may contain the other.
        escaped = parsed.userinfo.decode().partition(":")[2]
        self._secrets = sorted({escaped, parsed.password} - {""}, key=len, reverse=True)
        self._timeout_s = timeout_s
        self._copy_timeout_s = copy_timeout_s
        self._owns_http = http is None
        self._http = httpx.Client(trust_env=False) if http is None else http

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> Opened:
        """Open a new session."""
        request = {
            "run_id": ctx.run_id,
            "arm": ctx.arm,
            "instance_id": instance_id,
            "scope": scope,
        }
        return self._ask(Opened, "POST /open", request)

    def quiesce(self, session_id: str, timeout_s: float) -> QuiesceStatus:
        """Wait until background work is done, for at most ``timeout_s`` and never over a day."""
        # In this order NaN stays NaN, which cannot be sent and so is an error.
        wait_s = min(max(timeout_s, 0.0), _MAX_QUIESCE_S)
        request = {"session_id": session_id, "timeout_s": wait_s}
        answer = self._ask(_Quiesced, "POST /quiesce", request, wait_s + self._timeout_s)
        return QuiesceStatus(**dict(answer))

    def snapshot(self, session_id: str, path: Path) -> None:
        """Save the session's state to ``path``."""
        self._tell("POST /snapshot", {"session_id": session_id, "path": path}, self._copy_timeout_s)

    def restore(self, session_id: str, path: Path, pause_background: bool = False) -> None:
        """Replace the session's state by the snapshot at ``path``."""
        request = {"session_id": session_id, "path": path, "pause_background": pause_background}
        self._tell("POST /restore", request, self._copy_timeout_s)

    def context_injection(self, session_id: str, step: StepContext) -> list[Message]:
        """The messages the memory system adds before this step."""
        request = {"session_id": session_id, "step": step}
        return self._ask(_Injection, "POST /context_injection", request).messages

    def pending(self, session_id: str) -> int:
        """How many background items are not done yet."""
        return self._ask(_Pending, "GET /pending", {"session_id": session_id}).pending

    def usage(self, session_id: str) -> list[UsageRecord]:
        """What the session's own model calls have used."""
        return self._ask(_Usage, "GET /usage", {"session_id": session_id}).records

    def close_session(self, session_id: str) -> None:
        """End the session."""
        self._tell("POST /close", {"session_id": session_id})

    def close(self) -> None:
        """Close the HTTP client if this object made it itself."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Self:
        """Return the client."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the client."""
        self.close()

    def _ask[T: BaseModel](
        self, kind: type[T], call: str, request: dict[str, Any], limit_s: float | None = None
    ) -> T:
        """Make a call whose answer is a ``kind``."""
        answer = self._send(call, request, limit_s)
        try:
            return kind.model_validate(answer, strict=True)
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, detail['loc']))}: {detail['msg']}"
                for detail in error.errors(include_input=False, include_url=False)
            )
            raise self._error(call, "the answer does not fit: ", problems, _MAX_MISFIT) from error

    def _tell(self, call: str, request: dict[str, Any], limit_s: float | None = None) -> None:
        """Make a call whose answer is ``{}``."""
        answer = self._send(call, request, limit_s)
        if answer:
            raise self._error(call, "expected {}, got ", json.dumps(answer, ensure_ascii=False))

    def _error(
        self, call: str, reason: str, excerpt: str = "", limit: int = _EXCERPT
    ) -> ControlError:
        """The error for a call: always encodable, without the password, the excerpt cut."""

        def clean(text: str) -> str:
            text = text.encode(errors="replace").decode()  # replaces surrogates
            for secret in self._secrets:
                text = text.replace(secret, "***")
            return text

        # Cut only after cleaning, or a part of the password could be left at the end.
        return ControlError(f"{call}: {clean(reason)}{clean(excerpt)[:limit]}")

    def _send(self, call: str, request: dict[str, Any], limit_s: float | None) -> dict[str, Any]:
        """Send one request, never repeated, and return the JSON object that comes back."""
        method, address = call.split(" ")
        try:
            fields = {name: _plain(value) for name, value in request.items()}
            response = self._http.request(
                method,
                self._url + address,
                params=fields if method == "GET" else None,
                json=fields if method == "POST" else None,
                timeout=self._timeout_s if limit_s is None else limit_s,
                follow_redirects=False,
            )
        except Exception as error:  # not hidden: building and sending fail with many types
            raise self._error(call, f"{type(error).__name__}: {error}") from error

        # For error texts only. JSON is UTF-8, whatever charset the headers claim.
        text = response.content.decode(errors="replace")
        if response.status_code != 200:
            status = f"status {response.status_code}"
            if reason := _error_text(text):
                raise self._error(call, f"{status}: {reason}")
            raise self._error(call, f"{status}: " if text else status, text)
        try:
            answer = _decode(response.content)
        except (ValueError, RecursionError) as error:
            raise self._error(call, f"the body is not JSON ({error}): ", text) from error
        if not isinstance(answer, dict):
            raise self._error(call, "expected a JSON object, got ", text)
        return answer


def _plain(value: Any) -> Any:
    """A request field as JSON; paths become absolute, for the server runs in another directory."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value.resolve())
    return value


def _decode(content: bytes) -> Any:
    """The JSON value in ``content``; ValueError unless it is strict UTF-8 and strict JSON."""
    value = json.loads(content.decode())
    # json.loads lets infinite numbers, NaN and lone surrogates pass; writing them back does not.
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    return value


def _error_text(body: str) -> str | None:
    """The ``error`` text of an error answer, if it has one."""
    try:
        answer = json.loads(body)
    except (ValueError, RecursionError):  # an error page need not be JSON
        return None
    error = answer.get("error") if isinstance(answer, dict) else None
    return error if isinstance(error, str) else None

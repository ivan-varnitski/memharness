"""The addresses of a configuration: which model servers answer, and what the page may show."""

from __future__ import annotations

import shlex
import time
from collections.abc import Callable
from threading import Lock, Thread
from typing import Any
from urllib.parse import urlsplit

import httpx

from memh.config import ExternalArm, ModelEndpoint, RunConfig
from memh.memory.mcp_client import parse_target
from memh.report.context import NO_DATA
from memh.report.panels.metadata import public_url

# How long a model server may take to answer, and how long its answer is kept.
_PATIENCE_S = 2.0
_KEPT_S = 5.0


def answers(endpoint: ModelEndpoint) -> bool:
    """Ask a server for its models; any answer but an error of the server itself will do."""
    try:
        url = httpx.URL(endpoint.base_url)
        url = url.copy_with(path=url.path.rstrip("/") + "/models")
        with httpx.stream("GET", url, timeout=_PATIENCE_S) as response:
            return response.status_code < 500
    except (httpx.HTTPError, httpx.InvalidURL):
        return False


class ModelServers:
    """The servers of the agent and the judge; safe to use from several threads.

    They are asked whether they answer, and asked again only after a while.
    """

    def __init__(
        self,
        config: RunConfig,
        *,
        reachable: Callable[[ModelEndpoint], bool] = answers,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._endpoints = {"agent": config.models.agent, "judge": config.models.judge}
        self._reachable = reachable
        self._clock = clock
        self._asking = Lock()
        self._last: tuple[float, dict[str, bool]] | None = None  # replaced as a whole

    def state(self) -> dict[str, dict[str, Any]]:
        """`{"agent": {name, at, ok}, "judge": {…}}`, where `at` is the host and port."""
        ok = self._ok()
        return {
            role: {"name": endpoint.model, "at": _host(endpoint.base_url), "ok": ok[role]}
            for role, endpoint in self._endpoints.items()
        }

    def _ok(self) -> dict[str, bool]:
        """Whether each server answers, by the role of its model.

        Only one thread asks at a time. Meanwhile the others get the last answer, and wait only
        if there is none yet.
        """
        last = self._last
        if last is not None:
            if self._is_fresh(last) or not self._asking.acquire(blocking=False):
                return last[1]
        else:
            self._asking.acquire()
        try:
            last = self._last  # another thread may have asked since
            if last is None or not self._is_fresh(last):
                found = self._ask()
                self._last = last = (self._clock(), found)
            return last[1]
        finally:
            self._asking.release()

    def _is_fresh(self, last: tuple[float, dict[str, bool]]) -> bool:
        return self._clock() - last[0] < _KEPT_S

    def _ask(self) -> dict[str, bool]:
        """Ask all servers at the same time; one that takes too long does not answer.

        The threads are not waited for any longer, because looking up a host has no time limit.
        """
        found: dict[str, bool] = {}

        def ask(role: str, endpoint: ModelEndpoint) -> None:
            found[role] = self._reachable(endpoint)

        threads = [Thread(target=ask, args=one, daemon=True) for one in self._endpoints.items()]
        for thread in threads:
            thread.start()
        end = time.monotonic() + _PATIENCE_S
        for thread in threads:
            thread.join(max(0.0, end - time.monotonic()))
        return {role: found.get(role, False) for role in self._endpoints}


def without_secrets(config: RunConfig) -> RunConfig:
    """The configuration as the page may show it.

    No address has a user, password or query, and no command its arguments.
    """
    models = {
        role: endpoint.model_copy(update={"base_url": public_url(endpoint.base_url)})
        for role, endpoint in config.models
        if endpoint is not None
    }
    arms = [
        arm.model_copy(update={"mcp": _public_target(arm.mcp), "control": public_url(arm.control)})
        if isinstance(arm, ExternalArm)
        else arm
        for arm in config.arms
    ]
    return config.model_copy(
        update={"models": config.models.model_copy(update=models), "arms": arms}
    )


def _host(address: str) -> str:
    """The host and port of an address; the rest of it is not for the page."""
    return urlsplit(public_url(address)).netloc or NO_DATA


def _public_target(mcp: str) -> str:
    """An MCP target without the secrets of its address, or without the arguments of its command."""
    target = parse_target(mcp)
    if isinstance(target, str):
        return public_url(target)
    program, *arguments = target
    return f"stdio:{shlex.quote(program)} …" if arguments else mcp

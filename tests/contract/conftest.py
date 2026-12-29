"""The memory systems the contract suite runs on.

A system joins the suite by writing one ``System`` subclass and adding it to ``SYSTEMS``.
Imports of a system are made inside its class, so that one broken system does not stop the rest.
"""

import itertools
import json
import shlex
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from memh.memory.base import MemorySystem, RunContext
from memh.schema import StepContext

WAIT_S = 10.0


def bounded(action: Callable[[], Any], timeout_s: float = WAIT_S) -> Any:
    """Run ``action`` in a thread and fail, rather than hang, if it does not return."""
    outcome: list[tuple[bool, Any]] = []

    def run() -> None:
        try:
            outcome.append((True, action()))
        except BaseException as error:  # handed to the test thread
            outcome.append((False, error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s)
    assert not thread.is_alive(), "the call did not return in time"
    succeeded, value = outcome[0]
    if not succeeded:
        raise value
    return value


class System(ABC):
    """One memory system; memories made by the same instance can exchange snapshots."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.memories: list[MemorySystem] = []
        self._instances = itertools.count()

    @abstractmethod
    def create(self) -> MemorySystem:
        """A new memory, not yet open."""

    @abstractmethod
    def save(self, memory: MemorySystem, text: str) -> None:
        """Save one line of text the way an agent would."""

    @abstractmethod
    def find(self, memory: MemorySystem, word: str) -> list[str]:
        """The saved texts the agent gets when it looks for ``word``."""

    def hold(self) -> None:
        """Stop background work; there is none unless a system says otherwise."""
        return None

    def release(self) -> None:
        """Let background work continue."""
        return None

    def shutdown(self) -> None:
        """Stop whatever serves the memories."""
        return None

    def new(self) -> MemorySystem:
        """A new memory, closed at the end of the test."""
        memory = self.create()
        self.memories.append(memory)
        return memory

    def opened(self) -> MemorySystem:
        """A new memory with an open session."""
        memory = self.new()
        self.open(memory)
        return memory

    def open(self, memory: MemorySystem) -> None:
        context = RunContext(run_id="contract", arm=memory.name)
        memory.open(context, f"instance-{next(self._instances)}", None)


class Folder(System):
    """The folder baseline: every text is one file, found with ``grep``."""

    def __init__(self, work_dir: Path) -> None:
        super().__init__(work_dir)
        self._files = itertools.count()

    def create(self) -> MemorySystem:
        from memh.memory.folder import FolderMemory

        return FolderMemory("raw", self.work_dir)

    def save(self, memory: MemorySystem, text: str) -> None:
        path = f"note-{next(self._files)}.txt"
        result = memory.call("write_file", {"path": path, "content": text + "\n"})
        assert not result.is_error, result.content

    def find(self, memory: MemorySystem, word: str) -> list[str]:
        result = memory.call("grep", {"pattern": word, "regex": False, "context": 0})
        assert not result.is_error, result.content
        if result.content == "(no matches)":
            return []
        return sorted(line.split(":", 2)[2] for line in result.content.splitlines())


class Stub(System):
    """The reference stub, on one engine."""

    def __init__(self, work_dir: Path) -> None:
        super().__init__(work_dir)
        from memh.memory.stub import StubEngine

        self.engine = StubEngine()

    def create(self) -> MemorySystem:
        from memh.memory.stub import StubMemory

        return StubMemory(self.engine)

    def save(self, memory: MemorySystem, text: str) -> None:
        result = memory.call("remember", {"text": text})
        assert not result.is_error, result.content

    def find(self, memory: MemorySystem, word: str) -> list[str]:
        result = memory.call("recall", {"query": word, "limit": 100})
        assert not result.is_error, result.content
        return sorted(line[2:] for line in result.content.splitlines() if line.startswith("- "))

    def hold(self) -> None:
        self.engine.hold()

    def release(self) -> None:
        self.engine.release()

    def shutdown(self) -> None:
        self.engine.shutdown()


class External(Stub):
    """The stub behind the control plane and MCP, as a system in another process is reached."""

    def __init__(self, work_dir: Path) -> None:
        super().__init__(work_dir)
        from memh.memory.stub import StubServer

        self.control = StubServer(self.engine)
        self.control.start()

    def create(self) -> MemorySystem:
        from memh.memory.external import ExternalMemory

        return ExternalMemory("external", self.mcp(), self.control.url, work_dir=self.work_dir)

    @abstractmethod
    def mcp(self) -> str:
        """Where the tools are served."""

    def shutdown(self) -> None:
        self.control.close()
        super().shutdown()


class ExternalHttp(External):
    """MCP over streamable HTTP."""

    def __init__(self, work_dir: Path) -> None:
        super().__init__(work_dir)
        from memh.memory.stub.mcp import StubMcpServer

        self.server = StubMcpServer(self.engine)
        self.server.start()

    def mcp(self) -> str:
        return self.server.url

    def shutdown(self) -> None:
        self.server.close()
        super().shutdown()


class ExternalStdio(External):
    """MCP over stdio, one server process for each session."""

    def mcp(self) -> str:
        command = [sys.executable, "-m", "memh.memory.stub.mcp", "--control", self.control.url]
        return "stdio:" + shlex.join(command)


class Ledger(System):
    """The todo ledger: saving adds one item, finding reads what the agent is shown."""

    def __init__(self, work_dir: Path) -> None:
        super().__init__(work_dir)
        self._tasks = itertools.count(1)

    def create(self) -> MemorySystem:
        from memh.envs.todo_ledger import TodoLedger

        return TodoLedger()

    def _items(self, memory: MemorySystem) -> list[dict[str, str]]:
        step = StepContext(phase="env", step=1, messages=[])
        (message,) = memory.context_injection(step)
        data: dict[str, list[dict[str, str]]] = json.loads(
            message.content.removeprefix("Your todo ledger:\n")
        )
        return data["items"]

    def save(self, memory: MemorySystem, text: str) -> None:
        item = {"task_id": f"task_{next(self._tasks)}", "notes": text}
        result = memory.call("update_ledger", {"items": [*self._items(memory), item]})
        assert not result.is_error, result.content

    def find(self, memory: MemorySystem, word: str) -> list[str]:
        return sorted(item["notes"] for item in self._items(memory) if word in item["notes"])


SYSTEMS: dict[str, Callable[[Path], System]] = {
    "folder-raw": Folder,
    "stub": Stub,
    "todo-ledger": Ledger,
    "external-http": ExternalHttp,
    "external-stdio": ExternalStdio,
}


@pytest.fixture(params=list(SYSTEMS))
def system(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[System]:
    made = SYSTEMS[request.param](tmp_path / "work")
    try:
        yield made
    finally:
        made.release()
        for memory in made.memories:
            bounded(memory.close)
        bounded(made.shutdown)

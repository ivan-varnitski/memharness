"""The todo ledger of the PM-Bench paper: a short list of open tasks, always in view."""

import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from memh.memory.base import MemoryClosedError, RunContext
from memh.memory.folder_tools import ToolError
from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    StepContext,
    ToolResult,
    ToolSpec,
    UsageRecord,
)

PROMPT_SECTION = """\
Your memory is a todo ledger: a list of at most five open tasks. It is the only
thing that lasts; everything else you see now will be forgotten. The ledger is
shown to you at the start of every step. Change it with update_ledger, which
replaces the whole list: pass every task you want to keep, with when it is due
and what you need to know to do it, and leave out the finished ones."""

_TOOL = "update_ledger"
_DESCRIPTION = (
    "Replace the whole todo ledger with a new list. Pass every item you want to keep: "
    "an item you leave out is lost. At most five items fit. Finished items are removed: "
    "leave them out or give them the status done or cancelled."
)
_FINISHED = {"done", "completed", "finished", "cancelled", "canceled"}

# The one file of a snapshot directory.
_SNAPSHOT_FILE = "ledger.json"


class LedgerItem(BaseModel):
    """One open task."""

    model_config = {"frozen": True, "extra": "forbid"}

    task_id: str
    when: str = ""
    status: str = "open"
    notes: str = ""


def _render(items: list[LedgerItem]) -> str:
    return json.dumps({"items": [item.model_dump() for item in items]}, ensure_ascii=False)


def _item(number: int, value: Any) -> LedgerItem:
    """The item at position ``number``, counted from 1."""
    if not isinstance(value, dict):
        raise ToolError(f"{_TOOL}: item {number} must be an object")
    try:
        item = LedgerItem.model_validate(value, strict=True)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(repr, detail['loc']))}: {detail['msg']}" for detail in error.errors()
        )
        raise ToolError(f"{_TOOL}: item {number}: {problems}") from error
    if not item.task_id:
        raise ToolError(f"{_TOOL}: item {number}: 'task_id' must not be empty")
    return item


def _new_items(tool: str, args: dict[str, Any]) -> list[LedgerItem]:
    """The open items of an ``update_ledger`` call, once the whole call has been checked."""
    if tool != _TOOL:
        raise ToolError(f"unknown tool: {tool!r}; the only tool is {_TOOL}")
    unknown = [name for name in args if name != "items"]
    if unknown:
        raise ToolError(f"{_TOOL}: unexpected arguments: {', '.join(map(repr, unknown))}")
    if "items" not in args:
        raise ToolError(f"{_TOOL}: missing argument 'items'")
    if not isinstance(args["items"], list):
        raise ToolError(f"{_TOOL}: argument 'items' must be of type array")
    items = [_item(number, value) for number, value in enumerate(args["items"], start=1)]
    seen: set[str] = set()
    for item in items:
        if item.task_id in seen:
            raise ToolError(f"{_TOOL}: more than one item has the task_id {item.task_id!r}")
        seen.add(item.task_id)
    left = [item for item in items if item.status.strip().lower() not in _FINISHED]
    if len(left) > TodoLedger.MAX_ITEMS:
        raise ToolError(
            f"{_TOOL}: {len(left)} open items, but at most {TodoLedger.MAX_ITEMS} fit; "
            "the ledger is unchanged"
        )
    try:
        _render(left).encode("utf-8")
    except UnicodeEncodeError as error:  # a lone surrogate, which JSON arguments can contain
        raise ToolError(f"{_TOOL}: the items contain text that is not valid Unicode") from error
    return left


class TodoLedger:
    """Memory kept as one list of open tasks, which the agent maintains and always sees."""

    MAX_ITEMS = 5

    name: str = "todo-ledger"
    version: str = "1"

    def __init__(self) -> None:
        """Make a ledger without an open session."""
        self._session: list[LedgerItem] | None = None

    @property
    def _items(self) -> list[LedgerItem]:
        if self._session is None:
            raise MemoryClosedError(f"{self.name} has no open session")
        return self._session

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        """Start with an empty ledger."""
        if self._session is not None:
            raise RuntimeError(f"{self.name} is already open")
        self._session = []

    def tools(self) -> list[ToolSpec]:
        """The one tool, which replaces the list."""
        properties: dict[str, Any] = {
            "task_id": {"type": "string"},
            "when": {"type": "string", "default": ""},
            "status": {"type": "string", "default": "open"},
            "notes": {"type": "string", "default": ""},
        }
        item = {
            "type": "object",
            "properties": properties,
            "required": ["task_id"],
            "additionalProperties": False,
        }
        schema = {
            "type": "object",
            "properties": {"items": {"type": "array", "maxItems": self.MAX_ITEMS, "items": item}},
            "required": ["items"],
            "additionalProperties": False,
        }
        return [ToolSpec(name=_TOOL, description=_DESCRIPTION, parameters=schema)]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Replace the list; the agent's mistakes come back as error results."""
        _ = self._items
        started = time.perf_counter()
        is_error = False
        try:
            self._session = _new_items(tool, args)
            content = _render(self._session)
        except ToolError as error:
            content, is_error = str(error), True
        duration_ms = (time.perf_counter() - started) * 1000
        return ToolResult(content=content, is_error=is_error, duration_ms=duration_ms)

    def prompt_section(self) -> str:
        """What the ledger is and how to keep it."""
        return PROMPT_SECTION

    def context_injection(self, step: StepContext) -> list[Message]:
        """The ledger at the first step of a loop run; later the tool results show it."""
        items = self._items
        if step.step != 1:
            return []
        return [Message(role="user", content=f"Your todo ledger:\n{_render(items)}")]

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        """Return at once: there is no background work."""
        _ = self._items
        return QuiesceStatus(done=True, pending=0, waited_s=0.0)

    def pending(self) -> int:
        """Always 0."""
        _ = self._items
        return 0

    def usage(self) -> list[UsageRecord]:
        """A ledger uses no models."""
        _ = self._items
        return []

    def snapshot(self, path: Path) -> None:
        """Write the ledger into the directory ``path``, which must not exist yet."""
        text = _render(self._items)
        path.mkdir(parents=True)
        (path / _SNAPSHOT_FILE).write_text(text, encoding="utf-8")

    def restore(self, path: Path, pause_background: bool = False) -> None:
        """Replace the ledger with the snapshot's; ``pause_background`` has no effect."""
        _ = self._items
        file = path / _SNAPSHOT_FILE
        if not file.is_file():
            raise FileNotFoundError(f"not a snapshot directory: {path}")
        data = json.loads(file.read_text(encoding="utf-8"))
        self._session = [LedgerItem.model_validate(item) for item in data["items"]]

    def close(self) -> None:
        """Forget the session's ledger, if there is one."""
        self._session = None

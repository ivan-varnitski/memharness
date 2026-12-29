"""The folder baseline: memory as a directory of files."""

import re
import shutil
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml

from memh.memory.base import MemoryClosedError, RunContext
from memh.memory.folder_tools import FolderTools, ToolError
from memh.memory.semantic import Embedder, SemanticIndex
from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    Source,
    StepContext,
    ToolResult,
    ToolSpec,
    UsageRecord,
)

FolderVariant = Literal["raw", "curated", "curated+raw"]

CURATED_PROMPT_SECTION = """\
Your memory is a folder of files. Tools: list_dir, glob, read_file, grep,
write_file, edit_file. When new material arrives, save what you may need later
(you decide what and how). Keep source_id references next to what you save.
Prefer updating existing notes over duplicating; never delete history about
what was true earlier — mark it as superseded with the date."""

# Without the sentence about new material: nothing is delivered to the agent.
PROMPT_SECTION = """\
Your memory is a folder of files. Tools: list_dir, glob, read_file, grep,
write_file, edit_file. Keep source_id references next to what you save.
Prefer updating existing notes over duplicating; never delete history about
what was true earlier — mark it as superseded with the date."""

_REQUIRED: Any = object()

# name: (description, {parameter: (JSON type, default)})
_ToolTable = dict[str, tuple[str, dict[str, tuple[str, Any]]]]

_TOOLS: _ToolTable = {
    "list_dir": (
        "List a directory with names, types and sizes.",
        {"path": ("string", "."), "depth": ("integer", 1)},
    ),
    "glob": ("Find paths matching a pattern.", {"pattern": ("string", _REQUIRED)}),
    "read_file": (
        "Read a file as numbered lines, at most 2,000 per call.",
        {
            "path": ("string", _REQUIRED),
            "start_line": ("integer", None),
            "end_line": ("integer", None),
        },
    ),
    "grep": (
        "Search file contents; returns path:line:content.",
        {
            "pattern": ("string", _REQUIRED),
            "path": ("string", "."),
            "regex": ("boolean", True),
            "context": ("integer", 2),
            "max_results": ("integer", 50),
        },
    ),
    "write_file": (
        "Create or overwrite a file.",
        {"path": ("string", _REQUIRED), "content": ("string", _REQUIRED)},
    ),
    "edit_file": (
        "Replace a string that occurs exactly once in a file.",
        {
            "path": ("string", _REQUIRED),
            "old_str": ("string", _REQUIRED),
            "new_str": ("string", _REQUIRED),
        },
    ),
}

# Only with an embedder.
_SEMANTIC_SEARCH = "semantic_search"
_SEMANTIC_TOOLS: _ToolTable = {
    _SEMANTIC_SEARCH: (
        "Find text by meaning; returns the closest passages with path and lines.",
        {"query": ("string", _REQUIRED), "k": ("integer", 8)},
    ),
}

_PYTHON_TYPES = {"string": str, "integer": int, "boolean": bool}


def _spec(name: str, description: str, parameters: dict[str, tuple[str, Any]]) -> ToolSpec:
    properties: dict[str, Any] = {}
    for parameter, (kind, default) in parameters.items():
        if default is _REQUIRED:
            properties[parameter] = {"type": kind}
        else:
            json_type = [kind, "null"] if default is None else kind
            properties[parameter] = {"type": json_type, "default": default}
        if parameter == "path":  # models like to put a folder of their own in front
            properties[parameter]["description"] = "relative to the memory folder"
    schema = {
        "type": "object",
        "properties": properties,
        "required": [p for p, (_, default) in parameters.items() if default is _REQUIRED],
        "additionalProperties": False,
    }
    return ToolSpec(name=name, description=description, parameters=schema)


def _arguments(tools: _ToolTable, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """``args`` checked against the tool table, with integral floats made integers."""
    if tool not in tools:
        raise ToolError(f"unknown tool: {tool!r}; the tools are {', '.join(tools)}")
    parameters = tools[tool][1]
    unknown = [name for name in args if name not in parameters]
    if unknown:
        raise ToolError(f"{tool}: unexpected arguments: {', '.join(map(repr, unknown))}")
    checked: dict[str, Any] = {}
    for name, (kind, default) in parameters.items():
        if name not in args:
            if default is _REQUIRED:
                raise ToolError(f"{tool}: missing argument {name!r}")
            continue
        value = args[name]
        if kind == "integer" and isinstance(value, float) and value.is_integer():
            value = int(value)
        # type(), not isinstance(): a boolean is not an integer here.
        if type(value) is not _PYTHON_TYPES[kind] and not (value is None and default is None):
            raise ToolError(f"{tool}: argument {name!r} must be of type {kind}")
        checked[name] = value
    return checked


def source_filename(source: Source) -> str:
    """The file name under ``sources/`` for a source."""
    stamp = "undated" if source.timestamp is None else source.timestamp.strftime("%Y%m%dT%H%M%S")
    platform, source_id = (
        re.sub(r"[^\w.-]", "-", text) for text in (source.platform, source.source_id)
    )
    return f"{stamp}__{platform}__{source_id}.md"


def _yaml_field(key: str, value: object) -> str:
    """One front matter entry, readable where possible and always loading back unchanged."""
    field = {key: value}
    text = yaml.safe_dump(field, allow_unicode=True)
    try:
        if yaml.safe_load(text) == field:
            return text
    except yaml.YAMLError:
        pass  # PyYAML cannot read some of its own unescaped output; escape it below.
    return yaml.safe_dump(field, allow_unicode=False)


def render_source(source: Source) -> str:
    """The file text for a source: YAML front matter, a blank line, then the content."""
    fields = {
        "source_id": source.source_id,
        "timestamp": None if source.timestamp is None else source.timestamp.isoformat(),
        "platform": source.platform,
        "participants": source.participants,
        "scope_labels": source.scope_labels,
    }
    front = "".join(_yaml_field(key, value) for key, value in fields.items())
    return f"---\n{front}---\n\n{source.content}"


class FolderMemory:
    """Memory kept as files in one directory per session."""

    name: str
    version: str = "1"

    def __init__(
        self, variant: FolderVariant, work_dir: Path, *, embedder: Embedder | None = None
    ) -> None:
        """Keep session folders under ``work_dir``; an ``embedder`` adds the semantic search."""
        self.name = f"folder-{variant}"
        self._prompt_section = PROMPT_SECTION if variant == "raw" else CURATED_PROMPT_SECTION
        self._tools = _TOOLS
        self._index: SemanticIndex | None = None
        if embedder is not None:
            self.name += "+semantic"
            self._prompt_section = self._prompt_section.replace(
                "edit_file.", f"edit_file, {_SEMANTIC_SEARCH}."
            )
            self._tools = _TOOLS | _SEMANTIC_TOOLS
            self._index = SemanticIndex(embedder)
        self._work_dir = work_dir
        self._session: Path | None = None

    @property
    def _root(self) -> Path:
        if self._session is None:
            raise MemoryClosedError(f"{self.name} has no open session")
        return self._session

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        """Create a new empty folder for this session."""
        if self._session is not None:
            raise RuntimeError(f"{self.name} is already open")
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._session = Path(tempfile.mkdtemp(prefix="session-", dir=self._work_dir))

    def tools(self) -> list[ToolSpec]:
        """The folder tool set."""
        return [_spec(name, *definition) for name, definition in self._tools.items()]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Run a folder tool; the agent's mistakes come back as error results."""
        root = self._root
        started = time.perf_counter()
        is_error = False
        try:
            checked = _arguments(self._tools, tool, args)
            if self._index is not None and tool == _SEMANTIC_SEARCH:
                content = self._index.search(root, **checked)
            else:
                content = getattr(FolderTools(root), tool)(**checked)
        except ToolError as error:
            content, is_error = str(error), True
        duration_ms = (time.perf_counter() - started) * 1000
        return ToolResult(content=content, is_error=is_error, duration_ms=duration_ms)

    def prompt_section(self) -> str:
        """The default folder section; ``raw`` lacks its sentence about new material."""
        return self._prompt_section

    def context_injection(self, step: StepContext) -> list[Message]:
        """A folder pushes nothing."""
        _ = self._root
        return []

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        """Return at once: there is no background work."""
        _ = self._root
        return QuiesceStatus(done=True, pending=0, waited_s=0.0)

    def pending(self) -> int:
        """Always 0."""
        _ = self._root
        return 0

    def usage(self) -> list[UsageRecord]:
        """A folder uses no models."""
        _ = self._root
        return []

    def snapshot(self, path: Path) -> None:
        """Copy the folder to ``path``, which must not exist yet."""
        shutil.copytree(self._root, path, symlinks=True)

    def restore(self, path: Path, pause_background: bool = False) -> None:
        """Make the folder equal to the snapshot; ``pause_background`` has no effect."""
        root = self._root
        if not path.is_dir():
            raise FileNotFoundError(f"not a snapshot directory: {path}")
        shutil.rmtree(root)
        shutil.copytree(path, root, symlinks=True)

    def close(self) -> None:
        """Delete the session's folder, if there is one."""
        if self._session is not None:
            shutil.rmtree(self._session)
            self._session = None

    def write_sources(self, sources: Sequence[Source]) -> None:
        """Write each source verbatim to ``sources/``; an existing name is an error."""
        directory = FolderTools(self._root).resolve("sources")
        for source in sources:
            directory.mkdir(exist_ok=True)
            with (directory / source_filename(source)).open("xb") as file:
                file.write(render_source(source).encode("utf-8"))
        if self._index is not None:  # here, so that it counts as part of taking in the sources
            self._index.refresh(self._root)

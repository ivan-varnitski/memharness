"""The folder tool set: file tools jailed to one root directory."""

import base64
import errno
import json
import os
import subprocess
import tempfile
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

MAX_READ_LINES = 2000
MAX_LINKS = 40  # symlinks followed in one path, as on Linux; a loop always exceeds it
MAX_PATTERN_PARTS = 100
MAX_DOUBLE_STARS = 3
WINDOWS = os.name == "nt"


class ToolError(Exception):
    """An error the agent caused; its text is shown to the agent."""


def _encode(text: str, what: str) -> bytes:
    """``text`` as UTF-8, refusing what cannot be encoded (a lone surrogate)."""
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ToolError(f"{what} is not valid Unicode text") from error


def _parts(path: str) -> tuple[str, ...]:
    """The components of a relative path or pattern, as the file system will see them."""
    if not WINDOWS:
        return PurePosixPath(path).parts
    # Backslashes separate here too, so `..\\x` must not pass as one harmless name.
    parsed = PureWindowsPath(path)
    if parsed.drive or parsed.root:
        raise ToolError(f"{path}: absolute paths are not allowed")
    for part in parsed.parts:
        # `a:b` is a stream hidden in the file `a`, and Windows drops dots and spaces at the end,
        # so the name checked would not be the name opened.
        if ":" in part or (part != ".." and part[-1] in ". "):
            raise ToolError(f"{path}: not a valid file name on Windows: {part!r}")
    return parsed.parts


def _text(field: dict[str, str]) -> str:
    """Read a ``rg --json`` value, which is base64 ``bytes`` when it is not UTF-8."""
    if "text" in field:
        return field["text"]
    return base64.b64decode(field["bytes"]).decode("utf-8", errors="replace")


class FolderTools:
    """File tools working on one root directory."""

    def __init__(self, root: Path) -> None:
        """Use ``root`` as the jail; raise ``ValueError`` if it is not an existing directory."""
        if not root.is_dir():
            raise ValueError(f"root is not an existing directory: {root}")
        self._root = root.resolve()

    def resolve(self, path: str) -> Path:
        """Return the real location of ``path``, refusing anything outside the root."""
        if "\0" in path:
            raise ToolError("path contains a NUL byte")
        if Path(path).is_absolute():
            raise ToolError(f"{path}: absolute paths are not allowed")
        # Walk one component at a time, as the OS does. `current` never contains a symlink, so
        # `..` is simply its parent. Path.resolve() does not guarantee this when it meets a loop.
        current = self._root
        pending = list(reversed(_parts(path)))
        links = 0
        while pending:
            part = pending.pop()
            if part == "..":
                current = current.parent
                continue
            step = current / part  # an absolute link target starts with "/", which restarts here
            try:
                target = os.readlink(step).removeprefix("\\\\?\\")  # the prefix is Windows only
            except OSError as error:
                # EINVAL: not a link. The other two: nothing there yet, so nothing to follow.
                if error.errno not in (errno.EINVAL, errno.ENOENT, errno.ENOTDIR):
                    raise ToolError(f"{path}: {error.strerror}") from error
                current = step
            except ValueError as error:
                raise ToolError(f"{path}: cannot resolve path") from error
            else:
                links += 1
                if links > MAX_LINKS:
                    raise ToolError(f"{path}: too many symbolic links (is there a loop?)")
                pending.extend(reversed(PurePath(target).parts))
        if not current.is_relative_to(self._root):
            raise ToolError(f"{path}: path is outside the folder")
        return current

    def list_dir(self, path: str = ".", depth: int = 1) -> str:
        """List a directory down to ``depth`` levels, one entry per line."""
        if depth < 1:
            raise ToolError("depth must be at least 1")
        directory = self.resolve(path)
        entries: list[tuple[str, str]] = []
        try:
            if not directory.is_dir():
                raise ToolError(f"{path}: not a directory")
            self._collect(directory, depth, entries)
        except OSError as error:
            raise ToolError(f"{path}: {error.strerror}") from error
        return "\n".join(line for _, line in sorted(entries)) or "(empty)"

    def _collect(self, directory: Path, depth: int, entries: list[tuple[str, str]]) -> None:
        """Append ``(relative path, output line)`` for everything under ``directory``."""
        # An explicit stack: a deep tree must not exhaust Python's recursion limit.
        pending = [(directory, depth)]
        while pending:
            parent, levels = pending.pop()
            with os.scandir(parent) as scan:
                children = list(scan)
            for child in children:
                full = Path(child.path)
                name = full.relative_to(self._root).as_posix()
                # A junction is a link to a folder that Windows does not call a link.
                if child.is_dir(follow_symlinks=False) and not child.is_junction():
                    entries.append((name, f"dir  {name}/"))
                    if levels > 1:
                        pending.append((full, levels - 1))
                elif (child.is_symlink() or child.is_junction()) and os.path.isdir(full):
                    entries.append((name, f"dir  {name}/"))
                else:
                    entries.append((name, f"file {name} ({self._size(name)} bytes)"))

    def _size(self, name: str) -> int:
        """Size of a file, following a link only if its target is inside the root."""
        try:
            return self.resolve(name).stat().st_size
        except (ToolError, OSError):
            # A link leading outside, in a loop or to nothing: report the link's own size, so
            # nothing about a target is revealed and the rest of the listing still works.
            return (self._root / name).lstat().st_size

    def glob(self, pattern: str) -> str:
        """Return the files and directories matching ``pattern``, relative to the root."""
        try:
            parts = _parts(pattern)
        except ToolError as error:
            raise ToolError(f"invalid pattern: {error}") from error
        if not parts or "\0" in pattern or pattern.startswith("/") or ".." in parts:
            raise ToolError(f"invalid pattern: {pattern!r}")
        # pathlib recurses once per component, so an unlimited pattern overflows the stack.
        if len(parts) > MAX_PATTERN_PARTS:
            raise ToolError(f"pattern has more than {MAX_PATTERN_PARTS} components")
        # Each `**` multiplies the search time by the depth of the tree.
        if parts.count("**") > MAX_DOUBLE_STARS:
            raise ToolError(f"pattern has more than {MAX_DOUBLE_STARS} `**` components")
        matches: dict[str, str] = {}
        try:
            for match in self._root.glob(pattern):
                name = match.relative_to(self._root).as_posix()
                if name == ".":
                    continue
                try:
                    target = self.resolve(name)
                except ToolError:
                    continue
                matches[name] = f"{name}/" if target.is_dir() else name
        except ValueError as error:
            raise ToolError(f"invalid pattern: {pattern!r}: {error}") from error
        except OSError as error:
            raise ToolError(f"{pattern}: {error.strerror}") from error
        return "\n".join(matches[name] for name in sorted(matches)) or "(no matches)"

    def grep(
        self,
        pattern: str,
        path: str = ".",
        regex: bool = True,
        context: int = 2,
        max_results: int = 50,
    ) -> str:
        """Search file contents with ripgrep, showing at most ``max_results`` matching lines."""
        if not pattern or "\0" in pattern:
            raise ToolError("pattern must not be empty or contain a NUL byte")
        if context < 0:
            raise ToolError("context must not be negative")
        if max_results < 1:
            raise ToolError("max_results must be at least 1")
        target = self.resolve(path)
        try:
            # Checked first so that a FIFO or device is never opened.
            if not (target.is_dir() or target.is_file()):
                raise ToolError(f"{path}: no such file or directory")
        except OSError as error:
            raise ToolError(f"{path}: {error.strerror}") from error

        command: list[str | bytes] = ["rg", "--no-config", "--json", "--no-ignore", "--hidden"]
        command += ["--sort=path", f"--context={context}"]
        if not regex:
            command.append("--fixed-strings")
        command += [b"--regexp=" + _encode(pattern, "pattern"), "--"]
        command.append(target.relative_to(self._root).as_posix())
        return self._run_grep(command, context, max_results)

    def _run_grep(self, command: list[str | bytes], context: int, max_results: int) -> str:
        """Format the output of ``rg --json``, stopping ripgrep once the limit is reached."""
        output: list[str] = []
        shown = 0
        last_match = ("", 0)  # file and line number
        previous = ("", 0)  # the same for the last line put out
        truncated = False
        # stderr goes to a file: an unread pipe could fill up and block ripgrep.
        with tempfile.TemporaryFile() as errors:
            try:
                process = subprocess.Popen(
                    command,
                    cwd=self._root,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=errors,
                )
            except FileNotFoundError as error:
                if getattr(error, "winerror", None) == 206:  # the command line is too long
                    raise ToolError(f"cannot run the search: {error.strerror}") from error
                raise RuntimeError("ripgrep (rg) is not installed") from error
            except OSError as error:  # for example a pattern too long to pass on
                raise ToolError(f"cannot run the search: {error.strerror}") from error
            with process:
                assert process.stdout is not None
                for raw in process.stdout:
                    message = json.loads(raw)
                    if message["type"] not in ("match", "context"):
                        continue
                    data = message["data"]
                    name = PurePath(_text(data["path"])).as_posix()
                    number = data["line_number"]
                    is_match = message["type"] == "match"
                    full = shown == max_results
                    # After the last allowed match only its own context is still shown.
                    end = last_match[1] + context
                    if full and is_match:
                        truncated = True
                    if not full or (name == last_match[0] and number <= end):
                        if context and output and previous != (name, number - 1):
                            output.append("--")
                        mark = ":" if is_match and not full else "-"
                        line = _text(data["lines"]).removesuffix("\n")
                        output.append(f"{name}{mark}{number}{mark}{line}")
                        previous = (name, number)
                        if is_match and not full:
                            shown += 1
                            last_match = (name, number)
                    if truncated and (name != last_match[0] or number >= end):
                        process.kill()
                        break
            # 1 means no match. A failure with results (some file unreadable, or ripgrep
            # stopped at the limit) keeps them.
            if not output and process.returncode not in (0, 1):
                errors.seek(0)
                reason = errors.read().decode("utf-8", errors="replace").strip()
                if "No files were searched" not in reason:
                    raise ToolError(reason or f"ripgrep failed with status {process.returncode}")
        if truncated:
            output.append(f"[truncated: first {max_results} matches shown]")
        return "\n".join(output) or "(no matches)"

    def write_file(self, path: str, content: str) -> str:
        """Create or overwrite a file with ``content`` as UTF-8, creating parent directories."""
        if path.endswith("/"):
            raise ToolError(f"{path}: ends in /, a file name is needed")
        data = _encode(content, "content")
        file = self.resolve(path)
        _encode(path, "path")
        try:
            # A directory cannot be written, and writing to a FIFO would block.
            if file.exists() and not file.is_file():
                raise ToolError(f"{path}: not a file")
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
        except OSError as error:
            raise ToolError(f"{path}: {error.strerror}") from error
        return f"wrote {path} ({len(data)} bytes)"

    def edit_file(self, path: str, old_str: str, new_str: str) -> str:
        """Replace the single occurrence of ``old_str`` in a UTF-8 file."""
        if not old_str:
            raise ToolError("old_str must not be empty")
        if old_str == new_str:
            raise ToolError("old_str and new_str are the same")
        _encode(new_str, "new_str")
        file = self.resolve(path)
        try:
            if not file.is_file():
                raise ToolError(f"{path}: not a file")
            # Bytes in and out, so that line endings stay as they are.
            text = file.read_bytes().decode("utf-8")
            count = 0
            start = text.find(old_str)
            while start >= 0:  # str.count would miss overlapping occurrences
                count += 1
                start = text.find(old_str, start + 1)
            if count != 1:
                raise ToolError(f"{path}: old_str occurs {count} times, it must occur exactly once")
            file.write_bytes(text.replace(old_str, new_str).encode("utf-8"))
        except UnicodeDecodeError as error:
            raise ToolError(f"{path}: not a UTF-8 file") from error
        except OSError as error:
            raise ToolError(f"{path}: {error.strerror}") from error
        return f"edited {path}"

    def read_file(
        self, path: str, start_line: int | None = None, end_line: int | None = None
    ) -> str:
        """Return the numbered lines of a file, both bounds inclusive, at most 2,000."""
        file = self.resolve(path)
        start = 1 if start_line is None else start_line
        if start < 1:
            raise ToolError("start_line must be at least 1")
        if end_line is not None and end_line < start:
            raise ToolError("end_line must not be less than start_line")
        try:
            # Checked first so that a FIFO or device is never opened.
            if not file.is_file():
                raise ToolError(f"{path}: not a file")
            text = file.read_bytes().decode("utf-8", errors="replace")
        except OSError as error:
            raise ToolError(f"{path}: {error.strerror}") from error

        lines = text.split("\n")
        if lines[-1] == "":
            lines.pop()
        total = len(lines)
        if total == 0 and start == 1:
            return "(empty file)"
        if start > total:
            raise ToolError(f"{path}: start_line {start} is past the end ({total} lines)")

        requested = total if end_line is None else min(end_line, total)
        last = min(requested, start + MAX_READ_LINES - 1)
        output = [f"{number}\t{lines[number - 1]}" for number in range(start, last + 1)]
        if last < requested:
            output.append(f"[truncated: showing lines {start}-{last} of {total}]")
        return "\n".join(output)

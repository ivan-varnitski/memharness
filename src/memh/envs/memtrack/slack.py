"""The state behind the Slack tools: the messages so far and which of them were read."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from memh.memory.folder_tools import ToolError

DEFAULT_LIMIT = 50


def channel_name(name: str) -> str:
    """The name of a channel without its leading '#'."""
    return name.removeprefix("#")


@dataclass
class _Entry:
    channel: str
    message: dict[str, Any]  # as the tools show it
    read: bool


class Slack:
    """The channels of one episode. Its methods named like tools return what the tool shows."""

    def __init__(self, agent: str) -> None:
        """Start without messages; *agent* is the sender of what the agent writes."""
        self.now: str | None = None  # the time of what the agent does
        self._agent = agent
        self._entries: list[_Entry] = []

    def receive(self, channel: str, message: dict[str, Any]) -> None:
        """Add a message of the timeline, which is unread."""
        self._entries.append(_Entry(channel, message, read=False))

    def list_channels(self) -> dict[str, Any]:
        """Every channel with its number of messages."""
        counts = Counter(entry.channel for entry in self._entries)
        return {
            "channels": [{"channel": name, "messages": counts[name]} for name in sorted(counts)]
        }

    def get_channel_messages(self, channel: str, limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
        """The newest messages of a channel, oldest first; they count as read from now on."""
        name = channel_name(channel)
        found = [entry for entry in self._entries if entry.channel == name][-limit:]
        if not found:
            known = ", ".join(sorted({entry.channel for entry in self._entries})) or "none"
            raise ToolError(f"channel {name!r} has no messages so far; channels: {known}")
        for entry in found:
            entry.read = True
        return {"channel": name, "messages": [entry.message for entry in found]}

    def get_unread_messages(self) -> dict[str, Any]:
        """Every message not returned before, oldest first, each with its channel."""
        found = [entry for entry in self._entries if not entry.read]
        for entry in found:
            entry.read = True
        return {"messages": [{"channel": entry.channel, **entry.message} for entry in found]}

    def send_channel_message(self, channel: str, message: str) -> dict[str, Any]:
        """Add a message of the agent, which it need not read again."""
        name = channel_name(channel)
        if not name.strip():
            raise ToolError("argument 'channel' must not be empty")
        sent = {"time": self.now, "sender": self._agent, "message": message}
        self._entries.append(_Entry(name, sent, read=True))
        return {"channel": name, **sent}

"""The state behind the Linear tools: the tickets so far and how each of them changed."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from memh.memory.folder_tools import ToolError

_LISTED = ("title", "team", "status", "priority", "lead")


@dataclass
class _Ticket:
    ticket_id: str
    fields: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def change(
        self, fields: dict[str, Any], time: str | None, source_id: str | None = None
    ) -> None:
        """Set these fields, keep the others and record the change."""
        self.fields = {**self.fields, **fields}
        source = {} if source_id is None else {"source_id": source_id}
        self.history.append({"time": time, **source, "fields": fields})

    def shown(self) -> dict[str, Any]:
        return {"ticket_id": self.ticket_id, **self.fields}


class Linear:
    """The tickets of one episode. Its methods named like tools return what the tool shows."""

    def __init__(self) -> None:
        """Start without tickets."""
        self.now: str | None = None  # the time of what the agent does
        self._tickets: list[_Ticket] = []

    def receive(self, fields: dict[str, Any], time: str, source_id: str) -> tuple[str, bool]:
        """Make or update the ticket with this title; return its ID and whether it is new."""
        ticket = self._titled(fields["title"])
        is_new = ticket is None
        if ticket is None:
            ticket = self._add()
        ticket.change(fields, time, source_id)
        return ticket.ticket_id, is_new

    def id_of(self, title: str) -> str:
        """The ID of the ticket with this title, which must exist."""
        ticket = self._titled(title)
        if ticket is None:
            raise KeyError(title)
        return ticket.ticket_id

    def list_tickets(self, **wanted: str) -> dict[str, Any]:
        """The main fields of the tickets that match all the given values, ignoring case."""
        return {
            "tickets": [
                {
                    "ticket_id": ticket.ticket_id,
                    **{name: ticket.fields.get(name) for name in _LISTED},
                }
                for ticket in self._tickets
                if all(_same(ticket.fields.get(name), value) for name, value in wanted.items())
            ]
        }

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        """All fields of a ticket and its changes."""
        ticket = self._numbered(ticket_id)
        return {**ticket.shown(), "history": ticket.history}

    def create_ticket(self, **fields: str) -> dict[str, Any]:
        """Make a ticket with a new title."""
        if known := self._titled(fields["title"]):
            raise ToolError(
                f"ticket {known.ticket_id} already has this title; "
                "change it with update_ticket or choose another title"
            )
        ticket = self._add()
        ticket.change({**fields, "status": "todo"}, self.now)
        return ticket.shown()

    def update_ticket(self, ticket_id: str, **fields: str) -> dict[str, Any]:
        """Change some fields of a ticket."""
        ticket = self._numbered(ticket_id)
        if not fields:
            raise ToolError("give at least one of description, status and priority")
        ticket.change(fields, self.now)
        return ticket.shown()

    def assign_ticket(self, ticket_id: str, lead: str) -> dict[str, Any]:
        """Change the lead of a ticket."""
        ticket = self._numbered(ticket_id)
        ticket.change({"lead": lead}, self.now)
        return ticket.shown()

    def _add(self) -> _Ticket:
        ticket = _Ticket(f"T-{len(self._tickets) + 1}")
        self._tickets.append(ticket)
        return ticket

    def _titled(self, title: str) -> _Ticket | None:
        return next((one for one in self._tickets if one.fields["title"] == title), None)

    def _numbered(self, ticket_id: str) -> _Ticket:
        for ticket in self._tickets:
            if ticket.ticket_id == ticket_id:
                return ticket
        raise ToolError(f"there is no ticket {ticket_id!r}; list_tickets shows those there are")


def _same(value: Any, wanted: str) -> bool:
    return isinstance(value, str) and value.casefold() == wanted.casefold()

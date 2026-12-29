"""The run metadata: models, endpoints without keys, settings, times, hashes, memory sections."""

from __future__ import annotations

from urllib.parse import urlsplit

from markupsafe import Markup

from memh.config import RunConfig, arm_name
from memh.report.context import NO_DATA, ReportContext, render_template
from memh.store import ResultStore

# A commit or a hash is shown by its start.
_SHORT = 12

_ANSWERING = "SELECT sum(wall_ms) AS ms FROM attempts"
_INTERNALIZING = "SELECT sum(wall_ms + quiesce_ms) AS ms FROM internalizations"
_ESTIMATED = "SELECT count(*) AS n FROM model_calls WHERE usage_estimated AND phase <> 'judge'"
_SECTIONS = "SELECT sha256, text FROM memory_sections WHERE arm = ? ORDER BY rowid"


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render the facts of the run, how long its jobs took and the memory sections of its arms."""
    return render_template(
        "metadata.html.j2",
        trim=ctx.config.trim,
        shortened=_shortened(ctx.config),
        facts=_facts(ctx),
        durations={
            "Time answering": _duration(store.query(_ANSWERING)[0]["ms"]),
            "Time internalizing": _duration(store.query(_INTERNALIZING)[0]["ms"]),
        },
        hashes={name: digest[:_SHORT] for name, digest in sorted(ctx.dataset_hashes.items())},
        estimated=store.query(_ESTIMATED)[0]["n"],
        notes={name: ctx.notes[name] for name in ctx.config.benchmarks if name in ctx.notes},
        memory_sections=[
            (name, row["sha256"][:_SHORT], row["text"])
            for name in map(arm_name, ctx.config.arms)
            for row in store.query(_SECTIONS, [name])
        ],
    )


def _shortened(config: RunConfig) -> list[str]:
    """Return the benchmarks whose size keeps only a part of the sources of an instance."""
    cuts = {name: config.cut(name) for name in config.benchmarks}
    return [name for name, cut in cuts.items() if cut is not None and cut.sources is not None]


def _facts(ctx: ReportContext) -> dict[str, object]:
    config = ctx.config
    facts: dict[str, object] = {
        "Created": f"{ctx.created_at:%Y-%m-%d %H:%M:%S} UTC",
        "Harness version": ctx.harness_version,
        "Git commit": (ctx.git_commit or NO_DATA)[:_SHORT],
    }
    models = {
        "Agent": config.models.agent,
        "Judge": config.models.judge,
        "Generator": config.models.gen,
    }
    for role, endpoint in models.items():
        if endpoint is not None:
            facts[f"{role} model"] = endpoint.model
            facts[f"{role} endpoint"] = public_url(endpoint.base_url)
    return facts | {
        "Arms": ", ".join(map(arm_name, config.arms)),
        "Seed": config.seed,
        "Repeats": config.repeats,
        "Concurrency": config.concurrency,
        "Context reset": config.context_reset,
    }


def public_url(url: str) -> str:
    """Scheme, host, port and path of a URL: the other parts can hold a key.

    A URL that cannot be split into these is not shown at all, since a key could be anywhere in it.
    Nor is one with an "@" after the host: a "/", "?" or "#" in a password ends the host early, so
    that the user name and the password pass for the host, the port and the path.
    """
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:  # its message can quote the password
        return NO_DATA
    if not parts.scheme or not host:
        return NO_DATA
    if any("@" in part for part in (parts.path, parts.query, parts.fragment)):
        return NO_DATA
    if ":" in host:
        host = f"[{host}]"
    if port is not None:
        host = f"{host}:{port}"
    return f"{parts.scheme}://{host}{parts.path}"


def _duration(ms: float | None) -> str:
    """Show milliseconds as H:MM:SS, and None as an en dash."""
    if ms is None:
        return NO_DATA
    minutes, seconds = divmod(round(ms / 1000), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}"

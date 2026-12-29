# Contributing

Bug reports, fixes, new benchmarks and reports about other platforms are welcome. For anything larger than a fix, open an issue first,
so that we can agree on it before you write code.

## Set up

You need [uv](https://docs.astral.sh/uv/) and [ripgrep](https://github.com/BurntSushi/ripgrep).

```sh
uv sync
uv run pytest -n auto
```

The tests need no network, no model and no downloaded data.

## Before you open a pull request

Work on a branch. All of these must pass:

```sh
uv run pytest -n auto
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

- **Tests:** a fix or feature comes with a test that fails without it.
- **Scope:** one change per pull request, without unrelated clean-ups.
- **Dependencies:** ask before you add one, and name its licence.
- **Data:** never commit benchmark data, and nothing from a dataset that states no licence or forbids commercial use. If you copy text or
  code from elsewhere, add it to [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Principles to keep

1. **The harness knows nothing about the memory it evaluates.** Runner, agent loop, judge and scoring never ask which arm they
   are working on.
2. **Record first, score later.** Raw answers are stored, so labels and metrics can be computed again without the agent.
3. **Fail loudly.** A technical error is recorded as an error, never as a wrong answer.
4. **Published prompts stay letter for letter.** Changing one makes native scores incomparable.

## Where things are

| Task | Start here |
|---|---|
| Add a benchmark | `src/memh/benchmarks/base.py`, then a small adapter such as `hipporag.py`. Dataset IDs and labels must never reach the text the agent sees |
| Connect a memory system | [docs/memory-integration.md](docs/memory-integration.md); no change to the harness is needed |
| Change the report | `src/memh/report/panels/` and `src/memh/report/templates/` |
| Change the interface | `src/memh/ui/`. Colours, sizes and fonts are in `static/tokens.css`, the names of the metrics in `static/metrics.js`. Look at the result with `uv run memh ui --demo` |

Before you write an adapter, check the data at its source and record what you found in [docs/verify-log.md](docs/verify-log.md): version,
checksum, licence, format and surprises.

## How this repository was built

Most of the code was written by AI agents under a test-first process: one agent writes the tests, another the code, a third reviews.
The tools of that process are not part of this repository, and you do not need them.

## Licence of contributions

Contributions are accepted under the [Apache License 2.0](LICENSE), as its section 5 says.

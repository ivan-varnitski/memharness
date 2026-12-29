# Connecting a memory system

You have built a memory system for agents and want to know whether it beats a plain folder of files. This guide shows how to connect
it to `memh`. In the examples it is called `my-memory`.

You do not change the harness. You give your system two small interfaces:

| Interface | Who uses it | What for |
|---|---|---|
| **Tools**, over [MCP](https://modelcontextprotocol.io) | The agent | Saving and searching |
| **Control API**, over HTTP | The harness | Starting a new memory, saving a copy of it, going back to that copy |

```mermaid
flowchart LR
    A[Agent] -- "tools (MCP)" --> M[Your memory system]
    H[Harness] -- "control API (HTTP)" --> M
```

The steps:

1. [Understand sessions](#1-sessions).
2. [Offer the tools](#2-the-tools).
3. [Build the control API](#3-the-control-api).
4. [Add your system to a configuration](#4-the-configuration).
5. [Test it](#5-test-it).

There is a small working example in [src/memh/memory/stub/](../src/memh/memory/stub/). `server.py` is its control API and `mcp.py`
serves its tools.

Your system must run on the same computer as the harness, because the two exchange folder paths. Start it yourself before a run.

## 1. Sessions

A **session** is one separate, empty memory. The harness opens many of them: one for each history that the agent reads, for example.

- The harness asks for a session with `POST /open`. You create an empty memory and return an ID for it.
- **Keep sessions apart.** What is saved in one must never show up in another.
- **Expect several at once.** The setting `concurrency` says how many jobs run at the same time. Some tests open one more.

Every tool call must reach the right session. How you learn the session ID depends on how you serve your tools:

| Your tools use | Where you find the session ID |
|---|---|
| HTTP (MCP's "streamable HTTP") | In the header `X-Memh-Session` of every request |
| stdio | In the environment variable `MEMH_SESSION_ID`. The harness starts one process of your server for each session |

With stdio, your process gets only `MEMH_SESSION_ID` and basic variables such as `PATH` and `HOME`. Pass any other setting on the
command line.

### What the harness does with a session

Most benchmarks ask questions about a long history. There, a session goes like this:

1. **Open.** The harness opens a session and lists your tools.
2. **Read.** The agent gets the history piece by piece, each piece in a new conversation. It decides what to save and calls your
   tools. The harness itself never writes into your memory.
3. **Wait.** The harness waits until your system has finished its background work.
4. **Copy.** You save a copy of the whole memory, called a **snapshot**.
5. **Answer.** Before each answer, the harness tells you to go back to the snapshot. Then the agent answers in a new conversation, using
   your tools. This way every question finds the same memory.
6. **Close.** The harness closes the session.

Some histories have questions in the middle. They get several snapshots.

MEMTRACK and PM-Bench work differently. There the agent works through one long task, and the memory is never set back. The harness waits
for your background work each time the agent's conversation is cleared, and at the end.

## 2. The tools

You decide which tools the agent gets. Most systems need at least one to save and one to search.

**Names**

- Use only letters, digits, `_` and `-`, and at most 64 characters. Each name must be unique.
- Choose names that nobody else will use, such as `my_memory_search`. MEMTRACK and PM-Bench add their own tools.
- `submit_answer` is taken by the harness.

**Descriptions:** every tool needs a description and an input schema of type `object`.

**Time limit:** a call may take 60 seconds.

**Changes:** the tools are listed once, when the session opens. Do not add or remove any later.

### Errors

| What went wrong | What to return |
|---|---|
| The agent made a mistake, such as a wrong argument | A normal result with `isError: true` and a text that says how to do it right. The agent can try again |
| Your system is broken | Any other MCP error. The harness then records a technical error for this answer or for the whole job |

### Source IDs

Every piece of the history has an ID, such as `src-0147`. The agent sees it together with the text, and must name the IDs
that support its answer.

So your system should:

1. let the agent save the ID with the text,
2. show the ID in the text of a search result, because the agent sees only the text,
3. list the IDs again in `structuredContent`, for the harness.

```json
{
  "content": [{"type": "text", "text": "Ana moved to Lisbon (src-0147)"}],
  "structuredContent": {"source_ids": ["src-0147"]}
}
```

The third step is optional. Without it, the report cannot say how good your search is. The answers are scored all the same.

## 3. The control API

Eight calls. Requests and answers are JSON, and `GET` calls have the `session_id` in the address.

| Call | The harness sends | You answer | Time limit |
|---|---|---|---|
| [`POST /open`](#open) | `run_id`, `arm`, `instance_id`, `scope` | `session_id`, `version`, `prompt_section` | 60 s |
| [`POST /quiesce`](#quiesce-wait-for-background-work) | `session_id`, `timeout_s` | `done`, `pending`, `waited_s` | `timeout_s` + 60 s |
| [`GET /pending`](#quiesce-wait-for-background-work) | `session_id` | `pending` | 60 s |
| [`POST /snapshot`](#snapshot) | `session_id`, `path` | `{}` | 600 s |
| [`POST /restore`](#restore) | `session_id`, `path`, `pause_background` | `{}` | 600 s |
| [`POST /context_injection`](#context_injection-optional) | `session_id`, `step` | `messages` | 60 s |
| [`GET /usage`](#usage) | `session_id` | `records` | 60 s |
| `POST /close` | `session_id` | `{}` | 60 s |

- **Success:** status 200 and exactly the fields in the table. A missing or an extra field is an error.
- **Failure:** any other status and `{"error": "what went wrong"}`. The harness shows your text.
- The harness never repeats a call.

### `open`

Create a new, empty session.

```json
{"run_id": "my-run-20270115", "arm": "my-memory", "instance_id": "q-7", "scope": null}
```

```json
{"session_id": "s-1", "version": "1.4.0", "prompt_section": "Save facts with my_memory_save. Search with my_memory_search before you answer."}
```

- `version` is the version of your system. It is stored with the results.
- `prompt_section` tells the agent how to use your tools. It becomes part of the agent's instructions. **It may have at most 1,200
  characters**; if it is longer, the job fails.
- `scope` is either `null` or `{"audience": "..."}`, which says who the task is for. If your system limits who may see what, apply it here.
- `run_id`, `arm` and `instance_id` say what the session is for. You can use them in your logs.

### `quiesce`: wait for background work

Many systems keep working after a save has returned, for example to build an index. This call asks you to wait until that work is done.

Answer as soon as nothing is left to do, or when `timeout_s` seconds have passed. With `timeout_s: 0`, answer at once.

```json
{"done": true, "pending": 0, "waited_s": 2.4}
```

- `pending` is the number of items not yet processed.
- `done` is `true` if `pending` is 0, and otherwise `false`.
- `waited_s` is how long you waited, in seconds.

`GET /pending` returns the same number without waiting: `{"pending": 0}`. A system without background work always answers 0.

### `snapshot`

Save a copy of the session in the new folder `path`. Copy **everything**: the saved texts, indexes, learned weights, the numbers for `usage`,
and the list of background work not yet done.

Background work may still be waiting when this call comes. Do not wait for it and do not disturb it. Just save it as it is.

### `restore`

Make the session exactly what it was in the snapshot at `path`. Drop everything that was saved later.

- The snapshot may come from a different session.
- The same snapshot is used many times. **Never change its files.**
- With `pause_background: true`, do not process the waiting background work. The harness wants to see the memory as it was at that moment.

### `context_injection` (optional)

With this call you can give the agent memories without being asked. The harness calls it before every request to the agent's model.

If you do not need it, always answer `{"messages": []}`.

Otherwise answer with the messages to add:

```json
{"messages": [{"role": "system", "content": "Recalled: Ana moved to Lisbon (src-0147)"}]}
```

- `step.messages` holds the conversation so far, `step.step` the number of the step, and `step.phase` what the agent is doing, such as
  `internalize` (reading) or `answer`.
- Your messages stay in the conversation, so do not send the same ones at every step.
- Their tokens count as tokens that your memory used.

### `usage`

Report the model calls that **your system** made in this session, for example to embed or summarize texts. Leave out the agent's
calls.

If your system uses no models, always answer `{"records": []}`.

Otherwise send one record for each model:

```json
{"records": [{"model": "my-embedder", "tokens_in": 5120, "tokens_out": 0, "calls": 12, "wall_s": 1.8, "gpu_s": null}]}
```

- The numbers are **totals since the session was opened**, not since the last call.
- `wall_s` is the time the calls took, in seconds. `gpu_s` is the time on the graphics card, or `null` if you do not know it.
- A total must never go down, and a model must not disappear from the list. The only exception is `restore`, which brings back the totals of
  the snapshot.

## 4. The configuration

Add your system as an arm, next to the two folder baselines:

```yaml
arms:
  - { type: folder, variant: raw }
  - { type: folder, variant: curated }
  - { type: external, name: my-memory, mcp: "http://127.0.0.1:7802/mcp", control: "http://127.0.0.1:7801" }
```

| Key | Value |
|---|---|
| `name` | Any name made of letters, digits, `.`, `_` and `-`. The report uses it |
| `mcp` | Where your tools are: a URL, or `stdio:` and a command line, such as `"stdio:my-memory serve"` |
| `control` | The URL of your control API |

The [user guide](user-guide.md#4-configure-a-real-run) explains the rest of the file.

## 5. Test it

### First, the contract tests

They check the rules above, such as whether sessions are kept apart and whether `restore` really goes back. They need no agent and no model.

Tell the tests how to reach your system and how to use its tools. Add this class to
[tests/contract/conftest.py](../tests/contract/conftest.py), above `SYSTEMS`:

```python
class MyMemory(System):
    """My memory system, already running on this computer."""

    def create(self) -> MemorySystem:
        from memh.memory.external import ExternalMemory

        return ExternalMemory(
            "my-memory", "http://127.0.0.1:7802/mcp", "http://127.0.0.1:7801", work_dir=self.work_dir
        )

    def save(self, memory: MemorySystem, text: str) -> None:
        result = memory.call("my_memory_save", {"text": text})
        assert not result.is_error, result.content

    def find(self, memory: MemorySystem, word: str) -> list[str]:
        """The saved texts that contain the word, sorted, and nothing else."""
        result = memory.call("my_memory_search", {"query": word})
        assert not result.is_error, result.content
        return sorted(line for line in result.content.splitlines() if word in line)
```

Change the names of the tools and their arguments to yours. `find` must return the saved texts exactly as they were saved, so change it if your tool
prints more than one text per line.

Then add a line to `SYSTEMS`, start your system and run the tests:

```python
    "my-memory": MyMemory,
```

```sh
uv run pytest tests/contract -k my-memory
```

**If your system works in the background,** also write the methods `hold` (stop that work) and `release` (continue it). The tests use them to
check snapshots while work is waiting. Without them those tests pass too easily.

Keep this change on a branch of your own. The tests on `main` must not need a running service.

### Then, a small real run

Use the arms from step 4 and these settings:

```yaml
benchmarks:
  longmemeval: { setting: S, n_per_type: 1 }
repeats: 1
concurrency: 1
trim: { instances: 1, probes: 2, sources: 5 }
```

`trim` cuts the run down to a few pieces and questions, so its scores mean nothing. Remove it when you want real results.

## 6. How your system is scored

- **Trust comes first.** What counts is whether answers are right, whether they state something false, and whether they point out
  contradictions. An old value presented as current does more harm than finding nothing.
- **Tokens and turns while answering come second.** Everything your tools return and everything you inject counts. Return little, but the
  right things.
- **The cost of saving** is shown in the report, together with your `usage`. It is not part of the verdict.
- **How soon new information can be used** is an extra test, switched on with `tta`. It asks 0, 10, 60 and 600 seconds after a piece has arrived,
  without waiting for your background work. If something is still being processed, say so in the search result. An answer such as
  "not known yet" counts as no answer, but an old value counts as a false statement.

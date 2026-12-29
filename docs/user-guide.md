# User guide

`memh` answers one question: does a memory system beat a plain folder of files? It gives the same agent the same material and
questions, once with each memory, and compares the answers. This guide takes you from a fresh clone to a report. To connect your
own memory system, read [memory-integration.md](memory-integration.md) as well.

## 1. Install

You need:

- [uv](https://docs.astral.sh/uv/), which also installs Python 3.12
- [ripgrep](https://github.com/BurntSushi/ripgrep) (`rg`), used by the folder memory
- two models behind an OpenAI-compatible endpoint, such as Ollama, LiteLLM or a cloud provider

The agent model must support native tool calling. The judge must be a different model from the agent, best from another vendor, so that
the two are less likely to make the same mistakes.

```sh
git clone https://github.com/ivan-varnitski/memharness.git
cd memharness
uv sync
uv run memh --help
```

Run all commands from the root of the repository.

**On Windows** install the tools with `winget install astral-sh.uv BurntSushi.ripgrep.MSVC` and open a
new terminal. In a `stdio:` command, a backslash separates folders; put a path with spaces in quotes. Tests that create links are skipped
unless the Developer Mode of Windows is on.

**With Ollama**, set the context length yourself. On a card with less than 24 GB, Ollama
[uses only 4k tokens](https://docs.ollama.com/context-length), and what does not fit is cut off. 16k is ample for a judge; an agent needs
64k or more. Set the environment variable `OLLAMA_CONTEXT_LENGTH=16384` and restart Ollama. `ollama ps` shows the
length in use, and whether the model fits on the card.

## 2. Get the data

```sh
uv run memh fetch-data --benchmark longmemeval --benchmark locomo   # only these
uv run memh fetch-data                                              # everything, with default options
```

Files go to `data/` and are checked against known checksums. `data/manifest.json` lists their licences. LongMemEval is by far the
largest: it takes 5.5 GB on the disk, the others about 110 MB together.

Some options need other files, such as further BEAM tiers. `fetch-data --config run.yaml` fetches what a configuration needs,
including the embedding model if an arm uses semantic search.

## 3. Try everything: the smoke run

```sh
uv run memh smoke --model AGENT --judge-model JUDGE --gen-model JUDGE --base-url http://127.0.0.1:4000/v1
```

Replace `AGENT` and `JUDGE` with model names that your endpoint knows. Without `--base-url`, Ollama's address is used. For an
endpoint with a key, name the environment variable that holds it: `--api-key-env MY_KEY`.

The smoke run takes one tiny piece of every benchmark you have fetched, runs it on the two folder arms, judges the answers and
prints the path of the report. **Its numbers mean nothing.** It shows that the models, data and tools work together.
With a 30B agent and a 24B judge on a laptop, all nine downloadable benchmarks took 24 minutes. `judge_unvalidated` is normal here,
because the samples of TriggerBench and PM-Bench may hold no gold answer to test the judge with.

`--benchmark longmemeval` limits it to one benchmark. Without `--judge-model` nothing is graded.

**No model at hand?** `uv run memh ui --demo` shows the interface with invented runs, one of them in progress. It needs no model
and no data.

**Models on two servers:** `memh smoke` knows only one endpoint. Fill in [configs/two-servers.yaml](../configs/two-servers.yaml) instead, a
similar tiny run, and start it with `memh run`.

## 4. Configure a real run

Save this as `configs/my-run.yaml` and change the models:

```yaml
run_name: my-run
models:
  agent: { base_url: http://127.0.0.1:4000/v1, model: AGENT }
  judge: { base_url: http://127.0.0.1:4000/v1, model: JUDGE }
  gen:   { base_url: http://127.0.0.1:4000/v1, model: JUDGE }
arms:
  - { type: folder, variant: raw }
  - { type: folder, variant: curated }
benchmarks:
  locomo:   { size: small }
  hipporag: { size: small }
repeats: 1
concurrency: 1
seed: 1
judging: during
stream: true
```

These two benchmarks need little data: `uv run memh fetch-data --config configs/my-run.yaml` fetches exactly what the run needs.

An unknown key is an error that names its place. Keys are never written into the file: `api_key_env: OPENAI_API_KEY` names the
environment variable that holds one.

### Models

| Role | What it does |
|---|---|
| `agent` | Reads the material, uses the memory and answers. The same for every arm. |
| `judge` | Grades the answers. Must not be the agent model. |
| `gen` | Writes the answers that test the judge, and generates custom suites. Must not be the agent model. Without it the judge cannot be validated, and there is no verdict. |

### Arms

| Arm | Memory |
|---|---|
| `{ type: folder, variant: raw }` | The harness saves every source as a file. |
| `{ type: folder, variant: curated }` | The agent reads the sources and writes its own notes. |
| `{ type: folder, variant: curated+raw }` | Both. |
| `{ type: external, name: ..., mcp: ..., control: ... }` | Your memory system. |
| `{ type: none }` | No memory. |
| `{ type: todo-ledger }` | The todo list of the PM-Bench paper. |

Any arm can have `benchmarks: [memtrack, pmbench]` to run only on those. A folder arm can have `semantic_search: true`; that needs
`uv sync --extra semantic`.

A verdict needs an external arm and at least one of the folder arms `raw` and `curated`. Use both, because the baseline is the better of
the two for each metric.

### Sizes

Give a benchmark a size, and it takes a fixed sample. **Every size covers every question type.** A smaller one asks fewer questions of
each type and shortens the histories.

| Size | Time per benchmark | Good for |
|---|---|---|
| `small` | about half an hour | Seeing that everything works, and where a memory breaks |
| `medium` | about an hour | A first impression |
| `large` | about 3 hours | The first size at which a verdict is likely |
| `full` | 5 hours to 9 days | Comparing with published results. Shortened histories are easier, so no other size can be compared with them |

The times are **estimates** for the two folder arms, one answer per question and one request at a time.
`uv run memh sizes configs/my-run.yaml` prints them for your arms and repeats, for every benchmark and size. After your first run they use the times
measured with your model.

The sample depends only on the benchmark, the size and the seed. So two runs with the same size and seed can be compared question by question.

### Benchmarks and their options

Instead of a size you can choose the sample yourself. An option that chooses a sample, and `trim`, cannot be used beside a size.
`null` means no limit.

| Benchmark | Tests | Options with their defaults |
|---|---|---|
| `longmemeval` | Facts from long chats, updates, abstention | `setting: M` (`S`, `M` or `oracle`), `n_per_type: 20`, `also: []`, `protocols: [trust]` |
| `locomo` | Long conversations between two people | `protocols: [trust]`, `corrected_key: true` |
| `memconflict` | Contradictions | `personas: 10`, `n_per_type: 10` |
| `memtrack` | Work across Slack, Linear and Git | `n: null`, `context_reset: none`, `max_events: null` |
| `pmbench` | Remembering to do things later | `weeks` (the released one), `context_reset: day` |
| `triggerbench` | False alarms | `bins: [base]`, `n_per_dimension: 20` |
| `beam` | Very long histories | `tiers: [100k, 1m]` |
| `evermembench` | Who said what in groups | `topics: ["01", "02", "03", "04", "05"]`, `n: 200` |
| `hipporag` | Facts that must be combined | `datasets: [musique, 2wiki, hotpotqa]`, `n: 300` |
| `custom` | Provenance, commitments, abstention and updates | `suites` (required), `seed` (that of the run) |

`protocols: [native, trust]` also scores LongMemEval and LoCoMo by their published method. Native scores never enter the verdict.

### Other settings

| Key | Default | Meaning |
|---|---|---|
| `repeats` | 3 | How often each question is answered. |
| `concurrency` | 4 | Jobs at the same time. Use 1 if your server answers one request at a time. |
| `seed` | 0 | Chooses the sample. |
| `tta` | off | How soon after arrival a fact can be used: `tta: { n_per_benchmark: 50, offsets_s: [0, 10, 60, 600] }`. |
| `prices` | none | A price file, relative to this one; see below. |
| `limits` | | `max_steps_internalize: 8`, `max_steps_answer: 12`, `max_tokens_answer: null`, `max_tokens_reply: 4000`, `quiesce_timeout_s: 600` |
| | | `max_tokens_reply` cuts off a single reply, so that a model that does not stop costs little time. Raise it, or set `null`, for a model that thinks at length before it answers. |
| `context_reset` | `session` | When the agent starts a new conversation while material arrives: `session`, `none` or `n_sources:5`. |
| `judge_validation` | | `n: 200`, `max_false_accept: 0.10`, `max_false_reject: 0.05` |
| `judging` | `after` | `during` judges each answer soon after it is given, so you see the accuracy grow; agent and judge must then be reachable at the same time. `after` judges all of them at the end. |
| `stream` | `false` | Ask the agent's server for its reply piece by piece, so that you can watch the agent write. |
| `keep_snapshots` | `false` | Keep the memory snapshots after the run. |
| `trim` | off | Cut a trial run down: `trim: { instances: 1, probes: 2, sources: 5 }`. |
| `goalpost` | | The rules of the verdict. By default accuracy, false statements and contradictions decide, then tokens and turns, with `alpha: 0.05`; see [the report](#6-read-the-report). |

A price file gives USD per 1M tokens, or USD per GPU-second for a local model:

```yaml
models:
  my-cloud-model: { input: 2.0, output: 8.0 }
  my-local-model: { gpu_s: 0.0005 }
```

## 5. Run it

You can start a run in the browser or in the terminal. Both do the same and write the same files, so you can also start a run in the
terminal and watch it in the browser.

### In the browser

```sh
uv run memh ui configs/my-run.yaml
```

This opens <http://127.0.0.1:7700>. New runs take their models and memories from the configuration. The benchmarks you choose
on the page: at first, all of those whose data you have are chosen, at the size Small. Without a configuration you can still look at the
runs you have. The page can only be reached from your own computer, and it never shows a key.

| Screen | What you do there |
|---|---|
| **New run** | Choose benchmarks, sizes and memories, and see how long it will take. Missing data can be downloaded here. Then *Start run*. |
| **Live** | Follow the run: when it will end, the numbers so far, the last answers, and every step of the agent. *Stop run* ends it after the running job. |
| **Report** | Opens by itself when the run ends. Every number has an explanation. |
| **Runs** | All runs in `runs/`, also those from the terminal. *Resume* continues one that was stopped. |

Closing the page, or ending `memh ui` with Ctrl-C, does not stop a run. Only one run can be in progress at a time.

`--port 0` takes a free port, and `--no-open` does not open the browser.

### In the terminal

```sh
uv run memh run configs/my-run.yaml --dry-run      # the plan, and the tokens to expect
uv run memh validate-judge --config configs/my-run.yaml   # is the judge good enough? (optional)
uv run memh run configs/my-run.yaml --report       # answer, judge and build the report
uv run memh report RUN_ID                          # build the report again
```

In a terminal, `run` says which job it works on. At the end it prints the run ID. It validates the judge by itself, so `validate-judge` only tells you earlier whether the judge
passes.

- **Always look at the dry run first.** With the default sizes a run is large, and `folder-curated` and external arms cost the most,
  because the agent reads all the material.
- **Stop** with Ctrl-C. The running job is finished first, which can take minutes. What is finished is kept, and with `--report` there is a report of it.
- **Continue after a stop:** `uv run memh run configs/my-run.yaml --resume` continues the newest run of that name and does only what is
  missing. The configuration must be unchanged. A dry run also creates a run, so `--resume` after one fills that one in.
- **Run a part:** `--only longmemeval`, `--arm folder-raw`.
- **Skip grading:** `--no-judge`.

The exit code is 0 if everything worked, 1 if some answers, jobs or judgments failed, and 2 if the command could not start, with an
`error:` line that says why.

### Custom suites

The suites `provenance`, `commitments` and `augmentation` are generated once and then frozen in `data/custom/`:

```sh
uv run memh gen provenance --config configs/my-run.yaml --seed 1
uv run memh audit-sample --suite provenance --seed 1    # a CSV for a person to check
```

`gen` uses `models.gen`. `augmentation` also uses the judge as a checker, and needs the data of LongMemEval and LoCoMo. Then add `custom: { suites: [provenance] }` to the
benchmarks. The seed must be that of the run, or set `seed` in the options of `custom`.

## 6. Read the report

The report is in the browser under **Report**, and in `runs/RUN_ID/report.html`: one file that opens without a network, so you can send it to
somebody. Before you do: it names the folder of the run on your computer, and it holds text of the benchmarks, which keep their own licences.
Its tables are also in `runs/RUN_ID/exports/` as CSV.

| Tab | Shows |
|---|---|
| *Overview* | The verdict, all numbers, the benchmarks side by side |
| *Question types* | Where a memory is strong or weak |
| *Disagreements* | Questions that one memory got right and another wrong, with what each agent did |
| *Judge and run* | How well the judge did, and what the run was made of |
| *All tables* | Every table and chart |

**The verdict** has one card for each external arm:

| Outcome | Meaning |
|---|---|
| `WIN` | No trust metric is significantly worse, at least one is significantly better, and tokens or turns are significantly better. |
| `LOSS` | A trust metric is significantly worse. |
| `INCONCLUSIVE` | Anything else, often too little data. Look at the intervals on the card. |
| `WITHHELD` | The judge failed its validation or was not validated, so its labels cannot carry a verdict. |

**The trust metrics:**

- *Accuracy*: correct answers, and correct refusals to answer.
- *False-statement rate*: how many of the answers that claimed something were wrong. Lower is better.
- *Contradiction surfacing*: how often the agent reported a conflict in its material.

Repeats repeat the answering, not the reading. How much an agent's notes vary between readings is not measured.

**Compare two runs:** `uv run memh report RUN_A --compare RUN_B`.

**Check the judge yourself:**

```sh
uv run memh audit-sample RUN_ID --n 100             # writes runs/RUN_ID/audit.csv
uv run memh audit-import RUN_ID runs/RUN_ID/audit.csv    # after you filled in the labels
```

## 7. When something goes wrong

| What you see | What to do |
|---|---|
| `... is missing; run memh fetch-data` | Fetch that benchmark, with `--config` if you changed its options. |
| `skipped custom: no suite is frozen` | Normal in a smoke run. Generate a suite if you want it included. |
| `models.judge.model: must differ from models.agent.model` | Use a second model as the judge. |
| `judge_unvalidated` | Read the `judge ...` lines above it. `failed`: the judge was wrong too often, so use a stronger one. `not run` for PM-Bench is normal and does no harm, as no model judges it. `not run` elsewhere: the reason is given, such as a missing `gen` model. |
| Many abstentions flagged `budget_exhausted` | The agent ran out of steps, or never called `submit_answer`; `turns` in the results tells which. Raise `limits.max_steps_answer` for the first, and use a model that is better with tools for the second. |
| *Start run* is off | The line beside it gives the reason, such as missing data or a model that cannot be reached. |
| `error: port 7700 is taken` | Another `memh ui` is probably still open. Use that one, or start with `--port 0`. |
| Requests time out or are refused | Lower `concurrency`. Then continue with `--resume`. |
| A model runs out of context on MEMTRACK | By default its conversation is never cleared, as published. Use a model with a larger window, or set `context_reset: "n_steps:4"`, which departs from the published setup. |

Every model and tool call is in `runs/RUN_ID/traces/`, and all results are in `runs/RUN_ID/results.duckdb`.

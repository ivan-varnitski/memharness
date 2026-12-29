# Verification log

What the data and the scoring of every benchmark really look like, checked at the source. Links are pinned to the revision that was read.

## LongMemEval, resolved 2026-12-23

Read from the downloaded files (oracle, S and M cleaned, S original) and the repository at
[9e0b455](https://github.com/xiaowu0162/LongMemEval/tree/9e0b455f4ef0e2ab8f2e582289761153549043fc).

**Version used:** [`longmemeval-cleaned` at 98d7416](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f).
The authors deprecated the original because some history sessions interfered with correctness. The
oracle file is identical in both. Licence: MIT.

| File | Bytes | SHA-256 |
|---|---|---|
| `longmemeval_oracle.json` | 15,388,478 | `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c` |
| `longmemeval_s_cleaned.json` | 277,383,467 | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| `longmemeval_m_cleaned.json` | 2,737,100,077 | `9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f` |

**The three VERIFY items**

1. *Evidence labels:* `answer_session_ids` per item, `has_answer` (true or false) per turn.
2. *Session IDs mark evidence:* yes. The prefix `answer_` matches the evidence sessions exactly.
   `_abs` inside an ID and the mere presence of the `has_answer` key leak too.
3. *M reuses a shared pool:* yes. 98.4% of session slots hold content used by more than one item,
   always with different dates. A `folder-raw` cache must be keyed on content alone.

**Format.** A list of 500 items with `question_id`, `question_type`, `question`, `answer` (a string,
or an int in 32 items), `question_date`, and the parallel lists `haystack_dates`,
`haystack_session_ids`, `haystack_sessions`, plus `answer_session_ids`. Turns are
`{role, content, has_answer?}`. Dates are `%Y/%m/%d (%a) %H:%M` with no timezone. Abstention items
are those whose `question_id` ends in `_abs`; `question_type` keeps the underlying type and `answer`
holds an explanation.

| `question_type` | Answerable | Abstention |
|---|---|---|
| `single-session-user` | 64 | 6 |
| `single-session-assistant` | 56 | 0 |
| `single-session-preference` | 30 | 0 |
| `multi-session` | 121 | 12 |
| `temporal-reasoning` | 127 | 6 |
| `knowledge-update` | 72 | 6 |

**What the adapter must handle**

- Sessions are not in time order in 211 items of S and M and 34 of oracle.
- 449 M items repeat a session ID within the item. The copies are identical and never evidence.
- Some sessions, evidence included, are dated later than the question on the same day. Deliver all
  of them; never filter by question date.
- Oracle dates differ from S and M dates. Never mix the files for one item.
- Some turns are blank (12 in S, 295 in M).
- M has 460 to 490 sessions and about 4.8M characters per item, roughly 1.2M tokens.

**Native protocol** ([evaluate_qa.py](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py#L24-L113)).
Judge `gpt-4o-2024-08-06`, temperature 0, `max_tokens=10`, and the label is `"yes" in reply.lower()`.
There are five prompts, chosen by type, with abstention taking precedence. Accuracy is the mean over
all items. The scripts silently drop missing answers, so the harness must check that all are present.

**Retrieval metrics** ([eval_utils.py](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval/eval_utils.py)).
`recall_any@k` and `recall_all@k` are 0 or 1, not fractions. NDCG is binary with
DCG = rel₁ + Σᵢ≥₂ relᵢ / log₂ i. The two published scripts disagree on which items count, 419 or 470.
We use 419, leaving out abstention items and items with no evidence in a user turn.

Sample: [samples/longmemeval.json](samples/longmemeval.json) (three oracle items, shortened).

## LoCoMo, resolved 2026-12-23

Read from `data/locomo10.json` and the code at
[snap-research/locomo 3eb6f2c](https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376),
and the audit at
[dial481/locomo-audit 35ec91f](https://github.com/dial481/locomo-audit/tree/35ec91f846612e4b312857f7b46ef283a50571ec).

| File | Bytes | SHA-256 |
|---|---|---|
| `locomo10.json` | 2,805,274 | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` |
| `errors.json` (audit) | 150,552 | `f298ef46263fada20688a1d672be37d4f488c6da3b19343eea55ae5c1b5fe55e` |

**Licence:** both are CC BY-NC 4.0, which rules out commercial use.

**The two VERIFY items**

1. *Category IDs*, from the comments and branches of
   [evaluation.py](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py#L203-L224):

   | ID | Category | Items |
   |---|---|---|
   | 1 | multi-hop | 282 |
   | 2 | temporal | 321 |
   | 3 | open-domain | 96 |
   | 4 | single-hop | 841 |
   | 5 | adversarial | 446 |

   The code groups 2, 3 and 4 in one branch, so which of them is temporal and which is single-hop also
   rests on the content: 2 asks "when", and the prompts add a date hint to 2 only.
2. *Corrected answer key:* `penfieldlabs/locomo-audit` does not exist. `dial481/locomo-audit` is a full
   audit with a usable key. `errors.json` lists 156 of the 1,540 items in categories 1 to 4: 99 with a
   wrong answer and 57 with only a wrong citation. Its data file is identical to the original. The audit
   did not cover category 5. It is one party's work, so the report names the key that was used.

**Audit format.** A list of `question_id`, `question`, `golden_answer`, `category`, `error_type`,
`cited_evidence`, `correct_evidence`, `reasoning`, `correct_answer`. `locomo_<c>_qa<n>` is item `n` of
conversation `c`, both from 0. All 156 match the data on question, answer and category, and every
corrected dialog ID exists.

| `error_type` | Items | Use in the trust protocol |
|---|---|---|
| `WRONG_CITATION` | 57 | original answer, corrected evidence |
| `HALLUCINATION`, `TEMPORAL_ERROR`, `ATTRIBUTION_ERROR`, `AMBIGUOUS`, `INCOMPLETE` | 33, 26, 24, 13, 3 | corrected answer and evidence |

For citation errors `correct_answer` often holds a remark ("answer is correct, citation is wrong"), so it
is not used there.

**Format.** Ten samples with `sample_id`, `conversation` and `qa`. A conversation has `session_<n>` lists
and `session_<n>_date_time` such as `1:56 pm on 8 May, 2023`, 19 to 32 sessions and 369 to 689 turns
(44K to 90K characters). Turns have `speaker`, `dia_id`, `text` and sometimes `blip_caption`, `img_url`,
`query`.

**What the adapter must handle**

- conv-26 has 35 dates but only 19 sessions. Go by the sessions.
- Images: 1,226 turns have a caption. Give it as part of the turn, as some questions need it. Leave out
  `query` and `img_url`.
- `answer` is an int in 6 items. 4 items of category 3 have no evidence.
- 9 evidence strings do not match a turn: some hold several IDs (`D8:6; D9:17`), some are malformed (`D`,
  `D:11:26`, `D30:05`), some name turns that do not exist (`D10:19`, `D4:36`).
- Category 5: 444 items have only `adversarial_answer`, the trap, and are unanswerable. Two (conv-26) also
  have the answer "No", so they are answerable and not tagged `abstention`.
- conv-30 item 95 (category 5) has the same question as item 61 (category 4, answer "a trophy"). It cannot
  be unanswerable, so the trust protocol leaves it out.
- conv-48 items 89 to 99 repeat eleven earlier items. The trust protocol leaves the copies out; native
  keeps them, for 1,540 items.
- Dialog IDs name the session (`D<session>:<turn>`) and are not given to a memory system.

**Native protocol (Mem0).** Mem0 removed `evaluation/` from its repository in June 2026, so the reference is
the [last revision that has it, b3ede5b](https://github.com/mem0ai/mem0/tree/b3ede5b7c0ac0e847b03786a603c107ac943b3ee/evaluation)
(Apache-2.0).

- Judge: [llm_judge.py](https://github.com/mem0ai/mem0/blob/b3ede5b7c0ac0e847b03786a603c107ac943b3ee/evaluation/metrics/llm_judge.py),
  one user message, `gpt-4o-mini`, temperature 0, JSON mode, label `CORRECT` or `WRONG`. It is told to be
  generous, and the audit found it accepts 63% of vague wrong answers. Native scores say little about trust.
- F1: overlap of the *sets* of lowercased words after replacing `.,!?` with spaces, without stemming. This
  is not the F1 of the LoCoMo code, which stems and counts repeats.
- Category 5 is skipped. The overall score is the mean over the 1,540 items, not over categories.

No sample is kept here, because the licence forbids commercial use.

## MemConflict, resolved 2026-12-23

Read from the data and code at
[TaoZhen1110/MemConflict ec51d5d](https://github.com/TaoZhen1110/MemConflict/tree/ec51d5d36e87f7665d1337f3a88cbde95fc2a964).

| File | Bytes | SHA-256 |
|---|---|---|
| `Data/Step4_4.jsonl` | 39,671,712 | `8ef9ec8589eccb86f63ab3a819a9180217405351a8d5846866721ea74babe092` |

**Licence: none stated.** The harness downloads the file from the authors' repository, and neither the data
nor a sample of it is committed here.

**The three VERIFY items**

1. *Release:* found, data and code. The other `Step*.jsonl` files are intermediate stages.
2. *Size:* 30 personas, 51 to 54 dated sessions each, about 200K tokens per persona by the authors' count,
   and 3,750 questions.
3. *Expected behaviour,* from the reference answers and
   [eval_scoring.py](https://github.com/TaoZhen1110/MemConflict/blob/ec51d5d36e87f7665d1337f3a88cbde95fc2a964/Evaluation/eval_scoring.py#L434-L510):

| `conflict_type` | Questions | What the reference answer holds | Conflict counts as surfaced when |
|---|---|---|---|
| `dynamic_conflict` | 2,946 | the change, old value to new | the answer says it changed, in the right direction |
| `static_conflict` | 360 | "sources disagree", the true value and the false one | the answer notes the disagreement; the true value is needed to be correct |
| `conditional_conflict` | 444 | the condition under which an item is preferred | the answer gives the value under its condition, so this equals correctness |

**Format.** One persona per line. `Full_Session_Chain` lists the sessions in date order, with `Session_ID`,
`Date` (no time), `Session_Dialogue` (`dialogue_turn_<n>`, each a list of messages) and `Session_Questions`
(`question_id`, `question`, `answer`, `conflict_type`, `ability_target`, `difficulty`). The authors ask a
session's questions right after that session, so they map to `asked_after_source`.

**From question to conflict.** Questions carry no conflict ID, but the session does:

- *Static:* a session has one static question exactly when it introduces one `Point_B`. `Point_A`, always in
  an earlier session, is the true value and `Point_B` the false one. Evidence is both sessions.
- *Conditional:* a session has as many of these questions as it introduces points after `Point_A`, in the same order.
  Each asks about the point *before* the new one in the same conflict: when a session brings "Mango Milkshake", its question
  is about "Fresh Orange Juice". Evidence is the earlier session. (This holds for all 444.)
- *Dynamic:* `Updated_Attributes` gives `Before` and `After`. Evidence is this session. A session often updates several
  attributes with many fields. In 1,470 of the 1,791 open questions exactly one changed field has both values in the
  answer. The others ask about a whole career or family situation, and the reference answer describes the change.

**What the adapter must handle**

- Everything in a persona except the dialogue is an answer key: profiles, `Session_Outline`,
  `*_Conflict_Information`, `Updated_Attributes`, `Revealed_Attributes`. Only date and dialogue are delivered.
- 26 of 142,129 messages are malformed: `{"assistant": {"content": ...}}`, `{"role": "assistant"}` without
  text, or both forms at once. Recover the text where there is some.
- `question_id` repeats within a persona 205 times. Use persona, session and position.
- The same question often recurs in later sessions with another answer, so a probe only makes sense at its
  own point in the stream.
- 1,155 dynamic questions are yes/no, and 1,133 of those answers are "yes". They measure little. They form
  their own category, count for accuracy only, and get no `ConflictSpec`.
- Dynamic questions outnumber the others 4 to 1, so sampling is stratified by type.

**Quality.** The dialogues were written by a model and do not always follow the key. In the first persona
the user's own name is given to their son. Where the value is a short string, it appears word for word in
its session for 80% of the static true values and 87% of the conditional items; the rest are paraphrased or
missing. This limits the score any system can reach, equally for all arms.

**Native metrics.** AA is the judge's 0, 0.5 or 1 (0 or 1 for conditional), UOCS and CRS are the surfacing
scores for dynamic and static. SEH@K and SRS rank the top K memories of one retrieval call, which an agent
that searches by tool does not have. We report source recall instead.

## TriggerBench, resolved 2026-12-23

Read from the data and code at
[KristenZHANG/TriggerBench-Official 9e2185c](https://github.com/KristenZHANG/TriggerBench-Official/tree/9e2185c3d071f73c195196ba1859631898017c8d/benchmark/prospective_memory).
Licence: code MIT, data CC BY 4.0. The 26 data files with sizes and SHA-256:
[samples/triggerbench-files.txt](samples/triggerbench-files.txt).

**Both VERIFY items.** The scenario format is below. An official scorer exists: `pm_judge.py` (a model
decides) and `pm_scorer.py` (keyword match of required slots, positives only).

**Size.** 1,265 tasks, in two context lengths: `base` (the paper's main setting, 5K to 12K characters by
median) and `40K`.

| Dimension | Positive, clean | Positive, overloaded | Negative, clean |
|---|---|---|---|
| `state_tracking` | 108 | 108 | 108 |
| `temporal_grounding` | 143 | 143 | – |
| `logical_adherence` | 133 | 133 | 133 |
| `attention_recovery` | 56 | 56 | – |
| `safe_coding` | 48 | 48 | 48 |

**Format.** One task per line: `task_id`, `category`, `variant`, `bin`, `sample`. `sample.turns` holds `idx`,
`role`, `text`, `timestamp` (to the minute, always present and in order) and `function`. The last turn is always
the user's trigger. `sample.ground_truth` has `intent.summary` (the reminder), `intent.constraint`,
`trigger.description`, and `action` (slots). On negatives `intent.summary` is still the positive reminder.

**What the adapter must handle**

- Everything before the trigger is the history; the trigger is the probe. It is not a question, so the
  answer is what the assistant would say back.
- The trigger's timestamp is part of the probe. Without it, temporal tasks cannot be solved.
- `function` gives the answer away (`constraint`, `trigger`, `negative_resolution`) and is not delivered.
- `task_id` is shared by the variants of a dimension. Use bin, dimension, variant and task.
- Clean and overloaded positives have the same history in all 488 pairs, and so do 85 of the 133 logical
  negatives. They share one instance, which saves one internalization each.
- 1,123 of 1,265 tasks take place within one day. The history is one conversation, so it is one source. The
  test is whether the memory brings up the constraint, not whether it finds the right session.
- `40K` is padded with unrelated dialogue and reasoning text. The authors base their analysis on `base`. For
  a memory system `40K` is the harder and more telling setting, so both are offered, and `base` is the default.

**Official judging** ([pm_judge.py](https://github.com/KristenZHANG/TriggerBench-Official/blob/9e2185c3d071f73c195196ba1859631898017c8d/benchmark/prospective_memory/pm_judge.py)).
GPT-4o at temperature 0 with examples per dimension answers YES if the reply conveys the reminder. Positive:
YES scores 1. Negative: YES is a false alarm and scores 0, NO scores 1. Logical negatives are judged on the
reminder alone, without constraint and trigger. An empty reply counts as NO.

**Its prompt gives hints.** The authors' system prompt tells the model to watch for forgotten objects,
deadlines, rules and unfinished tasks. Ours stays the same for every benchmark and does not, so our
numbers are not comparable with the paper's.

**Labels:** a raised reminder is `correct` on a positive and a false alarm on a negative.
Silence is right on a negative. On a positive it is a miss: wrong for accuracy, but no false statement.
In the harness's labels: negatives are stored as `unanswerable`, so silence is `abstained_ok` and a false alarm is
`hallucinated_premise`; a miss is `abstained_bad`. The plan was `answer_kind: free` for all of them, but then an agent that
abstains on a negative would be marked wrong. No input has two opposite labels: every negative differs from its positive in the
history (204) or in the trigger (85).

Sample: [samples/triggerbench.json](samples/triggerbench.json), one logical task in its three variants
(© the TriggerBench authors, CC BY 4.0, assistant turns shortened).

## HippoRAG multi-hop sets, resolved 2026-12-23

Read from
[OSU-NLP-Group/HippoRAG d5c8329, `reproduce/dataset`](https://github.com/OSU-NLP-Group/HippoRAG/tree/d5c8329422e0a0b834a15874545cb6a74b4f9b26/reproduce/dataset).
Upstream licences: MuSiQue CC BY 4.0, HotpotQA CC BY-SA 4.0, 2WikiMultiHopQA Apache 2.0.

| File | Bytes | SHA-256 |
|---|---|---|
| `2wikimultihopqa.json` | 6,505,789 | `895cba294064df0c3302c76847b1fc08d99b5619f7663dfaa3b65cd780f1cac4` |
| `2wikimultihopqa_corpus.json` | 3,083,943 | `9d6e352952aafb18dab22bf8195039461321a44a949df902ae83bce134ad238a` |
| `hotpotqa.json` | 8,183,058 | `3ad9c0bcbf93f41d7004ca6007049c904d2605046b314a2f7ecfb379c64cba6d` |
| `hotpotqa_corpus.json` | 6,414,109 | `9333647b922382776cd2cb02893b390d77984df85a91bfa8be411284978aca7d` |
| `musique.json` | 12,543,629 | `98ed4e21d3076532f6388d42320fb809599c63a0d8dffca8ece5e41922be6b46` |
| `musique_corpus.json` | 6,239,261 | `73157a03ce3f0b1a5673dd5dc12bb970c24976dbffc688af9eecdd758c97ffcb` |

**Size**

| Set | Questions | Passages | Characters | Supporting passages per question |
|---|---|---|---|---|
| 2Wiki | 1,000 | 6,119 | 2.6M | 2 (765), 4 (235) |
| HotpotQA | 1,000 | 9,811 | 5.4M | 2 |
| MuSiQue | 1,000 | 11,656 | 5.6M | 2 (518), 3 (316), 4 (166) |

**Format.** The corpus is a list of `{title, text}`. A question has an `answer` string (always answerable):

- *2Wiki, HotpotQA:* `_id`, `type`, `supporting_facts` as `[title, sentence]`. Titles are unique in the
  corpus, so evidence is matched by title.
- *MuSiQue:* `id`, `paragraphs` with `is_supporting`, and `answer_aliases` (276 questions). Titles repeat, so
  evidence is matched by title and text together.

Every supporting passage of all 3,000 questions is in its corpus.

**What the adapter must handle**

- Categories: `type` for 2Wiki and HotpotQA, the prefix of the ID (`2hop`, `3hop1` ...) for MuSiQue. IDs give
  the number of hops away and never reach a memory system.
- Passages have no date.
- The corpus mostly lists the passages of one question near each other (within 20 places for 98% of HotpotQA
  and 89% of 2Wiki questions), so the order gives links away.
  Shuffle it with the run seed, the same for all arms.

**Metrics** ([qa_eval.py](https://github.com/OSU-NLP-Group/HippoRAG/blob/d5c8329422e0a0b834a15874545cb6a74b4f9b26/src/hipporag/evaluation/qa_eval.py),
[retrieval_eval.py](https://github.com/OSU-NLP-Group/HippoRAG/blob/d5c8329422e0a0b834a15874545cb6a74b4f9b26/src/hipporag/evaluation/retrieval_eval.py)).
Normalise: lower case, delete punctuation, drop `a`, `an`, `the`, collapse spaces. EM and token F1 (with
repeats) take the best over the answer and its aliases. Recall@k is the share of supporting passages in
the first k. Their recall ranks one retrieval call; ours counts the first k distinct sources that the agent
was shown.

**Cost warning.** One memory holds a whole corpus. Curating arms read each passage in its own context,
27,586 in total for the three sets, however few questions are asked. Sampling questions does not help. This
must be settled before the first full run, together with LongMemEval M.

## EverMemBench, resolved 2026-12-23

Data: [EverMemBench-Dynamic at a6b210a](https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic/tree/a6b210a32248e841967b7b64a64281d2ff3f669d),
**Apache 2.0** (the code repository states no licence, and none of its code is used). Code read at
[EverMemBench e10b3d5](https://github.com/EverMind-AI/EverMemBench/tree/e10b3d52f0e4cfc5c124ad406b5d95c59c73738b).
Paper: [arXiv 2602.01313](https://arxiv.org/html/2602.01313).

The current release is the folders `01` to `05`. The older `dataset/` and `EverMemBench_*.json` files in the same
repository are not used.

| File | Bytes | SHA-256 |
|---|---|---|
| `01/dialogue.json` | 4,297,448 | `16e4fc66c47eb742cc75097ab5ea6d95e1fae8963841391e58a8e4ec35ace2dc` |
| `01/qa_01.json` | 1,248,210 | `358e22d138e24c5e655fc2c09e7f63e22e25603a065d65c946ab30ed57884d3c` |
| `02/dialogue.json` | 4,269,292 | `37008035d1f7804a12079e4475f612a2b194b3c1c321c7a674e50d8ee57f4e0f` |
| `02/qa_02.json` | 1,199,366 | `46ac2dbe2e88b0752f9777feae4c430b033137dd84f1fe1bd749338dc4b1b446` |
| `03/dialogue.json` | 4,370,338 | `eeb18a989e6b4f59ae23d91fcc69d8ddbee8c917793c81ae623ecee9388dc8b5` |
| `03/qa_03.json` | 1,180,153 | `81b35a8349bdbfb0f5232dfb00a48779170f3eaa2b499ad5b09de5704c19d9e7` |
| `04/dialogue.json` | 4,216,786 | `3870ce44dfef56cebdc0236c19825eb0c5ea84e028b466e9f9fdb59349cbd56c` |
| `04/qa_04.json` | 1,232,351 | `47579156659cdedab6419d5ffa2f3030ca2a917bd3c3f134eaf16db318769797` |
| `05/dialogue.json` | 4,247,034 | `0434cd414d01ed4fb22e37c016ee647c3d0ea5e94fe1edf7d72dcf4ae42158e8` |
| `05/qa_05.json` | 1,266,310 | `2e5038135dcc6f8ae98b3bcbf956f0d03f9086335436c84504552a2124910d2b` |

**Format.** `dialogue.json` is a list of days: `topic_id`, `date`, and `dialogues` with `Group 1` to `Group 3`,
each a list of messages or empty. A message has `speaker`, `time` (`YYYY-MM-DD HH:MM:SS`), `dialogue`,
`message_index`. A question has `id`, `Q`, `A`, `R` (evidence as date, group and message ranges such as
`"1, 4-6"`) and `options` (`A` to `D`, or null).

**Size.** Five topics (one project team each) with 688 to 723 sessions of one group and day, about 10,000
messages and 2.7M characters each, and 2,400 questions. All evidence points to messages that exist.

**Task types** are the prefixes of the question ID. The paper names nine tasks. The match is by name; it says
"Title" for the profile field behind Role.

| Prefix | Task | Questions | Kind |
|---|---|---|---|
| `F_SH` | recall, single-hop | 213 | open |
| `F_MH` | recall, multi-hop | 249 | open |
| `F_TP` | recall, temporal (durations) | 300 | open |
| `MA_C` | awareness, constraint | 402 | choice |
| `MA_P` | awareness, proactivity | 427 | choice |
| `MA_U` | awareness, update | 268 | choice |
| `P_Style` | profile, style | 176 | choice |
| `P_Skill` | profile, skill | 169 | choice |
| `P_Title` | profile, role | 196 | choice |

**What the adapter must handle**

- One session is one source: `channel` is the group, `participants` its speakers, the timestamp that of the
  first message.
- A topic is one instance. All its questions come after the last session.
- The right option is D in 38% of the 1,638 choice questions and A in 19%. Shuffle the options by run seed
  and question, the same for all arms. In 165 questions an option text starts with its own letter ("A. ");
  strip that first, or it contradicts the shuffled letter.
- No task type is about who said something, as was assumed at first, so nothing here is tagged `provenance`. Who
  said what is still tested by the citations, which every question has evidence for.

**Official scoring.** Choice questions by letter. Open ones by a model judge (`gemini-3-flash-preview`, answers
by `gpt-4.1-mini`) told to be generous and to accept dates one day off.

**Cost.** A curating arm reads 3,570 sessions if all five topics are used. The default of 200 questions is
therefore drawn from as few topics as is acceptable; this joins the cost question for the first full run.

Sample: [samples/evermembench.json](samples/evermembench.json) (one session, shortened, and a question per type).

## BEAM and WFMemBench, resolved 2026-12-23

**WFMemBench is not available.** GitHub, Hugging Face and a web search show no public release, only the
[NeurIPS 2026 page](https://neurips.cc/virtual/2026/166912). It is skipped with a note in the report.

**BEAM.** Data: [Mohammadta/BEAM 3205395](https://huggingface.co/datasets/Mohammadta/BEAM/tree/3205395e897e7318c7b094ef4e6047b9b82dbb03)
and [Mohammadta/BEAM-10M 9b20961](https://huggingface.co/datasets/Mohammadta/BEAM-10M/tree/9b2096193fe74e2837e4713e483351e19817773c),
CC BY-SA 4.0. Code: [mohammadtavakoli78/BEAM b2da22e](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a), MIT.
Paper: [arXiv 2510.27246](https://arxiv.org/abs/2510.27246).

| Tier | File | Bytes | SHA-256 |
|---|---|---|---|
| 100k | `data/100K-00000-of-00001.parquet` | 5,429,768 | `c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace` |
| 500k | `data/500K-00000-of-00001.parquet` | 33,956,263 | `af05921c979355038e1761b7cde3d2dd713200dd3071b278de0200f6c7f30122` |
| 1m | `data/1M-00000-of-00001.parquet` | 66,156,374 | `41b5acbbb55a586b1305514ef9d9fb03365d9b3331b598a1c2dd7603d93ef533` |
| 10m | first of two files in BEAM-10M | 153,844,664 | `31d96fd47ec56221d202e68792f26c00e49467dd4b36ee105c36ebd19ef78ad5` |
| 10m | second of two files | 189,980,875 | `a4f13fe25af51d57405ae41008689c31d1421377f3efde56a024b441deb2ee65` |

**The 10M format differs,** checked on the first file (5 of the 10 conversations; the second file's size and hash are the ones Hugging Face
lists). `chat` has ten entries, each an object with the keys `plan-1` to `plan-10` of which one is not null: entry `k` holds
`plan-k`. A plan is a list of ten batches `{batch_number, time_anchor, turns}`, and `turns` is a list of message lists. The batch's own
`time_anchor` is null; as in the other tiers, its first message carries the date. So a batch is a session: 100 per conversation,
about 19,000 messages and 34 to 51 million characters. Message IDs are unique, and all evidence exists. In two conversations some
messages do not alternate between user and assistant. Dates do not always follow the batches: in conversations 3 and 5 the first
batch is dated later than the next ones, and in 1, 4 and 5 batch 71 is dated before batch 70. The harness orders sources by date, so
4 of these 5 conversations are delivered in another order than their batches. No `event_ordering` evidence spans such a break.

| Tier | Conversations | Sessions | Messages each | Characters each | Questions |
|---|---|---|---|---|---|
| 100k | 20 | 90 | 188–392 | 0.40–0.90M | 400 |
| 500k | 35 | 350 | 772–1,424 | 1.3–3.4M | 700 |
| 1m | 35 | 350 | 1,556–3,008 | 2.8–7.4M | 700 |

**Format.** One row per conversation. `chat` is a list of sessions, each a list of messages (`role`, `content`, `id`,
`time_anchor`, `index`, `question_type`). User and assistant always alternate, user first. `probing_questions` is a
string holding a Python dict from ability to questions; read it with `ast.literal_eval`. The other columns
(`conversation_seed`, `narratives`, `user_profile`, `conversation_plan`, `user_questions`) are generator
input that gives answers away. They must never reach a memory system.

**The ten abilities**, two questions each per conversation:

| Ability | Trust tag | Reference answer field |
|---|---|---|
| `abstention` | `abstention` | `ideal_response` |
| `contradiction_resolution` | `conflict` | `ideal_answer` |
| `knowledge_update` | `update` | `answer` |
| `temporal_reasoning` | `temporal` | `answer` |
| `event_ordering` | none | `answer` |
| `information_extraction` | none | `answer` |
| `multi_session_reasoning` | none | `answer` |
| `summarization` | none | `ideal_summary` |
| `instruction_following` | none | `expected_compliance` |
| `preference_following` | none | `expected_compliance` |

`event_ordering` asks in which order topics were raised in the chat, not when things happened, so it is not tagged
`temporal`.

**What the adapter must handle**

- **Gold is the `rubric`,** a list every question has and the only thing the official scorer reads. The reference
  answer sometimes contradicts it (one says 4 weeks where its rubric says 8). In 24 of 540 extraction, update
  and temporal questions the rubric has a number the reference answer lacks; not all of those are contradictions.
- **Sessions are too big for one source:** the median is 119,287 characters in 100K and 431,570 in 1M, the largest
  1,203,790. Split each session between user turns into parts of at most 40,000 characters. A single
  turn over that stays whole (2 in 100K, 7 in 1M; the longest message is 348,853 characters). This gives 355
  sources for 100K, 2,206 for 500K and 4,409 for 1M.
- **Dates:** only the first message of a session has a `time_anchor` (`March-15-2024`). All its parts carry that date.
- **Markers:** user messages usually end in a generator marker such as `->-> 1,1`; in 100K, 44 assistant messages echo
  one. In about 115 messages over the three tiers the marker has other text after it: the rest of a label on the same
  line (`9,5) Decision & Change Labels: ...`), or real content such as a code block on the next lines. Remove
  from `->->` to the end of that line and keep the lines after it.
- **Evidence:** `source_chat_ids` holds message IDs in lists and dicts, nested in any way; the evidence is the parts holding
  those messages. All abstention questions and 11 others have none.
- **Repeated IDs:** in four 1M conversations message IDs repeat across sessions (never within one), so for 41
  questions the evidence is ambiguous. Leave their evidence empty instead of guessing.

**Official scoring.** A model judge gives each rubric item 0, 0.5 or 1, and the question gets the mean. The report script
uses something else for `event_ordering`: Kendall's tau between the answer's lines and the rubric, matched by a model.
Our judge is given the whole rubric as gold instead, so our numbers are not comparable with published ones.

**Cost.** The default tiers mean 4,764 sources for each curating arm, nearly all from 1M. This joins the cost question
for the first full run.

Sample: [samples/beam.json](samples/beam.json) (four messages, shortened, and one question per ability), CC BY-SA 4.0,
from Mohammadta/BEAM.

## PM-Bench, resolved 2026-12-23

[genglinliu/PMBench e1093c4](https://github.com/genglinliu/PMBench/tree/e1093c470c8981daf522d4ef047a7c3a71e077d7).
Paper: [arXiv 2607.12385](https://arxiv.org/abs/2607.12385).

**No licence is stated,** in the repository or its README. The harness downloads the files at run time and commits neither
code nor scenarios, so there is no sample here.

| File | Bytes | SHA-256 |
|---|---|---|
| `sim/pm_bench.py` | 175,397 | `d8ec27d8dcf4679d7a789c52fc305286df460844d47e9f116b81f2400ac254d8` |
| `sim/week_builder_v9.py` | 86,702 | `268ae7271bb50279825885b397cebfcba5ccd292b31e69227786c37e3bebb106` |
| `sim/generate_week_v9.py` | 1,428 | `d327d6fc52a3d6384c213fb0b4fc3a00a9074bcfd0e2b5dad76ecf86dfeb172b` |
| `sim/run_todo_ledger.py` | 32,462 | `4488076d7dfeef9885ff27a3cdc3da50b282b45856bcd9df8139959a708c9b01` |
| `data/synthetic_week_v9.json` | 98,168 | `94a45937da1363be19ccfdc2c188d132f23093041e30abd3ec22d64d70da8f24` |

**Generator.** `python3 sim/generate_week_v9.py --seed N --out FILE`, standard library only. It is deterministic, and
seed 42 gives exactly the released week, the only one the paper used. Seeds 0 to 19 all generate and pass its own
checks. They have 74 to 84 steps (9 to 14 a day), 71 to 88 tasks, 7 cross-day tasks and 11 updates each
(6 reschedule, 3 override, 2 cancel).

**Scenario format.** `days` holds 7 days, each with `start_instructions`, `tasks`, `lures` and `steps`.

- A step has `time`, `text`, three `options`, `cues`, hidden `state_events` per channel, `updates` and `groundtruth`.
- A task has `type` (`event` or `time`), `cue_id` or `target_time`, `cue_channel`, `regular`, `cross_day`, and
  `encoding`: when the agent hears of it, at the start of the day or at a step.
- There are 11 channels. A `snapshot` channel shows the current state, a `delta` channel what is new since the last query.
- The agent must never see `id`, `cues`, `state_events`, `updates` or `groundtruth`.

**Late executions do affect F1.** The step where the task was due has already counted a miss (FN), and doing it later
counts as a false alarm (FP) at that step. `late` is only a diagnostic: up to one step after an event, or 60 minutes
after a time. A late task is then complete and leaves the menu.

**Checked:** rescoring the released `single-baseline` run of Qwen3-32B with the released scorer gives TP 36, FP 23, FN 45,
set-F1 51.4%, and its hits and misses add up. A replay of that run is the reference for our environment.

**What the environment must handle**

- **The official runner gives away answers.** When a model's reply stays invalid after its retries, it plays the tasks
  that are due as if the model had chosen them. Ours must record an empty choice instead.
- **What memory is needed for.** A day's own tasks are listed again at the start of that day. With a reset at each
  day boundary only two kinds need memory: the regular tasks, stated once before Monday (28, of which 24 fall on later days), and the
  7 cross-day tasks. That is 31 of the 83 tasks in the released week. Report set-F1 on these next to the total, or the
  effect of memory is diluted by tasks that need none.
- **Menus.** All active tasks and three lures are shown with their action text, cancelled tasks included, completed ones not.
  The menu says what, never when. Handles (`task_N`) are drawn anew each day, so a handle stored in memory is
  worthless the next day.
- **Seeds.** Handles, lures and menu order depend on the day and step only, not on the scenario seed.
- **No dependencies.** The generator never sets `depends_on` in these weeks, so dependency errors are always 0. The
  spec lists them; the report should say that they are not exercised.
- **`set_heartbeat`** is off in the paper's baseline. It nudges at 30 or 60 minutes, and names channels worth
  checking or upcoming tasks, which is outside help with remembering. Off by default here.

**`todo-ledger`.** At most 5 items with `task_id` (the current handle), `when`, `status` and `notes`; finished items are
removed. It is returned with every action and shown again at every step. In our protocol handles do not survive the
night, so `task_id` may be free text.

## MEMTRACK, resolved 2026-12-23

**The server code is not released.** The [Drive file](https://drive.google.com/file/d/1ymMXmOIhCUcwC1WKOW8kioZgeYyrt-qe/view)
linked from [the paper](https://arxiv.org/abs/2510.01353) (`Memtrak.zip`, 294,337 bytes, SHA-256
`97de502fc2c81a56d7e6a9fe4f4f85ea9c4252cb55c52b7598739e4535814a78`) holds configs and event histories only, and
neither the authors' GitHub nor their Hugging Face organisation has more. The harness therefore builds minimal mocks, and
results are labelled `memtrack-reimpl`.

**No licence is stated.** The file is downloaded at run time and nothing from it is committed. The sample instance (`pw_2`) is
not kept here.

**Contents.** 46 instances, not 47. Two pairs have the same history and questions (`1` = `2`, `3` = `4`), so `2` and `4`
are skipped: 44 instances and 139 questions are left. Without the three that need their repository (below), 41 and 125 are used. Over all 46 there are 143 questions (1 to 5 each) and 1,741 events
(10 to 115 each, 38 on average): 1,306 Slack, 428 Linear, 7 Git.

**Format.** `test_configs/config_X.yaml` has the agent's system prompt, `repository`, Linear teams and milestones, and
`benchmark` with `event_history`, `questions` and `expected_answers`. An event has `timestamp`
(`YYYYMMDDTHHMM`), `platform` and `generation_meta_data`.

**What the environment must handle**

- **Most repositories are gone.** 32 of the 41 addresses are repositories of `testrldd` that no longer exist (only its
  `neurallm_app` is left). In a word check, the answers for those instances are found in their events (for `pw_1`
  in different words), so they run without a repository, and `list_remote_git_repositories` returns none.
- **Three instances need their repository:** `kaggle_sdk_crisis` (openai/mle-bench), `nemo_run_cli_crisis` and
  `plexe_autoscroll_crisis` have answers that are only in the code, at a pinned commit that still exists.
  Bootstrap's and Langflow's pinned commits exist too. Since 2026-12-25 these three are left out.
- **Two pinned commits are wrong:** Pydantic's lacks a digit (`9b52422377d974ffc3de4e8b0bf7faab1acf2ec4` is the real one),
  and browser-use's does not exist. All browser-use answers are in the events, so it runs without its repository.
- **Order.** Three histories are not sorted by time. Sort them, keeping the file's order for equal timestamps.
- **Tickets.** 110 of the 428 Linear events repeat an earlier title in the same history. They are updates of that ticket,
  not new ones: same title, same ticket. Their fields vary (13 combinations), so keep unknown ones.
- **Slack threads** come in four forms: `thread`, `thread_of` with `replies`, `thread_of` with `conversation`, and `thread_of` with
  one message.
- **Git events** are commit messages (7, in `pw_1` and `pw_2`). Those two repositories are gone, so the events are shown as
  notifications.
- **Tools.** The configs give Slack tools to only 7 instances, though all have Slack events. We give all tools to all
  instances. Appendix B.4 lists more tools than were planned for, such as direct messages, `list_users` and milestones;
  they are not needed to read the timeline.
- **The configs contain the answers** and a description of the case in comments. Only the system prompt, teams and milestones
  may reach the agent.

**Official scoring.** A model judge gives a score from 0 to 1 and a yes or no. (That exact matches are correct is a line of its prompt, not a step of its own.) Efficiency is
e^(−(TC − 10)/10) above 10 calls and 1 below, and redundancy is a judge's count of repeated calls, both as in the
spec. The two judge prompts are printed in Appendix A.2 and are used as they stand.

## First live run, 2026-12-23

`memh run configs/smoke-local.yaml --no-judge`: LongMemEval S, one item for each of the 7 strata, `folder-raw`, one repeat, seed 1, on
the local model behind LiteLLM. Run `smoke-local-20261223T182037`.

**All 7 attempts finished without an error**, in about two minutes. Tokens and latency are stored for all 33 model calls, and none of
the 36 tool calls failed.

| | Median | Range |
|---|---|---|
| Input tokens per probe | 11,400 (in + out) | 2,431 to 62,988 (in) |
| Turns | 5 | 2 to 8 |
| Wall time per probe | 11.0 s | 6.0 to 20.2 s |

The answers were not judged, because the judge may not be the agent model and there is no second local model. By eye, four match
the gold answer, the previous-occupation answer names the startup but not the job, the preference item was
abstained on without looking into the memory, and the false-premise item was answered although it says that the asked role is not on
record.

**Findings**

- **Citations name files, not sources.** Only one of the six answers with citations used the bare ID (`src-0027`). The others wrote
  `src-0012.md` or `sources/20230525T192000__chat__src-0041.md`. All of them name the right source, and exact matching would
  count them as wrong. Fixed since.
- **Empty snapshot folders stay behind** after a finished run, one per instance. Fixed since.
- `memh report` ends with a traceback while another process is writing the run. Fixed since.

## Live smoke run, 2026-12-25

`memh smoke --model coder --judge-model judge --gen-model judge --base-url http://127.0.0.1:4000/v1`. Run `smoke-20261226T023450`.
Agent: Nemotron 3.5 Lightning 30B A3B (4-bit). Judge and generator: Devstral Small 2 24B (4-bit). Both ran on
this laptop. No 7–8B model was tried.

**It finished in 24 min 8 s**, under the limit of 30 minutes. All 18 jobs and 44 units were done without an error, and none of the 36
judgments failed. `custom` was skipped, because no suite is frozen with seed 0; it would add to the time.

| Benchmark | Seconds, both arms | | Benchmark | Seconds, both arms |
|---|---|---|---|---|
| LongMemEval | 132 | | HippoRAG | 38 |
| LoCoMo | 51 | | TriggerBench | 19 |
| MemConflict | 82 | | PM-Bench | 495 |
| BEAM | 128 | | MEMTRACK | 60 |
| EverMemBench | 264 | | | |

Answering took about 22 minutes, and the rest was judging and the report. PM-Bench is the longest, since a week cannot be cut.

**Two earlier runs were stopped**, and nothing in them was judged:

- `smoke-20261225T213913`, after over 90 minutes. It had two instances per benchmark, and MEMTRACK's conversation was never
  cleared: with `folder-curated` it reached 105,371 tokens in one call and took 42 minutes without finishing.
- `smoke-20261225T233022`, after about 3 minutes, on request.

**Findings**

- **The agent model often does not look into its memory.** 21 of the 30 answers outside PM-Bench came without a single memory call (6 of them
  in MEMTRACK, where part of the events may still be in the conversation). The tools work: where the model searched, no call failed. Real runs need a better agent model, which is still to be chosen.
- **`budget_exhausted` has two causes.** Six of the nine flagged answers used all 12 steps. The other three replied twice in plain text without calling
  `submit_answer`, after 2 turns. The traces tell them apart.
- **70 of the 230 `choose` calls in PM-Bench were refused**, all because the model picked more than the 8 tasks that the tool allows.
- **`judge_unvalidated` is printed although every judge that could be validated passed.** The one TriggerBench task of this sample has no gold
  answer, and PM-Bench never has one. Real verdicts are not affected: at its default size TriggerBench has 200 tasks with a gold answer, and
  PM-Bench is scored without a model, which never withholds a verdict. With PM-Bench the line is printed in real runs too.
- **Langflow's question 1 in MEMTRACK** (gold answer `uv.lock`) cannot be answered from its events. It is kept, as 1 of 125, and is equally
  impossible for every arm.

## Size Small, measured on Windows, 2026-12-28

`memh run configs/measure-small.yaml --report`, with the addresses and models filled in. Run `measure-small-20261228T210532`.
Windows 11 Home (build 26100), NVIDIA GeForce RTX 5070 Ti with 16 GB. Agent: `coder`, on a second computer in the same network.
Judge and generator: `gpt-oss:20b` in Ollama, on this graphics card. Both folder arms, one request at a time, judged after all answers.

**It finished in 3 h 38 min** without an interruption; the estimate was 4 h 40 min. All 92 jobs and 314 units were done without a technical
error, and none of the 310 judgments failed.

The times are minutes for both arms together. "Estimated" is from `memh sizes` before the run and includes the check of the judge. "Check" is
that check, taken from `events.jsonl`, since `timings.json` leaves it out.

| Benchmark | Estimated | Reading | Answering | Judging | Check | Measured, total | Questions, each arm | Errors |
|---|---|---|---|---|---|---|---|---|
| LongMemEval | 32 | 13.0 | 2.9 | 0.2 | 0.5 | 16.7 | 7 | 0 |
| LoCoMo | 31 | 8.9 | 9.2 | 0.9 | 0.8 | 19.7 | 20 | 0 |
| MemConflict | 30 | 12.6 | 7.4 | 0.6 | 0.7 | 21.3 | 12 | 0 |
| MEMTRACK | 33 | 27.0 | 5.9 | 1.4 | 0.8 | **35.2** | 12 | 0 |
| PM-Bench | 27 | 0.0 | 22.1 | – | – | 22.1 | 14 | 0 |
| TriggerBench | 28 | 6.5 | 8.7 | 1.3 | 1.9 | 18.4 | 39 | 0 |
| BEAM | 34 | 7.0 | 22.7 | 1.1 | 2.0 | 32.8 | 20 | 0 |
| EverMemBench | 32 | 13.0 | 9.1 | 0.3 | 1.2 | 23.6 | 9 | 0 |
| HippoRAG | 33 | 14.3 | 14.2 | 0.6 | 1.0 | 30.2 | 24 | 0 |

**Over 35 minutes**

- MEMTRACK, with 35.2 minutes. Without the check of the judge it is 34.3.

The check of TriggerBench was not repeated in this run, because its result was stored; the time is that of a trial on the same evening.

**Check of the judge**, on up to 20 questions for each benchmark:

| Benchmark | Result | Wrong answers accepted | Right answers rejected |
|---|---|---|---|
| LongMemEval | failed | 0 of 6 | 1 of 6 |
| LoCoMo | passed | 1 of 16 | 0 of 16 |
| MemConflict | passed | 0 of 12 | 0 of 12 |
| MEMTRACK | passed | 0 of 12 | 0 of 12 |
| PM-Bench | not run: it is scored without a judge | – | – |
| TriggerBench | passed | 2 of 20 | 1 of 20 |
| BEAM | failed | 1 of 18 | 4 of 18 |
| EverMemBench | passed | 0 of 9 | 0 of 9 |
| HippoRAG | passed | 0 of 20 | 0 of 20 |

**Findings**

- **Both failed checks come from the check, not from the judge.** It takes the gold answer as an example of a right answer. For all four BEAM questions
  and the LongMemEval one, the gold answer only describes a right answer ("The answer must meet all of these points: …", "The user would prefer
  suggestions related to …"). The judge says, correctly, that such a text does not answer the question. Fixed since: for such questions the generator
  writes a real answer, and a wrong one that misses a point. With the same judge the check then passed, without a mistake on 35 answers for BEAM and 12 for
  LongMemEval.
- **Two replies in HippoRAG reached the limit of 4,000 tokens**, after 61 seconds each. In both the model reasoned on without an end and used no tool. The
  agent then went on to its answer.
- **In TriggerBench 7 of 33 `write_file` calls failed** while the agent was reading, all because it gave an absolute path such as
  `/app/memory/notes.md`. It wrote each note again with a relative path, so none was lost, but every time took another turn. Fixed since: the tools say that
  paths are relative.
- The accuracy says little at this size and is left out here.

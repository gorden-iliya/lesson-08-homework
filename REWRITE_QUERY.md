# Exercise 4: Query rewriting

A retrieval-tuning mode: turn a vague or multi-part user message into focused search
queries *before* retrieval, then measure whether it helps using the Exercise 2 harness
(`eval.py`).

## 1. The idea

Users ask in everyday words, but the documents use formal ones.

| User says | Document says |
|---|---|
| "what happens to my time off if I quit?" | "unused vacation payout on resignation or termination" |
| "a month off with pay to recharge" | "sabbatical" |

Embeddings and BM25 match poorly when the two share few words. One Nova call rewrites
the question into document language (or splits a two-part question into two queries).
We search with those queries, merge the results, and let the harness say whether it
helped.

```
question -> rewrite_query -> [q1, q2?] -> retrieve each -> merge -> rerank -> answer
```

## Status

| Piece | File | State |
|---|---|---|
| `rewrite_query` | `rewrite.py` | done, tested on 3 questions |
| `merge_ranked` | `rewrite.py` | done (`default=` typo fixed); re-run the section 3.1 check 5 to confirm |
| `ask(use_rewrite, queries)` | `pipeline.py` | done, smoke-tested with `test_ask.py` |
| `+filter-rerank-rewrite` config, precomputed rewrites, `queries` in the log | `eval.py` | done, compiles |
| A/B eval run | `eval.py` | **not run yet** |
| Report (section 5) | this file | **not filled in yet** |

## 2. Implementation steps

### Step 1: `rewrite.py` with `rewrite_query(question) -> list[str]`

Model it on `planner.py` (forced tool-use for structured output).

1. Create a `bedrock` client and read `MODEL_ID` from the env (same two lines as
   `planner.py`).
2. Define a tool spec `submit_queries` whose input is `{"queries": [string]}` with
   `minItems: 1`, `maxItems: 2`.
3. Call `bedrock.converse(...)` with
   `toolConfig={"tools": [tool], "toolChoice": {"tool": {"name": "submit_queries"}}}`
   and `temperature: 0.0`. Find the `toolUse` block in
   `resp["output"]["message"]["content"]` and read `input["queries"]`.
4. The prompt should say:
   - rewrite into the formal wording a policy document would use;
   - keep every concrete detail (numbers, names, durations), invent nothing;
   - do not change the meaning or circumstances (laid off is not the same as quit);
   - prefer the plain words a handbook uses over legalistic phrasing;
   - two separate questions -> two queries, otherwise exactly one;
   - end with `f"Question: {question}"`. Without the question in the prompt the model
     rewrites the instructions instead (this was a real bug).
   - Keep a space at the end of each adjacent prompt string, otherwise sentences run
     together ("quit).Prefer").
5. Wrap in `try/except` and return `[question]` on any failure or empty result, so
   rewriting can never break retrieval. The `toolChoice` name must match the tool name
   (`submit_queries`), otherwise Bedrock rejects the call and the `except` hides it.

### Step 2: a merge helper

Each query returns its own ranked list of chunk dicts. Combine them:

- interleave (rank 1 of each list, then rank 2, ...) so every sub-query is represented;
- dedupe with a `seen` set keyed on `(c["source"], c["text"])`;
- truncate to `retrieve_n`.

Within one rank the first list is placed first. That is a tie-break only: no chunk is
dropped because of it, and it matters only if `limit` cuts the list mid-rank (with two
lists and an odd `limit`, the first list gets one extra slot). The reranker reorders
the pool afterwards anyway.

### Step 3: wire into `pipeline.ask()`

Add `use_rewrite: bool = False` and `queries: list[str] | None = None` (the latter lets
the eval pass in precomputed rewrites). Replace the single `retrieve(...)` call:

```python
if not use_rewrite:    queries = [question]
elif queries is None:  queries = rewrite_query(question)
per_query = [retrieve(client, q, audience, subjects, retrieve_n, updated_after)
             for q in queries]
retrieved = merge_ranked(per_query, retrieve_n)
```

What to do with `queries`:

| `use_rewrite` | `queries` | What happens |
|---|---|---|
| `False` | anything | `queries = [question]`: the control config must ignore any precomputed rewrites |
| `True` | `None` | call `rewrite_query(question)` |
| `True` | a list | use it unchanged, no Nova call (this is how `eval.py` shares rewrites) |

Check `use_rewrite` first, and test `queries is None` (not truthiness).

Rules:

- `rerank(question, ...)` and `answer(question, ...)` keep the **original** question.
  The rewrite only changes what is searched.
- Do not touch the filters. Access, subject and recency filters apply to every query,
  so rewriting cannot leak manager content.
- Return `"queries": queries` in the result dict (optionally print it in `show()`).

### Step 4: add it to `eval.py`

1. Import `rewrite_query`.
2. Add a config to `CONFIGS`: copy `+subject-filter-and-rerank` and add
   `"use_rewrite": True`, e.g. `+filter-rerank-rewrite`.
3. In `evaluate()`, next to `plans`, precompute the rewrites, but only if a selected
   config needs them (otherwise every run pays one Nova call per question for nothing):
   ```python
   rewrites = ({q["id"]: rewrite_query(q["question"]) for q in questions}
               if any(c.get("use_rewrite") for c in configs) else {})
   ```
   One rewrite per question, shared by all configs, keeps the comparison fair.
4. Pass `use_rewrite=config.get("use_rewrite", False)` and
   `queries=rewrites.get(q["id"])` into `ask(...)`.
5. Add `"queries": res["queries"]` to the log record for debugging.

## 3. Test plan

### 3.1 Unit-level checks (no OpenSearch needed for the first two)

| # | Check | Input | Expected |
|---|---|---|---|
| 1 | Single-part rewrite | "what happens to my time off if I quit?" | One query using formal terms (vacation payout, resignation/termination) |
| 2 | Two-part split | "How many vacation days do I get, and how often should I hold 1:1s with a new report?" | Two queries, one per part |
| 3 | Detail preserved | "If I've worked here 3 years and get laid off, how much severance?" | Rewrite still contains "3 years" / severance |
| 4 | Fallback | Force the Nova call to fail (bad model id or patch it to raise) | Returns `[original question]`, pipeline still answers |
| 5 | Merge | Two lists that share one chunk | Shared chunk appears once; order interleaved; length <= `retrieve_n` |

Result so far (check 1, via `test_ask.py`): "what happens to my time off if i quit?"
-> `['What is the policy regarding accrued time off for employees who voluntarily
resign?']`, contexts from `handbook/severance.md` and `handbook/benefits-and-perks.md`;
with rewriting off, `queries` is just the original question.

Known weak spot (check 3): an earlier rewrite of the "laid off" severance question said
"voluntary separation", changing the meaning. The prompt now says not to change
circumstances; re-check this case.

### 3.2 End-to-end smoke tests (`pipeline.ask`)

| # | Check | Expected |
|---|---|---|
| 6 | `use_rewrite=False` | Behaviour identical to before (`queries == [question]`) |
| 7 | `use_rewrite=True`, employee audience | No `manager_playbook` chunks in `retrieved` (access filter still applied per query) |
| 8 | `use_rewrite=True` with `updated_after` set | Recency filter still honoured; old-doc questions still refuse |
| 9 | Unanswerable / off-topic question | Still replies "I don't have that information." |

### 3.3 Eval run (A/B)

```
python eval.py rewrite-ab --configs +subject-filter-and-rerank +filter-rerank-rewrite
```

- The `+subject-filter-and-rerank` row is the control (rewriting off); the other row is
  the experiment. Everything else (top-k, retrieve-n, prompt, planner output) is
  identical.
- It makes many Nova calls (the full set can take over an hour), so run it in the
  background. Do not run the default `--configs`: it now includes all five configs.
- Results go to `results/<timestamp>_rewrite-ab.jsonl` (gitignored).

Compare per row: recall, MRR, faithfulness, **context relevance**, **completeness**,
refusal_ok. Then group the log by `type` and look at `cross_source` first (the case the
exercise names), then `single`, `access`, `recency`, `unanswerable`.

### 3.4 Decision checklist

- [ ] Does context relevance or completeness improve on `cross_source`?
- [ ] Did recall/MRR hold or improve (rewrite did not drop a needed file)?
- [ ] Did context relevance fall because two sub-queries pulled in off-topic chunks?
- [ ] Did `access` and `unanswerable` refusals stay at 1.0?
- [ ] Is any gain bigger than run-to-run noise? Re-run once; gaps of 0.02-0.05 on a few
      questions may not be real.
- [ ] Is the gain worth one extra Nova call per question?

## 4. Pitfalls

- **Noise.** Small question groups (5-12 rows) swing a lot. Re-run before concluding.
- **Weak test set.** If few questions are paraphrased, rewriting has little to fix.
  Add 5-8 paraphrase questions (e.g. "a month off with pay to recharge" -> sabbatical)
  and re-run.
- **Lost detail.** If the rewrite drops a number or name, retrieval gets worse. The
  prompt must say to keep specifics.
- **Too many queries.** More than two bloats the candidate pool and lowers context
  relevance. Cap at 2.

## 5. Report template

| config | recall | MRR | faithful | ctx_rel | complete | refuse_ok |
|---|---|---|---|---|---|---|
| rewriting off | | | | | | |
| rewriting on | | | | | | |

Reference only (not your run): an earlier prototype of this same design, with a
different prompt, scored on the 65-question set:

| config | recall | MRR | faithful | ctx_rel | complete | refuse_ok |
|---|---|---|---|---|---|---|
| rewriting off | 0.99 | 1.00 | 1.00 | 0.92 | 0.96 | 0.95 |
| rewriting on | 1.00 | 1.00 | 1.00 | 0.88 | 0.96 | 1.00 |

It showed a small recall gain on `cross_source` (0.96 -> 1.00) but lower context
relevance there (0.98 -> 0.91) and on `recency` (0.88 -> 0.72). Groups of 5-12 rows are
too small to trust a single run. Replace this table with your own numbers.

Then answer in a few lines:

1. Which question types improved, and by how much?
2. Which got worse, and why (see the logged `queries`)?
3. Keep rewriting on by default, make it optional, or drop it?

## 6. How `rewrite.py` works end to end

`rewrite.py` has two parts: `rewrite_query` (one Nova call, question in, 1-2 queries
out) and `merge_ranked` (many ranked lists in, one list out). They are used one after
the other inside `pipeline.ask()`.

### 6.1 The input to the tool

The input is the user's raw question, for example:

```
"If I have worked here 3 years and get laid off, how much severance do I get?"
```

It goes to `bedrock.converse(...)` in two places:

1. **The prompt text** (`messages`): the instructions plus `f"Question: {question}"`.
   The question must be in the prompt, otherwise the model rewrites the instructions
   instead of the question.
2. **The tool definition** (`toolConfig`): a tool named `submit_queries`.
   - Its JSON schema says the model must return `{"queries": [string, ...]}`, with
     1 to 2 strings (`minItems` / `maxItems`).
   - `toolChoice` forces the model to call that tool, so it cannot answer in free
     text. The reply is structured data, not prose to parse.

Settings: `temperature: 0.0` so the same question gives the same rewrite.

### 6.2 The result of the tool

Bedrock replies with a content block like:

```json
{"toolUse": {"name": "submit_queries",
             "input": {"queries": ["severance pay for laid-off employees with 3 years of service"]}}}
```

`rewrite_query` then:

1. loops over `resp["output"]["message"]["content"]` to find the `toolUse` block;
2. reads `input["queries"]`, strips each string and drops empty ones;
3. returns at most two (`[:2]`);
4. if anything fails (exception, no `toolUse` block, empty list) it returns
   `[question]`, the original question. Rewriting is an optimisation, so it must never
   break retrieval.

So the function always returns a non-empty `list[str]`:

| Question | Returns |
|---|---|
| one-part, rewrite worked | `["<one focused query>"]` |
| two-part, rewrite worked | `["<query for part 1>", "<query for part 2>"]` |
| call failed | `["<original question>"]` |

### 6.3 The ranking (`merge_ranked`)

Each query is searched separately, so the pipeline holds one ranked list per query,
best chunk first:

```
list for query 1:  [X, Y, ...]
list for query 2:  [X, Z, ...]
```

`merge_ranked(lists, limit)` turns these into one list:

- It walks down the ranks together: every list's rank-0 chunk, then every list's
  rank-1 chunk, and so on. This is **interleaving**, so each query gets a fair share
  of the slots.
- It skips a chunk it has already taken. The key is `(source, text)`, so the same chunk
  found by both queries appears once, while two different chunks from the same file
  are both kept.
- It stops at `limit` (`merged[:limit]`).
- `max(..., default=0)` handles an empty list of lists; the `rank < len(l)` check
  handles lists of different lengths.

Trace with `a = [X, Y]` and `b = [X, Z]`:

| rank | list | chunk | already taken? | merged so far |
|---|---|---|---|---|
| 0 | a | X | no | X |
| 0 | b | X | yes, skip | X |
| 1 | a | Y | no | X, Y |
| 1 | b | Z | no | X, Y, Z |

Why interleave instead of sorting by score: the lists come from separate searches, and
their scores are not comparable. Rank position is, which is the same reason Exercise 3
fused BM25 and vector results with reciprocal-rank fusion.

Note that this ranking is only a fair *ordering of candidates*. It is not the final
relevance ranking. That is still the reranker's job.

### 6.4 How it is used in the main flow

```
ask(question, audience)
  1. subjects  = plan_subjects(question)                  (unchanged)
  2. queries   = rewrite_query(question)                  -> 1-2 queries
  3. per_query = [retrieve(q, audience, subjects, retrieve_n) for q in queries]
                                                          -> one ranked list per query
  4. retrieved = merge_ranked(per_query, retrieve_n)      -> one deduped candidate list
  5. top       = rerank(question, retrieved, top_k)       -> final top-k (ORIGINAL question)
  6. answer    = answer(question, top)                    -> cited answer (ORIGINAL question)
```

Key points:

- Steps 5 and 6 use the **original** question. The rewrite only changes what is
  searched, so the reranker and the answer still serve what the user actually asked.
- The access, subject and recency filters run inside `retrieve` for every query, so
  rewriting cannot leak manager content.
- `retrieve_n` is the candidate pool. With rewriting off there is one list and
  `merge_ranked` is not needed. With rewriting on, two lists compete for the same
  `retrieve_n` slots, which is why the cap matters.
- In `eval.py` the rewrites are computed once per question and shared by every config,
  so the on/off comparison uses identical queries.

# How to run the NovaOps RAG pipeline

This folder contains a RAG pipeline for the NovaOps HR assistant:

```
access filter -> subject planner -> recency filter -> retrieve (k-NN) -> rerank -> cited answer
```

It also contains an eval harness that measures the pipeline with LLM judges and retrieval metrics.
`README.md` is the homework brief. This file explains how to run the scripts.

Run every command from this folder (`lesson-08-homework/`).

---

## 1. Setup

### Install

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

### Configure `.env`

Create a `.env` file in this folder. It is git-ignored.

| Variable | Required | Purpose |
|---|---|---|
| `BEDROCK_MODEL_ID` | yes | Nova model used by the planner, reranker, answer step and judges |
| `OPENSEARCH_COLLECTION` | yes, unless `OPENSEARCH_ENDPOINT` is set | OpenSearch Serverless collection name |
| `OPENSEARCH_ENDPOINT` | optional | Explicit endpoint. Overrides the collection lookup |
| `AWS_REGION` | optional (default `us-east-1`) | Region for Bedrock and OpenSearch |
| `BEDROCK_EMBEDDING_MODEL_ID` | optional (default `amazon.titan-embed-text-v2:0`) | Embedding model |
| `OPENSEARCH_AWS_ACCESS_KEY_ID` / `OPENSEARCH_AWS_SECRET_ACCESS_KEY` | optional | Separate credentials for OpenSearch. If not set, the default AWS credentials are used |

Bedrock calls use your default AWS credentials (`aws configure`, an AWS profile, or environment variables).

---

## 2. Build the index (first time, or after changing the chunking)

```bash
python create_index.py     # DELETES and recreates the 'novaops-kb2' index (asks for confirmation)
python ingest.py           # chunks, tags, embeds and indexes all documents
```

- **Documents:** `data/handbook/*.md` (`audience: all`) and `data/manager_playbook/*.md` (`audience: manager`).
  Each file's frontmatter sets `audience` and `last_updated`.
- **Chunking:** `chunkers/doc_chunker.py`, the Lesson 6 winner. It splits on headings, with a soft limit of 250 words
  per chunk and 50 words of overlap within a section.
- **Stored per chunk:** `text`, `vector`, `source` (e.g. `handbook/severance.md`), `corpus`, `audience`,
  `subjects`, `last_updated`.
- **Subject tags** are cached in `subjects.json`, so re-ingesting only recomputes the embeddings.
  Delete that file to re-tag the documents.
- **Expected result:** `Indexed 464 chunks ... into 'novaops-kb2'.`

> To run `create_index.py` without the confirmation prompt (for example in a script): `echo | python create_index.py`

---

## 3. Try the filters (`search.py`)

```bash
python search.py
```

This prints three demos that show retrieval only, without an LLM answer:
1. **Access:** the same question asked as an employee and as a manager. The employee sees no playbook chunks.
2. **Subject:** the subjects the planner chooses, and how much they shrink the candidate pool.
3. **Recency:** results with and without an `updated_after` cutoff.

---

## 4. Run the pipeline end to end (`pipeline.py`)

```bash
python pipeline.py
```

This runs three demo questions (an employee question, a manager question, and a recency case) and prints every step:

```
1. ACCESS FILTER     audience and visible corpora
2. PLANNED SUBJECTS  the subject filter chosen by the planner
3. RETRIEVED         wide set (up to 20 chunks) and the corpora seen
4. RERANKED TOP-k    the chunks the model actually sees
5. ANSWER            the cited answer
6. CITATIONS         cited files. Prints a warning if a cited file was not in the context
```

### Use it from code

```python
from pipeline import ask

res = ask("How much severance do I get after 3 years?", "employee")
print(res["answer"])

res = ask(question, "manager",
          updated_after="2025-01-01",   # recency filter (optional)
          use_filter=True,              # subject planner on/off
          use_rerank=True,              # reranker on/off
          retrieve_n=20, top_k=4)
```

`ask()` returns: `question`, `audience`, `subjects`, `updated_after`, `retrieved` (wide set),
`contexts` (final top-k) and `answer`. The settings after `audience` are keyword-only.

---

## 5. Evaluate (`eval.py`)

### Test set: `data/eval_questions.jsonl`

There are 65 rows. Each row has this form:

```json
{"id": "SEV_3YR", "type": "single", "audience": "employee",
 "question": "...", "expect_refusal": false,
 "key_facts": ["..."], "expected_source": ["handbook/severance.md"],
 "updated_after": "2025-01-01"}
```

`updated_after` is optional. `type` is one of: `single`, `cross_source`, `access`, `unanswerable`, `off_topic`, `recency`.
Some `single` rows also have `"tags": ["exact_term"]` or `["paraphrase"]`.

Rules for writing rows:
- `expected_source` uses the `folder/file.md` format. It is `[]` exactly when `expect_refusal` is `true`.
- `key_facts` contains **only what the question asks for**. A fact that a correct, direct answer would leave out
  does not belong in the list.

### What is measured

| Metric | Measures | How |
|---|---|---|
| `recall` | Is the expected file in the final top-k? | Labels (`expected_source`), no LLM |
| `mrr` | How high is the first correct chunk? (1 / rank) | Labels, no LLM |
| `faithful` | Is the answer supported by the chunks? | LLM judge |
| `ctx_rel` | Are the chunks useful for the question? | LLM judge |
| `complete` | Does the answer contain the `key_facts`? | LLM judge |
| `refuse_ok` | Did refusal rows get refused? | Phrase match in `judges.refused()` |

### Which rows get which metrics

Each row is scored in one of two ways, depending on `expect_refusal`:

| Row kind | Types | Scored with | Console line |
|---|---|---|---|
| **Should be answered** (`expect_refusal: false`) | `single`, `cross_source`, most `recency` | `recall`, `mrr`, `faithful`, `ctx_rel`, `complete` | `rec=1.00 faith=1.00 ctx_rel=0.75 complete=0.67` |
| **Should be refused** (`expect_refusal: true`) | `access`, `unanswerable`, `off_topic`, stale `recency` rows | `refuse_ok` only | `refusal expected -> refused OK` / `ANSWERED (bad)` |

So some rows show `faith=` and some don't. This is intended:

- **faithful** checks that the answer's claims are supported by the chunks. A correct refusal makes no claims, so there's nothing to check.
- **complete** needs `key_facts`. Refusal rows have none, because the correct answer contains no facts.
- **ctx_rel** would mostly score unrelated chunks, which is expected when the topic doesn't exist or isn't visible to this user.
- **recall / mrr** need a correct file to look for. Refusal rows have `expected_source: []`, so there is none.

As a result, the summary averages are taken over **different subsets of rows**: the answer metrics over the
answerable rows (46 of the 65), and `refuse_ok` over the refusal rows (19). The detail log follows
the same split: answerable rows have `recall`, `mrr`, the judge scores and their `*_reason` fields, and refusal
rows have `refusal_ok`.

> **`faith= n/a` is different.** On an answerable row, `n/a` means the judge call failed after its retries. The
> line above it shows `! faithfulness failed for <id>: …`. That row is left out of the average. A few are
> fine, but many mean the averages cover fewer questions than you think.

### Configs

| Name | Subject filter | Rerank | Retrieve -> keep |
|---|---|---|---|
| `baseline` | - | - | top-k -> top-k |
| `+subject-filter` | yes | - | top-k -> top-k |
| `+rerank` | - | yes | retrieve-n -> top-k |
| `+subject-filter-and-rerank` | yes | yes | retrieve-n -> top-k |

Every config always applies the access filter, the `updated_after` recency filter (when a row has one)
and the `MIN_SCORE` floor.

### Run it

```bash
python eval.py <run-name> [options]
```

| Option | Default | Meaning |
|---|---|---|
| `<run-name>` | `run` | Name used in the results file. It's a plain word with **no dashes**: `eval.py baseline`, not `eval.py --baseline` |
| `--configs NAME [NAME ...]` | all 4 | Which configs to run |
| `--top-k N` | 5 | Chunks the model sees |
| `--retrieve-n N` | 20 | Wide retrieve size before reranking (rerank configs only) |
| `--min-score X` | 1.15 | Minimum k-NN `_score` for a chunk to be kept |
| `--prompt NAME` | `base` | Answer prompt variant: `base`, `calc`, `exceptions` (defined in `PROMPTS` in `eval.py`) |

Examples:

```bash
# Full baseline: 65 questions x 4 configs. About 1,300 Nova calls, several minutes.
python eval.py baseline

# Tuning: run only the default config (about 4x faster), changing ONE setting per run
python eval.py base       --configs +subject-filter-and-rerank

# fewer chunks should mean less noise, so ctx_rel may rise (MOON_PT had two off-topic sections).
# But a needed chunk might be cut, so completeness may fall, especially on cross-source questions.
python eval.py topk3      --configs +subject-filter-and-rerank --top-k 3

# the reranker has more to choose from, which may help cross-source questions where the second file wasn't in the first 20.
# It costs more per call.
python eval.py rn30       --configs +subject-filter-and-rerank --retrieve-n 30

# more filler chunks are removed, so refusals should be more reliable. The risk is losing real answers: MOON_PT's correct chunks score 1.19–1.31,
# so some of them fall below 1.20.
python eval.py floor120   --configs +subject-filter-and-rerank --min-score 1.20

# tests the fix for the 12-weeks-instead-of-10 severance mistake. Look at faithfulness on SEV_3YR and XSRC_LAYOFF_TEAM.
python eval.py calc       --configs +subject-filter-and-rerank --prompt calc
```

> On Windows PowerShell, quote config names that start with `+`, for example `--configs "+subject-filter-and-rerank"`.

### Always put the run name first

`--configs` doesn't know where its list ends. It keeps taking words until it reaches the next option that starts
with `--`, or the end of the command.

**Name first: works.**

```
python eval.py topk3 --configs +subject-filter-and-rerank
               -----           --------------------------
               name            the configs list
```

**Name last: goes wrong.**

```
python eval.py --configs +subject-filter-and-rerank topk3
                         --------------------------------
                         --configs takes BOTH words
```

In the second command, `--configs` also takes `topk3`, because nothing told it the list had ended. The eval
looks for a config called `topk3`, doesn't find one, and **ignores it without any warning**. Nothing is left to be
the run name, so the default `run` is used.

The eval still runs correctly, but the results file is called `…_run.jsonl` instead of `…_topk3.jsonl`. After a
few experiments you'd have several `_run` files and no way to tell which was which.

It's like saying *"bring me apples and pears and then call me Bob"* to someone who hears *"bring me apples,
pears and Bob"*. They find no fruit called Bob, quietly skip it, and never learn your name.

**How to avoid it:**
- Put the run name **first**, as in every example above: `python eval.py topk3 --configs …`
- Or make `eval.py` reject unknown config names by adding `choices=[c["name"] for c in CONFIGS]` to the
  `--configs` argument. Then the mistake stops the run with *"invalid choice: 'topk3'"* instead of passing silently.

### The run name is only a label

The program **never reads anything from the run name**. A name like `topk3` doesn't set top-k to 3. It only
looks related because it was chosen to describe the setting. The setting itself comes only from the option
`--top-k 3`.

```
python eval.py   topk3   --top-k   3
                 -----   -------   -
                   |        |      +-- the value for --top-k
                   |        +--------- an option (starts with --)
                   +------------------ a plain word with no dashes, so it is the run name
```

How the program sorts these words:

| Word on the command line | What the program does with it |
|---|---|
| `topk3` | Has no dashes, so it becomes the **run name**. It is only used in the results file name: `results/…_topk3.jsonl` |
| `--top-k 3` | Starts with `--top-k`, so it becomes the **top-k setting**. The model receives 3 chunks |

Inside `eval.py` these become two separate values, `args.name` and `args.top_k` (the dash in `--top-k` becomes
an underscore). `args.name` is used only for the file name and `args.top_k` only for the setting. They never touch.

**So the name and the setting can disagree, and nothing warns you:**

```
python eval.py topk3  --top-k 3   -> top-k 3, file …_topk3.jsonl
python eval.py hello  --top-k 3   -> top-k 3, file …_hello.jsonl    (same results, different label)
python eval.py topk3              -> top-k 5 (the default!), file …_topk3.jsonl
```

The last line is the dangerous one: the file is **named** top-k 3 but contains **top-k 5** results.

**Rule:** the name is a note to yourself. Choose it to describe the options, and always pass the option itself.

### Output

1. **One line per question**: `rec=… faith=… ctx_rel=… complete=…`, or `refused OK` / `ANSWERED (bad)`.
2. **A summary table** with one row per config.
3. **A detail log**: `results/<YYYYMMDD-HHMM>_<run-name>.jsonl`, one JSON line per question and config.
   Each line contains: `config`, `id`, `type`, `subjects`, `retrieved_sources`, `context_sources`,
   `expected_source`, `answer`, `recall`, `mrr`, each judge score and its `*_reason`, and `refusal_ok`.

`results/` is git-ignored. To keep a run as evidence, add it explicitly: `git add -f results/<file>`.

---

## 6. Read the results

### Read the summary metrics together

| Pattern | Problem is in |
|---|---|
| `recall` low | **Retrieval:** the file was never found, or the reranker dropped it |
| `recall` high, `mrr` low | **Ranking** |
| `recall` high, `complete` low | **Usually the answer step, but not always.** See the next section |
| `recall` high, `ctx_rel` low | **Too many chunks:** the right file was found, along with unhelpful sections |
| The same low score in every config | Probably **the test row** (for example `key_facts` that go beyond the question) |

### High recall but low completeness: what went wrong?

High recall means **the right file** reached the model. It does **not** mean the right **part** of that file did.
Recall only checks file names. A file is split into several chunks, and only some of them are retrieved.

So there are two different ways this can happen:

**A. The model had the fact but left it out of its answer.**

```
chunks the model saw:  [chunk with the fact] [chunk] [chunk] [chunk]
answer:                does not mention the fact
```

The search did its job and the **answer step** failed. Example: for MOON_PT, the chunk saying "side gigs
outside the industry are acceptable" was given to the model, but the model only answered "no".
**Fix:** the answer prompt (for example, tell it to include exceptions and what *is* allowed).

**B. The right file was found, but not the part of it that contains the fact.**

```
the file:              [section 1] [section 2] [section 3 <- the fact is here]
chunks the model saw:  [section 1] [section 2]        (section 3 never arrived)
answer:                cannot mention a fact it never saw
```

The search only **partly** worked, but recall still shows 1.0 because the file name matches.
**Fix:** retrieval (a larger top-k, a better rerank prompt, or different chunking).

**Two more possible causes**, where neither the search nor the model is at fault:

- **The test row asks for too much.** Its `key_facts` include something the question never asked about, so even
  a perfect answer scores low. Fix the test row.
- **The judge made a mistake.** The fact is in the answer, but the judge missed it. Re-run before changing anything.

**How to tell which one it is.** Open the row in the detail log and check in this order:

1. Read `completeness_reason`. Which fact does the judge say is missing?
2. Is that fact in the answer? If **yes**, the judge made a mistake.
3. Would a good answer to this exact question include that fact? If **no**, the test row asks for too much.
4. Was that fact in the chunks the model saw? If **yes**, it's case A (the answer step). If **no**, it's case B
   (the wrong part of the file was retrieved).

Step 4 needs the chunk text, and the detail log only stores file names (`context_sources`). To check it, look
the chunks up in the index, or re-run the question with `ask()` and read `res["contexts"]`.

### Inspect one question

```bash
python -c "import json,sys; [print(json.dumps(r, indent=2, ensure_ascii=False)) for r in map(json.loads, open(sys.argv[1], encoding='utf-8')) if r['id']==sys.argv[2] and r['config']==sys.argv[3]]" results/<file>.jsonl TERM_STEPS +rerank
```

Check the fields in this order:
1. `*_reason`: what the judge says is missing or unsupported.
2. `expected_source` vs `context_sources`: did the right file reach the model?
3. `retrieved_sources` vs `context_sources`: was the file found and then dropped by the reranker?
4. `answer`: does it actually contain what the judge says is missing? The judges make mistakes too.

### List every failure in a run

```bash
python -c "import json,sys; [print(f\"{r['config']:28} {r['id']:24} rec={r.get('recall')} complete={r.get('completeness')} refusal_ok={r.get('refusal_ok')}\") for r in map(json.loads, open(sys.argv[1], encoding='utf-8')) if r.get('refusal_ok') is False or r.get('recall')==0 or (r.get('completeness') or 1)<0.7]" results/<file>.jsonl
```

### Judge noise

A single LLM judge score can vary by about ±0.25 on identical input. Trust a difference only when it shows in the
**averages**, or for a **whole question type**, and preferably in two runs. Investigate any one-off score of 0.00
in the detail log before acting on it.

### Compare runs (`compare_runs.py`)

Each time you run `eval.py`, you get one results file. `compare_runs.py` puts several of those files side by side,
so you can see what one change did compared with your baseline.

**Two words used below:**
- A **run** is one execution of `eval.py`, which produces one results file in `results/`.
- A **row** is one line in that file: the result of **one question in one config**. A full 4-config run has
  65 × 4 = 260 rows; a run with `--configs +subject-filter-and-rerank` has 65.

**How to use it:**

```bash
python compare_runs.py BASELINE_FILE RUN_FILE [RUN_FILE ...]
```

The **first** file is the "before" (your baseline). Every other file is compared against it:

```bash
python compare_runs.py results/20261216-1632_baseline.jsonl results/*_base.jsonl results/*_topk4.jsonl results/*_calc.jsonl
```

| Option | Default | Meaning |
|---|---|---|
| `--config NAME` | `+subject-filter-and-rerank` | Which config to compare. A full baseline file has all four configs; tuning runs usually have only this one |
| `--threshold X` | `0.25` | How much one question's score must move to be listed in table 3 |

**What it prints:**

**1. Overall averages.** One line per run, and a "change vs baseline" line under each run after the first:

```
run                        n   recall      mrr    faith  ctx_rel complete   refuse
20261216-1632_baseline    65     0.99     1.00     1.00     0.90     0.95     1.00
topk4                     65     ...
  change vs baseline            -0.01        =    +0.03    ...
```

`=` means no real change, `+` means higher and `-` means lower.

**2. By question type.** The same numbers split into `single`, `cross_source`, `recency`, `access`,
`unanswerable` and `off_topic`, so you can see **which kind** of question a change helped. Answerable types show
recall, MRR and completeness; refusal types show the refusal rate.

**3. Questions that changed.** For each run after the baseline, the individual questions whose score moved by at
least the threshold, or whose refusal result flipped:

```
  calc vs baseline:
    SEV_3YR                    faith 0.00 -> 1.00
    N_ACCESS_SPOT_LIMIT        refused -> ANSWERED
```

- `refused -> ANSWERED` is the **dangerous** direction: after the change, the assistant answers something it
  should refuse. For an access question, that means an employee got manager-only information. Treat it as a
  reason to reject the change, even if the other scores went up.
- `answered -> refused` means a question that was wrongly answered before is now refused correctly. That's an
  improvement.

Use this table to check that a change helped the questions it was aimed at, and didn't break any others.

**The three functions behind the tables:**

Each table is printed by one function in `compare_runs.py`, and each answers a different question. Read them in
order, from the big picture down to single questions.

**`print_overall`: "Did the change help overall?"** (table 1)
- **What it shows:** one line per run with the average of every score, plus a "change vs baseline" line under
  each run after the first.
- **How it works:** it averages each score over all of a run's rows, skipping rows that don't have that score
  (refusal questions have no recall, for example).
- **Use it for:** a quick first look. Did anything move, and in which direction?
- **Limitation:** an average over 65 questions hides small effects. A change that fixes 3 questions barely moves it.

**`print_by_type`: "Which kind of question did it help or hurt?"** (table 2)
- **What it shows:** the same averages, split by question type.
- **How it works:** it groups each run's rows by their `type` field, then averages each group separately.
- **Use it for:** finding effects the overall average hides. A change might raise `cross_source` completeness
  while slightly lowering `single`, and the overall average would show almost nothing. It also answers the
  brief's question "which question types improve".

**`print_changed_questions`: "Which exact questions changed?"** (table 3)
- **What it shows:** for each run after the baseline, the questions whose score moved by at least the threshold,
  or whose refusal result flipped.
- **How it works:** it matches each question in the new run with the same question in the baseline (by `id`),
  compares every score, and lists the large differences and refusal flips.
- **Use it for:**
  - checking that a change fixed the questions it **targeted** (e.g. `calc` → SEV_3YR faith back to 1.00);
  - catching **side effects** on other questions;
  - catching **security regressions** (`refused -> ANSWERED`).
- **Then:** look up any listed question in the detail log to see *why* it changed.

| Function | Level | Question it answers |
|---|---|---|
| `print_overall` | Whole run | Did the change help overall? |
| `print_by_type` | Question type | Which kind of question did it help or hurt? |
| `print_changed_questions` | Single question | Which exact questions changed, and did anything break? |

Typical reading: table 1 shows that *something* moved, table 2 shows *where*, table 3 shows *which questions*,
and the detail log shows *why*.

**Built-in safety checks:**
- **Different question sets:** if the runs didn't use the same questions (for example an old 35-question run
  and the 65-question set), it prints a warning. The averages are then not directly comparable, because a change
  could come from the different questions rather than from the setting you changed. Table 3 still compares only
  the questions both runs share.
- **Same run name twice:** if two files have the same run name (for example two runs called `baseline`), it shows
  the full file names so you can tell the lines apart.
- **No rows for the config:** if a file has no rows for the chosen config, it stops with a clear message instead
  of crashing. Use `--config` to choose another config.

**Quick self-test:** compare the baseline with itself. Table 1 should show `=` everywhere, and table 3 should say
*"no question changed by that much"*:

```bash
python compare_runs.py results/20261216-1632_baseline.jsonl results/20261216-1632_baseline.jsonl
```

**Before trusting a result, measure the noise.** Run the baseline settings a second time
(`python eval.py base --configs +subject-filter-and-rerank`) and include it in the comparison. Nothing changed
between those two runs, so any difference between them is judge noise. A change from a tuning run is only
meaningful if it's clearly bigger than that. See `compare_decide_update.md` for the full compare, decide and
update process.

---

## 7. Improving ranking (MRR)

### Recall vs MRR

- **Recall** asks whether the right file is **anywhere** in the top-k.
- **MRR** asks **how high** it is: 1st place = 1.0, 2nd = 0.5, 3rd = 0.33, 5th = 0.2, missing = 0.

**High recall with low MRR** means the right file was found but ranked below similar-looking files. Example for
*"What is the title for level S4?"* (expected `titles-for-support.md`, top-k 5):

```
rank 1  titles-for-ops.md
rank 2  titles-for-QA.md
rank 3  titles-for-designers.md
rank 4  titles-for-programmers.md
rank 5  titles-for-support.md     <- recall 1.0, MRR 0.2
```

Low MRR matters even when the answer is correct. Models pay most attention to the first chunks, and lowering
top-k becomes risky: at `--top-k 3` the example above would lose the right file completely.

Typical causes in this corpus:

| Cause | Example |
|---|---|
| Several files that look alike | the five `titles-for-*.md` ladders |
| Summary files | `manager_playbook/README.md` repeats facts from other files ("Retrieval-Friendly Facts") |
| Exact codes and numbers | "S4", "USD 250", "QA5" carry little meaning in an embedding |
| Broad questions | many files are about equally close |

For cross-source rows, MRR only counts the **first** correct file found, so use Recall for those.

### Measure first

Check MRR **by type and tag** in the detail log, especially the configs **without** rerank. Improve ranking
only where the numbers show it's weak. The `exact_term` and `paraphrase` rows (3 each) are where ranking
changes will show. Over all 46 answerable rows, an improvement on 3 questions shrinks to about 0.05.

### What can improve it (from least to most effort)

**1. Use the reranker.** `baseline` and `+subject-filter` have no reranker, so low MRR there is expected.
Within the rerank configs:
- **Larger `--retrieve-n`** (e.g. 30): the reranker can only move up chunks that are in its input.
- **Improve the rerank prompt** (`RERANK_SYSTEM` in `rerank.py`), for example:
  - *"If the question contains an exact code, level, amount or name (e.g. S4, USD 250), a chunk that contains
    that exact term ranks above chunks that only discuss the topic."*
  - *"Prefer the chunk that directly answers over a summary or overview that mentions it."*

**2. Hybrid search (Exercise 3), best for exact terms.** BM25 matches the literal text "S4", which vector search
gives little weight to. Combine BM25 and k-NN results with reciprocal-rank fusion. Expect gains on `exact_term` rows.

**3. Query rewriting (Exercise 4), best for paraphrases.** *"a month off with pay to recharge"* shares almost
no words with *"sabbatical"*. Rewriting the question into document language improves the first search.
Expect gains on `paraphrase` rows.

**4. Help the chunks identify themselves.** `DocChunker` already adds the heading path. Two additions to try:
- Put the file's topic in the chunk prefix (e.g. `[Support titles] Titles for Support > …`), so similar ladder
  files are easier to tell apart.
- Use smaller chunks for list-like files such as the title ladders, so "S4" is the main content of its chunk.

Both need re-ingesting. Use a **separate index** for the experiment so the main one isn't overwritten.

**5. Reduce near-duplicates.** `manager_playbook/README.md` can win rank 1 over the real source. The answer is
still correct, but MRR drops because the label points to the original file. Either add README as an
alternative `expected_source` for those rows (a label fix), or exclude summary sections at ingest. Decide
based on which file you want cited.

**6. Subject filter.** Removes unrelated files before ranking. It's already in the default config, but it
can't separate files with the **same** subject, like the four title ladders.

### How to test

Change one thing per run, on the default config, and compare with the baseline:

```bash
python eval.py rn30     --configs +subject-filter-and-rerank --retrieve-n 30
python eval.py rr-exact --configs +subject-filter-and-rerank      # after changing RERANK_SYSTEM
```

Compare MRR for the `exact_term` and `paraphrase` rows in the two detail logs.

Suggested order: baseline (check MRR by tag) -> retrieve-n -> rerank prompt -> hybrid search and query
rewriting (Exercises 3 and 4) -> chunk changes last, because they need re-ingesting.

---

## 8. Typical workflow

```text
change chunking?  -> create_index.py -> ingest.py
change pipeline?  -> pipeline.py (check the demo looks right)
measure           -> eval.py <name> --configs +subject-filter-and-rerank [one changed option]
compare           -> compare_runs.py <baseline file> <new run file(s)>  (then the detail log for single questions)
keep or revert    -> record before/after in the report
```

## File map

| File | Role |
|---|---|
| `client.py` | AWS / OpenSearch clients, `embed_text()`, `INDEX_NAME`, `TOP_K` |
| `create_index.py` | Index mapping (k-NN + metadata fields) |
| `ingest.py` | Load documents -> chunk -> tag subjects -> embed -> index |
| `chunkers/` | Chunking strategies (`DocChunker` is the one in use) |
| `subjects.py` / `subjects.json` | Subject list and cached per-document tags |
| `planner.py` | `plan_subjects()`: Nova picks the subjects for a question |
| `retrieval.py` | Filters, `knn_search()` (with `MIN_SCORE`), `retrieve()`, `answer()` + `SYSTEM` prompt |
| `rerank.py` | Listwise Nova reranker |
| `pipeline.py` | `ask()`: the full pipeline, plus the end-to-end demo |
| `judges.py` | Faithfulness / context-relevance / completeness judges, `refused()` |
| `eval.py` | Eval harness: configs, metrics, summary table, detail log |
| `compare_runs.py` | Puts several eval runs side by side: overall, by question type, and questions that changed |
| `compare_decide_update.md` | Step-by-step guide to finishing Exercise 2: run, compare, decide, update, report |
| `EVALUATE.md` | Testing plan for the Exercise 2 experiments: noise check, runs, decision checklist, report table |
| `HYBRID_SEARCH.md` | Exercise 3 guide: hybrid search (BM25 + vector) with RRF, build steps, runs, what to watch for |
| `search.py` | Filter demos (retrieval only) |
| `data/eval_questions.jsonl` | Labeled test set |
| `results/` | Eval detail logs (git-ignored) |

# Example calls:
python eval.py topk4 --configs +subject-filter-and-rerank --top-k 4
python eval.py rn30  --configs +subject-filter-and-rerank --retrieve-n 30
python eval.py calc  --configs +subject-filter-and-rerank --prompt calc
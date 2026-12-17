# Testing plan: Exercise 2 experiments

This file is the step-by-step plan for the second part of Exercise 2: start from the baseline, improve the
pipeline **one change at a time**, and report what happened before and after each change.

- How to run the scripts: see [RUNNING.md](RUNNING.md).
- How to read and decide on the results: see [compare_decide_update.md](compare_decide_update.md).

---

## Ground rules

1. **Change one thing per run.** If two settings change at once, you can't tell which one caused the difference.
2. **Run only the default config** (`--configs +subject-filter-and-rerank`). The 4-config baseline is already
   done. Running all 4 configs again costs about 4× the LLM calls and tells you nothing new.
3. **Put the run name first**, before any options. `--configs` takes every word after it, so a name placed
   after it is read as a config name.
4. **Always compare against the same baseline**: `results/20261216-1632_baseline.jsonl`
   (65 questions × 4 configs, including `+subject-filter-and-rerank`).
5. **Run one experiment at a time.** Each run makes about 65 × 6 LLM calls (planner, rerank, answer, 3 judges).

> **Windows note:** PowerShell does not expand `*` for Python, so `results/*_base.jsonl` will not work there.
> Either type the full file name (for example `results/20261217-1010_base.jsonl`) or run the commands in Git Bash.

---

## Step 0: Clean up (optional)

Delete the broken partial run that the old run-name bug created:

```bash
rm results/20261217-0255_--configs.jsonl
```

---

## Step 1: Measure the judge noise

Run the default config again **without changing anything**, then compare it with the baseline:

```bash
python eval.py base --configs +subject-filter-and-rerank
python compare_runs.py results/20261216-1632_baseline.jsonl results/<timestamp>_base.jsonl
```

**Why:** nothing changed between these two runs, so every difference you see comes from the LLM judges
scoring the same answer differently. This gives you the **noise level**:

| What to write down | Expected size |
|---|---|
| Biggest change in an overall average (table 1) | about ±0.02 |
| Biggest change on a single question (table 3) | about ±0.25 |

Later, a change only counts as real if it is **bigger than this noise**. Don't skip this step: without it you
can't tell an improvement from luck.

---

## Step 2: Run the experiments (one change each)

| Run name | Command | What it changes | Why it might help | Watch these questions |
|---|---|---|---|---|
| `topk4` | `python eval.py topk4 --top-k 4 --configs +subject-filter-and-rerank` | 4 chunks to the answer instead of 5 | Less unrelated text, higher ctx_rel | `cross_source` recall and complete may drop |
| `topk6` | `python eval.py topk6 --top-k 6 --configs +subject-filter-and-rerank` | 6 chunks instead of 5 | More room for facts from a second file | `cross_source` recall and complete |
| `rn30` | `python eval.py rn30 --retrieve-n 30 --configs +subject-filter-and-rerank` | Reranker chooses from 30 chunks instead of 20 | Better chunks reach the top | `paraphrase`, `cross_source` |
| `calc` | `python eval.py calc --prompt calc --configs +subject-filter-and-rerank` | Answer prompt that works out arithmetic step by step | Fixes wrong totals (e.g. 12 weeks instead of 10/14) | `SEV_*` faith and complete |

You don't need all four. **Two or three experiments are enough for the report.** Pick the ones aimed at the
weaknesses the baseline showed: cross-source misses and arithmetic mistakes.

---

## Step 3: Compare

Put the baseline first, then the noise run, then the experiments:

```bash
python compare_runs.py results/20261216-1632_baseline.jsonl \
    results/<timestamp>_base.jsonl \
    results/<timestamp>_topk4.jsonl \
    results/<timestamp>_rn30.jsonl \
    results/<timestamp>_calc.jsonl
```

Read the output from the big picture down:

| Table | Question | What to look for |
|---|---|---|
| 1. Overall | Did anything move? | Changes bigger than the noise from Step 1 |
| 2. By type | Where did it move? | The type the change was aimed at (e.g. `cross_source` for `topk6`) |
| 3. Changed questions | Which questions moved? | The targeted questions, side effects, and any `refused -> ANSWERED` |
| Detail log | Why did it move? | `answer`, `context_sources` and the judge `*_reason` fields for that question |

To look at one question in the detail log:

```bash
grep '"id": "SEV_3YR"' results/<timestamp>_calc.jsonl
```

---

## Step 4: Decide

Keep a change only if **all** of these are true:

- [ ] The improvement is **bigger than the noise** measured in Step 1.
- [ ] **No refusal got worse.** Table 3 shows no `refused -> ANSWERED`, and `refuse` stays at 1.00.
- [ ] **No other question type got clearly worse** (table 2).
- [ ] The questions it was **aimed at** actually changed (table 3).

If a change is about equal to the baseline (within the noise), **don't keep it.** Simpler is better.

---

## Step 5: Update the defaults and run the final version

1. Put the kept changes into `eval.py` as the new defaults: `TOP_K`, `RETRIEVE_N_RERANK`, or the
   `--prompt` default.
2. Run all the kept changes **together** once, because two good changes don't always add up:

   ```bash
   python eval.py final --configs +subject-filter-and-rerank
   python compare_runs.py results/20261216-1632_baseline.jsonl results/<timestamp>_final.jsonl
   ```

3. Check that the final run is still better than the baseline and has no refusal regressions.

---

## Step 6: Write the report

Fill in this table (numbers from table 1 of `compare_runs.py`):

| Run | recall | mrr | faith | ctx_rel | complete | refuse | Kept? | Why |
|---|---|---|---|---|---|---|---|---|
| baseline (filter+rerank) | 0.99 | 1.00 | 1.00 | 0.90 | 0.95 | 1.00 | - | starting point |
| base (noise check) | | | | | | | - | same settings, measures judge noise |
| topk4 | | | | | | | | |
| rn30 | | | | | | | | |
| calc | | | | | | | | |
| final | | | | | | | - | kept changes combined |

Then write a few sentences on each of these:

1. **What each change did:** which question types improved or got worse (table 2), with one or two example
   questions (table 3).
2. **What you kept and why:** the change, how much it beat the noise, and that there were no refusal regressions.
3. **Where labeled metrics and ctx_rel agree or disagree** (the brief asks for this):
   - *Agree:* recall/MRR high and ctx_rel high. The right file was found and the chunks are on topic.
   - *Disagree, recall high but ctx_rel low:* the right file is in the top-k, but extra chunks from other
     files lower the ctx_rel score (e.g. `topk6`).
   - *Disagree, recall high but complete low:* the right file was found but not the chunk with the needed
     fact, or the model made a mistake using it (e.g. the severance arithmetic).
   - *Not covered by recall:* refusal questions have no expected file, so only `refuse` measures them.

---

## Results (first round, 2026-12-17)

Runs compared (all with `--configs +subject-filter-and-rerank`):

| Run | File | Change |
|---|---|---|
| baseline | `results/20261216-1632_baseline.jsonl` | defaults: top_k 5, retrieve_n 20, base prompt |
| base | `results/20261217-0643_base.jsonl` | nothing (noise check) |
| topk4 | `results/20261217-0654_topk4.jsonl` | `--top-k 4` (**not yet included in the comparison**) |
| topk6 | `results/20261217-0701_topk6.jsonl` | `--top-k 6` |
| rn30 | `results/20261217-0714_rn30.jsonl` | `--retrieve-n 30` |
| calc | `results/20261217-0725_calc.jsonl` | `--prompt calc` |

### Overall numbers (table 1)

| Run | recall | mrr | faith | ctx_rel | complete | refuse | Kept? |
|---|---|---|---|---|---|---|---|
| baseline | 0.99 | 1.00 | 1.00 | 0.90 | 0.95 | 1.00 | - |
| base (noise) | 0.99 | 1.00 | 1.00 | 0.90 | 0.96 | 1.00 | - |
| topk6 | 0.99 | 1.00 | 1.00 | 0.90 | 0.93 | 1.00 | no |
| rn30 | 0.99 | 1.00 | 1.00 | 0.93 | 0.95 | **0.95** | no |
| calc | 0.99 | 1.00 | 1.00 | 0.91 | 0.95 | 1.00 | no |

### Summary: none of the changes is worth keeping

Recall and MRR are identical in every run, so **retrieval didn't change**. Every difference is in the answer step
or in how the judges scored it. None of the changes beat the noise without a side effect, so **the defaults
stay as they are**. That is a valid result: the pipeline was already near its limit on this test set.

### Noise (`base` vs `baseline`)

- **Averages:** moved by up to 0.01 (complete).
- **Single questions:** moved by up to 0.25 (L6_DECISION_RECORD went from 0.75 to 1.00).
- **L6_DECISION_RECORD** shows the same +0.25 in **all four** runs. It's a judge that swings on this question,
  not an effect of any change, so ignore it everywhere.
- **Rule from this:** an average change has to be clearly bigger than about ±0.02 before it means anything.

### `topk6`: rejected

- **Overall:** complete −0.02, which is at the noise level.
- **Recency got worse:** 0.93 → 0.73. That's mostly one question, BOUNDARIES_PARTIAL, whose complete score
  went from 0.80 to 0.00.
- **Why:** all six chunks still came from `boundaries.md`. The extra chunk held conversation scripts, and the
  model built its answer around those. It dropped the required facts: managers aren't therapists, the limits of
  confidentiality, when to involve People Ops. **More context changed what the model focused on, not what it knew.**
- **MOON_PT** also lost relevance (ctx_rel 0.50 → 0.00), because the extra chunk was off-topic.
- **Cross-source:** complete 0.93 → 0.95, but that's within the noise. The thing topk6 was meant to help didn't
  measurably improve.

### `rn30`: rejected (refusal regression)

- **The good part:** ctx_rel +0.02 and cross_source complete 0.98, which is the best of any run. It's a real
  hint that a bigger pool helps cross-source questions.
- **The deal-breaker:** N_ACCESS_PERF_STATES went `refused -> ANSWERED`. An employee asked for the manager-only
  "four performance states", and the model made up four states ("increasing judgment, scope…") from
  `making-a-career.md`. That's a **hallucination and a refusal failure together**.
- **Caveat (now answered):** the context *files* were identical to the baseline, because the log stores only
  file names, not which chunks were picked. A hand re-run showed the reranker picked a different chunk from the
  same file, and the flip repeats every time. See "The rn30 hallucination: cause and fix" below.
- **Two questions got worse:** TERM_STEPS (complete 1.00 → 0.60) and MOON_PT_RECENT (complete 1.00 → 0.67).

### The rn30 hallucination: cause and fix

**Short version:** `rn30` didn't create the problem; it exposed one that's already in the pipeline. With
`retrieve_n 20` the answer is correct only because the misleading chunk happens not to be picked.

#### How the problem was found (investigation flow)

```
 1. compare_runs.py table 1      rn30 refuse 1.00 -> 0.95             "something broke"
            │
 2. table 2 (by type)            access 1.00 -> 0.88                  "it's an access question"
            │
 3. table 3 (changed questions)  N_ACCESS_PERF_STATES                 "this exact question"
            │                    refused -> ANSWERED
            │
 4. detail log (both runs)       same audience, same subjects,        "retrieval looks the same,
            │                    same context FILES; answer differs    but the answer isn't"
            │
 5. re-run by hand, 2× each      rn=20 refuses both times,            "not random: rn30
            │                    rn=30 hallucinates both times         causes it every time"
            │
 6. print the chunks             rn=30 swaps one chunk for            "a different chunk
            │                    "Growth Philosophy"                   from the same file"
            │
 7. read that chunk              "judgment, scope, and trust"         "the model stretched a
            │                    (3 items, question asks for 4)        3-item list to fit"
            │
 8. find the root cause          question assumes a list exists;      "false-premise question,
            │                    prompt doesn't forbid relabeling      not an rn30 bug"
            │
 9. try a fix by hand            stricter prompt, rn=30: refuses ✓    "fix works on this case"
            │                    control question still answered ✓
            │
10. plan the full test           run strict + rn30-strict on all 65   "check it doesn't cause
                                 questions, compare                    over-refusal"
```

**Each step in plain English:**

1. **Table 1 shows something broke.** `rn30` was the only run where `refuse` dropped (1.00 → 0.95). A refusal
   drop is a security problem, so it gets checked first, before any good news.
2. **Table 2 narrows it to a question type.** Only `access` dropped (1.00 → 0.88, so 1 of 8 questions).
   `unanswerable` and `off_topic` stayed at 1.00.
3. **Table 3 names the question:** `N_ACCESS_PERF_STATES refused -> ANSWERED`.
4. **The detail log compares the two runs on that question.**

   ```bash
   grep '"id": "N_ACCESS_PERF_STATES"' results/20261216-1632_baseline.jsonl
   grep '"id": "N_ACCESS_PERF_STATES"' results/20261217-0714_rn30.jsonl
   ```

   Same audience (`employee`), same subjects, same context **files**. Only the answer differs. The log stores
   file names, not which chunk was picked, so it can't say whether the chunks were the same. The log alone
   can't explain it.
5. **Re-run the question by hand, twice per setting,** to tell a random swing from a real effect:

   ```python
   from pipeline import ask
   q = "What are the four performance states managers use to describe how I'm doing?"
   for rn in (20, 30):
       for _ in range(2):
           r = ask(q, "employee", subjects=["performance_and_feedback"], retrieve_n=rn, top_k=5)
           print(rn, r["answer"][:100])
   ```

   With 20 candidates it refused both times; with 30 it made up an answer both times. So it isn't random, and
   rn30 causes it.
6. **Print the chunks, not just the files** (`c["source"]` and the first line of `c["text"]` for each context).
   One chunk differs: with 30 candidates, the reranker picks "Growth Philosophy" in place of "Promotion Packet
   Contents". Both are from `making-a-career.md`, which is why the file list looked the same.
7. **Read that chunk** in `data/handbook/making-a-career.md`: "increasing judgment, scope, and trust". The
   answer used exactly these words, plus a made-up fourth item ("impact").
8. **Find the root cause.** The access filter worked (the real states are manager-only and were hidden). The
   problem is that the question assumes a "four-item list" exists, and nothing in the prompt stops the model
   from relabeling a different list to fit. That means **the prompt needs fixing, not rn30**.
9. **Try a fix by hand before changing any files.** Add the stricter rule to `retrieval.SYSTEM` in memory only
   and run it again: the bad question is now refused, and a normal control question (severance) is still
   answered. Testing a control question matters: a fix that makes the model refuse everything would also
   "pass" the bad question.
10. **Plan the full test.** One question passing isn't enough; the rule could cause over-refusal elsewhere. So
    it goes through the normal process: one run per setting on all 65 questions, then `compare_runs.py`.

**General lesson:** go from the big picture to one question (tables 1 → 2 → 3 → detail log). When the log
doesn't explain it, **reproduce by hand** and print more than the log keeps. Then **test a fix on the bad case
and on a control case** before running the full eval.

#### Reproduction details

The question was run twice with each setting:

| retrieve_n | Chunks picked | Answer |
|---|---|---|
| 20 | Performance Conversations ×2, Calibration, Promotion Packet, D4 Designer | "I don't have that information." (both tries) |
| 30 | the same, but **Growth Philosophy** replaces Promotion Packet | made-up "four performance states" (both tries) |

It happens every time, so it isn't luck. The new chunk (`data/handbook/making-a-career.md`, line 11) says:

> "A career at NovaOps is built through increasing **judgment, scope, and trust**."

**Cause: the question's false premise.** The question asks for "the **four** performance states". The real
states are in the manager playbook, and the access filter correctly hides them from employees, so that part
worked. The model found a list of **three** growth themes, called them "performance states", and **made up a
fourth** ("impact") to reach four. Every claim cited a real file, so nothing on the surface looks wrong.

**Why using retrieve_n 20 doesn't fix it:** any question with a built-in assumption ("the five steps",
"the three tiers") whose words match some unrelated list could trigger the same thing. The smaller pool only
hides it for this one question.

**Fix: a stricter answer prompt.** One extra rule, tested by hand (no files changed):

> *"If the question assumes something the context does not state, such as a named list, a specific number of
> items, or a term the context never uses, reply exactly: I don't have that information. Never rename, merge
> or extend other content from the context to fit the question."*

Results with `retrieve_n 30`:
- **The bad question:** refused correctly, both tries ("…does not explicitly list or describe four performance
  states").
- **A normal question** (severance after 3 years): still answered correctly with citations.
- The model adds an explanation after "I don't have that information". That's fine, because `refused()` in
  `judges.py` searches for the phrase anywhere in the answer.

**How to test it properly.** The risk is the opposite problem: the model starts refusing questions it should
answer, and completeness drops. So test it on all 65 questions with both pool sizes:

1. Add this entry to `PROMPTS` in `eval.py`:

   ```python
   "strict": retrieval.SYSTEM + (
       " If the question assumes something the context does not state - such as a named list, "
       "a specific number of items, or a term the context never uses - reply exactly: "
       "I don't have that information. Never rename, merge or extend other content from the "
       "context to fit the question."
   ),
   ```

2. Run both:

   ```bash
   python eval.py strict --prompt strict --configs +subject-filter-and-rerank
   python eval.py rn30-strict --retrieve-n 30 --prompt strict --configs +subject-filter-and-rerank
   ```

3. Compare them with the baseline and `rn30`:

   ```bash
   python compare_runs.py results/20261216-1632_baseline.jsonl results/20261217-0714_rn30.jsonl \
       results/<timestamp>_strict.jsonl results/<timestamp>_rn30-strict.jsonl
   ```

**How to decide:**
- **Keep `strict`** if refuse stays at 1.00 and complete doesn't drop by more than the noise (about 0.02).
- **If `rn30-strict` keeps rn30's cross-source gain** (complete 0.98) without the refusal failure, that's the
  improvement to report: **"rn30 needed a stricter prompt to be safe."**

### Second round: `strict` and `rn30-strict`

Runs: `results/20261217-0839_strict.jsonl` (`--prompt strict`) and `results/20261217-0929_rn30-strict.jsonl`
(`--retrieve-n 30 --prompt strict`), both with `--configs +subject-filter-and-rerank`.

| Run | ctx_rel | complete | refuse | Change from baseline |
|---|---|---|---|---|
| baseline | 0.90 | 0.95 | 1.00 | - |
| rn30 | 0.93 | 0.95 | **0.95** | refusal failure |
| strict | 0.90 | **0.92** | 1.00 | complete −0.03, recency 0.93 → **0.68** |
| rn30-strict | 0.92 | 0.94 | **1.00** | refusal failure fixed, complete −0.01 (noise) |

**What worked:**
- **The hallucination is fixed.** `rn30-strict` refuses N_ACCESS_PERF_STATES, and `refuse` is back to 1.00 for
  all types.
- **No over-refusal.** Every question that should be answered was checked: none was refused in either strict
  run. A first check did flag three answers, but they were false alarms. They contain phrases like "not provided"
  inside normal answers. For example, N_PARA_OLD_COMPUTER says "the purchase date… is not provided in the
  context" and then answers fully.

**What it cost:**
- **MOON_PT and MOON_PT_RECENT** (complete 1.00 → 0.67) are **a real side effect, not noise**. Both strict runs
  wrote nearly identical answers, and both left out the same exception: "occasional side gigs outside our
  industry can be acceptable". The strict rule makes the model more careful, so it states the ban and drops the
  "what IS allowed" part. This is exactly what the `exceptions` prompt was written for.
- **BOUNDARIES_PARTIAL** scored 0.00 in `strict` and 1.00 in `rn30-strict`, and 0.00 in `topk6` earlier. It
  swings between extremes depending on which chunk leads the context. Treat it as an **unstable question**, not
  evidence about the prompt.
- **TERM_STEPS** (1.00 → 0.60) happens in both `rn30` and `rn30-strict`, so **the bigger pool causes it**, not
  the prompt.

**rn30's cross-source gain didn't hold up.** `rn30` alone scored 0.98 on cross_source. With strict it's 0.95,
the same as the `base` noise run. So the 0.98 was most likely noise. That leaves no measured benefit from rn30,
and one repeatable regression (TERM_STEPS).

**Decision:**
- **Keep the defaults** (rn 20, base prompt) for now.
- **`strict` alone:** completeness drops 0.03, which is beyond the noise. On this test set it adds no safety at
  rn 20, because the baseline already refused N_ACCESS_PERF_STATES.
- **`rn30-strict`:** safe again, but no better than the baseline.

**For the report:** the bigger pool exposed a false-premise hallucination. A stricter prompt fixed it, but the
answers became more careful and dropped allowed exceptions. That's a clear **safety-vs-completeness trade-off**
you can show with numbers.

### Third round (to run): `strict-exc`

**Idea:** combine the two prompt rules, so the model refuses false premises **and** still includes what IS
allowed. It's already in `eval.py`: the rules are named constants (`STRICT_RULE`, `EXCEPTIONS_RULE`), and
`PROMPTS["strict-exc"]` joins both.

```bash
python eval.py strict-exc --prompt strict-exc --configs +subject-filter-and-rerank
python compare_runs.py results/20261216-1632_baseline.jsonl results/20261217-0839_strict.jsonl \
    results/<timestamp>_strict-exc.jsonl
```

**How to decide:**
- **Keep it** if MOON_PT and MOON_PT_RECENT go back to 1.00, refuse stays at 1.00, and the overall completeness
  is within the noise of the baseline (about 0.02). Then it's safer than the baseline at almost no cost, and
  should become the default `--prompt`.
- **Optional extra check:** run it with `--retrieve-n 30` as well, to confirm N_ACCESS_PERF_STATES is still
  refused when the misleading chunk is in the context.

### `calc`: rejected (nothing to fix)

- **No change** beyond the noise, and faith was already 1.00.
- **Why:** the arithmetic mistakes found earlier (12 weeks instead of 10/14) were in the *other* configs. In
  filter+rerank there was nothing for `calc` to fix.
- **XSRC_SEV_TERM** (complete 1.00 → 0.75) is judge noise. The answer still gives the correct 8 weeks, and the
  judge says it "omits" that the manager delivers the conversation, but the answer does include it
  ("Schedule and Deliver the Conversation").

### Notes for the report

1. **The faith judge misses hallucinations on refusal questions.** The made-up answer to N_ACCESS_PERF_STATES
   didn't lower faith (still 1.00), because refusal rows aren't scored on faith. Only `refuse` caught it. This is
   a good example for the brief's "where metrics agree or disagree" section.
2. **`topk4` isn't in the comparison yet.** Add `results/20261217-0654_topk4.jsonl` to the `compare_runs.py`
   command and include it in the table above.

### Next steps

- [x] ~~Re-run `rn30` once to see whether the refusal flip repeats.~~ Done by hand: it repeats every time.
      See "The rn30 hallucination: cause and fix" above.
- [x] **Add the `strict` prompt** to `PROMPTS` in `eval.py`, run `strict` and `rn30-strict`, and compare them.
      See "Second round" above.
- [ ] **Run `strict-exc`** and compare it (see "Third round" above).
- [ ] **Add `topk4`** to the comparison and the table above.
- [ ] **Write the decision in the report:** keep the defaults (top_k 5, retrieve_n 20, base prompt), with one
      reason per rejected change, as above.
- [ ] **Optional, a stronger test for `calc`:** run it on the `baseline` config, where the arithmetic mistakes
      actually happened, and compare that config:

  ```bash
  python eval.py calc-baseline --prompt calc --configs baseline
  python compare_runs.py results/20261216-1632_baseline.jsonl results/<timestamp>_calc-baseline.jsonl --config baseline
  ```

---

## Checklist

- [ ] Step 0: deleted the broken `--configs` results file
- [x] Step 1: noise run done, noise level written down
- [x] Step 2: 2–3 experiments run
- [x] Step 3: compared with `compare_runs.py`
- [x] Step 4: decided what to keep (nothing; defaults stay, pending the rn30 re-run)
- [ ] Step 5: defaults updated and final run done
- [ ] Step 6: report written

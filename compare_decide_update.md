# Compare, decide, update: finishing Exercise 2

After the baseline, Exercise 2 asks you to **change one setting at a time, measure it, and keep only what
helps**. This file explains how to do that with `compare_runs.py`:

```
1. Run      one eval per change (plus a noise check)
2. Compare  put the runs side by side with compare_runs.py
3. Decide   keep or revert each change
4. Update   make the winning settings the new defaults
5. Report   write down what you found
```

---

## 1. Run

Your **"before"** is the `+subject-filter-and-rerank` rows of the 65-question baseline,
`results/20261216-1632_baseline.jsonl`. That run used top-k 5, retrieve-n 20 and the base prompt.

Each experiment changes **exactly one** of those settings:

```
python eval.py topk4 --configs +subject-filter-and-rerank --top-k 4
python eval.py rn30  --configs +subject-filter-and-rerank --retrieve-n 30
python eval.py calc  --configs +subject-filter-and-rerank --prompt calc
```

**Also run a noise check.** It uses the same settings as the baseline, so it changes nothing on purpose:

```
python eval.py base --configs +subject-filter-and-rerank
```

Since nothing changed, any difference between `base` and the baseline is **judge noise**. That tells you how
big a difference must be before you can trust it. For example, if `base` differs from the baseline by 0.02 in
completeness, an improvement of 0.02 from `calc` means nothing, while 0.06 probably means something.

> Put the run name **first** (`eval.py topk4 --configs …`), and always pass the option itself. The name is
> only a label: `topk4` alone does not set top-k to 4. See `RUNNING.md`, section 5.

---

## 2. Compare with `compare_runs.py`

```
python compare_runs.py BASELINE_FILE RUN_FILE [RUN_FILE ...]
```

The **first** file is the "before", and every other file is compared against it:

```
python compare_runs.py results/20261216-1632_baseline.jsonl results/*_base.jsonl results/*_topk4.jsonl results/*_rn30.jsonl results/*_calc.jsonl
```

| Option | Default | Meaning |
|---|---|---|
| `--config NAME` | `+subject-filter-and-rerank` | Which config to compare. The baseline file has all four; the experiment files have only this one |
| `--threshold X` | `0.25` | How much one question's score must move to be listed in table 3 |

### What it prints

**Table 1, overall averages.** One row per run, with a "change vs baseline" row under each experiment:

```
run                        n   recall      mrr    faith  ctx_rel complete   refuse
20261216-1632_baseline    65     0.99     1.00     1.00     0.90     0.95     1.00
topk4                     65     ...
  change vs baseline            -0.01        =    +0.03    ...
```

`=` means no real change, `+` means higher and `-` means lower.

**Table 2, by question type.** The same numbers split into `single`, `cross_source`, `recency`, `access`,
`unanswerable` and `off_topic`. This shows **which kind** of question a change helped. Answerable types show
recall, MRR and completeness; refusal types show the refusal rate.

**Table 3, questions that changed.** For each experiment, the individual questions whose score moved by at
least 0.25, or whose refusal flipped:

```
  calc vs base:
    SEV_3YR                    faith 0.00 -> 1.00
    N_ACCESS_SPOT_LIMIT        refused -> ANSWERED
```

Use this table to check that a change helped the questions it was aimed at, and didn't break others.

### Built-in safety checks

- **Different question sets.** If the runs didn't use the same questions (e.g. an old 35-question run and the
  65-question set), it warns that the averages are not directly comparable. A change in the average could then
  come from the different questions, not from the setting you changed. Table 3 still compares only the
  questions both runs share.
- **Same run name twice.** If two files have the same name (e.g. two runs called `baseline`), it shows the full
  file names so you can tell them apart.
- **No lines for the config.** If a file has no lines for the chosen config, it stops with a clear message
  instead of crashing.

### How the script is organized

| Part | What it does |
|---|---|
| `load_run()` | Reads one results file and keeps only the lines for the chosen config |
| `value()`, `average()` | Get a score from a question's line and average it, skipping questions that don't have that score (refusal questions have no recall, for example) |
| `print_overall()` | Table 1 |
| `print_by_type()` | Table 2 |
| `print_changed_questions()` | Table 3 |
| `main()` | Reads the command line, loads the files, runs the checks and prints the tables |

---

## 3. Decide

Averages over 65 questions hide small effects, so look at the questions each change is **meant** to affect:

| Run | What to look at | Keep it if… |
|---|---|---|
| **topk4** | `ctx_rel` overall; completeness on **cross_source** questions | ctx_rel goes up and cross-source completeness doesn't drop |
| **rn30** | recall on **cross_source** questions (e.g. XSRC_E3_PROMO, N_XSRC_REMOTE_NEWHIRE) | cross-source recall goes up with no loss elsewhere |
| **calc** | faithfulness on the severance questions: **SEV_3YR, XSRC_LAYOFF_TEAM, XSRC_SEV_TERM** | no wrong week counts, and refusals still pass |

For `calc`, the wrong severance totals didn't happen in every run. Open the detail log and check the number
in each severance answer (10, 14 or 8 weeks), rather than relying only on the average.

**Rules for deciding:**

- **Keep** a change if it helps by **more than the noise** you measured with `base`, and doesn't break refusals.
- **Revert** it otherwise. "No effect" is a valid result, and worth reporting.
- **Refusals matter most.** A change that raises completeness but lets an access question through
  (`refused -> ANSWERED` in table 3) is a security problem, not an improvement.
- **Judge noise:** one judge score can move by about 0.25 on identical input. Trust a change when it shows in
  the averages or for a whole question type, not because one question moved.

**If two or more changes help, test them together once**, because changes that help on their own can
interfere when combined:

```
python eval.py combined --configs +subject-filter-and-rerank --top-k 4 --prompt calc
python compare_runs.py results/20261216-1632_baseline.jsonl results/*_combined.jsonl
```

---

## 4. Update the defaults

Once you've decided, make the winning settings the defaults, so the demo, the final project and future evals
all use them:

| Setting | Where to change it |
|---|---|
| top-k | `top_k=` default in `ask()` in `pipeline.py` (currently 4), and `TOP_K` in `eval.py` (currently 5) |
| retrieve-n | `retrieve_n=` default in `ask()` in `pipeline.py`, and `RETRIEVE_N_RERANK` in `eval.py` |
| min score | `MIN_SCORE` in `retrieval.py` |
| answer prompt | `SYSTEM` in `retrieval.py`: copy in the wording of the winning `PROMPTS` entry from `eval.py` |

After updating, run the full comparison once more (all 4 configs) as your **final** result:

```
python eval.py final
python compare_runs.py results/20261216-1632_baseline.jsonl results/*_final.jsonl
```

This confirms that the new defaults work, and that `+subject-filter-and-rerank` is still the best config.

> `pipeline.py` uses top-k 4 while `eval.py` uses 5. Make them the same, so the eval measures exactly what the
> demo and the final project run.

---

## 5. Report

The Exercise 2 section of the report should include:

1. **Test set:** 65 questions, the six types and their counts, how the labels were checked, and the
   `key_facts` correction (facts must match what the question asks).
2. **Baseline table:** all four configs, and why `+subject-filter-and-rerank` became the default (it was the
   only config with perfect refusals).
3. **Before/after table:** from table 1 of `compare_runs.py`, including the `base` noise row.
4. **The lever that helped,** named in one sentence. For example: *"Adding the calculation rule removed the
   wrong severance totals; top-k 4 raised ctx_rel without losing cross-source facts."*
5. **Where Recall/MRR and ctx_rel agree or disagree,** using examples from your runs:
   - **Agree:** XSRC_E3_PROMO without rerank had recall 0.5 and lower completeness, so both show that
     retrieval missed a file.
   - **Disagree:** MOON_PT had recall 1.0 and MRR 1.0 but ctx_rel 0.50–0.75. The right file was found, but
     with unhelpful sections, and Recall can't see that.
   - **Disagree:** ONE21_CADENCE. The fact is in five files but the label names one, so Recall can be 0 for a
     correct answer that came from `onboarding.md`. The label is too narrow.
6. **Limitations:** judge noise, few questions in some types, and retrieval that was already near the
   maximum, which leaves little room for retrieval changes to show an effect.

Keep the results files you cite in the report: `results/` is git-ignored, so add them explicitly with
`git add -f results/<file>`.

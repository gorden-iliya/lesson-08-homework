# Exercise 3: Hybrid search (BM25 + vector) with RRF

This file explains, in plain English, what Exercise 3 asks for, how hybrid search works, and the steps to build
and test it.

- How to run the scripts: see [RUNNING.md](RUNNING.md).
- How the Exercise 2 experiments were run and judged: see [EVALUATE.md](EVALUATE.md).

---

## What the exercise asks for

From the homework brief (README.md, section 3):

1. Run each question as **two searches**:
   - a **BM25 keyword search** (`match` on the `text` field), top 20;
   - the existing **k-NN vector search**, top 20.
2. **Merge** the two result lists with **reciprocal-rank fusion (RRF)**.
3. Keep the **audience (access) filter on both** searches.
4. Run the Exercise 2 eval harness on the hybrid retriever and report **which question types improve**.

---

## Why hybrid search?

The two kinds of search are good at different things:

| Search | How it finds chunks | Good at | Bad at |
|---|---|---|---|
| **Vector (k-NN)** | Compares the *meaning* of the question with the meaning of each chunk | Questions in different words from the document ("my computer is old" → "laptop refresh cycle") | Exact terms: codes, levels, amounts, names ("S4", "D4", "USD 500") |
| **BM25 (keyword)** | Counts which *words* of the question appear in each chunk, giving rare words more weight | Exact terms: "S4" appears in only a few chunks, so it scores very high | Questions with different words from the document |

A vector embedding treats "S4" and "S3" as almost the same thing, because they *mean* almost the same thing.
BM25 sees them as completely different words. Hybrid search runs both and combines them, so each one covers the
other's weak spot.

---

## No re-indexing needed

In `create_index.py`, the `text` field is already mapped as `"type": "text"`. That means OpenSearch already
keeps a keyword index of every chunk, which is what BM25 needs. **Hybrid search is a code change only.** You don't
need to recreate the index or ingest again.

---

## How RRF works

The problem: the two searches give scores on **different scales**. A BM25 score might be 12.4, a k-NN score
might be 1.45. You can't add them or compare them directly.

RRF's solution: **ignore the scores and use only each chunk's position (rank) in each list.**

Each chunk gets points from every list it appears in:

```
RRF score = 1 / (60 + rank in BM25 list)  +  1 / (60 + rank in k-NN list)
```

- **Rank 1 is the best.** The higher a chunk ranks, the more points it gets.
- **A chunk in both lists** collects points twice, so it rises to the top. That's the main idea: if both searches
  agree a chunk is good, it probably is.
- **A chunk in only one list** still gets points from that list, so neither search can veto the other.
- **60** is the standard constant from the original RRF paper. It keeps the difference between rank 1 and rank 2
  small, so one list's #1 doesn't outweigh everything else.

**Example:**

| Chunk | BM25 rank | k-NN rank | RRF score | Final order |
|---|---|---|---|---|
| A | 1 | 3 | 1/61 + 1/63 = 0.0323 | 1st |
| B | - | 1 | 1/61 = 0.0164 | 2nd |
| C | 2 | - | 1/62 = 0.0161 | 3rd |

A ranks first even though neither search put it at the very top by a wide margin, because **both** searches found it.

**Why merge in Python and not in OpenSearch?** OpenSearch has a built-in hybrid query, but it needs a "search
pipeline". OpenSearch Serverless may not support that, and the brief only asks for a simple rank merge. Doing it
in Python is about 10 lines and works everywhere.

---

## Step 1: Add hybrid search to `retrieval.py`

Add these next to `knn_search`:

```python
RRF_K = 60              # the standard RRF constant
SEARCH_MODE = "knn"     # "knn" or "hybrid"; eval.py sets this, the same way it sets MIN_SCORE


def bm25_search(client, query, audience, subjects=None, top_k=TOP_K, updated_after=None):
    """Keyword search on the chunk text, with the same filters as the vector search."""
    match = {"match": {"text": query}}
    filt = build_filter(audience, subjects, updated_after)       # access + subject + recency filters
    q = {"bool": {"must": [match], "filter": [filt]}} if filt else match
    body = {"size": top_k, "query": q,
            "_source": ["text", "source", "corpus", "audience", "subjects", "last_updated"]}
    return client.search(index=INDEX_NAME, body=body)["hits"]["hits"]


def rrf_fuse(*ranked_lists, top_k):
    """Merge several ranked hit lists by rank position (reciprocal-rank fusion)."""
    scores, docs = {}, {}
    for hits in ranked_lists:
        for rank, h in enumerate(hits, start=1):                 # rank 1 = best
            scores[h["_id"]] = scores.get(h["_id"], 0) + 1 / (RRF_K + rank)
            docs[h["_id"]] = h
    best = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [docs[i] for i in best]


def hybrid_search(client, query, audience, subjects=None, top_k=TOP_K, updated_after=None, n=20):
    """Run vector and keyword search (top n each), then merge them with RRF."""
    vec = knn_search(client, query, audience, subjects, n, updated_after)
    kw = bm25_search(client, query, audience, subjects, n, updated_after)
    return rrf_fuse(vec, kw, top_k=top_k)
```

Then make `retrieve()` choose the search mode:

```python
def retrieve(client, query, audience, subjects=None, top_k=TOP_K, updated_after=None):
    search = hybrid_search if SEARCH_MODE == "hybrid" else knn_search
    return [hit["_source"] for hit in search(client, query, audience, subjects, top_k, updated_after)]
```

**What each piece does:**

- **`bm25_search`:** a normal OpenSearch keyword query. The `bool` query means "must match the words, **and** must
  pass the filters". It reuses `build_filter()`, so the **access, subject and recency filters work exactly the same
  as in the vector search**. An employee can never get a manager-only chunk from either search.
- **`rrf_fuse`:** goes through each list, gives each chunk `1 / (60 + rank)` points, and adds the points up.
  Chunks are matched by their OpenSearch `_id`, so a chunk found by both searches is counted **once** with points
  from both lists. Then it sorts by points and keeps the top `top_k`.
- **`hybrid_search`:** runs both searches and merges them.
- **`retrieve()`:** picks the vector or hybrid search based on `SEARCH_MODE`. Everything after it (rerank, answer)
  doesn't need to know which search was used.

---

## Step 2: Add a `--search` option to `eval.py`

In `parse_args()`:

```python
p.add_argument("--search", choices=["knn", "hybrid"], default="knn")
```

In `main()`, next to the `MIN_SCORE` line:

```python
retrieval.SEARCH_MODE = args.search
```

`pipeline.ask()` doesn't need any change, because it already calls `retrieve()`.

---

## Step 3: Show exact-term questions separately in `compare_runs.py`

Your test set has **3 `exact_term` questions** (N_EXACT_S4_TITLE, N_EXACT_D4_TITLE, N_EXACT_USD500_SIDEGIG) and
**3 `paraphrase` questions**, marked in the `tags` field of `data/eval_questions.jsonl`.

**The problem:** `eval.py` doesn't write `tags` to the detail log, and `compare_runs.py` groups only by `type`.
The exact-term questions are inside `single` (29 questions), so any change in them is hidden in that average. But
they're exactly the questions hybrid search is meant to help.

**The fix:** in `compare_runs.py`, read the tags from `data/eval_questions.jsonl` by `id`, and print extra
`exact_term` and `paraphrase` groups in table 2. Because the tags come from the questions file and not the results
file, this also works with your **old** results files, including the baseline.

---

## Step 4: Run it

### First: make a new vector-only baseline

**Don't compare with the old baseline** (`results/20261216-1632_baseline.jsonl`). After it was run, the
calculation rule ("When the answer requires a calculation, show each step…") was **removed from `answer()`** in
`retrieval.py`. Now `--prompt base` is really the base prompt, and the calc rule comes only from `--prompt calc`.

That means the answer prompt changed. If you compared hybrid with the old baseline, any difference could come
from the **search change** or the **prompt change**, and you couldn't tell which. That breaks the "one change at a
time" rule. So first run a new vector-only baseline with the current code.

### The runs

Run both commands with **two configs** each:

```bash
# 1. New vector-only baseline (current code and prompt)
python eval.py knn-base --search knn --configs baseline +subject-filter-and-rerank

# 2. Hybrid search, the same two configs
python eval.py hybrid --search hybrid --configs baseline +subject-filter-and-rerank
```

The only difference between the two runs is `--search`, so any change in the results comes from hybrid search.

**Why two configs?**

| Config | Filter | Rerank | What it shows |
|---|---|---|---|
| `baseline` | no | no | The **raw search effect**: the top 5 chunks from the search go straight to the answer, so you see exactly what hybrid search changed |
| `+subject-filter-and-rerank` | yes | yes | Whether hybrid search still matters in **your real pipeline**. The reranker picks the best 5 out of 20, which hides most search differences |

**Name the runs clearly.** The results file doesn't record which search mode was used, so the run name
(`knn-base`, `hybrid`) is the only record of it. Remember: put the run name **first**, before `--configs`.

### Compare

Compare each config separately. `compare_runs.py` compares `+subject-filter-and-rerank` by default, and
`--config baseline` picks the other one:

```bash
# Real pipeline: filter + rerank
python compare_runs.py results/<timestamp>_knn-base.jsonl results/<timestamp>_hybrid.jsonl

# Raw search effect: no filter, no rerank
python compare_runs.py results/<timestamp>_knn-base.jsonl results/<timestamp>_hybrid.jsonl --config baseline
```

Replace `<timestamp>` with the real file names in `results/`. PowerShell doesn't expand `*` for Python, so type
the full names, or use Git Bash.

**Until step 3 is done,** `compare_runs.py` doesn't show the exact-term questions as their own group. Look for
N_EXACT_S4_TITLE, N_EXACT_D4_TITLE and N_EXACT_USD500_SIDEGIG in table 3 (and in the detail log) instead.

### Optional: measure the noise

The judges can score the same answer differently. If a change looks small, run the vector-only baseline a second
time (`python eval.py knn-base2 --search knn --configs baseline +subject-filter-and-rerank`) and compare it with
`knn-base`. The differences you see there are the noise level, as in Step 1 of EVALUATE.md.

---

## What to watch for

1. **Don't expect a big win on the default pipeline.** Recall is already 0.99 and MRR 1.00 there, so there's
   almost no room to improve. The `baseline` config comparison matters more: plain vector search is where misses show
   (paraphrase MRR was 0.75 in that config).
2. **Exact-term questions are the target** (S4, D4, USD 500). Check their recall and MRR. They should improve, or
   stay at 1.00 if vector search already found them.
3. **Refusal risk.** BM25 always finds *some* word overlap ("policy", "employee"), and it has **no score floor**
   like `MIN_SCORE`. So an unanswerable question can now pull in chunks that vector search would have filtered out,
   and the model may try to answer from them. Check that `refuse` stays at 1.00, especially for `unanswerable` and
   `off_topic`.
4. **Paraphrase questions may get slightly worse,** because their words don't match the documents, so BM25 adds
   unrelated chunks. RRF should limit the damage, because the vector search still contributes its good results.
5. **Noise.** The same rules as Exercise 2 apply: one question's judge score can move by about 0.25 on identical
   input, and averages by about 0.02. Trust a change only when it's bigger than that.

---

## How to decide and report

**Keep hybrid** (make `knn` → `hybrid` the default) if:
- [ ] exact-term recall/MRR improve (or stay at 1.00) in the `baseline` config;
- [ ] `refuse` stays at 1.00 in both configs;
- [ ] no other question type gets clearly worse.

**For the report**, answer the brief's question "which question types improve most?" with table 2 from both configs,
and name the specific questions that changed (table 3). If nothing improves on the default pipeline, say why:
retrieval was already near its limit, and the reranker hides search differences. That is still a valid result.

---

## Results (2026-12-17/18)

### Runs

| Run | File | Settings |
|---|---|---|
| knn-base | `results/20261217-1209_knn-base.jsonl` | `--search knn`, configs `baseline` + `+subject-filter-and-rerank` |
| hybrid | `results/20261217-1329_hybrid.jsonl` | `--search hybrid`, configs `baseline` + `+subject-filter-and-rerank` |
| hybrid-plain | `results/20261218-0858_hybrid-plain.jsonl` | `--search hybrid`, config `baseline` only (a repeat of hybrid) |

All three use the current prompt (calc rule removed from `answer()`). The comparison is against `knn-base`, **not**
the old `20261216-1632_baseline.jsonl`, which was run with the older prompt.

### Overall numbers

**`baseline` config (no filter, no rerank): the raw search effect**

| Run | recall | mrr | faith | ctx_rel | complete | refuse |
|---|---|---|---|---|---|---|
| knn-base | 0.98 | 0.98 | 0.98 | 0.86 | 0.92 | 0.95 |
| hybrid | 0.96 | 0.97 | 0.99 | 0.88 | 0.93 | 0.95 |
| hybrid-plain | 0.96 | 0.97 | 1.00 | 0.89 | 0.92 | 1.00 |

**`+subject-filter-and-rerank` config: the real pipeline**

| Run | recall | mrr | faith | ctx_rel | complete | refuse |
|---|---|---|---|---|---|---|
| knn-base | 0.99 | 1.00 | 1.00 | 0.90 | 0.96 | 1.00 |
| hybrid | 0.98 | 1.00 | 1.00 | 0.90 | 0.96 | **0.95** |

### Noise check (for free)

`hybrid` and `hybrid-plain` used the **same settings** on the `baseline` config, so the differences between them
are noise:

| | recall | mrr | recency complete | access refuse |
|---|---|---|---|---|
| hybrid | 0.96 | 0.97 | 0.97 | 0.88 |
| hybrid-plain | 0.96 | 0.97 | 0.81 | 1.00 |

- **Recall and MRR are identical in both runs.** The search is deterministic, so these numbers repeat exactly.
- **The judge scores and refusals moved a lot**, even with nothing changed.

So **trust the recall/MRR changes, and be careful with single complete or refuse changes** in the no-rerank config.
This is also a good example for the brief's "where labeled metrics and LLM judges agree or disagree": the labeled
metrics are repeatable, the judges are not.

### 1. Exact-term questions (the target): no change, because there was nothing to fix

| Question | knn (recall / MRR) | hybrid (recall / MRR) |
|---|---|---|
| N_EXACT_S4_TITLE | 1.0 / 1.0 | 1.0 / 1.0 |
| N_EXACT_D4_TITLE | 1.0 / 1.0 | 1.0 / 1.0 |
| N_EXACT_USD500_SIDEGIG | 1.0 / 1.0 | 1.0 / 1.0 |

The same in both configs. Vector search already found all three perfectly. With 464 short, heading-prefixed
chunks, "S4" sits next to the words "Support Lead" in the chunk text, so the vector search finds it anyway.
**The test set has no exact-term question that vector search actually fails on,** so it can't show hybrid's main
strength.

### 2. Paraphrase: one real win

**N_PARA_LONG_BREAK** ("a month or so off with pay to recharge"): MRR went from **0.25 to 1.00** in both hybrid
runs, so it's repeatable. With vector search the sabbatical chunk ranked 4th. BM25 matched words like "paid" and
"month", which lifted it to 1st. (With rerank, MRR was already 1.00, so the reranker had fixed this anyway.)

### 3. Cross-source: clearly worse, and repeatable

In the `baseline` config, recall went **0.92 → 0.83** and MRR **1.00 → 0.92**, identical in both hybrid runs:

| Question | knn top 5 | hybrid top 5 |
|---|---|---|
| XSRC_LAYOFF_TEAM | severance ×4 + **underperformance** | severance ×5 |
| XSRC_ONBOARD_DAY1 | onboarding ×3, **getting-started**, coaching | onboarding ×3, hiring ×2 |

**Why:** RRF rewards chunks that **both** searches find. Those are mostly chunks from the file that dominates the
question's words ("severance", "onboard"). The one chunk from the second file was found only by vector search, at a
low rank, so it got points from one list only and dropped out of the top 5. In the real pipeline, XSRC_SEV_TERM lost
its second file the same way (cross_source recall 0.96 → 0.92).

### 4. Refusals: BM25 adds risk

- **ACCESS_CORRECTION_PLAN** (filter+rerank, `refused -> ANSWERED`). Hybrid filled all 5 slots with
  `making-a-career.md`, because BM25 matched "plan" and "report". The model answered about *declined promotion
  packets* and then said "the context does not explicitly mention a correction plan". That's an answer to a
  different question. `refused()` doesn't catch "does not explicitly mention", so it counts as answered.
- **N_ACCESS_SPOT_LIMIT** (`hybrid` run, `baseline` config). BM25 pulled in the spend-approval chunk
  ("approval… USD 500 per month"), and the model presented that as the spot-award limit. It didn't happen in
  `hybrid-plain`, so it's unstable. Still, it's exactly the risk predicted above: **BM25 has no score floor, so it
  brings in chunks that share words but not meaning.**
- **No access leak.** Every chunk in those contexts was from the handbook. The access filter held; the problem is
  wrong answers from allowed chunks.

### Effect by question type (answer to the brief)

| Question type | Effect of hybrid |
|---|---|
| exact_term | no change (already perfect with vector search) |
| paraphrase | **better**: 1 question, MRR 0.25 → 1.00, without rerank |
| cross_source | **worse**: recall −0.09 without rerank, −0.04 with rerank |
| refusals (access) | **riskier**: 2 new false answers across runs |
| single, unanswerable, off_topic | no change |

### Decision: keep vector search (`--search knn`) as the default

In the real pipeline, hybrid gains nothing measurable and costs a little: cross-source recall −0.04 and one refusal
failure. Its target (exact terms) was already solved by vector search on this test set. Its one gain (a paraphrase
question) is already fixed by the reranker in the default pipeline.

### Optional next steps

1. **Add 2–3 harder exact-term questions** that vector search actually gets wrong, for example a code or term that
   appears in only one chunk, deep inside unrelated text. Without them, the test set can't show hybrid's benefit.
2. **Weight the vector list more in RRF**, for example vector `1/(60+rank)` and BM25 `0.5/(60+rank)`, so BM25 only
   breaks ties. That should reduce the cross-source loss.
3. **Add `"does not explicitly mention"` and similar phrases to `refused()`** in `judges.py`. Right now, partial
   "I can't find it" answers count as answered.

---

## Checklist

- [x] Step 1: `bm25_search`, `rrf_fuse`, `hybrid_search` added; `retrieve()` uses `SEARCH_MODE`
      (checked: BM25 returns all fields, the access filter works on BM25, both search modes work)
- [x] Step 2: `--search` option in `eval.py`
- [x] Calc rule removed from `answer()`, so `--prompt base` is really the base prompt
- [ ] Step 3: `exact_term` / `paraphrase` groups in `compare_runs.py`
- [x] Step 4: new `knn-base` baseline and `hybrid` run (both with `baseline` + `+subject-filter-and-rerank`), compared
      (plus `hybrid-plain`, a repeat that doubles as a noise check)
- [x] Decision: keep `--search knn` as the default (see Results)
- [ ] Report written

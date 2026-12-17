"""
compare_runs.py - put several eval runs side by side.

What it's for
-------------
Every time you run eval.py it writes a results file in results/, with one line per question.
This script reads several of those files and shows them next to each other, so you can see
what one change (for example --top-k 4) did compared with your baseline.

How to use it
-------------
    python compare_runs.py BEFORE_FILE AFTER_FILE [AFTER_FILE ...]

    python compare_runs.py results/..._baseline.jsonl results/..._topk4.jsonl results/..._calc.jsonl

The FIRST file is the "before" (your baseline). Every other file is compared against it.

Options:
    --config NAME     which config to compare (default: +subject-filter-and-rerank)
    --threshold X     how big a change on one question must be to be listed (default: 0.25)

It prints three things:
    1. Overall averages, one row per run
    2. The same, split by question type (single, cross_source, access, ...)
    3. The individual questions whose scores changed compared with the baseline
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

ANSWER_METRICS = ["recall", "mrr", "faithfulness", "context_relevance", "completeness"]

SHORT_NAMES = {
    "recall": "recall",
    "mrr": "mrr",
    "faithfulness": "faith",
    "context_relevance": "ctx_rel",
    "completeness": "complete",
    "refusal_ok": "refuse"
}

TYPE_ORDER = ["single", "cross_source", "recency", "access", "unanswerable", "off_topic"]

# ---------------------------------------------------------------------------
# Reading the files
# ---------------------------------------------------------------------------

def load_run(path: Path, config: str) -> dict:
    """
    Read one results file and keep only the lines for the chosen config.

    Returns a dictionary that maps each question id to its line, for example:
        {"SEV_3YR": {...scores...}, "MOON_PT": {...}, ...}
    """
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue # skip empty lines
        row = json.loads(line)
        if "config" not in row:
            continue # skip lines that aren't questions (e.g. a "settings" line)
        if row["config"] != config:
            continue # skip the other configs in a full 4-config run
        rows[row["id"]] = row
    return rows

def run_label(path: Path) -> str:
    """
    Turn a file name into a short label for the tables.
    "20261217-1005_topk4.jsonl" -> "topk4"
    """
    stem = path.stem
    return stem.split("_", 1)[1] if "_" in stem else stem

# ---------------------------------------------------------------------------
# Small helpers for numbers
# ---------------------------------------------------------------------------

def value(row: dict, metric: str):
    """
    Get one score from a question's line as a number, or None if this question doesn't have it.
    (Refusal questions have no recall or completeness, and answerable questions have no refusal_ok.)
    refusal_ok is stored as True/False, so it becomes 1.0/0.0 here.
    """
    v = row.get(metric)
    # if it's refusal_ok boolean
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    return v

def average(rows, metric: str):
    """Average one score over many questions, ignoring the ones that don't have it."""
    numbers = [value(r, metric) for r in rows]
    numbers = [n for n in numbers if n is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)

def fmt(x) -> str:
    """Show a number with 2 decimals, or 'n/a' when there's nothing to show."""
    return " n/a" if x is None else f"{x:.2f}"

def fmt_change(before, after) -> str:
    """Show how much a number moved, e.g. '+0.05' or '-0.12'. Blank if we can't compare."""
    if before is None or after is None:
        return ""
    diff = after - before
    if abs(diff) < 0.005:
        return "  =" # no real change
    return f"{diff:+.2f}"

# ---------------------------------------------------------------------------
# Table 1: overall averages
# ---------------------------------------------------------------------------
def print_overall(labels, runs):
    """One row per run. Each run after the first also gets a row showing its change vs the baseline."""
    metrics = ANSWER_METRICS + ["refusal_ok"]

    print("\n1. OVERALL AVERAGES")
    header = f"{'run':24} {'n':>3} " + " ".join(f"{SHORT_NAMES[m]:>8}" for m in metrics)
    print(header)
    print("-" * len(header))

    baseline_rows = list(runs[0].values())
    for i, (label, rows) in enumerate(zip(labels, runs)):
        rows = list(rows.values())
        line = f"{label:24} {len(rows):>3} " + " ".join(f"{fmt(average(rows, m)):>8}" for m in metrics)
        print(line)

        # For every run except the baseline, show the change underneath.
        if i  > 0:
            changes = " ".join(
                f"{fmt_change(average(baseline_rows, m), average(rows, m)):>8}" for m in metrics
            )
            print(f"{'  change vs baseline':24} {'':>3} " + changes)

# ---------------------------------------------------------------------------
# Table 2: the same, split by question type
# ---------------------------------------------------------------------------

def print_by_type(labels, runs):
    """
    Averages for each question type, so you can see WHICH kind of question a change helped.
    Answerable types show recall / mrr / complete. Refusal types show refuse.
    """
    print("\n2. BY QUESTION TYPE")

    # Group each run's questions by their "type" field.
    grouped = []
    for rows in runs:
        by_type = defaultdict(list)
        for row in rows.values():
            by_type[row.get("type", "?")].append(row)
        grouped.append(by_type)

    '''
    this is like:

    result = set()
    for by_type in grouped:
        for t in by_type:
            result.add(t)
    this flattens the list, for example:
    grouped = [
        {"int", "str"},
        {"str", "float"},
        {"bool"}
        ]
    # Output: {'int', 'str', 'float', 'bool'}
    '''
    all_types = {t for by_type in grouped for t in by_type}
    types = [t for t in TYPE_ORDER if t in all_types] + sorted(all_types - set(TYPE_ORDER))

    for t in types:
        count = len(grouped[0].get(t, []))
        is_refusal_type = all(value(r, "refusal_ok") is not None for r in grouped[0].get(t, []))

        title = f"{t} (n={count})"
        if is_refusal_type:
            print(f"\n  {title:24} {'refuse':>8}")
            for label, by_type in zip(labels, grouped):
                print(f"    {label:22} {fmt(average(by_type.get(t, []), 'refusal_ok')):>8}")
        else:
            print(f"\n  {title:24} {'recall':>8} {'mrr':>8} {'complete':>9}")
            for label, by_type in zip(labels, grouped):
                rows = by_type.get(t, [])
                print(f"    {label:22} {fmt(average(rows, 'recall')):>8} {fmt(average(rows, 'mrr')):>8} {fmt(average(rows, 'completeness')):>9}")

# ---------------------------------------------------------------------------
# Table 3: which individual questions changed
# ---------------------------------------------------------------------------

def print_changed_questions(labels, runs, threshold: float):
    """
    For each run after the baseline, list the questions whose scores moved by at least `threshold`,
    or whose refusal result flipped (refused before and answered now, or the other way round).
    This is where you check whether a change did what you expected on the questions it targets.
    """
    print(f"\n3. QUESTIONS THAT CHANGED (by {threshold:.2f} or more, or refusal flipped)")

    baseline = runs[0]
    for label, rows in zip(labels[1:], runs[1:]):
        print(f"\n  {label} vs {labels[0]}:")
        found_any = False

        for qid, after in rows.items():
            before = baseline.get(qid)
            if before is None:
                continue # this question wasn't in the baseline, so nothing to compare
            changes = []

            # Did the refusal result flip?
            # Only refusal questions have "refusal_ok" (1.0 = refused, 0.0 = answered).
            # If it changed between the two runs, report which way it went.
            # "refused -> ANSWERED" is the dangerous direction: the change made the
            # assistant answer something it should refuse (e.g. manager-only content).
            b, a = value(before, "refusal_ok"), value(after, "refusal_ok")
            if b is not None and a is not None and b != a:
                changes.append("refused -> ANSWERED" if b == 1.0 else "answered -> refused")

            # Did any score move a lot?
            for m in ANSWER_METRICS:
                b, a = value(before, m), value(after, m)
                if b is not None and a is not None and abs(a - b) >= threshold:
                    changes.append(f"{SHORT_NAMES[m]} {b:.2f} -> {a:.2f}")

            if changes:
                found_any = True
                print(f"    {qid:26} {', '.join(changes)}")
        if not found_any:
            print("    (no question changed by that much)")

# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compare eval runs side by side.")
    parser.add_argument("files", nargs="+", type=Path,
                        help="results files: the FIRST one is the baseline, the rest are compared to it.")
    parser.add_argument("--config", default="+subject-filter-and-rerank", help="which config to compare (default: +subject-filter-and-rerank)")
    parser.add_argument("--threshold", type=float, default=0.25, help="smallest change on one question worth listing (default: 0.25)")
    args = parser.parse_args()

    labels = [run_label(f) for f in args.files]
    runs = [load_run(f, args.config) for f in args.files]

    # If two files have the same run name (e.g. two runs both called "baseline"),
    # use the full file name instead, so the rows in the tables can be told apart.
    if len(set(labels)) < len(labels):
        labels = [f.stem for f in args.files]

    # Stop with a clear message if a file has no lines for this config,
    # for example a single-config run made with a different --configs value.
    # iliya: for each file label needs to be a list of config list.
    # a pair of (file label, config rows list)
    for label, rows in zip(labels, runs):
        if not rows:
            raise SystemExit(f"'{label}' has no lines for config '{args.config}'. Check the file, or choose another config with --config.")

    print(f"Comparing config '{args.config}'. Baseline: {labels[0]}")

    # Averages are only comparable if every run used the same questions.
    # If the question sets differ (e.g. an old 35-question run vs the 65-question set),
    # warn, because a change in the averages could come from the different questions
    # rather than from the setting you changed. Table 3 still compares only the shared questions.
    question_sets = [set(rows) for rows in runs]
    if any(qs != question_sets[0] for qs in question_sets[1:]):
        print("WARNING: these runs used different question sets, so the averages in tables 1 and 2")
        print("         are NOT directly comparable. Re-run with the same eval_questions.jsonl.")
    print_overall(labels, runs)
    print_by_type(labels, runs)
    print_changed_questions(labels, runs, args.threshold)

    print("\nReminder: one LLM judge score can move by about 0.25 on identical input.")
    print("Trust a change when it shows in the averages or for a whole question type,")
    print("ideally confirmed by a second run with the same settings.")

if __name__ == "__main__":
    main()
"""Shared Markdown helpers for the chunkers: YAML front matter, heading sections, sentences, overlap."""

import re
from dataclasses import dataclass
from typing import List, Tuple

_FRONT_MATTER = re.compile(r"\A---[ \t]*\n.*?\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_HEADING = re.compile(r"^(#{1,3})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_BULLET = re.compile(r"^\s*[-*+] ")

MIN_SENTENCE_WORDS = 3


@dataclass
class Section:
    """Text under one heading, up to the next heading of any level."""
    path: List[Tuple[int, str]]  # (level, title) pairs, top-level heading first
    heading_line: str            # raw heading line, "" for text before the first heading
    body: str                    # section text without the heading line


def word_count(text: str) -> int:
    return len(text.split())


def strip_front_matter(text: str) -> str:
    return _FRONT_MATTER.sub("", text, count=1)


def split_sections(text: str) -> List[Section]:
    """Drop the YAML front matter and split on `#`/`##`/`###` headings.

    Headings with no text of their own produce no section. Headings inside fenced
    code blocks are ignored. A document without headings becomes one section.
    """
    sections: List[Section] = []
    path: List[Tuple[int, str]] = []
    heading_line = ""
    body_lines: List[str] = []
    in_fence = False

    def flush():
        body = "\n".join(body_lines).strip()
        if body:
            sections.append(Section(list(path), heading_line, body))

    for line in strip_front_matter(text).splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if not match:
            body_lines.append(line)
            continue
        flush()
        level, title = len(match.group(1)), match.group(2).strip()
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, title))
        heading_line = line.strip()
        body_lines = []
    flush()
    return sections


def split_sentences(text: str) -> List[str]:
    """Split on `.`, `?`, `!` followed by whitespace; fragments under 3 words join the next sentence.

    Abbreviations (`Dr.`, `U.S.`) are not handled - known limitation.
    """
    pieces = [" ".join(p.split()) for p in _SENTENCE_END.split(text.strip())]
    sentences: List[str] = []
    carry = ""
    for piece in filter(None, pieces):
        sentence = f"{carry} {piece}" if carry else piece
        if word_count(sentence) < MIN_SENTENCE_WORDS:
            carry = sentence
            continue
        sentences.append(sentence)
        carry = ""
    if carry:
        if sentences:
            sentences[-1] = f"{sentences[-1]} {carry}"
        else:
            sentences.append(carry)
    return sentences


def is_bullet_block(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    return bool(lines) and all(_BULLET.match(line) for line in lines)


def overlap_sentences(sentences: List[str], overlap_words: int, max_sentences: int) -> List[str]:
    """Last whole sentences totalling at least `overlap_words` words (the sentence holding the cut is completed)."""
    tail: List[str] = []
    words = 0
    for sentence in reversed(sentences):
        if words >= overlap_words or len(tail) >= max_sentences:
            break
        tail.insert(0, sentence)
        words += word_count(sentence)
    return tail


def doc_path(path: List[Tuple[int, str]]) -> str:
    """`Titles for QA > Levels > QA1` (DocChunker format)."""
    return " > ".join(title for _, title in path)


def marked_path(path: List[Tuple[int, str]]) -> str:
    """`# Benefits and Perks -> ## Eligibility` (SentenceChunker / SemanticChunker format)."""
    return " -> ".join(f"{'#' * level} {title}" for level, title in path)


def with_prefix(prefix: str, body: str) -> str:
    return f"{prefix}\n\n{body}" if prefix else body

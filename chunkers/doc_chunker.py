"""Doc chunker - used for documents with clear structure. Splits on headings; oversized sections split on paragraphs / bullet blocks"""

import re
from typing import List

from chunkers.chunker import Chunker
from chunkers.markdown_utils import doc_path, is_bullet_block, split_sections, with_prefix, word_count

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


class DocChunker(Chunker):
    CHUNK_WORDS = 250

    def chunk(self, text: str) -> List[str]:
        chunks = []
        for section in split_sections(text):
            body = f"{section.heading_line}\n\n{section.body}" if section.heading_line else section.body
            pieces = self._split_oversized(body) if word_count(body) > self.CHUNK_WORDS else [body]
            prefix = doc_path(section.path)
            previous = None
            for piece in pieces:
                content = piece
                if previous is not None:
                    # Overlap only between chunks of the same section.
                    tail = " ".join(previous.split()[-self.OVERLAP_WORDS:])
                    content = f"{tail}\n\n{piece}"
                chunks.append(with_prefix(prefix, content))
                previous = piece
        return chunks

    def _split_oversized(self, body: str) -> List[str]:
        """Pack paragraphs up to CHUNK_WORDS; keep bullet blocks with their intro paragraph."""
        groups: List[List[str]] = []
        current: List[str] = []
        words = 0
        for piece in (p.strip() for p in _PARAGRAPH_BREAK.split(body)):
            if not piece:
                continue
            piece_words = word_count(piece)
            if is_bullet_block(piece) and piece_words >= self.CHUNK_WORDS:
                # Large bullet block: own chunk, taking its intro paragraph with it.
                intro = [current.pop()] if current and not is_bullet_block(current[-1]) else []
                if current:
                    groups.append(current)
                groups.append(intro + [piece])
                current, words = [], 0
            elif is_bullet_block(piece) or not current or words + piece_words <= self.CHUNK_WORDS:
                # Small bullet blocks always join the previous chunk (250 is a soft limit for them).
                current.append(piece)
                words += piece_words
            else:
                groups.append(current)
                current, words = [piece], piece_words
        if current:
            groups.append(current)
        return ["\n\n".join(group) for group in groups]

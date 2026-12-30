"""Heading-aware chunking.

Each section (by #, ## and ###) is chunked on its own; an article without headings is
one section, split by paragraphs. A section that fits the target size becomes one
chunk. A longer one is cut into pieces at the coarsest boundary that works (block,
then table row or list item, then sentence, then word) and the pieces are packed into
chunks of about equal size. Code blocks, table rows and list items stay whole up to the
hard limit; a split table repeats its header row, and a split list item its first line.

Every chunk's embedded text starts with the article and section titles. Sizes count
that prefix and the model's special tokens. Within a section, each chunk after the
first starts with up to `overlap_tokens` from the end of the previous one.

Token counts are additive here: the tokenizers used split on whitespace first, and
every cut and join is made at whitespace. The final count of each chunk is still taken
on its full embedded text and checked against the hard limit.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from hybrid_rag.indexing.markdown import (
    Block,
    Section,
    parse_document,
    split_list_item,
    table_header,
)
from hybrid_rag.indexing.tokens import TokenCounter
from hybrid_rag.models import Chunk

if TYPE_CHECKING:
    from hybrid_rag.config import Settings
    from hybrid_rag.indexing.loader import Article

LEAD_SECTION_TITLE = "Introduction"
TITLE_SEPARATOR = " > "
# Below this many tokens left for text after the prefix, chunking makes no sense.
MIN_TEXT_BUDGET = 32

PieceKind = Literal["prose", "code", "row", "item"]


class ChunkingError(Exception):
    """A chunk cannot be made within the limits."""


@dataclass(frozen=True)
class ChunkingParams:
    target_tokens: int = 350
    overlap_tokens: int = 50
    max_tokens: int = 512
    merge_min_tokens: int = 100

    def __post_init__(self) -> None:
        if not 0 < self.target_tokens <= self.max_tokens:
            raise ValueError("target_tokens must be > 0 and at most max_tokens")
        if not 0 <= self.overlap_tokens < self.target_tokens:
            raise ValueError("overlap_tokens must be >= 0 and smaller than target_tokens")
        if self.merge_min_tokens < 0:
            raise ValueError("merge_min_tokens must be >= 0")

    @classmethod
    def from_settings(cls, settings: Settings) -> ChunkingParams:
        return cls(
            target_tokens=settings.chunk_size_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            max_tokens=settings.chunk_max_tokens,
            merge_min_tokens=settings.chunk_merge_min_tokens,
        )


@dataclass(frozen=True)
class Piece:
    """A part of a section that is never cut further while packing."""

    text: str
    sep: str = "\n\n"
    """Put before the piece when it follows another piece in the same chunk."""
    kind: PieceKind = "prose"
    header: str = ""
    """Repeated before the piece when a chunk starts inside its group (table header row,
    first line of a split list item)."""
    group: int = -1
    glue: bool = False
    """A lead-in (bold label, "...:" line, table caption): never the last piece of a chunk
    when more follows."""


# --------------------------------------------------------------------------- text splitting

_CODE_SPAN = re.compile(r"`[^`\n]*`")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+")
_LAST_WORD = re.compile(r"\S+$")
_INITIALS = re.compile(r"(?:[A-Z]\.){1,3}")
_ABBREVIATIONS = frozenset(
    {
        *("e.g.", "i.e.", "etc.", "vs.", "cf.", "al.", "approx.", "ca.", "fig.", "figs."),
        *("no.", "nos.", "vol.", "pp.", "p.", "ed.", "eds.", "dr.", "mr.", "mrs.", "ms."),
        *("prof.", "st.", "jr.", "sr.", "inc.", "ltd.", "co.", "corp.", "dept.", "sec."),
        *("ch.", "ver.", "rev.", "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug."),
        *("sep.", "sept.", "oct.", "nov.", "dec."),
    }
)
# A sentence starts with a capital, a digit, an opening quote or bracket, or inline code.
_SENTENCE_START = re.compile("[A-Z0-9\"'(\\[`\u201c\u2018]")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences. Never splits inside `inline code` (math is kept there),
    after common abbreviations, or after initials such as "E. F. Codd"."""
    masked = _CODE_SPAN.sub(lambda m: "_" * len(m.group()), text)
    sentences: list[str] = []
    start = 0
    for boundary in _SENTENCE_END.finditer(masked):
        end = boundary.end()
        if end >= len(text) or not _SENTENCE_START.match(text, end):
            continue
        word_match = _LAST_WORD.search(
            text, max(start, boundary.start() - 40), boundary.start() + 1
        )
        word = word_match.group().lstrip("(\"'") if word_match else ""
        if word.lower() in _ABBREVIATIONS or _INITIALS.fullmatch(word):
            continue
        sentences.append(text[start:end].strip())
        start = end
    sentences.append(text[start:].strip())
    return [s for s in sentences if s]


class _Costs:
    """Token costs without the special tokens, cached (the same strings recur)."""

    def __init__(self, counter: TokenCounter) -> None:
        self.count = functools.lru_cache(maxsize=None)(counter.count)
        self.special = self.count("")

    def __call__(self, text: str) -> int:
        return self.count(text) - self.special


def _pack_words(text: str, budget: int, costs: _Costs) -> list[str]:
    """Cut text at spaces into parts of at most `budget` tokens (a lone longer word stays)."""
    parts: list[list[str]] = []
    used = 0
    for word in text.split():
        cost = costs(word)
        if parts and parts[-1] and used + cost <= budget:
            parts[-1].append(word)
            used += cost
        else:
            parts.append([word])
            used = cost
    return [" ".join(words) for words in parts]


def _prose_pieces(
    text: str, budget: int, costs: _Costs, sep: str, header: str = "", group: int = -1
) -> list[Piece]:
    """Lines, then sentences, then words, until every piece fits `budget`."""
    texts: list[tuple[str, str]] = []  # (separator before it, text)
    for line_number, line in enumerate(text.split("\n")):
        line_sep = sep if line_number == 0 else "\n"
        if costs(line) <= budget:
            texts.append((line_sep, line))
            continue
        for sentence_number, sentence in enumerate(split_sentences(line)):
            sentence_sep = line_sep if sentence_number == 0 else " "
            if costs(sentence) <= budget:
                texts.append((sentence_sep, sentence))
                continue
            for word_number, part in enumerate(_pack_words(sentence, budget, costs)):
                texts.append((sentence_sep if word_number == 0 else " ", part))
    return [Piece(t, sep=s, kind="prose", header=header, group=group) for s, t in texts]


def _code_parts(text: str, budget: int, costs: _Costs) -> list[str]:
    """Cut a fenced code block at line ends into fenced parts of about equal size."""
    lines = text.split("\n")
    opener, body, closer = lines[0], lines[1:], ""
    if len(lines) >= 2 and lines[-1].strip().startswith(opener.strip()[:3]):
        body, closer = lines[1:-1], lines[-1]
    room = max(budget - costs(opener) - costs(closer), 1)
    total = sum(costs(line) for line in body)
    goal = math.ceil(total / math.ceil(total / room)) if total else room
    parts: list[list[str]] = []
    used = 0
    for line in body:
        cost = costs(line)
        if cost > room:
            indent = line[: len(line) - len(line.lstrip())]
            parts.extend([[indent + part] for part in _pack_words(line, room, costs)])
            used = room  # start a new part after this line
            continue
        if not parts or used >= goal or used + cost > room:
            parts.append([])
            used = 0
        parts[-1].append(line)
        used += cost
    return ["\n".join([opener, *part, closer] if closer else [opener, *part]) for part in parts]


def _is_glue(block: Block) -> bool:
    text = block.text.strip()
    return block.kind == "paragraph" and (
        text.endswith(":")
        or text.startswith("Table: ")
        or (text.startswith("**") and text.endswith("**") and "\n" not in text)
    )


# --------------------------------------------------------------------------- chunker


class _SectionChunker:
    def __init__(
        self, costs: _Costs, params: ChunkingParams, prefix_cost: int, groups: Iterator[int]
    ) -> None:
        self.costs = costs
        self.params = params
        self.groups = groups
        room = costs.special + prefix_cost
        self.budget = params.target_tokens - room
        """Tokens for text in a normal chunk."""
        self.max_budget = params.max_tokens - room
        """Tokens for text in a chunk that is one whole code block, table row or list item."""
        if self.budget < MIN_TEXT_BUDGET:
            raise ChunkingError(
                f"the titles prefix uses {prefix_cost} tokens, leaving {self.budget} for text"
            )

    # ----------------------------------------------------------------- pieces

    def pieces(self, blocks: Iterable[Block]) -> list[Piece]:
        out: list[Piece] = []
        for block in blocks:
            block_pieces = self._block_pieces(block)
            if _is_glue(block):
                block_pieces[-1] = replace(block_pieces[-1], glue=True)
            out.extend(block_pieces)
        return out

    def _block_pieces(self, block: Block) -> list[Piece]:
        cost = self.costs(block.text)
        if block.kind == "code":
            if cost <= self.max_budget:
                return [Piece(block.text, kind="code")]
            parts = _code_parts(block.text, self.budget, self.costs)
            return [Piece(part, kind="code") for part in parts]
        if cost <= self.budget:
            kind: PieceKind = "prose"
            if block.kind == "table":
                kind = "row"
            elif block.kind == "list":
                kind = "item"
            return [Piece(block.text, kind=kind)]
        if block.kind == "table":
            return self._table_pieces(block.text)
        if block.kind == "list":
            return self._list_pieces(block.items)
        return _prose_pieces(block.text, self.budget, self.costs, sep="\n\n")

    def _table_pieces(self, text: str) -> list[Piece]:
        header, rows = table_header(text)
        group = next(self.groups)
        row_budget = self.max_budget - self.costs(header)
        pieces: list[Piece] = []
        for row in rows:
            sep = "\n\n" if not pieces else "\n"
            if self.costs(row) <= row_budget:
                pieces.append(Piece(row, sep=sep, kind="row", header=header, group=group))
            else:
                budget = min(self.budget, row_budget)
                pieces += _prose_pieces(row, budget, self.costs, sep, header, group)
        return pieces

    def _list_pieces(self, items: tuple[str, ...]) -> list[Piece]:
        pieces: list[Piece] = []
        for item in items:
            sep = "\n\n" if not pieces else "\n"
            if self.costs(item) <= self.max_budget:
                pieces.append(Piece(item, sep=sep, kind="item"))
                continue
            head, children = split_list_item(item)
            if not children:
                pieces += _prose_pieces(item, self.budget, self.costs, sep)
                continue
            group = next(self.groups)
            child_budget = self.max_budget - self.costs(head)
            for child_number, child in enumerate(children):
                child_sep = sep if child_number == 0 else "\n"
                if self.costs(child) <= child_budget:
                    pieces.append(Piece(child, child_sep, "item", header=head, group=group))
                else:
                    budget = min(self.budget, child_budget)
                    pieces += _prose_pieces(child, budget, self.costs, child_sep, head, group)
        return pieces

    # ----------------------------------------------------------------- packing

    def _added_cost(self, chunk: list[Piece], piece: Piece) -> int:
        cost = self.costs(piece.text)
        if piece.header and (not chunk or chunk[-1].group != piece.group):
            cost += self.costs(piece.header)
        return cost

    def cost_of(self, chunk: list[Piece]) -> int:
        return sum(self._added_cost(chunk[:i], p) for i, p in enumerate(chunk))

    def pack(self, pieces: list[Piece]) -> list[list[Piece]]:
        """Pack pieces into chunks of about equal size, each within the budget."""
        total = self.cost_of(pieces)
        if total <= self.budget:
            return [pieces]
        overlap = self.params.overlap_tokens
        wanted = math.ceil(max(total - overlap, 1) / max(self.budget - overlap, 1))
        goal = math.ceil(total / wanted)
        step = max(1, (self.budget - goal) // 20)
        for limit in [*range(goal, self.budget, step), self.budget]:
            chunks = self._greedy(pieces, limit)
            if len(chunks) <= wanted:
                return chunks
        return self._greedy(pieces, self.budget)

    def _greedy(self, pieces: list[Piece], limit: int) -> list[list[Piece]]:
        chunks: list[list[Piece]] = []
        current: list[Piece] = []
        new = 0  # pieces in `current` that are not overlap from the previous chunk
        for piece in pieces:
            if new and self.cost_of(current) + self._added_cost(current, piece) > limit:
                carry: list[Piece] = []
                while new - len(carry) > 1 and current[-1 - len(carry)].glue:
                    carry.insert(0, current[-1 - len(carry)])
                # A lead-in moves on only if it still fits the target with what it introduces;
                # otherwise it stays at the end of the previous chunk.
                if carry and self.cost_of([*carry, piece]) > self.budget:
                    carry = []
                done = current[: len(current) - len(carry)]
                chunks.append(done)
                lead_in = self._overlap(done)
                if self.cost_of([*lead_in, *carry, piece]) > self.budget:
                    lead_in = []
                current, new = [*lead_in, *carry], len(carry)
            current.append(piece)
            new += 1
        if new:
            chunks.append(current)
        return chunks

    def _overlap(self, chunk: list[Piece]) -> list[Piece]:
        """Up to `overlap_tokens` from the end of a chunk: whole pieces if they fit, else
        the last sentences or words of a prose piece. Never code."""
        limit = self.params.overlap_tokens
        if limit <= 0:
            return []
        tail: list[Piece] = []
        used = 0
        for piece in reversed(chunk):
            cost = self.costs(piece.text)
            if piece.kind == "code" or used + cost > limit:
                break
            tail.insert(0, piece)
            used += cost
        if tail or chunk[-1].kind != "prose":
            return tail
        last = chunk[-1]
        picked: list[str] = []
        for sentence in reversed(split_sentences(last.text)):
            if used + self.costs(sentence) > limit:
                break
            picked.insert(0, sentence)
            used += self.costs(sentence)
        if not picked:
            for word in reversed(last.text.split()):
                if used + self.costs(word) > limit:
                    break
                picked.insert(0, word)
                used += self.costs(word)
        if not picked:
            return []
        return [replace(last, text=" ".join(picked), glue=False)]


def assemble(pieces: list[Piece]) -> str:
    """Join pieces into a chunk's text, repeating a group's header where a chunk starts in it."""
    out: list[str] = []
    previous: Piece | None = None
    for piece in pieces:
        if previous is not None:
            out.append(piece.sep)
        if piece.header and (previous is None or previous.group != piece.group):
            out.append(piece.header + "\n")
        out.append(piece.text)
        previous = piece
    return "".join(out)


def section_title(path: tuple[str, ...]) -> str:
    return TITLE_SEPARATOR.join(path) if path else LEAD_SECTION_TITLE


def titles_prefix(title: str, path: tuple[str, ...]) -> str:
    return TITLE_SEPARATOR.join((title, *path))


def _section_body(section: Section) -> str:
    return "\n\n".join(block.text for block in section.blocks)


def _merged_body(sections: list[Section]) -> str:
    parts = []
    for section in sections:
        body = _section_body(section)
        parts.append(f"### {section.path[-1]}\n\n{body}" if len(section.path) == 2 else body)
    return "\n\n".join(parts)


class Chunker:
    """Turns articles into chunks. Same input and token counter, same chunks."""

    def __init__(self, counter: TokenCounter, params: ChunkingParams | None = None) -> None:
        self.costs = _Costs(counter)
        self.params = params or ChunkingParams()

    def _embedded(self, prefix: str, text: str) -> str:
        return f"{prefix}\n\n{text}"

    def _units(self, title: str, sections: tuple[Section, ...]) -> list[list[Section]]:
        """Each section alone, or runs of short siblings under one ## merged into one unit."""
        units: list[list[Section]] = [[s] for s in sections]
        minimum = self.params.merge_min_tokens
        if minimum <= 0:
            return units

        def size(unit: list[Section]) -> int:
            if len(unit) == 1:
                section = unit[0]
                text = _section_body(section)
                return self.costs.count(self._embedded(titles_prefix(title, section.path), text))
            prefix = titles_prefix(title, unit[0].path[:1])
            return self.costs.count(self._embedded(prefix, _merged_body(unit)))

        merged: list[list[Section]] = []
        for unit in units:
            if merged:
                last = merged[-1]
                same_parent = last[0].group is not None and last[0].group == unit[0].group
                short = size(last) < minimum or size(unit) < minimum
                if same_parent and short and size([*last, *unit]) <= self.params.target_tokens:
                    merged[-1] = [*last, *unit]
                    continue
            merged.append(unit)
        return merged

    def chunk_article(self, article: Article) -> list[Chunk]:
        document = parse_document(article.text)
        groups = iter(range(1_000_000))
        drafts: list[tuple[tuple[str, ...], str, str]] = []  # (section titles, prefix, text)
        for unit in self._units(article.title, document.sections):
            if len(unit) > 1:
                prefix = titles_prefix(article.title, unit[0].path[:1])
                titles = tuple(section_title(s.path) for s in unit)
                drafts.append((titles, prefix, _merged_body(unit)))
                continue
            section = unit[0]
            prefix = titles_prefix(article.title, section.path)
            try:
                chunker = _SectionChunker(self.costs, self.params, self.costs(prefix), groups)
            except ChunkingError as exc:
                raise ChunkingError(f"{article.id}, {section_title(section.path)}: {exc}") from None
            for pieces in chunker.pack(chunker.pieces(section.blocks)):
                drafts.append(((section_title(section.path),), prefix, assemble(pieces)))

        chunks = []
        for index, (titles, prefix, text) in enumerate(drafts):
            embedded = self._embedded(prefix, text)
            token_count = self.costs.count(embedded)
            if token_count > self.params.max_tokens:
                raise ChunkingError(
                    f"{article.id}#{index:04d} ({titles[0]}) has {token_count} tokens, "
                    f"over the limit of {self.params.max_tokens}"
                )
            chunks.append(
                Chunk(
                    article_id=article.id,
                    chunk_index=index,
                    title=article.title,
                    subject=article.subject,
                    section_titles=titles,
                    text=text,
                    embedded_text=embedded,
                    source_url=article.source_url,
                    token_count=token_count,
                )
            )
        return chunks

    def chunk_articles(self, articles: Iterable[Article]) -> list[Chunk]:
        return [chunk for article in articles for chunk in self.chunk_article(article)]

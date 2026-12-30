"""Split an article's Markdown into sections (by #, ## and ###) and blocks.

Only the Markdown the corpus uses is handled: ATX headings, paragraphs, fenced code
blocks, pipe tables, block quotes and (nested) lists. A line inside a fenced code
block is never a heading, even if it starts with "#".
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

BlockKind = Literal["paragraph", "code", "table", "list", "quote"]

_HEADING = re.compile(r"^(#{1,3})[ \t]+(.+?)[ \t]*$")
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_LIST_ITEM = re.compile(r"^([ \t]*)(?:[-*+]|\d{1,9}[.)])(?:[ \t]+|$)")


@dataclass(frozen=True)
class Block:
    kind: BlockKind
    text: str
    items: tuple[str, ...] = ()
    """For a list: its top-level items, each with its own nested lines."""


@dataclass(frozen=True)
class Section:
    path: tuple[str, ...]
    """Heading titles from ## down: () for the lead, ("A",) for ## A, ("A", "B") for ### B."""
    group: int | None
    """Which ## heading the section belongs to (counted from 1); None for the lead and for
    a ### that has no ## above it. Only sections of the same group may be merged."""
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class Document:
    title: str | None
    """The text of the leading "# " heading, if there is one."""
    sections: tuple[Section, ...]
    """Sections in document order; sections without any text are left out."""


def _fence_marker(line: str) -> str | None:
    match = _FENCE.match(line)
    return match.group(1) if match else None


def _closes_fence(line: str, marker: str) -> bool:
    stripped = line.strip()
    return (
        len(stripped) >= len(marker)
        and set(stripped) == {marker[0]}
        and stripped.startswith(marker)
    )


def _fence_end(lines: list[str], start: int) -> int:
    """Index just past the code block that opens at `lines[start]` (end of input if unclosed)."""
    marker = _fence_marker(lines[start])
    assert marker is not None
    for i in range(start + 1, len(lines)):
        if _closes_fence(lines[i], marker):
            return i + 1
    return len(lines)


def parse_document(text: str) -> Document:
    """Split Markdown (with LF line endings) into its title and non-empty sections."""
    lines = text.split("\n")
    title: str | None = None
    sections: list[Section] = []
    path: tuple[str, ...] = ()
    group: int | None = None
    groups_seen = 0
    body: list[str] = []

    def close_section() -> None:
        blocks = parse_blocks(body)
        if blocks:
            sections.append(Section(path=path, group=group, blocks=tuple(blocks)))

    i = 0
    while i < len(lines):
        line = lines[i]
        if _fence_marker(line):
            end = _fence_end(lines, i)
            body.extend(lines[i:end])
            i = end
            continue
        heading = _HEADING.match(line)
        if heading is None:
            body.append(line)
            i += 1
            continue
        level, heading_text = len(heading.group(1)), heading.group(2)
        i += 1
        if level == 1 and title is None and not sections and not any(s.strip() for s in body):
            title = heading_text
            continue
        close_section()
        body = []
        if level <= 2:
            groups_seen += 1
            path, group = (heading_text,), groups_seen
        elif group is not None:
            path = (path[0], heading_text)
        else:
            path = (heading_text,)
    close_section()
    return Document(title=title, sections=tuple(sections))


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def parse_blocks(lines: list[str]) -> list[Block]:
    """Group a section's lines into blocks. Blank lines separate blocks, except inside code
    blocks and inside list items (an indented line after a blank line continues the item)."""
    blocks: list[Block] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if _fence_marker(line):
            end = _fence_end(lines, i)
            blocks.append(Block("code", "\n".join(lines[i:end])))
            i = end
        elif _LIST_ITEM.match(line):
            end = _list_end(lines, i)
            block_lines = lines[i:end]
            blocks.append(Block("list", "\n".join(block_lines), _list_items(block_lines)))
            i = end
        elif line.startswith("|"):
            end = _run_end(lines, i, lambda s: s.startswith("|"))
            blocks.append(Block("table", "\n".join(lines[i:end])))
            i = end
        elif line.startswith(">"):
            end = _run_end(lines, i, lambda s: s.startswith(">"))
            blocks.append(Block("quote", "\n".join(lines[i:end])))
            i = end
        else:
            end = _run_end(lines, i, _continues_paragraph)
            blocks.append(Block("paragraph", "\n".join(lines[i:end])))
            i = end
    return blocks


def _continues_paragraph(line: str) -> bool:
    return bool(
        line.strip()
        and not _fence_marker(line)
        and not _LIST_ITEM.match(line)
        and not line.startswith(("|", ">"))
    )


def _run_end(lines: list[str], start: int, keep: Callable[[str], bool]) -> int:
    end = start + 1
    while end < len(lines) and keep(lines[end]):
        end += 1
    return end


def _list_end(lines: list[str], start: int) -> int:
    base = _indent(lines[start])
    i, n = start + 1, len(lines)
    end = i
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        item = _LIST_ITEM.match(line)
        if _indent(line) > base or (item and _indent(line) == base):
            if _fence_marker(line):
                i = _fence_end(lines, i)
            else:
                i += 1
            end = i
            continue
        break
    return end


def _list_items(block_lines: list[str]) -> tuple[str, ...]:
    """Split a list block into its top-level items, dropping blank lines between items."""
    base = _indent(block_lines[0])
    items: list[list[str]] = []
    i = 0
    while i < len(block_lines):
        line = block_lines[i]
        if _LIST_ITEM.match(line) and _indent(line) <= base:
            items.append([line])
            i += 1
            continue
        if _fence_marker(line):
            end = _fence_end(block_lines, i)
            items[-1].extend(block_lines[i:end])
            i = end
            continue
        items[-1].append(line)
        i += 1
    return tuple("\n".join(item).strip("\n") for item in items)


def split_list_item(item: str) -> tuple[str, list[str]]:
    """Split one list item into its first line and its nested sub-items.

    Lines that are not a nested item marker stay with the sub-item before them. Returns
    (item, []) if the item has no nested sub-items.
    """
    lines = item.split("\n")
    head, rest = lines[0], lines[1:]
    children: list[list[str]] = []
    i = 0
    while i < len(rest):
        line = rest[i]
        if _fence_marker(line):
            end = _fence_end(rest, i)
            target = children[-1] if children else None
            if target is None:
                return item, []
            target.extend(rest[i:end])
            i = end
            continue
        if _LIST_ITEM.match(line):
            children.append([line])
        elif children:
            children[-1].append(line)
        elif line.strip():
            return item, []  # text before the first sub-item: keep the item as prose
        i += 1
    if not children:
        return item, []
    return head, ["\n".join(child).strip("\n") for child in children]


def table_header(text: str) -> tuple[str, list[str]]:
    """Split a pipe table into its header (header row plus separator) and body rows."""
    lines = text.split("\n")
    if len(lines) >= 2 and re.fullmatch(r"\|?[\s:|-]+\|?", lines[1]) and "-" in lines[1]:
        return "\n".join(lines[:2]), lines[2:]
    return "", lines

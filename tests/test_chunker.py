"""Chunker tests with a fake token counter: one token per word, plus 2 special tokens."""

from __future__ import annotations

import itertools
import re

import pytest

from hybrid_rag.config import load_settings
from hybrid_rag.indexing.chunker import (
    Chunker,
    ChunkingError,
    ChunkingParams,
    split_sentences,
)
from hybrid_rag.indexing.loader import Article

SPECIAL = 2


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split()) + SPECIAL


def article(text: str, title: str = "Test article", article_id: str = "test") -> Article:
    return Article(id=article_id, title=title, subject="networking", revision=123, text=text)


def chunk(text: str, **params: int) -> list:
    """Chunk one article. Merging is off unless a test sets merge_min_tokens, so the
    splitting tests see one section per chunk."""
    params.setdefault("merge_min_tokens", 0)
    return Chunker(WordCounter(), ChunkingParams(**params)).chunk_article(article(text))


def sentences(count: int, words: int = 10, start: int = 0) -> str:
    """`count` distinct sentences of `words` words each."""
    return " ".join(
        "S" + str(n) + " " + " ".join(f"w{n}x{i}" for i in range(words - 2)) + " end."
        for n in range(start, start + count)
    )


# --------------------------------------------------------------------------- basics


def test_short_sections_give_one_chunk_each_with_titles_prefix() -> None:
    chunks = chunk(
        "# Test article\n\nLead text.\n\n## Usage\n\nUsage text.\n\n### Detail\n\nMore.\n"
    )
    assert [c.section_titles for c in chunks] == [
        ("Introduction",),
        ("Usage",),
        ("Usage > Detail",),
    ]
    assert chunks[0].embedded_text == "Test article\n\nLead text."
    assert chunks[2].embedded_text == "Test article > Usage > Detail\n\nMore."
    assert chunks[2].text == "More."


def test_chunk_fields_ids_and_token_counts() -> None:
    chunks = chunk("# Test article\n\nLead.\n\n## A\n\nOne two three.\n")
    assert [c.chunk_id for c in chunks] == ["test#0000", "test#0001"]
    first = chunks[1]
    assert (first.article_id, first.title, first.subject) == ("test", "Test article", "networking")
    assert first.source_url == "https://en.wikipedia.org/w/index.php?title=Test_article&oldid=123"
    assert first.token_count == WordCounter().count(first.embedded_text)


def test_same_input_gives_the_same_chunks() -> None:
    text = "# T\n\n" + "\n\n".join(f"## S{i}\n\n{sentences(40, start=i * 40)}" for i in range(3))
    assert chunk(text) == chunk(text)


def test_empty_sections_are_skipped() -> None:
    chunks = chunk("# T\n\n## Empty parent\n\n### Child\n\nText.\n\n## Also empty\n")
    assert [c.section_titles for c in chunks] == [("Empty parent > Child",)]
    assert chunks[0].embedded_text.startswith("Test article > Empty parent > Child\n\n")


def test_article_without_headings_falls_back_to_paragraphs() -> None:
    paragraphs = [sentences(10, start=i * 10) for i in range(8)]  # 8 x 100 words
    chunks = chunk("\n\n".join(paragraphs))
    assert len(chunks) >= 3
    assert all(c.section_titles == ("Introduction",) for c in chunks)
    for c in chunks:
        assert c.token_count <= 350
        # Cut only between paragraphs and sentences: every chunk ends a sentence.
        assert c.text.endswith("end.")


def test_hash_line_in_code_does_not_start_a_section() -> None:
    chunks = chunk("# T\n\n## Routes\n\nText.\n\n```console\n# run show route\n```\n")
    assert len(chunks) == 1
    assert "# run show route" in chunks[0].text


# --------------------------------------------------------------------------- splitting


def test_long_section_is_split_into_balanced_chunks_within_the_target() -> None:
    chunks = chunk(f"# T\n\n## Long\n\n{sentences(80)}\n")  # 800 words
    sizes = [c.token_count for c in chunks]
    assert len(chunks) == 3
    assert max(sizes) <= 350
    assert max(sizes) - min(sizes) <= 40  # no tiny last chunk


def test_overlap_repeats_the_end_of_the_previous_chunk_within_a_section() -> None:
    chunks = chunk(f"# T\n\n## Long\n\n{sentences(80)}\n")
    assert len(chunks) == 3
    for previous, current in itertools.pairwise(chunks):
        # The longest run of current's first sentences that ends the previous chunk.
        shared = ""
        lead: list[str] = []
        for sentence in split_sentences(current.text):
            lead.append(sentence)
            if previous.text.endswith(" ".join(lead)):
                shared = " ".join(lead)
        assert 0 < len(shared.split()) <= 50


def test_no_overlap_across_sections() -> None:
    chunks = chunk(f"# T\n\n## A\n\n{sentences(40)}\n\n## B\n\n{sentences(40, start=100)}\n")
    b_chunks = [c for c in chunks if c.section_titles == ("B",)]
    assert "S0 " not in b_chunks[0].text and "S39 " not in b_chunks[0].text


def test_overlap_setting_zero_means_no_overlap() -> None:
    chunks = chunk(f"# T\n\n## Long\n\n{sentences(80)}\n", overlap_tokens=0)
    assert len(chunks) == 3
    assert sum(len(c.text.split()) for c in chunks) == 800  # every word exactly once


def test_long_sentence_is_split_by_words() -> None:
    long_sentence = " ".join(f"w{i}" for i in range(900)) + "."
    chunks = chunk(f"# T\n\n## A\n\n{long_sentence}\n")
    assert all(c.token_count <= 350 for c in chunks)
    assert len(chunks) >= 3


def test_target_and_overlap_come_from_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_RAG_CHUNK_SIZE_TOKENS", "120")
    monkeypatch.setenv("HYBRID_RAG_CHUNK_OVERLAP_TOKENS", "0")
    params = ChunkingParams.from_settings(load_settings(env_file=None))
    assert (params.target_tokens, params.overlap_tokens, params.max_tokens) == (120, 0, 512)
    chunks = Chunker(WordCounter(), params).chunk_article(article(f"## A\n\n{sentences(40)}"))
    assert all(c.token_count <= 120 for c in chunks)


# --------------------------------------------------------------------------- whole units


def test_code_block_over_the_target_stays_whole_up_to_the_hard_limit() -> None:
    code = "```python\n" + "\n".join(f"x{i} = {i}" for i in range(140)) + "\n```"  # ~420 words
    chunks = chunk(f"# T\n\n## Code\n\nIntro.\n\n{code}\n")
    code_chunks = [c for c in chunks if "```python" in c.text]
    assert len(code_chunks) == 1
    assert code in code_chunks[0].text
    assert 350 < code_chunks[0].token_count <= 512


def test_code_block_over_the_hard_limit_is_split_into_fenced_parts() -> None:
    code = "```c\n" + "\n".join(f"int x{i} = {i};" for i in range(200)) + "\n```"  # ~800 words
    chunks = chunk(f"# T\n\n## Code\n\n{code}\n")
    assert len(chunks) >= 3
    for c in chunks:
        assert c.text.startswith("```c\n") and c.text.endswith("\n```")
        assert c.token_count <= 350
    lines = [line for c in chunks for line in c.text.split("\n") if line.startswith("int ")]
    assert lines == [f"int x{i} = {i};" for i in range(200)]  # nothing lost, no overlap in code


def test_split_table_repeats_its_header_and_keeps_rows_whole() -> None:
    rows = "\n".join(
        f"| r{i} | " + " ".join(f"c{i}x{j}" for j in range(8)) + " |" for i in range(80)
    )
    table = "| Name | Value |\n|---|---|\n" + rows
    chunks = chunk(f"# T\n\n## Table\n\n{table}\n")
    assert len(chunks) >= 3
    for c in chunks:
        assert c.text.startswith("| Name | Value |\n|---|---|\n| r")
        assert all(re.fullmatch(r"\| r\d+ \| .* \|", row) for row in c.text.split("\n")[2:])
        assert c.token_count <= 350
    body_rows = {row for c in chunks for row in c.text.split("\n")[2:]}
    assert len(body_rows) == 80


def test_small_table_stays_whole() -> None:
    table = "| A | B |\n|---|---|\n| 1 | 2 |"
    chunks = chunk(f"# T\n\n## Table\n\nIntro:\n\n{table}\n")
    assert chunks[0].text == f"Intro:\n\n{table}"


def test_list_item_over_the_target_stays_whole_up_to_the_hard_limit() -> None:
    big_item = "- " + sentences(40)  # 400 words
    items = "\n".join([big_item, "- small one.", "- small two."])
    chunks = chunk(f"# T\n\n## List\n\n{items}\n")
    assert any(c.text == big_item for c in chunks)
    assert all(c.token_count <= 512 for c in chunks)


def test_nested_list_item_over_the_hard_limit_repeats_its_first_line() -> None:
    children = "\n".join(f"   - {sentences(5, start=i * 5)}" for i in range(12))  # 600 words
    chunks = chunk(f"# T\n\n## Steps\n\n1. Negotiation phase:\n{children}\n")
    assert len(chunks) >= 2
    for c in chunks:
        assert c.text.startswith("1. Negotiation phase:\n   - ")
        assert c.token_count <= 350


def test_lead_in_line_is_not_left_at_the_end_of_a_chunk() -> None:
    text = f"# T\n\n## A\n\n{sentences(33)}\n\n**Marker: 128 bits**\n\n{sentences(20, start=50)}\n"
    chunks = chunk(text)
    assert len(chunks) >= 2
    assert not any(c.text.endswith("**Marker: 128 bits**") for c in chunks)
    assert any("**Marker: 128 bits**\n\nS50 " in c.text for c in chunks)


def test_lead_in_never_pushes_a_chunk_over_the_target() -> None:
    # Text, then a long lead-in and a table that only fits the target on its own.
    rows = "\n".join(
        f"| r{i} | " + " ".join(f"c{i}x{j}" for j in range(20)) + " |" for i in range(13)
    )
    lead_in = " ".join(f"intro{i}" for i in range(40)) + " states:"
    text = f"# T\n\n## A\n\n{sentences(5)}\n\n{lead_in}\n\n| A | B |\n|---|---|\n{rows}\n"
    chunks = chunk(text)
    assert len(chunks) == 2
    assert all(c.token_count <= 350 for c in chunks)
    assert chunks[0].text.endswith("states:")
    assert chunks[1].text.endswith(rows)


def test_every_chunk_is_within_the_hard_limit() -> None:
    text = "# T\n\n" + "\n\n".join(
        f"## S{i}\n\n{sentences(30 + 7 * i, start=100 * i)}" for i in range(6)
    )
    assert all(c.token_count <= 512 for c in chunk(text))


def test_prefix_too_long_for_the_budget_is_an_error() -> None:
    heading = " ".join(["word"] * 340)
    with pytest.raises(ChunkingError, match="titles prefix"):
        chunk(f"# T\n\n## {heading}\n\nText.\n")


# --------------------------------------------------------------------------- sentences


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One. Two! Three? Four", ["One.", "Two!", "Three?", "Four"]),
        ("See e.g. this. And i.e. that.", ["See e.g. this.", "And i.e. that."]),
        ("Codd and E. F. Codd wrote it. Then.", ["Codd and E. F. Codd wrote it.", "Then."]),
        (
            "Ratio `\\tfrac{k}{k-h+1}. X` holds. Next.",
            ["Ratio `\\tfrac{k}{k-h+1}. X` holds.", "Next."],
        ),
        ("Version 2.0 is out. It works.", ["Version 2.0 is out.", "It works."]),
        ('He said "Stop." Then left.', ['He said "Stop."', "Then left."]),
        ("lowercase. after a period stays", ["lowercase. after a period stays"]),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


# --------------------------------------------------------------------------- merging

MERGE_ARTICLE = """\
# T

## Parent

Short parent intro.

### Child one

Short child one.

### Child two

Short child two.

## Other

Short other.
"""


def test_merging_is_on_by_default_and_zero_turns_it_off() -> None:
    assert ChunkingParams().merge_min_tokens == 100
    default = Chunker(WordCounter()).chunk_article(article(MERGE_ARTICLE))
    assert [len(c.section_titles) for c in default] == [3, 1]
    assert len(chunk(MERGE_ARTICLE, merge_min_tokens=0)) == 4


def test_short_siblings_under_one_parent_are_merged() -> None:
    chunks = chunk(MERGE_ARTICLE, merge_min_tokens=30)
    assert [c.section_titles for c in chunks] == [
        ("Parent", "Parent > Child one", "Parent > Child two"),
        ("Other",),
    ]
    merged = chunks[0]
    assert merged.embedded_text.startswith("Test article > Parent\n\nShort parent intro.")
    assert "### Child one\n\nShort child one.\n\n### Child two\n\nShort child two." in merged.text


def test_merging_never_crosses_a_level_two_heading_or_an_article() -> None:
    merged = [("Parent", "Parent > Child one", "Parent > Child two"), ("Other",)]
    assert [c.section_titles for c in chunk(MERGE_ARTICLE, merge_min_tokens=1000)] == merged
    both = Chunker(WordCounter(), ChunkingParams(merge_min_tokens=1000)).chunk_articles(
        [article(MERGE_ARTICLE), article(MERGE_ARTICLE, article_id="other")]
    )
    assert [(c.article_id, c.section_titles) for c in both] == [
        ("test", merged[0]),
        ("test", merged[1]),
        ("other", merged[0]),
        ("other", merged[1]),
    ]


def test_merge_stops_at_the_target_size() -> None:
    text = (
        f"# T\n\n## P\n\nTiny.\n\n### A\n\n{sentences(30)}\n\n### B\n\n{sentences(30, start=50)}\n"
    )
    chunks = chunk(text, merge_min_tokens=20)
    assert [c.section_titles for c in chunks] == [("P", "P > A"), ("P > B",)]
    assert all(c.token_count <= 350 for c in chunks)


def test_lead_is_never_merged() -> None:
    chunks = chunk("# T\n\nLead.\n\n## A\n\nShort.\n", merge_min_tokens=100)
    assert [c.section_titles for c in chunks] == [("Introduction",), ("A",)]


# --------------------------------------------------------------------------- params


@pytest.mark.parametrize(
    "params",
    [
        {"target_tokens": 0},
        {"target_tokens": 600},
        {"overlap_tokens": 350},
        {"merge_min_tokens": -1},
    ],
)
def test_bad_params_are_rejected(params: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ChunkingParams(**params)

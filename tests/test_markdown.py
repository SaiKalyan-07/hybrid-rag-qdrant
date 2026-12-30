from hybrid_rag.indexing.markdown import (
    parse_document,
    split_list_item,
    table_header,
)

ARTICLE = """\
# Border Gateway Protocol

Lead paragraph.

## Operation

Intro to operation.

### Multi-exit discriminators

Some text.

```console
# run show ospf route
## not a heading either
```

## Packet format

### Message header format

Header text.
"""


def test_title_lead_and_heading_paths() -> None:
    doc = parse_document(ARTICLE)
    assert doc.title == "Border Gateway Protocol"
    assert [s.path for s in doc.sections] == [
        (),
        ("Operation",),
        ("Operation", "Multi-exit discriminators"),
        ("Packet format", "Message header format"),
    ]


def test_hash_line_inside_a_code_block_is_not_a_heading() -> None:
    section = parse_document(ARTICLE).sections[2]
    assert [b.kind for b in section.blocks] == ["paragraph", "code"]
    assert "# run show ospf route\n## not a heading either" in section.blocks[1].text


def test_empty_sections_are_skipped_but_their_titles_stay_in_child_paths() -> None:
    doc = parse_document(ARTICLE)
    assert ("Packet format",) not in [s.path for s in doc.sections]
    assert doc.sections[-1].path == ("Packet format", "Message header format")


def test_groups_follow_the_level_two_heading() -> None:
    doc = parse_document(ARTICLE)
    assert [s.group for s in doc.sections] == [None, 1, 1, 2]


def test_article_without_headings_is_one_lead_section() -> None:
    doc = parse_document("First paragraph.\n\nSecond paragraph.\n")
    assert doc.title is None
    assert len(doc.sections) == 1
    assert doc.sections[0].path == ()
    assert [b.text for b in doc.sections[0].blocks] == ["First paragraph.", "Second paragraph."]


def test_level_three_heading_without_a_level_two_parent_has_no_group() -> None:
    doc = parse_document("# T\n\n### Orphan\n\nText.\n")
    assert doc.sections[0].path == ("Orphan",)
    assert doc.sections[0].group is None


def test_block_kinds() -> None:
    text = (
        "# T\n\nPara line.\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n> Quote.\n\n"
        "- one\n- two\n\n```\ncode\n```\n"
    )
    blocks = parse_document(text).sections[0].blocks
    assert [b.kind for b in blocks] == ["paragraph", "table", "quote", "list", "code"]
    assert blocks[3].items == ("- one", "- two")


def test_list_item_keeps_its_indented_code_block_across_blank_lines() -> None:
    text = (
        "# T\n\n- Transaction 1:\n\n  ```sql\n  BEGIN;\n\n  SELECT 1;\n  ```\n\n"
        "- Transaction 2: `ROLLBACK;`\n\nAfter the list.\n"
    )
    blocks = parse_document(text).sections[0].blocks
    assert [b.kind for b in blocks] == ["list", "paragraph"]
    assert blocks[0].items == (
        "- Transaction 1:\n\n  ```sql\n  BEGIN;\n\n  SELECT 1;\n  ```",
        "- Transaction 2: `ROLLBACK;`",
    )


def test_nested_list_items_stay_with_their_parent() -> None:
    text = "1. Negotiation phase:\n   - Hello.\n   - Reply.\n2. Next step.\n"
    blocks = parse_document(text).sections[0].blocks
    assert blocks[0].items == ("1. Negotiation phase:\n   - Hello.\n   - Reply.", "2. Next step.")


def test_split_list_item_into_head_and_sub_items() -> None:
    head, children = split_list_item("1. Negotiation phase:\n   - Hello.\n   - Reply.\n     More.")
    assert head == "1. Negotiation phase:"
    assert children == ["   - Hello.", "   - Reply.\n     More."]
    assert split_list_item("- just one line") == ("- just one line", [])


def test_table_header_is_the_header_row_and_separator() -> None:
    header, rows = table_header("| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |")
    assert header == "| A | B |\n|---|---|"
    assert rows == ["| 1 | 2 |", "| 3 | 4 |"]
    assert table_header("| 1 | 2 |") == ("", ["| 1 | 2 |"])

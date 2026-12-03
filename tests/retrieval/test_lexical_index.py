from memory.retrieval.lexical_index import LexicalIndex


def test_lexical_index_keeps_exact_terms_and_stable_ties() -> None:
    index = LexicalIndex({
        "correct": "Zoë did not reserve AX-7 on 2026-12-04.",
        "wrong": "Zoë did reserve AX-70 on 2026-12-040.",
        "b": "The quincunx moved.",
        "a": "A quincunx moved.",
    })

    assert [key for key, _ in index.rank("AX-7 2026-12-04 not", 5)] == ["correct"]
    assert [key for key, _ in index.rank("ZOË", 5)] == ["wrong", "correct"]
    assert [key for key, _ in index.rank("quincunx", 1)] == ["a"]
    assert index.rank("who is in the zyzygy", 5) == []
    assert LexicalIndex({}).rank("AX-7", 5) == []


def test_lexical_index_does_not_follow_mutable_input() -> None:
    rows = {"old": "stale value"}
    index = LexicalIndex(rows)
    rows.clear()
    assert index.rank("stale", 5)[0][0] == "old"
    assert LexicalIndex(rows).rank("stale", 5) == []

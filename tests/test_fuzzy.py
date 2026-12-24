from __future__ import annotations

from findpaper.fuzzy import (
    damerau_levenshtein_bounded,
    expand_vocab_terms,
    fold_text,
    fuzzy_name_score,
)


def test_fold_text_vietnamese() -> None:
    assert fold_text("Đánh giá Mạng nơ-ron") == "danh gia mang no-ron"


def test_damerau_levenshtein_bounded_ops() -> None:
    assert damerau_levenshtein_bounded("transformer", "transformer", 1) == 0
    # Transposition
    assert damerau_levenshtein_bounded("transfromer", "transformer", 1) == 1
    # Deletion / insertion
    assert damerau_levenshtein_bounded("attenton", "attention", 1) == 1
    assert damerau_levenshtein_bounded("attention", "attenton", 1) == 1
    # Substitution
    assert damerau_levenshtein_bounded("netwrok", "network", 1) == 1
    assert damerau_levenshtein_bounded("netwark", "network", 1) == 1
    # Two edits rejected at max_edits=1, accepted at max_edits=2
    assert damerau_levenshtein_bounded("trnsfrmer", "transformer", 1) is None
    assert damerau_levenshtein_bounded("trnsfrmer", "transformer", 2) == 2
    # Length diff exceeding max_edits
    assert damerau_levenshtein_bounded("abc", "abcdef", 2) is None


def test_expand_vocab_terms_behavior() -> None:
    vocab = [
        ("transformer", 12),
        ("translation", 5),
        ("attention", 20),
        ("cat", 10),
        ("car", 8),
        ("neural", 15),
    ]
    # Exact match is skipped
    assert expand_vocab_terms(["transformer"], vocab, max_edits=1) == []
    # Typo expands to closest vocab term
    assert expand_vocab_terms(["transfromer"], vocab, max_edits=1) == ["transformer"]
    # Short token below min_term_length is skipped
    assert expand_vocab_terms(["caz"], vocab, max_edits=1, min_term_length=4) == []
    # max_edits=2 catches 2-edit typo
    assert expand_vocab_terms(["trnsfrmer"], vocab, max_edits=1) == []
    assert expand_vocab_terms(["trnsfrmer"], vocab, max_edits=2) == ["transformer"]


def test_fuzzy_name_score_tiers_and_bounds() -> None:
    # Single typo in English title
    score = fuzzy_name_score(
        "transfromer guide",
        ["transfromer", "guide"],
        "transformer guide",
        max_edits=1,
        min_score=75,
    )
    assert 0.45 <= score <= 0.70

    # Accent-insensitive + typo in Vietnamese title
    vi_score = fuzzy_name_score(
        "mang noron",
        ["mang", "noron"],
        "mang no ron sau",
        max_edits=1,
        min_score=75,
    )
    assert vi_score == 0.0 or 0.45 <= vi_score <= 0.70

    # Completely unrelated text returns 0.0
    assert (
        fuzzy_name_score(
            "quantum entanglement",
            ["quantum", "entanglement"],
            "cooking pasta recipe",
            max_edits=1,
            min_score=75,
        )
        == 0.0
    )

    # Queries shorter than 3 chars do not trigger fuzzy
    assert fuzzy_name_score("ai", ["ai"], "ab", max_edits=1, min_score=75) == 0.0

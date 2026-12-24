"""Fuzzy matching utilities powered by rapidfuzz (C++ bit-parallel OSA/Levenshtein)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from rapidfuzz import fuzz
from rapidfuzz.distance import OSA

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def fold_text(text: str) -> str:
    """Lowercase and strip Vietnamese/Unicode diacritics for accent-insensitive matching."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d")


def damerau_levenshtein_bounded(a: str, b: str, max_edits: int) -> int | None:
    """Compute Optimal String Alignment distance if <= max_edits, else None.

    Supports insert, delete, substitute, and adjacent transposition.
    """
    if max_edits < 0:
        return None
    if a == b:
        return 0
    if abs(len(a) - len(b)) > max_edits:
        return None
    dist = OSA.distance(a, b, score_cutoff=max_edits)
    return int(dist) if dist <= max_edits else None


def expand_vocab_terms(
    query_tokens: Sequence[str],
    vocab: Sequence[tuple[str, int]],
    *,
    max_edits: int = 1,
    min_term_length: int = 4,
    max_expansions_per_token: int = 3,
) -> list[str]:
    """Expand out-of-vocabulary query tokens using bounded OSA distance via rapidfuzz.

    Tokens already present in ``vocab`` or shorter than ``min_term_length`` are skipped.
    """
    if not query_tokens or not vocab or max_edits < 1 or max_expansions_per_token < 1:
        return []

    vocab_set = {term for term, _ in vocab}
    seen_query: set[str] = set()
    expanded: list[str] = []
    seen_expanded: set[str] = set()

    for raw_tok in query_tokens:
        token = fold_text(raw_tok).strip()
        if not token or token in seen_query:
            continue
        seen_query.add(token)
        if token in vocab_set or len(token) < min_term_length:
            continue

        effective_edits = 1 if len(token) <= 4 else max_edits
        tok_len = len(token)
        candidates: list[tuple[int, int, str]] = []
        for term, doc_freq in vocab:
            if abs(len(term) - tok_len) > effective_edits:
                continue
            dist = OSA.distance(token, term, score_cutoff=effective_edits)
            if 0 < dist <= effective_edits:
                candidates.append((int(dist), -int(doc_freq), term))

        candidates.sort()
        for _, _, term in candidates[:max_expansions_per_token]:
            if term not in seen_expanded and term not in seen_query:
                seen_expanded.add(term)
                expanded.append(term)

    return expanded


def fuzzy_name_score(
    folded_query: str,
    query_tokens: Sequence[str],
    candidate_text: str,
    *,
    max_edits: int = 1,
    min_score: int = 75,
) -> float:
    """Return a fuzzy match score in [0.45, 0.70], or 0.0 if below min_score.

    Always scores below exact/prefix/substring/token tiers (0.75..1.0).
    """
    if len(folded_query) < 3 or not candidate_text:
        return 0.0

    best_pct = 0.0

    # 1. Token-level fuzzy matching (every query token must match some candidate token)
    if query_tokens:
        cand_tokens = _TOKEN_RE.findall(candidate_text)
        if cand_tokens:
            token_scores: list[float] = []
            all_matched = True
            for qtok in query_tokens:
                if not qtok:
                    continue
                q_best = 0.0
                q_len = len(qtok)
                effective_edits = 1 if q_len <= 4 else max_edits
                for ctok in cand_tokens:
                    if qtok in ctok:
                        q_best = 100.0
                        break
                    if q_len < 3:
                        continue
                    if abs(len(ctok) - q_len) > effective_edits:
                        continue
                    dist = OSA.distance(qtok, ctok, score_cutoff=effective_edits)
                    if dist <= effective_edits:
                        pct = (1.0 - dist / max(q_len, len(ctok))) * 100.0
                        if pct > q_best:
                            q_best = pct
                if q_best <= 0.0:
                    all_matched = False
                    break
                token_scores.append(q_best)
            if all_matched and token_scores:
                avg_pct = round(sum(token_scores) / len(token_scores))
                if avg_pct > best_pct:
                    best_pct = float(avg_pct)

    # 2. Whole-string ratio for short candidates (bounded by total edit budget)
    if len(candidate_text) <= len(folded_query) * 3:
        total_edit_budget = max_edits * max(1, len(query_tokens))
        if OSA.distance(folded_query, candidate_text, score_cutoff=total_edit_budget) <= (
            total_edit_budget
        ):
            ratio_pct = round(fuzz.ratio(folded_query, candidate_text, score_cutoff=min_score))
            if ratio_pct > best_pct:
                best_pct = float(ratio_pct)

    if best_pct < min_score:
        return 0.0

    if min_score >= 100:
        return 0.70
    normalized = (best_pct - min_score) / (100.0 - min_score)
    normalized = min(1.0, max(0.0, normalized))
    return round(0.45 + 0.25 * normalized, 4)

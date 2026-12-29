"""Answer normalization, exact match and token F1."""

import re
import string
from collections.abc import Sequence

__all__ = ["exact_match", "normalize_answer", "token_f1"]


def normalize_answer(text: str) -> str:
    """Normalize an answer for comparison.

    Steps (in order):
    1. lower case
    2. delete every character of ``string.punctuation``
    3. replace whole words ``a``, ``an``, ``the`` with a space
    4. collapse whitespace and strip
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    for article in ("a", "an", "the"):
        text = re.sub(rf"\b{article}\b", " ", text)
    text = " ".join(text.split())
    return text


def exact_match(prediction: str, golds: Sequence[str]) -> float:
    """1.0 if the normalized prediction equals any normalized gold; else 0.0.

    Raises ``ValueError`` if *golds* is empty.
    """
    if not golds:
        raise ValueError("golds must not be empty")
    norm_pred = normalize_answer(prediction)
    return 1.0 if any(norm_pred == normalize_answer(g) for g in golds) else 0.0


def token_f1(prediction: str, golds: Sequence[str]) -> float:
    """Best token-level F1 over the gold answers.

    Tokens are the normalized text split at whitespace, counted with repeats
    (multiset).  Returns 0.0 when no match is found (including when both
    sides are empty after normalizing).

    Raises ``ValueError`` if *golds* is empty.
    """
    if not golds:
        raise ValueError("golds must not be empty")
    norm_pred_tokens = normalize_answer(prediction).split()
    pred_counts: dict[str, int] = {}
    for t in norm_pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1

    best = 0.0
    for gold in golds:
        norm_gold_tokens = normalize_answer(gold).split()
        gold_counts: dict[str, int] = {}
        for t in norm_gold_tokens:
            gold_counts[t] = gold_counts.get(t, 0) + 1

        c = sum(min(pred_counts.get(t, 0), gold_counts.get(t, 0)) for t in gold_counts)
        if c == 0:
            continue

        precision = c / len(norm_pred_tokens) if norm_pred_tokens else 0.0
        recall = c / len(norm_gold_tokens) if norm_gold_tokens else 0.0
        if precision + recall == 0:
            continue
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best:
            best = f1

    return best

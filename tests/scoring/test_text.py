"""Tests for memh.scoring.text: answer normalization, exact match and token F1."""

import string

import pytest

from memh.scoring.text import exact_match, normalize_answer, token_f1

NORMALIZED: list[tuple[str, str]] = [
    ("", ""),
    ("Paris", "paris"),
    ("The Cat.", "cat"),
    ("  A   dog,  an\towl and\nTHE fox!  ", "dog owl and fox"),
    ("AN Owl", "owl"),
    ("20 March 851", "20 march 851"),
    # Articles are removed as whole words only.
    ("Theatre of another banana, anthem", "theatre of another banana anthem"),
    # Punctuation is deleted, not turned into a space, and before the articles are looked for.
    ("U.S.A.", "usa"),
    ("can't stop", "cant stop"),
    ("The-end", "theend"),
    ("a.n apple", "apple"),
    ("t,h,e sun", "sun"),
    # Only the characters of string.punctuation are deleted.
    ("Café “Noir” – it’s", "café “noir” – it’s"),
    ("the a an", ""),
    ("?!...", ""),
]


@pytest.mark.parametrize(("text", "expected"), NORMALIZED)
def test_normalize_answer(text: str, expected: str) -> None:
    assert normalize_answer(text) == expected


def test_normalize_answer_deletes_every_punctuation_character() -> None:
    assert normalize_answer(f"x{string.punctuation}y") == "xy"


MATCHES: list[tuple[str, list[str], float]] = [
    ("Paris", ["Paris"], 1.0),
    ("the PARIS!", ["Paris."], 1.0),
    ("1982", ["June 1982", "1982"], 1.0),
    ("June 1982", ["June 1982", "1982"], 1.0),
    ("U.S.A", ["The USA"], 1.0),
    ("London", ["Paris"], 0.0),
    # A part of a gold, or more than a gold, is not a match.
    ("June", ["June 1982"], 0.0),
    ("June 1982 or so", ["June 1982", "1982"], 0.0),
    ("york new", ["new york"], 0.0),
    ("", ["Paris"], 0.0),
    # Both normalize to the empty string, so they are equal.
    ("the", ["a"], 1.0),
]


@pytest.mark.parametrize(("prediction", "golds", "expected"), MATCHES)
def test_exact_match(prediction: str, golds: list[str], expected: float) -> None:
    result = exact_match(prediction, golds)
    assert isinstance(result, float)
    assert result == expected


F1: list[tuple[str, list[str], float]] = [
    ("Paris", ["Paris"], 1.0),
    ("The Eiffel-Tower!", ["eiffeltower"], 1.0),
    ("york new", ["New York"], 1.0),  # order does not count
    # cat sat on mat / cat sat: c=2, P=2/4, R=2/2, F1=2*0.5*1/1.5
    ("The cat sat on the mat", ["cat sat"], 2 / 3),
    # the same the other way round: P=1, R=0.5
    ("cat sat", ["The cat sat on the mat"], 2 / 3),
    # red green blue / blue yellow purple orange green: c=2, P=2/3, R=2/5,
    # F1=2*(4/15)/(16/15)=0.5
    ("red green blue", ["blue yellow purple orange green"], 0.5),
    # c=min(3,1)=1, P=1/3, R=1, F1=(2/3)/(4/3)
    ("paris paris paris", ["paris"], 0.5),
    # c=min(1,3)=1, P=1, R=1/3
    ("paris", ["paris paris paris"], 0.5),
    # c=min(new 2,1)+min(york 1,2)=2, P=2/3, R=2/3
    ("new new york", ["new york york"], 2 / 3),
    # c=2 (new twice), P=2/3, R=2/3
    ("new new york", ["new new city"], 2 / 3),
    ("duran duran", ["Duran Duran"], 1.0),
    # against "michelle obama": c=1, P=1/3, R=1/2, F1=0.4
    # against "barack obama": c=2, P=2/3, R=1, F1=0.8
    ("barack hussein obama", ["michelle obama", "barack obama"], 0.8),
    ("barack hussein obama", ["barack obama", "michelle obama"], 0.8),
    ("London", ["Paris"], 0.0),
    ("", ["Paris"], 0.0),
    ("Paris", ["the"], 0.0),
    ("", [""], 0.0),
    ("the", ["a", "!"], 0.0),
    # an empty gold does not spoil a good one
    ("Paris", ["the", "Paris"], 1.0),
]


@pytest.mark.parametrize(("prediction", "golds", "expected"), F1)
def test_token_f1(prediction: str, golds: list[str], expected: float) -> None:
    result = token_f1(prediction, golds)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


def test_golds_may_be_any_sequence() -> None:
    assert exact_match("b", ("a", "b")) == 1.0
    assert token_f1("b", ("a", "b")) == 1.0


@pytest.mark.parametrize("prediction", ["Paris", ""])
def test_no_golds_is_an_error(prediction: str) -> None:
    with pytest.raises(ValueError):
        exact_match(prediction, [])
    with pytest.raises(ValueError):
        token_f1(prediction, [])

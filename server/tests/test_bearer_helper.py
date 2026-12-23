"""Unit tests for the shared bearer helper (app.core.bearer.bearer_header_value)."""
import pytest

from app.core.bearer import bearer_header_value


@pytest.mark.parametrize("raw, expected", [
    ("abc", "Bearer abc"),
    ("Bearer abc", "Bearer abc"),
    ("bearer abc", "Bearer abc"),
    ("BEARER abc", "Bearer abc"),
    ("  abc  ", "Bearer abc"),
    ("  Bearer abc  ", "Bearer abc"),
    ("Bearer   abc", "Bearer abc"),
    # Only ONE leading prefix is dropped.
    ("Bearer Bearer abc", "Bearer Bearer abc"),
    # The word alone, with no value after it, is a bare value.
    ("Bearer", "Bearer Bearer"),
    # Empty and missing values give the prefix only, as /connect did before.
    ("", "Bearer "),
    ("   ", "Bearer "),
    (None, "Bearer "),
])
def test_bearer_header_value(raw, expected):
    assert bearer_header_value(raw) == expected


def test_bearer_header_value_is_idempotent_after_one_pass():
    once = bearer_header_value("Bearer abc")
    assert bearer_header_value(once) == once

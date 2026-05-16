"""Unit tests for dynamat.gui.dependencies._kwarg_helpers.

Single tiny function (``_extract_kwarg``) used by both calculation_engine
and generation_engine to find a semantic-pattern input in a kwargs dict
that may use URI local names (``hasStrikerLength``), snake_case param
names (``striker_length``), or mixed shapes.

Validates that:
- Returns the first matching value when a pattern occurs in the key
  (case- and underscore-insensitive).
- Matches URI local-name keys (``hasStrikerLength``) and snake_case
  keys (``striker_length``) with one pattern (``"StrikerLength"``).
- Multiple patterns: returns the first matching value found.
- Returns the supplied default when no key matches.
- Empty kwargs returns default; empty patterns matches nothing.
"""

import pytest

from dynamat.gui.dependencies._kwarg_helpers import _extract_kwarg


class TestExtractKwarg:

    def test_matches_uri_local_name_key(self):
        kwargs = {"hasStrikerLength": 0.5}
        assert _extract_kwarg(kwargs, "StrikerLength") == 0.5

    def test_matches_snake_case_key(self):
        kwargs = {"striker_length": 0.5}
        assert _extract_kwarg(kwargs, "StrikerLength") == 0.5

    def test_matches_camel_case_pattern_against_snake_key(self):
        """Both key + pattern get lower-cased + underscore-stripped."""
        kwargs = {"striker_length": 0.5}
        assert _extract_kwarg(kwargs, "strikerlength") == 0.5

    def test_returns_first_match_when_multiple_keys_match(self):
        """Dict iteration order is insertion order (Python 3.7+); first
        matching key wins."""
        kwargs = {"hasStrikerLength": 0.5, "striker_length": 0.7}
        # First key inserted matches first — returns 0.5
        assert _extract_kwarg(kwargs, "StrikerLength") == 0.5

    def test_multiple_patterns_any_match(self):
        """Any pattern matching any key triggers a return."""
        kwargs = {"bar_diameter": 19.05}
        assert _extract_kwarg(kwargs, "Mass", "Diameter") == 19.05

    def test_no_match_returns_default_none(self):
        kwargs = {"foo": 1, "bar": 2}
        assert _extract_kwarg(kwargs, "DoesNotMatch") is None

    def test_custom_default_returned_on_miss(self):
        kwargs = {"foo": 1}
        assert _extract_kwarg(kwargs, "DoesNotMatch", default=42) == 42

    def test_empty_kwargs_returns_default(self):
        assert _extract_kwarg({}, "Anything", default="missing") == "missing"

    def test_no_patterns_never_matches(self):
        """Calling without patterns: nothing to match against → default."""
        assert _extract_kwarg({"foo": 1}, default="x") == "x"

    def test_zero_value_still_returned(self):
        """0 is a valid value; must not be confused with no-match (None)."""
        kwargs = {"hasMass": 0}
        result = _extract_kwarg(kwargs, "Mass")
        assert result == 0  # not None

    def test_substring_match_in_middle_of_key(self):
        """Pattern can match anywhere in the key, not just prefix."""
        kwargs = {"my_strikerLength_field": 99}
        assert _extract_kwarg(kwargs, "StrikerLength") == 99

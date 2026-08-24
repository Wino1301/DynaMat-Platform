"""Tests for dynamat.mechanical.shpb.reprocess.

Covers the TTL-rewriting half of the uncertainty reprocessor: the
literal parser and the in-place patcher.  ``reprocess_specimen`` itself
needs a full specimen tree plus a loaded ontology and belongs in an
integration test; what is unit-testable — and what quietly breaks a
whole campaign if it regresses — is how the rewrite treats the literals
it finds.

Two properties matter.  The writer emits uncertainties in *two*
serialisation styles (a bare double, and a quoted literal with an
``^^xsd:double`` suffix) and a rewrite must preserve whichever style it
found, or the patched TTL stops round-tripping through the reader that
produced it.  And the patcher must touch only the uncertainty literal on
the series subjects it was given: it walks the file line by line rather
than parsing a graph, so an over-broad match would silently edit a
neighbouring triple.

Validates that:
- ``_parse_unc_token`` splits both styles and returns the suffix needed
  to reconstruct the original form.
- ``_patch_ttl`` rewrites the named series, preserves each one's literal
  style, and leaves other subjects and other predicates untouched.
- Only *changed* values are reported: a value already equal within the
  1e-6 relative tolerance is rewritten in place but not listed as a
  change, so a no-op pass reports nothing.
- ``ReprocessResult`` defaults describe a test that has not run rather
  than one that succeeded.
"""

from __future__ import annotations

import pytest

from dynamat.mechanical.shpb.reprocess import (
    ReprocessResult,
    _parse_unc_token,
    _patch_ttl,
)

TEST_URI = "https://dynamat.utep.edu/ontology#SS316_0040_SHPB"
LOCAL = "SS316_0040_SHPB"


def _ttl(*, incident_style: str = "bare", transmitted: bool = True) -> str:
    """A minimal series TTL in one of the two literal styles."""
    inc = (
        '1.000000e-02' if incident_style == "bare"
        else '"1.000000e-02"^^xsd:double'
    )
    text = (
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
        "\n"
        f"dyn:{LOCAL} a dyn:SHPBCompression ;\n"
        "    dyn:hasTestID \"SS316_0040\" .\n"
        "\n"
        f"dyn:{LOCAL}_incident a dyn:DataSeries ;\n"
        f"    qudt:relativeStandardUncertainty {inc} ;\n"
        "    dyn:hasColumnName \"incident\" .\n"
    )
    if transmitted:
        text += (
            "\n"
            f"dyn:{LOCAL}_transmitted a dyn:DataSeries ;\n"
            '    qudt:relativeStandardUncertainty "2.000000e-02"^^xsd:double ;\n'
            "    dyn:hasColumnName \"transmitted\" .\n"
        )
    return text


# ============================================================================
# Literal parsing
# ============================================================================

class TestParseUncToken:
    """Both serialisation styles the writer emits."""

    def test_bare_double_has_no_suffix(self):
        value, suffix = _parse_unc_token("1.0e-01")
        assert value == pytest.approx(0.1)
        assert suffix == ""

    def test_quoted_typed_literal_returns_its_suffix(self):
        value, suffix = _parse_unc_token('"0.0145"^^xsd:double')
        assert value == pytest.approx(0.0145)
        assert suffix == "^^xsd:double"

    def test_quoted_without_datatype_returns_empty_suffix(self):
        value, suffix = _parse_unc_token('"0.5"')
        assert value == pytest.approx(0.5)
        assert suffix == ""

    def test_negative_exponent_parses(self):
        value, _ = _parse_unc_token("3.25e-05")
        assert value == pytest.approx(3.25e-05)


# ============================================================================
# In-place patching
# ============================================================================

class TestPatchTtl:
    """The line-wise rewrite of series uncertainties."""

    def test_changed_value_is_reported(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        changed = _patch_ttl(ttl, TEST_URI, {"incident": 0.05})
        assert "incident" in changed
        old, new = changed["incident"]
        assert old == pytest.approx(0.01)
        assert new == pytest.approx(0.05)

    def test_new_value_is_written_to_the_file(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        _patch_ttl(ttl, TEST_URI, {"incident": 0.05})
        assert "5.000000e-02" in ttl.read_text(encoding="utf-8")

    def test_bare_style_is_preserved(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(incident_style="bare"), encoding="utf-8")
        _patch_ttl(ttl, TEST_URI, {"incident": 0.05})
        text = ttl.read_text(encoding="utf-8")
        assert "qudt:relativeStandardUncertainty 5.000000e-02" in text

    def test_typed_style_is_preserved(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(incident_style="typed"), encoding="utf-8")
        _patch_ttl(ttl, TEST_URI, {"incident": 0.05})
        text = ttl.read_text(encoding="utf-8")
        assert 'qudt:relativeStandardUncertainty "5.000000e-02"^^xsd:double' in text

    def test_unnamed_series_is_left_alone(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        _patch_ttl(ttl, TEST_URI, {"incident": 0.05})
        text = ttl.read_text(encoding="utf-8")
        assert '"2.000000e-02"^^xsd:double' in text

    def test_other_predicates_are_untouched(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        _patch_ttl(ttl, TEST_URI, {"incident": 0.05})
        text = ttl.read_text(encoding="utf-8")
        assert 'dyn:hasColumnName "incident"' in text
        assert 'dyn:hasTestID "SS316_0040"' in text

    def test_unchanged_value_is_not_reported(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        # Same value the file already carries.
        assert _patch_ttl(ttl, TEST_URI, {"incident": 0.01}) == {}

    def test_value_within_relative_tolerance_is_not_reported(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        # 1e-8 relative drift sits inside the 1e-6 rtol gate.
        assert _patch_ttl(ttl, TEST_URI, {"incident": 0.01 * (1 + 1e-8)}) == {}

    def test_value_outside_relative_tolerance_is_reported(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        assert _patch_ttl(ttl, TEST_URI, {"incident": 0.01 * (1 + 1e-3)}) != {}

    def test_multiple_series_patch_in_one_pass(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        changed = _patch_ttl(
            ttl, TEST_URI, {"incident": 0.05, "transmitted": 0.07}
        )
        assert set(changed) == {"incident", "transmitted"}

    def test_unknown_column_matches_nothing(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        before = ttl.read_text(encoding="utf-8")
        assert _patch_ttl(ttl, TEST_URI, {"no_such_column": 0.5}) == {}
        assert ttl.read_text(encoding="utf-8") == before

    def test_empty_mapping_leaves_the_file_byte_identical(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(_ttl(), encoding="utf-8")
        before = ttl.read_text(encoding="utf-8")
        assert _patch_ttl(ttl, TEST_URI, {}) == {}
        assert ttl.read_text(encoding="utf-8") == before


# ============================================================================
# Result defaults
# ============================================================================

class TestReprocessResultDefaults:
    """A freshly constructed result describes a test that has not run."""

    def test_gate_error_defaults_to_infinity(self):
        assert ReprocessResult(specimen_id="X").gate_error == float("inf")

    def test_not_applied_by_default(self):
        assert ReprocessResult(specimen_id="X").applied is False

    def test_no_changes_by_default(self):
        assert ReprocessResult(specimen_id="X").changes == {}

    def test_not_skipped_by_default(self):
        assert ReprocessResult(specimen_id="X").skipped is None

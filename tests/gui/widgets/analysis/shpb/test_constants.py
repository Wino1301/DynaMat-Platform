"""Tests for dynamat.gui.widgets.analysis.shpb.constants.

Single-constant module documenting the ontology namespace string
consumed by SHPB wizard pages.

Validates that:
- ``DYN_NS`` is the documented platform ontology namespace string.
"""

from __future__ import annotations

from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS


class TestDynNs:

    def test_value(self):
        assert DYN_NS == "https://dynamat.utep.edu/ontology#"

    def test_is_string(self):
        assert isinstance(DYN_NS, str)

    def test_ends_with_hash(self):
        # NS strings end with '#' so '+'-style concatenation with a
        # local name produces a valid URI.
        assert DYN_NS.endswith("#")

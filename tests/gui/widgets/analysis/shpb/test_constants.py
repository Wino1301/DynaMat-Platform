"""Tests for dynamat.gui.widgets.analysis.shpb.constants.

Constants shared by the SHPB wizard pages: the ontology namespace
string and the ``dc:source`` text for wizard-computed values.

Validates that:
- ``DYN_NS`` is the documented platform ontology namespace string.
- ``COMPUTED_SOURCE`` is ``"Computed"`` and is not one of the
  user-selectable ``SOURCE_CATEGORIES`` of the provenanced QV widget.
"""

from __future__ import annotations

from dynamat.gui.widgets.analysis.shpb.constants import COMPUTED_SOURCE, DYN_NS


class TestComputedSource:

    def test_value(self):
        assert COMPUTED_SOURCE == "Computed"

    def test_not_a_user_choice(self):
        from dynamat.gui.widgets.base import SOURCE_CATEGORIES
        assert COMPUTED_SOURCE not in SOURCE_CATEGORIES


class TestDynNs:

    def test_value(self):
        assert DYN_NS == "https://dynamat.utep.edu/ontology#"

    def test_is_string(self):
        assert isinstance(DYN_NS, str)

    def test_ends_with_hash(self):
        # NS strings end with '#' so '+'-style concatenation with a
        # local name produces a valid URI.
        assert DYN_NS.endswith("#")

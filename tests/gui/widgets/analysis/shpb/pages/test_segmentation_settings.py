"""The segmentation page records its settings as operator value pairs.

Validates that:
- Leaving the page on the ontology defaults records no operator value.
- A length, threshold or sign tolerance off its default lands in
  ``state.operator_settings``; going back to the default drops it.
- The page segments with the values in the (measurement) fields, a sign
  tolerance of 0 included, although the form reads a measurement at 0 as
  "not filled".

Ontology Terms
--------------
- ``dyn:hasSegmentPoints`` / ``dyn:hasSegmentThreshold`` /
  ``dyn:hasSegmentSignTolerance`` -- the settings
"""

from __future__ import annotations

import pytest

from dynamat.gui.widgets.analysis.shpb.pages.segmentation_page import SegmentationPage
from dynamat.gui.widgets.analysis.shpb.state.analysis_state import SHPBAnalysisState
from dynamat.mechanical.shpb.io import operator_values as OV


@pytest.fixture
def page(qtbot, ontology_manager, monkeypatch):
    state = SHPBAnalysisState()
    page = SegmentationPage(state=state, ontology_manager=ontology_manager)
    qtbot.addWidget(page)
    page._setup_ui()
    monkeypatch.setattr(state, "has_segmented_pulses", lambda: True)
    return page


def test_defaults_record_no_operator_value(page):
    assert page.validatePage()
    assert page.state.operator_settings == {}
    assert page.state.segmentation_form_data[OV.SIGN_TOLERANCE] == 0.0      # used, so in the form data
    assert page._get_thresh_ratio() == pytest.approx(0.01)
    assert page._get_sign_tolerance() == 0.0


def test_off_default_values_are_the_operators_and_going_back_drops_them(page):
    page.form_builder.set_form_data(page._form_widget, {OV.SEGMENT_THRESHOLD: 0.001, OV.SIGN_TOLERANCE: 0.02})
    assert page._get_thresh_ratio() == pytest.approx(0.001)
    assert page._get_sign_tolerance() == pytest.approx(0.02)
    assert page.validatePage()
    assert page.state.operator_settings == {OV.SEGMENT_THRESHOLD: pytest.approx(0.001),
                                            OV.SIGN_TOLERANCE: pytest.approx(0.02)}

    page.form_builder.set_form_data(page._form_widget, {OV.SEGMENT_THRESHOLD: 0.01, OV.SIGN_TOLERANCE: 0.0})
    assert page.validatePage()
    assert page.state.operator_settings == {}

"""Tests for the page-level view-mode primitive on the calibration wizard.

The Wave 3 model-browser Load action calls
BaseWizardPage.set_view_mode on each calibration wizard page to lock
mutation when the user is browsing a past run.  The base class
supplies the recursive widget-tree walk and snapshot-based
restoration; each page overrides _view_mode_protected_buttons to
nominate which buttons should be hidden.

These tests cover the base-class primitive (dispatch table per
widget type, idempotency, restoration) and the per-page button
overrides for the six pages that own mutation buttons.  The
remaining pages (DQV Setup, Evaluation, Residual Overlay, OOD
Surfaces) have no mutation buttons -- they get a single smoke test
that set_view_mode(True) does not crash and the default override
returns an empty list.
"""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages import (
    DatasetExplorationPage,
    DQVSetupPage,
    EvaluationPage,
    ExportPage,
    ForwardPredictionsPage,
    ForwardValidationPage,
    ModelAssessorPage,
    ModelBrowserPage,
    OODSurfacesPage,
    ResidualOverlayPage,
    TrainingConfigPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)
from dynamat.gui.widgets.base.quantity_value_widget import QuantityValueWidget


@pytest.fixture
def fresh_state():
    return CalibrationState()


def _attach_widget_zoo(page):
    """Add one of every dispatch-table widget type to *page*.

    Returns the zoo dict keyed by short name so tests can assert
    individual widget states after set_view_mode toggles.  Each
    widget is parented to *page* via the layout so
    findChildren(QWidget) from the recursive walk picks them up.
    """
    layout = page.layout()
    if layout is None:
        layout = QVBoxLayout(page)

    zoo = {
        "line_edit": QLineEdit(),
        "spin": QSpinBox(),
        "dspin": QDoubleSpinBox(),
        "text_edit": QTextEdit(),
        "combo": QComboBox(),
        "check": QCheckBox("toggle"),
        "qv": QuantityValueWidget(),
        "untouched_btn": QPushButton("Untouched"),
    }
    zoo["combo"].addItems(["a", "b"])
    zoo["combo"].setEditable(True)
    for widget in zoo.values():
        layout.addWidget(widget)
    return zoo


class TestBaseDispatch:
    """Direct exercise of set_view_mode via a synthetic page."""

    @pytest.fixture
    def page(self, qtbot, fresh_state, ontology_manager):
        p = DQVSetupPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(p)
        return p

    def test_line_edit_read_only_round_trip(self, page):
        zoo = _attach_widget_zoo(page)
        assert zoo["line_edit"].isReadOnly() is False
        page.set_view_mode(True)
        assert zoo["line_edit"].isReadOnly() is True
        page.set_view_mode(False)
        assert zoo["line_edit"].isReadOnly() is False

    def test_spin_boxes_read_only(self, page):
        zoo = _attach_widget_zoo(page)
        page.set_view_mode(True)
        assert zoo["spin"].isReadOnly() is True
        assert zoo["dspin"].isReadOnly() is True
        page.set_view_mode(False)
        assert zoo["spin"].isReadOnly() is False
        assert zoo["dspin"].isReadOnly() is False

    def test_text_edit_read_only(self, page):
        zoo = _attach_widget_zoo(page)
        page.set_view_mode(True)
        assert zoo["text_edit"].isReadOnly() is True
        page.set_view_mode(False)
        assert zoo["text_edit"].isReadOnly() is False

    def test_combo_non_editable_and_disabled(self, page):
        zoo = _attach_widget_zoo(page)
        combo = zoo["combo"]
        assert combo.isEditable() is True
        page.set_view_mode(True)
        assert combo.isEditable() is False
        assert combo.isEnabled() is False
        page.set_view_mode(False)
        assert combo.isEditable() is True
        assert combo.isEnabled() is True

    def test_check_box_disabled(self, page):
        zoo = _attach_widget_zoo(page)
        page.set_view_mode(True)
        assert zoo["check"].isEnabled() is False

    def test_view_mode_exempt_combo_stays_interactive(self, page):
        """The ``viewModeExempt`` dynamic property opts a widget out of
        the lock walk — retrofit controls (Export page's snapshot
        selector, OOD page's checkpoint combo) must operate ON a
        loaded read-only run rather than edit it."""
        zoo = _attach_widget_zoo(page)
        combo = zoo["combo"]
        combo.setProperty("viewModeExempt", True)
        page.set_view_mode(True)
        assert combo.isEnabled() is True
        assert combo.isEditable() is True
        page.set_view_mode(False)
        assert combo.isEnabled() is True
        page.set_view_mode(False)
        assert zoo["check"].isEnabled() is True

    def test_quantity_value_widget_read_only(self, page):
        zoo = _attach_widget_zoo(page)
        qv = zoo["qv"]
        page.set_view_mode(True)
        assert qv.value_spinbox.isReadOnly() is True
        page.set_view_mode(False)
        assert qv.value_spinbox.isReadOnly() is False

    def test_untouched_button_stays_visible(self, page):
        """Buttons not in protected list are not hidden."""
        zoo = _attach_widget_zoo(page)
        page.set_view_mode(True)
        assert zoo["untouched_btn"].isHidden() is False

    def test_idempotent_enter(self, page):
        """Calling set_view_mode(True) twice is the same as once."""
        zoo = _attach_widget_zoo(page)
        page.set_view_mode(True)
        page.set_view_mode(True)
        page.set_view_mode(False)
        assert zoo["line_edit"].isReadOnly() is False
        assert zoo["combo"].isEditable() is True

    def test_idempotent_exit(self, page):
        """Calling set_view_mode(False) when off is a no-op."""
        zoo = _attach_widget_zoo(page)
        page.set_view_mode(False)
        assert zoo["line_edit"].isReadOnly() is False


class TestPerPageProtectedButtons:
    """Verify each page nominates the right mutation buttons."""

    def test_dataset_exploration_load_btn(
        self, qtbot, fresh_state, ontology_manager,
    ):
        page = DatasetExplorationPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(page)
        page._load_btn = QPushButton("Load Data")
        assert page._view_mode_protected_buttons() == [page._load_btn]

    def test_dataset_exploration_handles_unbuilt(
        self, qtbot, fresh_state, ontology_manager,
    ):
        page = DatasetExplorationPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(page)
        assert page._view_mode_protected_buttons() == []

    def test_training_config_start_stop_buttons(
        self, qtbot, fresh_state, ontology_manager,
    ):
        page = TrainingConfigPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(page)
        page._start_btn = QPushButton("Start Training")
        page._stop_btn = QPushButton("Stop Early")
        protected = page._view_mode_protected_buttons()
        assert page._start_btn in protected
        assert page._stop_btn in protected
        assert len(protected) == 2

    def test_model_assessor_compute_btn(
        self, qtbot, fresh_state, ontology_manager,
    ):
        page = ModelAssessorPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(page)
        page._compute_btn = QPushButton("Refresh")
        assert page._view_mode_protected_buttons() == [page._compute_btn]

    def test_model_browser_compute_btn(
        self, qtbot, fresh_state, ontology_manager,
    ):
        page = ModelBrowserPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(page)
        page._compute_btn = QPushButton("Compute Predictions")
        assert page._view_mode_protected_buttons() == [page._compute_btn]

    def test_forward_predictions_compute_btn(
        self, qtbot, fresh_state, ontology_manager,
    ):
        page = ForwardPredictionsPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(page)
        page._compute_btn = QPushButton("Compute Predictions")
        assert page._view_mode_protected_buttons() == [page._compute_btn]

    def test_forward_validation_compute_btn(
        self, qtbot, fresh_state, ontology_manager,
    ):
        page = ForwardValidationPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(page)
        page._compute_btn = QPushButton("Compute")
        assert page._view_mode_protected_buttons() == [page._compute_btn]

    def test_export_export_btn_only(
        self, qtbot, fresh_state, ontology_manager,
    ):
        """Export protects only _export_btn; violations dialog stays visible."""
        page = ExportPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(page)
        page._export_btn = QPushButton("Export")
        page._view_violations_btn = QPushButton("View / Copy Violations")
        protected = page._view_mode_protected_buttons()
        assert protected == [page._export_btn]
        assert page._view_violations_btn not in protected


class TestButtonHiding:
    """Confirm that set_view_mode(True) actually hides protected buttons."""

    def test_compute_btn_hidden_in_view_mode(
        self, qtbot, fresh_state, ontology_manager,
    ):
        """Hide gesture round-trips via :meth:`set_view_mode`.

        Uses ``testAttribute(Qt.WidgetAttribute.WA_WState_Hidden)``
        rather than ``isVisible()`` because ``QWizardPage`` is not
        meant to be shown standalone — its descendants always report
        ``isVisible() == False``.  The hidden-state attribute tracks
        explicit ``setVisible(False)`` calls regardless of parent
        visibility.
        """
        from PyQt6.QtCore import Qt

        page = ForwardValidationPage(
            state=fresh_state, ontology_manager=ontology_manager,
        )
        qtbot.addWidget(page)
        layout = QVBoxLayout(page)
        page._compute_btn = QPushButton("Compute")
        layout.addWidget(page._compute_btn)
        # Baseline — no explicit hide gesture yet.
        baseline_hidden = page._compute_btn.testAttribute(
            Qt.WidgetAttribute.WA_WState_Hidden,
        )
        page.set_view_mode(True)
        assert page._compute_btn.testAttribute(
            Qt.WidgetAttribute.WA_WState_Hidden,
        ) is True
        page.set_view_mode(False)
        # Restoration brings the hidden flag back to its original.
        assert page._compute_btn.testAttribute(
            Qt.WidgetAttribute.WA_WState_Hidden,
        ) is baseline_hidden


@pytest.mark.parametrize(
    "page_cls",
    [DQVSetupPage, EvaluationPage, ResidualOverlayPage, OODSurfacesPage],
    ids=lambda c: c.__name__,
)
def test_no_button_pages_default_to_empty(
    page_cls, qtbot, fresh_state, ontology_manager,
):
    """Pages without mutation buttons return an empty protected list."""
    page = page_cls(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(page)
    assert page._view_mode_protected_buttons() == []
    page.set_view_mode(True)
    page.set_view_mode(False)

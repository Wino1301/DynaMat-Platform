"""Unit tests for dynamat.gui.widgets.base.base_wizard_page.

``BaseWizardPage`` is the parent class for every wizard page in the
project (SHPB analysis, calibration, future pathways). Tests focus
on the tractable surface:

- Layout helpers (``_create_base_layout``, ``_add_status_area``,
  ``_create_group_box``, ``_create_section_label``,
  ``_create_splitter_layout``).
- Status / progress UI (``set_status``, ``show_progress``,
  ``hide_progress``).
- Message-box dispatch (``show_warning``, ``show_error``,
  ``confirm_action`` — all patched to no-ops in tests); a ``details``
  text goes behind the dialog's Show Details pane.
- ``guarded_slot``: return value passes through untouched on
  success; an ``Exception`` becomes a ``show_error`` dialog with the
  traceback in ``details`` instead of the ``qFatal`` abort PyQt
  raises for an unhandled slot exception; the cleanup hook runs
  before the dialog, only on failure, and its own failure does not
  mask the original; ``BaseException`` still propagates.
- ``guarded_slot`` argument truncation: surplus positional arguments
  are dropped so the ``*args`` wrapper does not defeat the
  truncation PyQt performs from a slot's code object.  Driven
  through a real ``QPushButton.clicked`` (checkable and not), which
  emits a ``checked: bool`` the decorated zero-argument slot cannot
  take — the regression that stopped the Forward Predictions sweep
  from launching.  A wanted payload still arrives, extras are
  dropped from the trailing end, ``*args`` slots opt out, and
  keyword arguments pass through untruncated.
- Form save / restore via the ``_state_form_field`` hook + stub
  form_builder.
- Page-graph accumulation (``_record_page_graph``).
- ``initializePage`` template-method ordering (clear → restore →
  on_page_ready).
- Wizard / main-window / current-user getters.
- View mode over measurement widgets: every ``MeasurementWidget`` (the
  point value and the bounds corridor) is locked as one unit through
  its own ``setReadOnly`` (the walk does not descend into its child
  spinboxes / combo) and restored to its prior state, including a
  corridor that was already read-only.

Heavy dependencies (``_create_plot``, ``_instance_writer``,
``_build_graph_from_form_data``) are tested only at the seam level:
``_create_plot`` exercised by patching the create_plot_widget
factory; ``_build_graph_from_form_data`` deferred (orchestrator
glue between InstanceWriter + RDF mutation + range-class lookup).

Tests use a ``_DummyPage`` subclass that overrides ``_setup_ui`` to
a no-op so construction stays cheap; methods are called explicitly.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QGroupBox,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
)
from rdflib import Graph

from dynamat.gui.widgets.base.base_wizard_page import (
    BaseWizardPage, DYN_NS, guarded_slot,
)


# ============================================================================
# Dummy subclass — no-op _setup_ui so we can call helpers directly
# ============================================================================

class _DummyPage(BaseWizardPage):
    """Minimal subclass that defers UI construction so tests can call
    layout/status helpers in isolation."""

    def _setup_ui(self) -> None:
        return None


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def state():
    """Minimal state object — a SimpleNamespace with the attributes
    BaseWizardPage's methods touch."""
    return SimpleNamespace(page_graphs={})


@pytest.fixture
def page(qtbot, state, ontology_manager):
    p = _DummyPage(state=state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


@pytest.fixture
def silence_messagebox(monkeypatch):
    """Patch every modal popup so dispatch tests never block."""
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: None)
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **kw: QMessageBox.StandardButton.Yes,
    )


# ============================================================================
# Class-level + construction
# ============================================================================

class TestConstruction:

    def test_dyn_ns_class_attribute(self):
        assert BaseWizardPage.DYN_NS == DYN_NS
        assert BaseWizardPage.DYN_NS == "https://dynamat.utep.edu/ontology#"

    def test_state_attached(self, page, state):
        assert page.state is state

    def test_ontology_manager_attached(self, page, ontology_manager):
        assert page.ontology_manager is ontology_manager

    def test_qudt_manager_defaults_to_none(self, page):
        assert page.qudt_manager is None

    def test_lazy_uninitialised(self, page):
        assert page._main_layout is None
        assert page._progress_bar is None
        assert page._status_label is None
        assert page._initialized is False

    def test_logger_is_per_class(self, page):
        assert page.logger.name == "_DummyPage"

    def test_signals_exposed(self, page):
        for name in ("processing_started", "processing_finished", "status_message"):
            assert hasattr(page, name)


# ============================================================================
# Layout helpers
# ============================================================================

class TestLayoutHelpers:

    def test_create_base_layout_returns_qvboxlayout(self, page):
        layout = page._create_base_layout()
        assert isinstance(layout, QVBoxLayout)
        assert page._main_layout is layout

    def test_add_status_area_creates_label_and_bar(self, page):
        page._create_base_layout()
        page._add_status_area()
        assert isinstance(page._status_label, QLabel)
        assert isinstance(page._progress_bar, QProgressBar)
        assert page._status_label.text() == "Ready"
        # Progress bar hidden by default
        assert page._progress_bar.isVisible() is False

    def test_add_status_area_noop_without_base_layout(self, page):
        # No _main_layout set — _add_status_area silently returns
        page._add_status_area()
        assert page._status_label is None
        assert page._progress_bar is None

    def test_create_group_box_bold_title_default(self, page):
        gb = page._create_group_box("Test Group")
        assert isinstance(gb, QGroupBox)
        assert gb.title() == "Test Group"
        assert gb.font().bold() is True

    def test_create_group_box_non_bold(self, page):
        gb = page._create_group_box("Test Group", bold_title=False)
        # Non-bold path doesn't customise font — default QFont() bold=False
        assert isinstance(gb, QGroupBox)

    def test_create_section_label(self, page):
        label = page._create_section_label("Section Title")
        assert isinstance(label, QLabel)
        assert label.text() == "Section Title"
        assert label.font().bold() is True
        assert label.font().pointSize() == 11

    def test_create_splitter_layout_default(self, page):
        splitter, params, plot = page._create_splitter_layout()
        assert isinstance(splitter, QSplitter)
        assert splitter.orientation() == Qt.Orientation.Horizontal
        # Two child frames — params + plot
        assert splitter.count() == 2
        # An unshown splitter doesn't apply explicit sizes until first
        # paint; pin the count + returned layouts shape, not concrete
        # sizes (Qt's behaviour, not a contract worth asserting).
        assert len(splitter.sizes()) == 2
        assert isinstance(params, QVBoxLayout)
        assert isinstance(plot, QVBoxLayout)

    def test_create_splitter_layout_custom_sizes_accepted(self, page):
        # Just verify the call accepts the kwarg without raising —
        # actual size application happens on first paint.
        splitter, _, _ = page._create_splitter_layout(sizes=[200, 800])
        assert splitter.count() == 2


# ============================================================================
# set_status + progress
# ============================================================================

class TestSetStatus:

    def test_no_label_safe(self, page):
        # _status_label is None before _add_status_area — should not raise
        page.set_status("hello")
        # Signal still fires
        # (no assertion here — separate test verifies signal)

    def test_updates_label_when_present(self, page):
        page._create_base_layout()
        page._add_status_area()
        page.set_status("Working...")
        assert page._status_label.text() == "Working..."

    def test_error_status_uses_red(self, page):
        page._create_base_layout()
        page._add_status_area()
        page.set_status("Bad thing", is_error=True)
        # Stylesheet contains red
        assert "red" in page._status_label.styleSheet()

    def test_non_error_uses_gray(self, page):
        page._create_base_layout()
        page._add_status_area()
        page.set_status("OK", is_error=False)
        assert "gray" in page._status_label.styleSheet()

    def test_emits_status_message_signal(self, page, qtbot):
        with qtbot.waitSignal(page.status_message, timeout=500) as blocker:
            page.set_status("hello")
        assert blocker.args == ["hello"]


class TestProgress:

    def test_show_noop_when_no_bar(self, page):
        # Status area not built — show_progress is safe
        page.show_progress()
        # No raise, no progress bar reference

    def test_show_indeterminate(self, page):
        page._create_base_layout()
        page._add_status_area()
        page.show_progress(indeterminate=True)
        # Page isn't shown so isVisible() is False — check the
        # explicit hidden flag instead (setVisible(True) leaves
        # isHidden() == False even when ancestors aren't shown).
        assert page._progress_bar.isHidden() is False
        # Indeterminate -> range (0, 0)
        assert page._progress_bar.minimum() == 0
        assert page._progress_bar.maximum() == 0

    def test_show_determinate(self, page):
        page._create_base_layout()
        page._add_status_area()
        page.show_progress(indeterminate=False, value=42, maximum=100)
        assert page._progress_bar.isHidden() is False
        assert page._progress_bar.value() == 42
        assert page._progress_bar.maximum() == 100

    def test_hide_progress(self, page):
        page._create_base_layout()
        page._add_status_area()
        page.show_progress()
        page.hide_progress()
        # After explicit setVisible(False), isHidden() is True
        assert page._progress_bar.isHidden() is True

    def test_hide_noop_when_no_bar(self, page):
        page.hide_progress()  # safe even without status area


# ============================================================================
# Message-box dispatch
# ============================================================================

class TestMessageBoxDispatch:

    def test_show_warning_calls_qmessagebox_warning(self, page, monkeypatch):
        calls: list = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda *a, **kw: calls.append((a, kw)),
        )
        page.show_warning("Title", "Message body")
        assert len(calls) == 1
        args = calls[0][0]
        assert args[0] is page
        assert args[1] == "Title"
        assert args[2] == "Message body"

    def test_show_error_calls_set_status_first(self, page, monkeypatch):
        captured: list = []

        # Subclass QMessageBox so attribute lookups like
        # `QMessageBox.Icon.Critical` still resolve via inheritance.
        class _SpyMsgBox(QMessageBox):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                captured.append("init")

            def exec(self):
                captured.append("exec")
                return 0

        monkeypatch.setattr(
            "dynamat.gui.widgets.base.base_wizard_page.QMessageBox",
            _SpyMsgBox,
        )
        page._create_base_layout()
        page._add_status_area()
        page.show_error("Title", "Body", details="More info")
        # set_status fired before the dialog (status label shows error)
        assert page._status_label.text() == "Body"
        # MsgBox built + exec'd in order
        assert captured == ["init", "exec"]

    def test_confirm_action_yes(self, page, monkeypatch):
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: QMessageBox.StandardButton.Yes,
        )
        assert page.confirm_action("T", "M") is True

    def test_confirm_action_no(self, page, monkeypatch):
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: QMessageBox.StandardButton.No,
        )
        assert page.confirm_action("T", "M") is False

    @staticmethod
    def _spy_box(monkeypatch, answer):
        """A QMessageBox whose exec records the text and details shown."""
        shown: list = []

        class _SpyMsgBox(QMessageBox):
            def exec(self):
                shown.append((self.windowTitle(), self.text(), self.detailedText()))
                return answer

        monkeypatch.setattr(
            "dynamat.gui.widgets.base.base_wizard_page.QMessageBox", _SpyMsgBox,
        )
        return shown

    def test_show_warning_with_details_has_a_details_pane(self, page, monkeypatch):
        shown = self._spy_box(monkeypatch, 0)
        page.show_warning("T", "M", details="every record")
        assert shown == [("T", "M", "every record")]

    @pytest.mark.parametrize(("answer", "expected"), [
        (QMessageBox.StandardButton.Yes, True),
        (QMessageBox.StandardButton.No, False),
    ])
    def test_confirm_action_with_details_has_a_details_pane(
        self, page, monkeypatch, answer, expected,
    ):
        shown = self._spy_box(monkeypatch, answer)
        assert page.confirm_action("T", "M", details="a\nb") is expected
        assert shown == [("T", "M", "a\nb")]


# ============================================================================
# _save_params / _restore_params
# ============================================================================

class _StubFormBuilder:
    """Minimal form_builder stub — capture/replay form data."""

    def __init__(self):
        self.last_set: dict | None = None
        self._get_response: dict = {"k": "v"}

    def get_form_data(self, widget) -> dict:
        return self._get_response

    def set_form_data(self, widget, data) -> None:
        self.last_set = data


class TestSaveRestoreParams:

    def test_no_state_field_save_noop(self, page):
        # _state_form_field is None on the base — _save_params returns silently
        page.form_builder = _StubFormBuilder()
        page._form_widget = object()
        page._save_params()
        # State not mutated
        assert not hasattr(page.state, "some_form_data")

    def test_no_form_widget_save_noop(self, page):
        page._state_form_field = "my_form"
        page.form_builder = _StubFormBuilder()
        # No _form_widget attribute set
        page._save_params()
        assert not hasattr(page.state, "my_form")

    def test_save_writes_form_data_to_state(self, page):
        page._state_form_field = "my_form_data"
        page._form_widget = object()
        builder = _StubFormBuilder()
        builder._get_response = {"prop1": 42}
        page.form_builder = builder
        page._save_params()
        assert page.state.my_form_data == {"prop1": 42}

    def test_restore_loads_from_state_to_form(self, page):
        page._state_form_field = "my_form_data"
        page._form_widget = object()
        page.form_builder = _StubFormBuilder()
        page.state.my_form_data = {"prop1": 99}
        page._restore_params()
        assert page.form_builder.last_set == {"prop1": 99}

    def test_restore_skips_when_state_data_falsy(self, page):
        page._state_form_field = "my_form_data"
        page._form_widget = object()
        page.form_builder = _StubFormBuilder()
        page.state.my_form_data = None
        page._restore_params()
        assert page.form_builder.last_set is None


# ============================================================================
# Page-graph accumulation
# ============================================================================

class TestRecordPageGraph:

    def test_writes_under_page_key(self, page):
        g = Graph()
        page._record_page_graph(g, page_key="raw_data")
        assert page.state.page_graphs["raw_data"] is g

    def test_subsequent_call_replaces_previous(self, page):
        g1 = Graph()
        g2 = Graph()
        page._record_page_graph(g1, page_key="results")
        page._record_page_graph(g2, page_key="results")
        assert page.state.page_graphs["results"] is g2

    def test_distinct_keys_accumulate(self, page):
        g1 = Graph()
        g2 = Graph()
        page._record_page_graph(g1, page_key="k1")
        page._record_page_graph(g2, page_key="k2")
        assert set(page.state.page_graphs.keys()) == {"k1", "k2"}


# ============================================================================
# initializePage template ordering
# ============================================================================

class _OrderingPage(BaseWizardPage):
    """Page that records the sequence of hook calls."""

    def __init__(self, *a, **kw):
        self.calls: list[str] = []
        super().__init__(*a, **kw)

    def _setup_ui(self):
        self.calls.append("setup_ui")

    def _clear_display(self):
        self.calls.append("clear_display")

    def _restore_params(self):
        self.calls.append("restore_params")

    def _on_page_ready(self):
        self.calls.append("on_page_ready")


class TestInitializePage:

    def test_first_call_runs_setup_then_hooks(self, qtbot, state, ontology_manager):
        p = _OrderingPage(state=state, ontology_manager=ontology_manager)
        qtbot.addWidget(p)
        p.initializePage()
        # setup_ui fires first (only on the first call), then the three
        # lifecycle hooks in documented order.
        assert p.calls == [
            "setup_ui",
            "clear_display",
            "restore_params",
            "on_page_ready",
        ]
        assert p._initialized is True

    def test_subsequent_call_skips_setup(self, qtbot, state, ontology_manager):
        p = _OrderingPage(state=state, ontology_manager=ontology_manager)
        qtbot.addWidget(p)
        p.initializePage()
        p.calls.clear()
        p.initializePage()
        # setup_ui NOT called again
        assert "setup_ui" not in p.calls
        assert p.calls == ["clear_display", "restore_params", "on_page_ready"]


# ============================================================================
# guarded_slot
# ============================================================================

class _GuardedPage(_DummyPage):
    """Page whose slots fail on demand, to exercise the guard."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.errors: list[tuple] = []
        self.cleanup_calls = 0
        self.cleanup_raises = False
        self.zero_arg_calls = 0
        self.one_arg_seen: list = []
        self.variadic_seen: list = []

    def show_error(self, title, message, details=None):
        self.errors.append((title, message, details))

    def _recover(self) -> None:
        self.cleanup_calls += 1
        if self.cleanup_raises:
            raise RuntimeError("cleanup is broken too")

    @guarded_slot("Slot Failed", cleanup="_recover")
    def boom(self, exc=None):
        if exc is not None:
            raise exc
        return "ok"

    @guarded_slot()
    def boom_no_cleanup(self):
        raise ValueError("no cleanup configured")

    @guarded_slot("Zero Arg Failed")
    def zero_arg(self):
        """Slot shaped like ``_on_compute_predictions`` — takes nothing."""
        self.zero_arg_calls += 1

    @guarded_slot("One Arg Failed")
    def one_arg(self, payload):
        """Slot shaped like ``_on_forward_finished`` — takes exactly one."""
        self.one_arg_seen.append(payload)

    @guarded_slot("Variadic Failed")
    def variadic(self, *args):
        self.variadic_seen.append(args)


class TestGuardedSlot:

    @pytest.fixture
    def guarded(self, qtbot, state, ontology_manager):
        p = _GuardedPage(state=state, ontology_manager=ontology_manager)
        qtbot.addWidget(p)
        return p

    def test_passes_through_return_value_when_no_failure(self, guarded):
        assert guarded.boom() == "ok"
        assert guarded.errors == []
        assert guarded.cleanup_calls == 0

    def test_swallows_exception_and_reports_it(self, guarded):
        assert guarded.boom(exc=KeyError("missing")) is None
        assert len(guarded.errors) == 1
        title, message, details = guarded.errors[0]
        assert title == "Slot Failed"
        assert "KeyError" in message
        assert "missing" in details and "Traceback" in details

    def test_the_original_crash_shape_is_contained(self, guarded):
        """An UnboundLocalError — the ensemble-refactor bug — must not escape."""
        def stale(rebound=False):
            # Assigned on a branch that never runs — exactly the shape
            # the refactor left behind: local to the function, never
            # bound at the read.
            if rebound:
                network = object()
            return network
        try:
            stale()
        except UnboundLocalError as e:
            caught = e
        assert guarded.boom(exc=caught) is None
        assert "UnboundLocalError" in guarded.errors[0][1]

    def test_cleanup_runs_before_the_dialog(self, guarded):
        order: list[str] = []
        guarded._recover = lambda: order.append("cleanup")
        guarded.show_error = lambda *a, **kw: order.append("dialog")
        guarded.boom(exc=RuntimeError("x"))
        assert order == ["cleanup", "dialog"]

    def test_cleanup_not_called_on_success(self, guarded):
        guarded.boom()
        assert guarded.cleanup_calls == 0

    def test_failing_cleanup_does_not_mask_the_original_error(self, guarded):
        guarded.cleanup_raises = True
        guarded.boom(exc=RuntimeError("original"))
        assert guarded.cleanup_calls == 1
        assert "original" in guarded.errors[0][1]

    def test_works_without_a_cleanup_hook(self, guarded):
        assert guarded.boom_no_cleanup() is None
        assert guarded.errors[0][0] == "Unexpected Error"

    def test_base_exception_propagates(self, guarded):
        with pytest.raises(KeyboardInterrupt):
            guarded.boom(exc=KeyboardInterrupt())
        assert guarded.errors == []

    def test_preserves_wrapped_metadata(self):
        assert _GuardedPage.boom.__name__ == "boom"
        assert _GuardedPage.boom.__wrapped__.__name__ == "boom"


class TestGuardedSlotArgumentTruncation:
    """The guard must not defeat Qt's surplus-argument truncation.

    PyQt sizes a slot call from the callable's code object, so a
    ``*args`` wrapper looks like it accepts every signal argument.  A
    decorated zero-argument slot connected to ``clicked`` (which emits
    ``checked: bool``) therefore received one argument too many and
    raised ``TypeError`` on every click — the failure that stopped the
    Forward Predictions sweep from ever launching.
    """

    @pytest.fixture
    def guarded(self, qtbot, state, ontology_manager):
        p = _GuardedPage(state=state, ontology_manager=ontology_manager)
        qtbot.addWidget(p)
        return p

    def test_clicked_reaches_a_zero_argument_slot(self, qtbot, guarded):
        """The regression, through the real signal that triggered it."""
        button = QPushButton(guarded)
        qtbot.addWidget(button)
        button.clicked.connect(guarded.zero_arg)

        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)

        assert guarded.zero_arg_calls == 1
        assert guarded.errors == [], (
            f"click raised inside the guard: {guarded.errors}"
        )

    def test_checkable_button_also_truncates(self, qtbot, guarded):
        """``checked=True`` is the same surplus argument, non-falsy."""
        button = QPushButton(guarded)
        button.setCheckable(True)
        qtbot.addWidget(button)
        button.clicked.connect(guarded.zero_arg)

        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)

        assert guarded.zero_arg_calls == 1
        assert guarded.errors == []

    def test_a_wanted_argument_still_arrives(self, guarded):
        """Truncation drops only the surplus — never a real payload."""
        guarded.one_arg({"rate": 1000})
        assert guarded.one_arg_seen == [{"rate": 1000}]
        assert guarded.errors == []

    def test_surplus_is_dropped_from_the_right_end(self, guarded):
        """Qt appends its extras, so the kept arguments are the leading ones."""
        guarded.one_arg("payload", "surplus", "more surplus")
        assert guarded.one_arg_seen == ["payload"]
        assert guarded.errors == []

    def test_variadic_slots_receive_everything(self, guarded):
        """A slot that asks for ``*args`` opted out of truncation."""
        guarded.variadic(1, 2, 3)
        assert guarded.variadic_seen == [(1, 2, 3)]
        assert guarded.errors == []

    def test_keyword_arguments_pass_through_untruncated(self, guarded):
        """Qt sends no keywords, so a stray one is a real error to report.

        Truncation covers positional arguments only.  A bad keyword
        still reaches the wrapped function and raises there, where the
        guard reports it like any other slot failure rather than
        silently dropping it.
        """
        guarded.one_arg(payload="x", nonexistent="y")
        assert guarded.one_arg_seen == []
        assert len(guarded.errors) == 1
        assert "TypeError" in guarded.errors[0][1]
        assert "nonexistent" in guarded.errors[0][1]


# ============================================================================
# Wizard / main-window / current-user getters
# ============================================================================

class TestNavigationGetters:

    def test_get_wizard_returns_none_when_unparented(self, page):
        assert page.get_wizard() is None

    def test_get_main_window_none_without_wizard(self, page):
        assert page.get_main_window() is None

    def test_get_main_window_via_wizard_attr(self, page, monkeypatch):
        fake_main = SimpleNamespace(some_attr="value")
        fake_wizard = SimpleNamespace(main_window=fake_main)
        monkeypatch.setattr(page, "get_wizard", lambda: fake_wizard)
        assert page.get_main_window() is fake_main

    def test_get_main_window_none_when_wizard_lacks_attr(self, page, monkeypatch):
        monkeypatch.setattr(page, "get_wizard", lambda: SimpleNamespace())
        assert page.get_main_window() is None

    def test_get_current_user_none_without_main_window(self, page):
        assert page.get_current_user() is None

    def test_get_current_user_delegates_to_main_window(self, page, monkeypatch):
        fake_main = SimpleNamespace(
            get_current_user=lambda: "dyn:User_Erwin",
        )
        monkeypatch.setattr(page, "get_main_window", lambda: fake_main)
        assert page.get_current_user() == "dyn:User_Erwin"

    def test_get_current_user_none_when_main_window_lacks_method(self, page, monkeypatch):
        monkeypatch.setattr(page, "get_main_window", lambda: SimpleNamespace())
        assert page.get_current_user() is None


# ============================================================================
# validatePage / cleanupPage default behaviour
# ============================================================================

class TestDefaults:

    def test_validate_page_default_true(self, page):
        assert page.validatePage() is True

    def test_cleanup_page_logs_and_returns(self, page):
        # Should not raise; logger.debug only
        page.cleanupPage()


# ============================================================================
# _create_plot — patched create_plot_widget
# ============================================================================

class TestCreatePlot:
    """Patch the factory on the **plotting package**, not on this module.

    ``_create_plot`` imports ``create_plot_widget`` inside the method
    rather than at module scope: the plotting facade is lazy, and every
    wizard page inherits this class, so a module-level
    ``from ..plotting import create_plot_widget`` would force the facade
    to resolve during startup and pull matplotlib/pandas in with it (see
    ``dynamat/gui/widgets/plotting/__init__.py``).

    A function-local ``from pkg import name`` resolves
    ``getattr(pkg, name)`` at call time, so the package attribute is the
    binding the method actually reads.  Patching
    ``base_wizard_page.create_plot_widget`` now raises ``AttributeError``
    rather than silently failing to intercept.
    """

    def test_returns_widget_via_layout_param(self, page, monkeypatch):
        fake_widget = QLabel("fake plot")

        def _factory(om, qudt, **kw):
            return fake_widget

        monkeypatch.setattr(
            "dynamat.gui.widgets.plotting.create_plot_widget",
            _factory,
        )
        layout = QVBoxLayout()
        result = page._create_plot(layout=layout, label="Test Plot")
        assert result is fake_widget
        # Layout received the widget
        assert layout.count() == 1

    def test_the_plot_can_ask_for_its_controlled_materials(self, page, state, monkeypatch):
        """The warning before a data export reads the state at that moment."""
        plot = QLabel("fake plot")
        monkeypatch.setattr(
            "dynamat.gui.widgets.plotting.create_plot_widget", lambda *a, **kw: plot)
        monkeypatch.setattr(
            "dynamat.ontology.query.export_controlled_names",
            lambda _om, uris: [uri for uri in uris if uri == "dyn:Secret"])
        page._create_plot(layout=QVBoxLayout())
        assert plot.controlled_materials() == []        # no material yet
        state.material_uri = "dyn:Secret"
        assert plot.controlled_materials() == ["dyn:Secret"]

    def test_factory_failure_inserts_placeholder_label(self, page, monkeypatch):
        def _bad_factory(*a, **kw):
            raise RuntimeError("backend missing")

        monkeypatch.setattr(
            "dynamat.gui.widgets.plotting.create_plot_widget",
            _bad_factory,
        )
        layout = QVBoxLayout()
        result = page._create_plot(layout=layout, label="Test Plot")
        assert result is None
        # Fallback QLabel inserted in layout
        assert layout.count() == 1
        widget = layout.itemAt(0).widget()
        assert isinstance(widget, QLabel)
        assert widget.text() == "Plot unavailable"


# ============================================================================
# Slot contract — REQUIRES / PROVIDES / can_enter
# ============================================================================

class _GatedPage(_DummyPage):
    REQUIRES = ("dyn:performedOn", "dyn:hasIncidentBar")
    PROVIDES = ("dyn:hasAlignmentParams",)


class TestSlotContract:
    """The contract every wizard page inherits; enforced by the wizard."""

    def test_defaults_declare_nothing(self):
        assert BaseWizardPage.REQUIRES == ()
        assert BaseWizardPage.PROVIDES == ()
        assert BaseWizardPage.declared_slots() == ((), ())

    def test_declared_slots_reads_the_subclass_without_instantiating(self):
        assert _GatedPage.declared_slots() == (
            ("dyn:performedOn", "dyn:hasIncidentBar"),
            ("dyn:hasAlignmentParams",),
        )

    def test_undeclared_page_is_enterable_and_never_touches_state(self, page):
        # Calibration / bounds wizards pass states that are not
        # AnalysisStateBase; a page with no REQUIRES must not call into them.
        assert page.can_enter(object()) == (True, [])

    def test_missing_slots_block_entry_in_declaration_order(
        self, qtbot, ontology_manager,
    ):
        from dynamat.gui.widgets.analysis.shared import AnalysisStateBase
        state = AnalysisStateBase()
        gated = _GatedPage(state=state, ontology_manager=ontology_manager)
        qtbot.addWidget(gated)
        assert gated.can_enter(state) == (
            False, ["dyn:performedOn", "dyn:hasIncidentBar"],
        )
        state.set("dyn:hasIncidentBar", "dyn:IncidentBar_X")
        assert gated.can_enter(state) == (False, ["dyn:performedOn"])
        state.set("dyn:performedOn", "dyn:DYNML_A356_0001")
        assert gated.can_enter(state) == (True, [])

    def test_can_enter_probes_the_state_it_is_given(self, qtbot, ontology_manager):
        from dynamat.gui.widgets.analysis.shared import AnalysisStateBase
        own, other = AnalysisStateBase(), AnalysisStateBase()
        other.set("dyn:performedOn", "dyn:S")
        other.set("dyn:hasIncidentBar", "dyn:B")
        gated = _GatedPage(state=own, ontology_manager=ontology_manager)
        qtbot.addWidget(gated)
        assert gated.can_enter(other) == (True, [])
        assert gated.can_enter(own)[0] is False


# ============================================================================
# View mode over measurement widgets
# ============================================================================

class TestViewModeMeasurementWidgets:
    """A measurement widget is locked and restored as one unit."""

    _MEGA_PA = "http://qudt.org/vocab/unit/MegaPA"

    def _units(self):
        return [
            SimpleNamespace(symbol="MPa", uri=self._MEGA_PA),
            SimpleNamespace(symbol="Pa", uri="http://qudt.org/vocab/unit/PA"),
        ]

    @pytest.fixture
    def widgets(self, page):
        from dynamat.gui.widgets.base.bounds_quantity_value_widget import (
            BoundsQuantityValueWidget,
        )
        from dynamat.gui.widgets.base.quantity_value_widget import (
            QuantityValueWidget,
        )
        layout = page.layout() or QVBoxLayout(page)
        corridor = BoundsQuantityValueWidget(
            default_unit=self._MEGA_PA, available_units=self._units(),
        )
        point = QuantityValueWidget(
            default_unit=self._MEGA_PA, available_units=self._units(),
        )
        layout.addWidget(corridor)
        layout.addWidget(point)
        return corridor, point

    @staticmethod
    def _children(widget):
        return [widget.unit_combobox] + [
            getattr(widget, name)
            for name in ("lower_spinbox", "upper_spinbox", "value_spinbox")
            if hasattr(widget, name)
        ]

    def test_corridor_locked_as_a_unit(self, page, widgets):
        corridor, _ = widgets
        page.set_view_mode(True)
        assert corridor.isReadOnly() is True
        assert corridor.upper_spinbox.isReadOnly() is True
        assert corridor.unit_combobox.isEnabled() is False
        assert page._view_mode_snapshot[id(corridor)]["read_only"] is False

    @pytest.mark.parametrize("index", [0, 1], ids=["corridor", "point"])
    def test_walk_does_not_descend_into_measurement_widget(
        self, page, widgets, index,
    ):
        widget = widgets[index]
        page.set_view_mode(True)
        snapped = set(page._view_mode_snapshot)
        assert id(widget) in snapped
        assert not snapped & {id(child) for child in self._children(widget)}

    def test_corridor_restored_on_exit(self, page, widgets):
        corridor, _ = widgets
        page.set_view_mode(True)
        page.set_view_mode(False)
        assert corridor.isReadOnly() is False
        assert corridor.lower_spinbox.isReadOnly() is False
        assert corridor.upper_spinbox.isReadOnly() is False
        assert corridor.unit_combobox.isEnabled() is True

    def test_already_read_only_corridor_stays_locked(self, page, widgets):
        """A ``gui:isReadOnly`` corridor must not be unlocked by leaving
        view mode."""
        corridor, _ = widgets
        corridor.setReadOnly(True)
        page.set_view_mode(True)
        page.set_view_mode(False)
        assert corridor.isReadOnly() is True
        assert corridor.unit_combobox.isEnabled() is False

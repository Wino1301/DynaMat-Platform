"""
Domain-agnostic base for wizard pages — used by SHPB and calibration alike.

Role
----
Common scaffolding for any page in a DynaMat wizard. Provides state
access (state type is duck-typed; SHPB and calibration wizards each
pass their own state class), layout helpers, an ontology-aware plot
factory, form-data save/restore via a class-attribute hook, RDF
graph construction from form data, cumulative SHACL validation
(graphs from prior pages merge into the current page's validation
context), and Qt dialog conveniences.

Already domain-agnostic: consumed directly by 3 calibration pages
and by :class:`~dynamat.gui.widgets.analysis.shpb.pages.base_page.BaseSHPBPage`
which is the SHPB wizard's intermediate base.

It also carries the slot-dependency contract: a page declares the
ontology properties it reads (``REQUIRES``) and writes (``PROVIDES``) as
prefixed URIs, and :meth:`BaseWizardPage.can_enter` tests the former
against the wizard state. The wizard enforces it on every forward
transition (see ``SHPBAnalysisWizard.validateCurrentPage``). The contract
first lived on a separate ``WizardPage`` class that no real page ever
inherited; it was folded in here, where all the pages are, and that
class was removed.

Ontology Terms
--------------
- ``dyn:`` — ``DYN_NS`` constant exposed for graph construction
- ``rdf:type`` — added by :meth:`_build_graph_from_form_data` to
  object-property targets so SHACL ``sh:class`` constraints resolve

Related Modules
---------------
- :mod:`dynamat.gui.parsers.form_graph` — builds a page's graph from
  its form data (:meth:`_build_graph_from_form_data`)
- :mod:`dynamat.gui.widgets.base.plotting` — supplies
  :func:`create_plot_widget`
- :mod:`dynamat.gui.widgets.validation_results_dialog` — opens at
  validation time when violations or warnings are present
- :mod:`dynamat.gui.widgets.analysis.shared.analysis_state` — the
  URI-keyed state whose ``missing`` answers :meth:`BaseWizardPage.can_enter`
"""

import functools
import inspect
import logging
import traceback
from typing import TYPE_CHECKING, Any, ClassVar

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QWizardPage,
)

from .measurement_widget import MeasurementWidget
# ``dependencies.widget_values`` is imported inside ``_lock_one_widget``
# rather than here: it imports MeasurementWidget from this very
# package, so a module-level import closes a cycle
# (dependencies.widget_values -> widgets.base -> base_wizard_page ->
# dependencies.widget_values).  The eager facade in ``dynamat.gui``
# used to mask it by loading widgets before dependencies; now that the
# facade is lazy, importing ``dynamat.gui.dependencies`` first would
# hit the half-initialised module.

from rdflib import Graph

# NOTE: ``create_plot_widget`` is imported inside :meth:`_create_plot`,
# not here.  This module sits on the startup path (specimen_form →
# widgets → forms → base → here), and a module-level
# ``from ..plotting import ...`` forces the plotting package to resolve
# that symbol immediately — which used to drag in pandas, matplotlib
# and plotly before the main window could paint.  Every wizard page
# inherits from this class, so the cost was paid on every launch even
# though the landing screen draws no plots.  See the lazy-import
# contract in ``dynamat/gui/widgets/plotting/__init__.py``.

if TYPE_CHECKING:
    from ....ontology import OntologyManager
    from ....ontology.qudt import QUDTManager
    from ...parsers import InstanceWriter

DYN_NS = "https://dynamat.utep.edu/ontology#"


def guarded_slot(title: str = "Unexpected Error", *, cleanup: str | None = None):
    """Keep an exception inside a Qt slot from aborting the process.

    PyQt6 does not let a Python exception propagate back through the
    C++ signal machinery: an unhandled one in a slot reaches
    ``qFatal`` and the process dies with ``Aborted (core dumped)``.
    On a wizard page that is a brutal failure mode — the user loses
    an in-flight calibration run to what is often a one-line bug, with
    only a terminal traceback to show for it.  This decorator converts
    that into a dismissable error dialog with the traceback in its
    details pane, so the wizard stays alive and the run stays
    recoverable.

    Reach for it on slots where a crash destroys expensive work
    (launching or completing a long solve), not on every handler —
    a slot that swallows programming errors silently is its own
    hazard, and cheap handlers are better off failing loudly in
    development.  The traceback is always logged at ``exception``
    level regardless of what the dialog shows.

    ``BaseException`` (``KeyboardInterrupt``, ``SystemExit``) passes
    through untouched — those are shutdown, not page failure.

    Surplus signal arguments are dropped
    ------------------------------------
    PyQt decides how many arguments to hand a slot by inspecting the
    callable's code object, and passes *all* of the signal's arguments
    to anything variadic.  A ``*args`` wrapper therefore silently
    un-does the truncation Qt performs for a plain method: connecting
    ``QPushButton.clicked`` (which emits ``checked: bool``) to a
    decorated zero-argument slot raised ``TypeError: takes 1 positional
    argument but 2 were given`` on every click, and because the raise
    happened *inside* the wrapper it was reported as a page failure
    rather than as the wiring bug it was — every Compute click on the
    Forward Predictions page failed this way after the decorator was
    introduced, so no forward sweep ran and ``mat224/`` was never
    written.

    The wrapper therefore truncates positional arguments to what the
    wrapped function actually accepts, which is what Qt would have done
    had the decorator not been in the way.  Functions declaring their
    own ``*args`` receive everything, unchanged.  Keyword arguments are
    passed through as-is — Qt never sends any, so they only arrive from
    direct Python calls, where dropping them would hide a real error.

    Parameters
    ----------
    title : str, optional
        Dialog title for the failure.
    cleanup : str or None, optional
        Name of a zero-argument method on the page, called after the
        exception is logged and *before* the dialog opens, to restore
        UI state the half-run slot left inconsistent (re-enable a
        button, close a modal progress dialog).  A failure inside the
        cleanup itself is logged and then ignored — the original
        exception is the one worth reporting.

    Returns
    -------
    Callable
        Decorator wrapping a page method.  The wrapped method returns
        ``None`` when it fails, so do not use this on a slot whose
        return value is load-bearing (``validatePage``).
    """
    def decorate(fn):
        # Positional arguments ``fn`` can take beyond ``self``.  ``None``
        # means "variadic — pass everything through".  Keyword-only
        # parameters are excluded: they are not positionally fillable,
        # so they never bound what Qt may send.
        spec = inspect.getfullargspec(fn)
        max_positional = None if spec.varargs is not None else len(spec.args) - 1

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            if max_positional is not None and len(args) > max_positional:
                args = args[:max_positional]
            try:
                return fn(self, *args, **kwargs)
            except Exception as e:
                self.logger.exception(
                    "Unhandled exception in %s", fn.__qualname__,
                )
                if cleanup is not None:
                    try:
                        getattr(self, cleanup)()
                    except Exception:
                        self.logger.exception(
                            "Cleanup hook %s failed while handling %s",
                            cleanup, fn.__qualname__,
                        )
                self.show_error(
                    title,
                    f"{type(e).__name__}: {e}",
                    details=traceback.format_exc(),
                )
                return None
        return wrapper
    return decorate


class BaseWizardPage(QWizardPage):
    """
    Domain-agnostic base class for wizard pages.

    Subclasses provide page-specific UI in :meth:`_setup_ui`, optionally
    override :meth:`initializePage` / :meth:`validatePage` /
    :meth:`cleanupPage` for lifecycle hooks, and may override the
    smaller :meth:`_clear_display` / :meth:`_on_page_ready` hooks called
    by the default :meth:`initializePage` template.

    Parameters
    ----------
    state : object
        Wizard-shared state. Type varies per pathway (SHPB analysis,
        calibration); duck-typed access via attribute names.
    ontology_manager : OntologyManager
        Active ontology manager; consumed for class metadata, SPARQL,
        and unit conversion.
    qudt_manager : QUDTManager or None, optional
        Forwarded to plotting and unit-aware widgets. When ``None``,
        plotting falls back to ontology-only resolution.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    state : object
        The state object passed at construction.
    ontology_manager : OntologyManager
        Active ontology manager.
    qudt_manager : QUDTManager or None
        Active QUDT manager (or ``None``).
    logger : logging.Logger
        Per-class logger named after the subclass.
    processing_started : pyqtSignal
        Emitted by subclasses around long-running work.
    processing_finished : pyqtSignal[bool]
        Emitted with success flag after long-running work.
    status_message : pyqtSignal[str]
        Mirrors :meth:`set_status` calls for downstream listeners.
    REQUIRES : tuple of str
        Class-level declaration of the slot URIs this page reads, in
        prefixed form (``"dyn:hasIncidentBar"``). Empty means the page has
        no preconditions. Enforced by the wizard before the page is
        entered.
    PROVIDES : tuple of str
        Class-level declaration of the slot URIs this page may write.
        Declarative: it documents the page's ontology footprint and gives
        the knowledge-graph bridge first-class anchors; it is not
        enforced, because several provided properties are optional.

    See Also
    --------
    dynamat.gui.widgets.analysis.shared.AnalysisStateBase : State whose
        ``missing`` resolves ``REQUIRES``.

    Notes
    -----
    Keep ``REQUIRES`` / ``PROVIDES`` as immutable tuples of prefixed URIs,
    not local names or full IRIs: the bridge extractor relies on the prefix
    to resolve each entry to its ontology definition.

    The ``_state_form_field`` class attribute hooks form data save /
    restore: subclasses set it to the state attribute name where their
    form data lives, e.g. ``_state_form_field = "segmentation_form_data"``.
    """

    processing_started = pyqtSignal()
    processing_finished = pyqtSignal(bool)
    status_message = pyqtSignal(str)

    REQUIRES: ClassVar[tuple[str, ...]] = ()
    PROVIDES: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        state,
        ontology_manager: "OntologyManager",
        qudt_manager: "QUDTManager | None" = None,
        parent=None,
    ):
        super().__init__(parent)

        self.state = state
        self.ontology_manager = ontology_manager
        self.qudt_manager = qudt_manager
        self.logger = logging.getLogger(self.__class__.__name__)

        self._main_layout: QVBoxLayout | None = None
        self._progress_bar: QProgressBar | None = None
        self._status_label: QLabel | None = None

        self._initialized = False

        # View-mode bookkeeping.  ``set_view_mode(True)`` captures the
        # original (read-only, enabled, editable, visible) state of
        # every touched widget so ``set_view_mode(False)`` can restore
        # it exactly.  Keys are ``id(widget)``; values are dicts of
        # restoration kwargs.  Empty when view mode is inactive.
        self._view_mode_active: bool = False
        self._view_mode_snapshot: dict[int, dict[str, Any]] = {}

    def _create_base_layout(self) -> QVBoxLayout:
        """Create the base page layout with status area.

        The returned layout lives on a content widget inside a frameless,
        resizable :class:`QScrollArea` that fills the page.  While the
        page has room, the content stretches to the viewport exactly as a
        plain layout would (splitters, plots and stretch factors behave
        unchanged); when the page gets less height or width than its
        content needs, it scrolls instead of imposing that minimum on the
        wizard.  Without this, a page's minimum propagated through the
        wizard to the main window, and on a small screen or at a UI scale
        above 1.0 the window outgrew the display and the Back / Next row
        fell off its bottom edge.

        Returns:
            Main vertical layout for page content
        """
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        scroll.setWidget(content)
        outer.addWidget(scroll)
        self._scroll_area = scroll

        self._main_layout = QVBoxLayout(content)
        self._main_layout.setContentsMargins(10, 10, 10, 10)
        self._main_layout.setSpacing(10)

        return self._main_layout

    def _add_status_area(self) -> None:
        """Add status bar area at bottom of page."""
        if self._main_layout is None:
            return

        # Create status frame
        status_frame = QFrame()
        status_frame.setFrameStyle(QFrame.Shape.StyledPanel)
        status_frame.setMaximumHeight(40)

        status_layout = QHBoxLayout(status_frame)
        status_layout.setContentsMargins(5, 2, 5, 2)

        # Status label
        self._status_label = QLabel("Ready")
        self._status_label.setStyleSheet("color: gray;")
        status_layout.addWidget(self._status_label)

        status_layout.addStretch()

        # Progress bar (hidden by default)
        self._progress_bar = QProgressBar()
        self._progress_bar.setMaximumWidth(200)
        self._progress_bar.setVisible(False)
        status_layout.addWidget(self._progress_bar)

        self._main_layout.addWidget(status_frame)

    def _create_group_box(self, title: str, bold_title: bool = True) -> QGroupBox:
        """Create a styled group box.

        Args:
            title: Group box title
            bold_title: Whether to make title bold

        Returns:
            Configured QGroupBox
        """
        group = QGroupBox(title)

        if bold_title:
            font = QFont()
            font.setBold(True)
            group.setFont(font)

        return group

    def _create_section_label(self, text: str) -> QLabel:
        """Create a section header label.

        Args:
            text: Label text

        Returns:
            Configured QLabel
        """
        label = QLabel(text)
        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        label.setFont(font)
        return label

    def _create_plot(self, *, layout=None, tab_widget=None, tab_name=None,
                     label: str = "Plot"):
        """Create a plot widget with fallback.

        Use *either* ``layout`` (adds widget directly) or
        ``tab_widget``/``tab_name`` (adds as a tab).

        Returns:
            The plot widget, or None if creation failed.
        """
        # Deferred: pulls the plotting backend (and matplotlib/plotly)
        # only once a page actually draws.  See the module-header note.
        from ..plotting import create_plot_widget

        try:
            plot = create_plot_widget(
                self.ontology_manager, self.qudt_manager, show_toolbar=True
            )
            plot.controlled_materials = self._controlled_materials
            if tab_widget is not None:
                tab_widget.addTab(plot, tab_name or label)
            elif layout is not None:
                layout.addWidget(plot)
            return plot
        except Exception as e:
            self.logger.warning(f"Could not create {label} plot: {e}")
            fallback = QLabel("Plot unavailable")
            if tab_widget is not None:
                tab_widget.addTab(fallback, tab_name or label)
            elif layout is not None:
                layout.addWidget(fallback)
            return None

    def _plotted_materials(self) -> list[str | None]:
        """URIs of the materials this page plots, read from the state."""
        return [getattr(self.state, "material_uri", None)]

    def _controlled_materials(self) -> list[str]:
        """Names of the plotted materials that are export controlled."""
        from dynamat.ontology.query import export_controlled_names

        return export_controlled_names(self.ontology_manager, self._plotted_materials())

    def _create_splitter_layout(self, sizes=None):
        """Create horizontal splitter with left params and right plot frames.

        Args:
            sizes: Splitter size list, default [350, 650].

        Returns:
            Tuple of (splitter, params_layout, plot_layout).
        """
        splitter = QSplitter(Qt.Orientation.Horizontal)

        params_frame = QFrame()
        params_layout = QVBoxLayout(params_frame)
        splitter.addWidget(params_frame)

        plot_frame = QFrame()
        plot_layout = QVBoxLayout(plot_frame)
        splitter.addWidget(plot_frame)

        splitter.setSizes(sizes or [350, 650])
        return splitter, params_layout, plot_layout

    # ==================== FORM SAVE / RESTORE ====================

    _state_form_field: str | None = None  # Override in subclass

    def _restore_params(self) -> None:
        """Restore form data from state using ``_state_form_field``."""
        if not self._state_form_field or not hasattr(self, '_form_widget'):
            return
        data = getattr(self.state, self._state_form_field, None)
        if data:
            self.form_builder.set_form_data(self._form_widget, data)

    def _save_params(self) -> None:
        """Save form data to state using ``_state_form_field``."""
        if not self._state_form_field or not hasattr(self, '_form_widget'):
            return
        setattr(
            self.state, self._state_form_field,
            self.form_builder.get_form_data(self._form_widget),
        )

    # ==================== VIEW MODE ====================

    def _view_mode_protected_buttons(self) -> list[QPushButton]:
        """Return the page's mutation buttons that should hide in view mode.

        Subclasses with compute / save / write / start-training buttons
        override this to return the specific :class:`QPushButton`
        instances that lose their meaning when the user is browsing a
        past calibration run.  Read-only buttons that simply open a
        dialog or echo state (e.g. "View / Copy Violations…") stay
        visible and should NOT be returned here.

        The default implementation returns an empty list — pages with
        no mutation buttons (DQV Setup, Evaluation, Residual Overlay,
        OOD Surfaces) need no override.

        Returns
        -------
        list of QPushButton
            Buttons to hide on ``set_view_mode(True)``.  Order is not
            significant; duplicates are tolerated but pointless.
        """
        return []

    def set_view_mode(self, view_only: bool) -> None:
        """Toggle page-wide view-only semantics for past-run browsing.

        When called with ``view_only=True``, the page's widget tree is
        walked and every editable widget is locked: text inputs become
        read-only, spinboxes become read-only, combo boxes become
        non-editable + disabled, checkboxes are disabled, and every
        button returned by :meth:`_view_mode_protected_buttons` is
        hidden.  Calling with ``view_only=False`` restores the original
        state captured at the first ``True`` call.

        The method is idempotent: calling ``set_view_mode(True)`` twice
        is the same as once (the second call short-circuits via the
        ``_view_mode_active`` flag).  Calling ``set_view_mode(False)``
        when view mode is already off is also a no-op.

        Read-only navigation buttons (Wizard Next / Back) are never
        touched — those are owned by the parent wizard, not the page.

        Parameters
        ----------
        view_only : bool
            ``True`` to enter view mode, ``False`` to restore full
            editability.

        Notes
        -----
        This is called by the wizard launcher (Wave 3 model-browser
        Load action) directly on each page after navigation.  It is
        NOT threaded through ``state`` — the call site holds the
        view-only flag and applies it page-by-page.
        """
        if view_only and self._view_mode_active:
            return
        if not view_only and not self._view_mode_active:
            return

        if view_only:
            self._view_mode_snapshot.clear()
            self._apply_view_mode_recursive(self)
            for button in self._view_mode_protected_buttons():
                if button is None:
                    continue
                # Track ``isHidden()`` rather than ``isVisible()`` —
                # the former reflects the explicit-hide flag
                # (``WA_WState_Hidden``) regardless of whether the
                # parent is currently shown, the latter is the
                # composite "actually painted" state which is False
                # for any descendant of an unshown parent.  Using
                # the latter would clobber the visibility on
                # restoration for any wizard page constructed
                # outside an active QWizard.
                entry = self._view_mode_snapshot.setdefault(id(button), {})
                entry["widget"] = button
                entry["was_hidden"] = button.isHidden()
                button.setVisible(False)
            self._view_mode_active = True
        else:
            for widget_id, restoration in self._view_mode_snapshot.items():
                widget = restoration.get("widget")
                if widget is None:
                    continue
                if "read_only" in restoration:
                    widget.setReadOnly(restoration["read_only"])
                if "enabled" in restoration:
                    widget.setEnabled(restoration["enabled"])
                if "editable" in restoration:
                    widget.setEditable(restoration["editable"])
                if "was_hidden" in restoration:
                    # Original was visible (was_hidden=False) →
                    # setVisible(True).  Original was hidden →
                    # setVisible(False) so we don't surface a
                    # button the page had intentionally hidden.
                    widget.setVisible(not restoration["was_hidden"])
            self._view_mode_snapshot.clear()
            self._view_mode_active = False

    def _apply_view_mode_recursive(self, root: QWidget) -> None:
        """Walk *root*'s widget tree and lock editable widgets.

        Helper for :meth:`set_view_mode`.  Mirrors the dispatch table
        used by :meth:`~dynamat.gui.widgets.forms.specimen_form.SpecimenForm._set_group_read_only`,
        generalised to a recursive page-wide walk:

        - ``QLineEdit`` / ``QSpinBox`` / ``QDoubleSpinBox`` /
          ``QTextEdit`` / any :class:`MeasurementWidget` (point value,
          provenanced point value, bounds corridor) →
          ``setReadOnly(True)`` (a measurement widget cascades to its
          own child controls).
        - ``QComboBox`` → ``setEditable(False)`` + ``setEnabled(False)``
          so the dropdown can't be opened.
        - ``QCheckBox`` → ``setEnabled(False)``.
        - ``QPushButton`` → left alone here; mutation buttons are
          hidden by the caller via
          :meth:`_view_mode_protected_buttons`.  This keeps wizard
          navigation / dialog-open buttons untouched by default.

        A :class:`MeasurementWidget` is locked as one unit and the walk
        does not descend into it: its ``setReadOnly`` already cascades
        to its spinboxes and unit combo (and the provenance row on the
        provenanced point value), and snapshotting those children
        separately would record post-cascade state and restore them
        out of step with the wrapper.

        Snapshots are taken via ``_view_mode_snapshot`` keyed by
        ``id(widget)`` so :meth:`set_view_mode` can restore the
        original state on ``False``.

        Parameters
        ----------
        root : QWidget
            Subtree root.  Recurses into every child via
            ``findChildren(QWidget)``.
        """
        # Walk the widget subtree manually so we can prune below any
        # :class:`MeasurementWidget`: its ``setReadOnly`` already
        # cascades to its child spinboxes + unit combo, and visiting
        # those children separately would snapshot the post-cascade
        # state and break restoration.
        stack: list[QWidget] = [root]
        seen: set[int] = set()
        while stack:
            widget = stack.pop()
            wid = id(widget)
            if wid in seen:
                continue
            seen.add(wid)
            self._lock_one_widget(widget)
            if isinstance(widget, MeasurementWidget):
                # Don't descend — a measurement widget owns its
                # sub-widget lock-state via ``setReadOnly``.
                continue
            for child in widget.children():
                if isinstance(child, QWidget):
                    stack.append(child)

    def _lock_one_widget(self, widget: QWidget) -> None:
        """Apply read-only / disabled dispatch to a single widget.

        Snapshots the current state into ``_view_mode_snapshot`` before
        mutating so :meth:`set_view_mode` can restore on exit.
        Unknown widget types are left alone — only the explicit
        dispatch table cases are touched.

        Parameters
        ----------
        widget : QWidget
            The widget to inspect.  No-op when the widget's type
            isn't in the dispatch table.
        """
        # Deferred to call time to break a module-level import cycle —
        # see the note beside the imports at the top of this module.
        from ...dependencies.widget_values import set_widget_enabled

        # Opt-out hook: widgets carrying the ``viewModeExempt`` dynamic
        # property stay interactive in view mode.  Introduced for the
        # Export page's snapshot selector — retrofit controls that must
        # operate ON a loaded (read-only) run rather than edit it.
        if widget.property("viewModeExempt"):
            return

        if isinstance(widget, MeasurementWidget):
            self._snapshot_read_only(widget)
            widget.setReadOnly(True)
            return
        if isinstance(widget, (QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit)):
            self._snapshot_read_only(widget)
            widget.setReadOnly(True)
            return
        if isinstance(widget, QComboBox):
            entry = self._view_mode_snapshot.setdefault(id(widget), {})
            entry["widget"] = widget
            entry["editable"] = widget.isEditable()
            entry["enabled"] = widget.isEnabled()
            widget.setEditable(False)
            set_widget_enabled(widget, False)
            return
        if isinstance(widget, QCheckBox):
            entry = self._view_mode_snapshot.setdefault(id(widget), {})
            entry["widget"] = widget
            entry["enabled"] = widget.isEnabled()
            set_widget_enabled(widget, False)
            return

    def _snapshot_read_only(self, widget: QWidget) -> None:
        """Capture *widget*'s read-only state for later restoration.

        Helper for :meth:`_lock_one_widget`.  Uses ``isReadOnly``
        rather than tracking ``isEnabled`` because the dispatch path
        for these widget types only ever calls ``setReadOnly`` —
        capturing the wrong flag would silently break restoration.

        Parameters
        ----------
        widget : QWidget
            Widget that supports ``isReadOnly`` / ``setReadOnly``.
        """
        entry = self._view_mode_snapshot.setdefault(id(widget), {})
        entry["widget"] = widget
        entry["read_only"] = widget.isReadOnly()

    def set_status(self, message: str, is_error: bool = False) -> None:
        """Update status message.

        Args:
            message: Status text to display
            is_error: Whether this is an error message
        """
        if self._status_label:
            color = "red" if is_error else "gray"
            self._status_label.setStyleSheet(f"color: {color};")
            self._status_label.setText(message)

        self.status_message.emit(message)

        if is_error:
            self.logger.error(message)
        else:
            self.logger.info(message)

    def show_progress(self, indeterminate: bool = True, value: int = 0, maximum: int = 100) -> None:
        """Show progress bar.

        Args:
            indeterminate: Use indeterminate (bouncing) mode
            value: Current progress value
            maximum: Maximum progress value
        """
        if self._progress_bar:
            if indeterminate:
                self._progress_bar.setRange(0, 0)
            else:
                self._progress_bar.setRange(0, maximum)
                self._progress_bar.setValue(value)
            self._progress_bar.setVisible(True)

    def hide_progress(self) -> None:
        """Hide progress bar."""
        if self._progress_bar:
            self._progress_bar.setVisible(False)

    def show_error(self, title: str, message: str, details: str = None) -> None:
        """Show error message dialog.

        Args:
            title: Dialog title
            message: Error message
            details: Optional detailed information
        """
        self.set_status(message, is_error=True)

        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Icon.Critical)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)

        if details:
            msg_box.setDetailedText(details)

        msg_box.exec()

    def show_warning(self, title: str, message: str, details: str | None = None) -> None:
        """Show warning message dialog.

        Args:
            title: Dialog title
            message: Warning message
            details: Optional text behind the dialog's Show Details button
        """
        if not details:
            QMessageBox.warning(self, title, message)
            return
        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Icon.Warning)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.setDetailedText(details)
        msg_box.exec()

    def confirm_action(self, title: str, message: str, details: str | None = None) -> bool:
        """Show confirmation dialog.

        Args:
            title: Dialog title
            message: Confirmation message
            details: Optional text behind the dialog's Show Details button
                (a list too long for the message, such as every record
                a rename rewrites)

        Returns:
            True if user confirmed, False otherwise
        """
        buttons = QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        if not details:
            reply = QMessageBox.question(self, title, message, buttons)
            return reply == QMessageBox.StandardButton.Yes
        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Icon.Question)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.setDetailedText(details)
        msg_box.setStandardButtons(buttons)
        return msg_box.exec() == QMessageBox.StandardButton.Yes

    # ==================== INSTANCE WRITER HELPERS ====================

    DYN_NS = DYN_NS  # re-export as class attribute for self.DYN_NS access

    @property
    def _instance_writer(self) -> "InstanceWriter":
        """Lazy-loaded InstanceWriter for building validation graphs."""
        if not hasattr(self, '_writer_cache'):
            from ...parsers import InstanceWriter
            self._writer_cache = InstanceWriter(self.ontology_manager)
        return self._writer_cache

    def _build_graph_from_form_data(
        self,
        form_data: dict[str, Any],
        class_uri: str,
        instance_id: str,
        exclude_properties: set[str] | None = None,
        extra_triples: list[tuple] | None = None,
        skip_range_types: set[str] | None = None,
    ) -> Graph:
        """Build an RDF graph from form data using InstanceWriter.

        Delegates to :func:`dynamat.gui.parsers.form_graph.graph_from_form_data`
        (the instance, plus ``rdf:type`` on each object property's target
        for SHACL ``sh:class``), the same build the headless SHPB
        test-record writer uses.

        Args:
            form_data: Property URI -> value dict (from FormDataHandler).
            class_uri: Full OWL class URI for the instance.
            instance_id: Instance identifier (e.g. "_val_equipment").
            exclude_properties: Set of property local names to skip.
            extra_triples: Additional (s, p, o) triples to inject.
            skip_range_types: Property local names whose object targets
                should NOT get an rdf:type triple (e.g. externally validated).

        Returns:
            Populated RDF Graph.
        """
        from ...parsers.form_graph import graph_from_form_data

        return graph_from_form_data(
            form_data, class_uri, instance_id,
            writer=self._instance_writer, ontology_manager=self.ontology_manager,
            exclude_properties=exclude_properties, extra_triples=extra_triples,
            skip_range_types=skip_range_types,
        )

    # ==================== PAGE-GRAPH ACCUMULATION ====================

    def _record_page_graph(
        self, data_graph: Graph, page_key: str
    ) -> None:
        """Store this page's RDF contribution on the wizard state.

        Page graphs accumulate as the user advances through the wizard
        and are merged at write-time by the export page; SHACL
        validation runs only there (single write-time gate via
        :class:`InputContract`). Pages call this from
        :meth:`validatePage` once their widget-level readiness check
        passes.

        Args:
            data_graph: RDF graph containing the page's instance data.
            page_key: Key under which to store *data_graph* in
                ``state.page_graphs``. Subsequent calls with the same
                key replace the previous contribution (re-runnable
                pages).
        """
        self.state.page_graphs[page_key] = data_graph

    # ==================== SLOT CONTRACT ====================

    def can_enter(self, state) -> tuple[bool, list[str]]:
        """
        Test whether this page's declared preconditions are met.

        Parameters
        ----------
        state : AnalysisStateBase
            State to test against. Passed explicitly, rather than read
            from ``self.state``, so a caller can probe a hypothetical
            state without mutating the page.

        Returns
        -------
        tuple of (bool, list of str)
            ``(True, [])`` when every URI in ``REQUIRES`` is filled;
            otherwise ``(False, missing)`` with the absent URIs in
            declaration order.

        Notes
        -----
        A page that declares nothing is always enterable and never touches
        ``state``, so wizards whose state is not an
        :class:`AnalysisStateBase` are unaffected.
        """
        if not self.REQUIRES:
            return True, []
        missing = state.missing(self.REQUIRES)
        return not missing, missing

    @classmethod
    def declared_slots(cls) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return ``(REQUIRES, PROVIDES)`` without instantiating the page."""
        return cls.REQUIRES, cls.PROVIDES

    # ==================== WIZARD PAGE OVERRIDES ====================

    def initializePage(self) -> None:
        """Template method for page initialization.

        Calls hooks in order: ``_clear_display`` → ``_restore_params``
        → ``_on_page_ready``.  Simple pages just override the hooks;
        complex pages (detection, export) may override this method
        entirely and call ``super().initializePage()`` first.
        """
        self.logger.debug(f"Initializing page: {self.__class__.__name__}")

        if not self._initialized:
            self._setup_ui()
            self._initialized = True

        self.hide_progress()
        self.set_status("Ready")
        self._clear_display()
        self._restore_params()
        self._on_page_ready()

    # -------- lifecycle hooks (override in subclasses) --------

    def _clear_display(self) -> None:
        """Reset display widgets to their default state."""

    def _on_page_ready(self) -> None:
        """Called after params are restored; update plots / results."""

    def validatePage(self) -> bool:
        """Called when user clicks Next or Finish.

        Override in subclasses to validate before allowing navigation.
        Return True to allow navigation, False to stay on current page.

        Returns:
            True if validation passes
        """
        return True

    def cleanupPage(self) -> None:
        """Called when user clicks Back.

        Override in subclasses to clean up page state if needed.
        """
        self.logger.debug(f"Cleaning up page: {self.__class__.__name__}")

    def _setup_ui(self) -> None:
        """Setup page UI - override in subclasses.

        This is called once when the page is first shown.
        """
        layout = self._create_base_layout()

        placeholder = QLabel("Page not implemented")
        placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(placeholder)

        self._add_status_area()

    # ==================== HELPER METHODS FOR SUBCLASSES ====================

    def get_wizard(self):
        """Get parent wizard instance.

        Returns:
            Parent wizard or None
        """
        return self.wizard()

    def get_main_window(self):
        """Get main window instance.

        Returns:
            MainWindow instance or None
        """
        wizard = self.get_wizard()
        if wizard and hasattr(wizard, 'main_window'):
            return wizard.main_window
        return None

    def get_current_user(self) -> str | None:
        """Get currently selected user URI.

        Returns:
            User URI or None
        """
        main_window = self.get_main_window()
        if main_window and hasattr(main_window, 'get_current_user'):
            return main_window.get_current_user()
        return None

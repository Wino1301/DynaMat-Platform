"""
Top-level :class:`QMainWindow` for the DynaMat desktop application.

Role
----
Hosts a single top toolbar that combines the ``dyn:User`` selector with
the activity buttons, and a central activity content frame. Each
activity (specimen form, individual manager, lattice designs / manufacturing,
SHPB wizard, calibration wizard, visualisation placeholder) is constructed
lazily and cached by id so re-selecting an activity preserves in-progress
state. The window owns the singleton :class:`OntologyManager` and forwards
it to every activity widget.

The toolbar's ``Refresh Catalog`` action (between the hub read-out and the
user selector) picks up records a headless writer saved mid-session: it
reloads the ontology graph and the specimen / test indices from disk and
rebuilds the cached activity pages, sparing any page with a worker thread
still running.

The ``View`` menu carries the window-mode toggles (maximized, full
screen) and the UI scale presets; both are persisted by
:mod:`dynamat.gui.view_settings` and restored on the next launch.

Ontology Terms
--------------
- ``dyn:User`` — class queried for the top-bar user selector
- ``dyn:Specimen`` — target class for the initial activity

Related Modules
---------------
- :mod:`dynamat.gui.app` — instantiates this window inside the
  Qt event loop
- :mod:`dynamat.gui.view_settings` — persists the View-menu window
  mode / geometry and the UI scale factor
- :mod:`dynamat.gui.widgets.forms.specimen_form` — specimen activity
- :mod:`dynamat.gui.widgets.forms.individual_manager` — individual
  manager activity
- :mod:`dynamat.gui.widgets.analysis.shpb` — SHPB wizard activity
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration` —
  strength-model calibration wizard activity (lazy import to avoid loading
  PyTorch on startup)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PyQt6.QtCore import QEvent, QThread, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QFont, QGuiApplication
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..config import Config, config
from ..ontology import OntologyManager
from ..ontology.core.namespace_manager import NamespaceManager
from . import view_settings
from .core.widget_factory import refresh_catalog_fields
from .dependencies.dependency_manager import reapply_filters_on_open_forms
from .sync_ui import SyncStatusIndicator, start_background_sync
from .widgets.analysis.shpb import SHPBAnalysisWizard
from .widgets.forms.individual_manager import IndividualManagerWidget
from .widgets.forms.specimen_form import SpecimenFormWidget
from .widgets.lattice import LatticeDesignFormWidget, ModelDesignerWidget
from .widgets.visualization import VisualizationWidget
from .widgets.inspection.ttl_inspector_widget import TtlInspectorWidget

if TYPE_CHECKING:
    # Hub sync is opt-in; the sync package is imported at runtime only on
    # the paths that actually have a manager.
    from ..sync import SyncManager, SyncReport
    from ..updater import Notice

logger = logging.getLogger(__name__)

_DYN_NS = "https://dynamat.utep.edu/ontology#"
_USER_CLASS_URI = f"{_DYN_NS}User"

# Bound the GUI's tolerance for a hung hub: each launch git network call
# gives up after this many seconds.  Every network sync now runs on a
# background thread (exit commits locally and publishes nothing — see
# _sync_on_exit), so this ceiling costs no UI responsiveness and is set
# generously: the launch ahead-check is the sole publisher of anything
# an earlier session left local, and starving it is what turns a backlog
# into one that never drains.  Real failures (no route, refused) still
# return in seconds; this only bites a black-hole TCP.
_SYNC_NETWORK_TIMEOUT = 600


def _has_running_thread(widget: QWidget) -> bool:
    """
    Return ``True`` when *widget*, or a widget inside it, owns a running QThread.

    Activity pages hold their workers in two shapes: as Qt children
    (``Worker(..., parent=self)``) and as plain attributes with no Qt
    parent (``self._worker = Worker(...)``, the FEA and lattice
    generation runners).  Both are checked.  A thread whose C++ side is
    already deleted has finished and counts as not running.
    """
    threads = list(widget.findChildren(QThread))
    for obj in (widget, *widget.findChildren(QWidget)):
        threads.extend(v for v in vars(obj).values() if isinstance(v, QThread))
    for thread in threads:
        try:
            if thread.isRunning():
                return True
        except RuntimeError:
            continue  # already finished and deleted
    return False


class MainWindow(QMainWindow):
    """
    Main application window for the DynaMat platform.

    Lays out a Qt main window with four elements: a menu bar, a single
    top toolbar combining the ``dyn:User`` selector with one button per
    activity, the central activity content frame, and a status bar.
    Activities are constructed on first selection and cached in
    :attr:`activity_widgets` so reselecting an activity restores its
    state; :meth:`_refresh_catalog` discards that cache so the pages
    rebuild against records reloaded from disk.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology singleton forwarded to every activity widget.
    parent : QWidget, optional
        Qt parent (typically ``None`` — this is the top-level window).

    Attributes
    ----------
    ontology_manager : OntologyManager
        The shared ontology singleton.
    current_activity : str or None
        The id of the activity currently displayed in the content
        frame, or ``None`` before the first activity is shown.
    activity_widgets : dict[str, QWidget]
        Cache of constructed activity widgets keyed by activity id.
    content_widget : QWidget or None
        The widget currently embedded in the central content frame,
        or ``None`` between activity switches.
    restart_requested : bool
        ``True`` once the user accepted the restart offered after a UI
        scale change; :meth:`dynamat.gui.app.DynaMatApp.run` reads it
        after the event loop exits and re-execs the process.
    """

    status_message = pyqtSignal(str)
    activity_changed = pyqtSignal(str)

    # Preferred window geometry, in logical pixels.  Both are ceilings:
    # :meth:`_setup_window` shrinks them to fit the screen, which starts to
    # matter once a UI scale above 1.0 multiplies every logical pixel — an
    # unclamped 1200x800 minimum is 2400x1600 of real estate at 200%, more
    # than a 1080p panel has.
    PREFERRED_MIN_SIZE = (1200, 800)
    PREFERRED_SIZE = (1400, 900)

    # Fraction of the available screen the window may claim when the
    # preferred sizes do not fit.  Leaves room for panels and shadows.
    _SCREEN_FRACTION = 0.9

    def __init__(
        self,
        ontology_manager: OntologyManager,
        parent: Optional[QWidget] = None,
        *,
        sync_manager: Optional[SyncManager] = None,
    ) -> None:
        super().__init__(parent)

        self.ontology_manager = ontology_manager
        self.current_activity = None
        self.activity_widgets = {}
        self.content_widget = None

        # Warm the specimen index on a background thread before any
        # widget is built.  Nothing during startup consumes it — only
        # the "Load Existing Specimen" selector and the SHPB wizard's
        # specimen-selection page do — but scanning it costs ~850 ms
        # warm and ~3.5 s cold (per-file disk latency, not parsing).
        # Starting here overlaps that scan with form construction, so
        # the first consumer normally finds it already built.  A
        # consumer that arrives early blocks until it is complete and
        # therefore never sees a partial list; see
        # :meth:`OntologyManager.get_instance_index`.
        self._prefetch_specimen_index()

        # Set by the View ▸ UI Scale flow when the user opts to restart
        # immediately; read by DynaMatApp.run after the event loop exits.
        self.restart_requested = False

        # Hub sync.  Opt-in (see Config.SYNC_ENABLED); an injected manager
        # (tests) wins, otherwise one is constructed only when the machine
        # or the session opted in and the DYNAMAT_NO_SYNC env var (test
        # conftest) does not veto it — that veto is what keeps automated
        # runs from touching the network or the real data repository.
        # When off, ``sync_manager`` is None, every launch/exit hook is a
        # no-op, and the toolbar carries no hub indicator.
        self._exit_synced = False
        # Latched by closeEvent so the launch pull queued below cannot
        # start a worker on a window that is already going away — see
        # _start_launch_sync.
        self._closing = False
        if sync_manager is not None:
            self.sync_manager = sync_manager
        elif Config.SYNC_ENABLED and not os.environ.get("DYNAMAT_NO_SYNC"):
            # Bounded network timeout keeps launch/exit responsive.
            # Operates on Config.USER_DATA_DIR (the syncable tree).
            from ..sync import SyncManager

            self.sync_manager = SyncManager(network_timeout=_SYNC_NETWORK_TIMEOUT)
        else:
            self.sync_manager = None

        # Setup window
        self._setup_window()
        
        # Create interface
        self._create_menu_bar()
        self._create_activity_bar()
        self._create_central_widget()
        self._create_status_bar()
        
        # Connect signals
        self._connect_signals()
        
        # Initialize with specimen activity (create immediately)
        self._switch_activity("specimen")

        # Pull from the hub once the event loop is running, off the UI
        # thread, so startup never blocks on the network.
        QTimer.singleShot(0, self._start_launch_sync)

        logger.info("Main window initialized")
    
    def _setup_window(self) -> None:
        """
        Set the window title, a screen-aware size, and restore geometry.

        :attr:`PREFERRED_MIN_SIZE` / :attr:`PREFERRED_SIZE` are capped at
        :attr:`_SCREEN_FRACTION` of the available screen.  Without the cap
        a UI scale above 1.0 (see :mod:`dynamat.gui.view_settings`) yields
        a minimum size larger than the display, and the window opens with
        its lower edge — status bar and all — off screen and unreachable.

        Any geometry saved by a previous session is applied last, then
        clamped to the current screen by :meth:`_fit_to_screen` — a
        geometry saved on a larger display (e.g. a 1080p remote session)
        must not restore past the edges of a smaller workstation panel.
        Its maximized / full-screen state is kept as saved.
        """
        self.setWindowTitle("DynaMat Platform - Dynamic Materials Testing")

        max_w, max_h = self._available_screen_size()
        self.resize(
            min(self.PREFERRED_SIZE[0], max_w),
            min(self.PREFERRED_SIZE[1], max_h),
        )
        self.move(100, 100)

        self._restore_geometry()
        self._fit_to_screen()
        # The window's screen is only final once it is shown; showEvent
        # re-fits then and follows later screen / resolution changes.
        self._screen_tracking = False

    def _fit_to_screen(self) -> None:
        """Fit the window's minimum, size and position to its current screen.

        Reads the available geometry (resolution minus panels, in logical
        pixels, so the UI scale is already folded in) of the screen the
        window is on now.  The minimum is re-capped at
        :attr:`_SCREEN_FRACTION` of it; a normal (not maximized or full
        screen) window larger than the screen is shrunk to fit and moved
        back inside it.  Safe to call repeatedly — a window that already
        fits is left exactly where the user put it.
        """
        max_w, max_h = self._available_screen_size()
        self.setMinimumSize(
            min(self.PREFERRED_MIN_SIZE[0], max_w),
            min(self.PREFERRED_MIN_SIZE[1], max_h),
        )
        if self.isMaximized() or self.isFullScreen():
            return
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        frame = self.frameGeometry()
        # Frame decorations (title bar, borders) sit outside geometry().
        deco_w = max(frame.width() - self.width(), 0)
        deco_h = max(frame.height() - self.height(), 0)
        w = min(self.width(), avail.width() - deco_w)
        h = min(self.height(), avail.height() - deco_h)
        if (w, h) != (self.width(), self.height()):
            self.resize(w, h)
            frame = self.frameGeometry()
        x = min(max(frame.x(), avail.left()), avail.right() - frame.width() + 1)
        y = min(max(frame.y(), avail.top()), avail.bottom() - frame.height() + 1)
        if (x, y) != (frame.x(), frame.y()):
            self.move(x, y)

    def showEvent(self, event) -> None:
        """Fit to the real screen on first show, then track screen changes."""
        super().showEvent(event)
        if self._screen_tracking:
            return
        handle = self.windowHandle()
        if handle is None:
            return
        self._screen_tracking = True
        handle.screenChanged.connect(self._on_screen_changed)
        self._on_screen_changed(handle.screen())

    def _on_screen_changed(self, screen) -> None:
        """Re-fit when the window moves screens or its screen changes size.

        Also re-subscribes to the new screen's ``availableGeometryChanged``
        so a resolution change (or a panel appearing) on the same screen
        re-fits too.
        """
        old = getattr(self, "_tracked_screen", None)
        if old is not None and old is not screen:
            try:
                old.availableGeometryChanged.disconnect(self._on_screen_resized)
            except (TypeError, RuntimeError):
                pass
        if screen is not None and old is not screen:
            screen.availableGeometryChanged.connect(self._on_screen_resized)
        self._tracked_screen = screen
        self._fit_to_screen()

    def _on_screen_resized(self, _geometry) -> None:
        """The current screen's usable area changed — re-fit to it."""
        self._fit_to_screen()

    def _available_screen_size(self) -> tuple[int, int]:
        """
        Return the usable window size on the current screen, in logical px.

        Returns
        -------
        tuple[int, int]
            :attr:`_SCREEN_FRACTION` of the screen's available geometry, or
            :attr:`PREFERRED_SIZE` when Qt reports no screen at all (some
            headless / offscreen platform plugins) so the caps become
            no-ops rather than zeroes.
        """
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return self.PREFERRED_SIZE
        available = screen.availableGeometry()
        return (
            int(available.width() * self._SCREEN_FRACTION),
            int(available.height() * self._SCREEN_FRACTION),
        )

    def _restore_geometry(self) -> None:
        """Re-apply the geometry saved by the previous session, if any."""
        geometry = view_settings.load_geometry()
        if geometry is None:
            return
        if self.restoreGeometry(geometry):
            logger.info("Restored saved window geometry")
        else:
            logger.warning(
                "Saved window geometry could not be restored; "
                "falling back to the default size.",
            )

    def _create_menu_bar(self) -> None:
        """Build the File / Edit / View / Help menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        new_action = QAction("&New", self)
        new_action.setShortcut("Ctrl+N")
        file_menu.addAction(new_action)
        
        open_action = QAction("&Open", self)
        open_action.setShortcut("Ctrl+O")
        file_menu.addAction(open_action)
        
        save_action = QAction("&Save", self)
        save_action.setShortcut("Ctrl+S")
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Edit menu
        edit_menu = menubar.addMenu("&Edit")
        edit_menu.addAction("&Preferences")
        
        # View menu
        self._create_view_menu(menubar)

        # Help menu
        help_menu = menubar.addMenu("&Help")
        help_menu.addAction("&About")
        help_menu.addAction("&Documentation")

    def _create_view_menu(self, menubar) -> None:
        """
        Build the View menu: window mode and UI scale.

        Maximized and Full Screen are independent checkable toggles rather
        than a radio group, so they can mirror whatever the window manager
        did — a titlebar double-click or an F11 from the desktop shell
        changes the window state without going through the menu, and
        :meth:`changeEvent` syncs the checkmarks back.
        """
        view_menu = menubar.addMenu("&View")

        view_menu.addAction("&Refresh")
        view_menu.addSeparator()

        self.maximized_action = QAction("Ma&ximized", self)
        self.maximized_action.setCheckable(True)
        self.maximized_action.setShortcut("Ctrl+Shift+M")
        self.maximized_action.setStatusTip(
            "Fill the screen but keep the window frame and taskbar",
        )
        self.maximized_action.triggered.connect(self._set_maximized)
        view_menu.addAction(self.maximized_action)

        self.full_screen_action = QAction("&Full Screen", self)
        self.full_screen_action.setCheckable(True)
        self.full_screen_action.setShortcut("F11")
        self.full_screen_action.setStatusTip(
            "Use the whole screen with no window frame (F11 to leave)",
        )
        self.full_screen_action.triggered.connect(self._set_full_screen)
        view_menu.addAction(self.full_screen_action)

        view_menu.addSeparator()
        view_menu.addMenu(self._create_ui_scale_menu())

        self._sync_window_mode_actions()

    def _create_ui_scale_menu(self) -> QMenu:
        """
        Build the View ▸ UI Scale submenu.

        Returns
        -------
        QMenu
            A submenu with one exclusive entry per
            :data:`view_settings.UI_SCALE_CHOICES` plus relative
            Larger / Smaller / Reset steps.

        Notes
        -----
        A scale hand-edited into the settings file need not be one of the
        presets; in that case no preset is checked and the relative steps
        move to the nearest preset above or below.
        """
        menu = QMenu("UI &Scale", self)
        menu.setToolTipsVisible(True)

        current = view_settings.load_ui_scale()

        self._ui_scale_group = QActionGroup(self)
        self._ui_scale_group.setExclusive(True)
        self._ui_scale_actions = {}

        for scale in view_settings.UI_SCALE_CHOICES:
            action = QAction(f"{scale * 100:g}%", self)
            action.setCheckable(True)
            action.setChecked(abs(scale - current) < 1e-6)
            action.setToolTip(
                "Scales fonts, spacing and controls together, on top of "
                "the system's display scaling: below 100% gives DynaMat "
                "more room on a laptop screen scaled to 150%.",
            )
            action.triggered.connect(
                lambda _checked, value=scale: self._set_ui_scale(value)
            )
            self._ui_scale_group.addAction(action)
            self._ui_scale_actions[scale] = action
            menu.addAction(action)

        menu.addSeparator()

        larger = QAction("&Larger", self)
        larger.setShortcut("Ctrl+=")
        larger.triggered.connect(lambda: self._step_ui_scale(1))
        menu.addAction(larger)

        smaller = QAction("&Smaller", self)
        smaller.setShortcut("Ctrl+-")
        smaller.triggered.connect(lambda: self._step_ui_scale(-1))
        menu.addAction(smaller)

        reset = QAction("&Reset to 100%", self)
        reset.setShortcut("Ctrl+0")
        reset.triggered.connect(
            lambda: self._set_ui_scale(view_settings.DEFAULT_UI_SCALE)
        )
        menu.addAction(reset)

        return menu

    # ------------------------------------------------------------------
    # View menu — window mode
    # ------------------------------------------------------------------

    def _set_maximized(self, checked: bool) -> None:
        """Maximize or restore the window from the View menu."""
        if checked:
            self.showMaximized()
        else:
            self.showNormal()

    def _set_full_screen(self, checked: bool) -> None:
        """
        Enter or leave full screen from the View menu.

        Leaving returns to whichever mode was checked before, so
        F11-then-F11 is a true round trip rather than a downgrade from
        maximized to windowed.
        """
        if checked:
            self.showFullScreen()
        elif self.maximized_action.isChecked():
            self.showMaximized()
        else:
            self.showNormal()

    def changeEvent(self, event) -> None:
        """
        Keep the View-menu checkmarks in step with the window state.

        Qt keeps delivering state-change events while the window is being
        torn down, by which point the menu's ``QAction`` children may
        already be gone on the C++ side; touching one then raises
        ``RuntimeError`` from inside a virtual override, where there is no
        caller to handle it.  Guarded for the same reason
        :meth:`_join_background_syncs` is.
        """
        super().changeEvent(event)
        if event.type() != QEvent.Type.WindowStateChange:
            return
        try:
            self._sync_window_mode_actions()
        except RuntimeError:
            pass  # menu actions already destroyed — nothing left to sync

    def _sync_window_mode_actions(self) -> None:
        """
        Point the window-mode checkmarks at the window's actual state.

        Called both from the menu handlers and from
        :meth:`changeEvent`, so a window-manager-driven change (titlebar
        button, keyboard shortcut, tiling) is reflected too.  While full
        screen, Maximized is frozen rather than updated: Qt keeps the
        maximized bit set underneath the full-screen bit on some
        platforms and clears it on others, and freezing it is what lets
        :meth:`_set_full_screen` restore the pre-full-screen mode.
        """
        # changeEvent can fire during construction, before the menu bar
        # exists — _setup_window runs ahead of _create_menu_bar.
        if not hasattr(self, "full_screen_action"):
            return

        full_screen = self.isFullScreen()

        self.full_screen_action.blockSignals(True)
        self.full_screen_action.setChecked(full_screen)
        self.full_screen_action.blockSignals(False)

        self.maximized_action.setEnabled(not full_screen)
        if not full_screen:
            self.maximized_action.blockSignals(True)
            self.maximized_action.setChecked(self.isMaximized())
            self.maximized_action.blockSignals(False)

    # ------------------------------------------------------------------
    # View menu — UI scale
    # ------------------------------------------------------------------

    def _step_ui_scale(self, direction: int) -> None:
        """
        Move to the next preset scale above or below the current one.

        Parameters
        ----------
        direction : int
            ``+1`` for the next larger preset, ``-1`` for the next
            smaller.  A no-op at either end of
            :data:`view_settings.UI_SCALE_CHOICES`.
        """
        current = view_settings.load_ui_scale()
        choices = sorted(view_settings.UI_SCALE_CHOICES)
        if direction > 0:
            candidates = [s for s in choices if s > current + 1e-6]
            target = candidates[0] if candidates else None
        else:
            candidates = [s for s in choices if s < current - 1e-6]
            target = candidates[-1] if candidates else None

        if target is None:
            end = "largest" if direction > 0 else "smallest"
            self.status_message.emit(
                f"Interface scale is already at its {end} setting"
            )
            return
        self._set_ui_scale(target)

    def _set_ui_scale(self, scale: float) -> None:
        """
        Persist a new UI scale and offer to restart.

        Parameters
        ----------
        scale : float
            Requested scale factor; clamped by
            :func:`view_settings.save_ui_scale`.
        """
        applied = view_settings.save_ui_scale(scale)
        self._sync_ui_scale_actions(applied)
        self._prompt_scale_restart(applied)

    def _sync_ui_scale_actions(self, scale: float) -> None:
        """Check the preset matching ``scale``, unchecking the others."""
        for value, action in getattr(self, "_ui_scale_actions", {}).items():
            action.blockSignals(True)
            action.setChecked(abs(value - scale) < 1e-6)
            action.blockSignals(False)

    def _prompt_scale_restart(self, scale: float) -> None:
        """
        Tell the user the new scale needs a restart, and offer to do it.

        Qt samples ``QT_SCALE_FACTOR`` once, while ``QApplication`` is
        being constructed, so there is no way to re-scale a live window —
        only a fresh process picks the new value up.  Accepting the
        restart routes through :meth:`close`, so the normal exit path
        (hub push, geometry save) still runs before the re-exec; the
        close is deferred to the next event-loop turn rather than run
        inside this menu action's own slot.
        """
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("Interface Scale Changed")
        box.setText(f"Interface scale set to {scale * 100:g}%.")
        box.setInformativeText(
            "Qt reads the scale factor only at startup, so DynaMat must "
            "restart before the change is visible.\n\n"
            "Restarting closes every open activity — unsaved edits are lost."
        )
        restart_button = box.addButton(
            "Restart Now", QMessageBox.ButtonRole.AcceptRole
        )
        box.addButton("Apply at Next Launch", QMessageBox.ButtonRole.RejectRole)
        box.exec()

        if box.clickedButton() is restart_button:
            logger.info("Restarting to apply UI scale %g", scale)
            self.restart_requested = True
            QTimer.singleShot(0, self.close)

    def _create_activity_bar(self) -> None:
        """
        Build the single top toolbar: user selector + activity buttons.

        The ``dyn:User`` combo lives on the left so its selection — used
        by every save-side widget via :meth:`get_current_user` — is
        always visible.  Activity buttons follow as an exclusive action
        group; the specimen activity is checked by default to match the
        eager-init in :meth:`__init__`.
        """
        self.activity_toolbar = QToolBar("Activities")
        self.activity_toolbar.setMovable(False)
        self.activity_toolbar.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextOnly
        )

        # ----- Hub sync indicator (far left, before the user selector) -----
        # Only when sync is on: every other use of the indicator sits
        # behind a ``sync_manager is None`` guard, and a user with no hub
        # should not be shown a "Hub:" read-out at all.
        self.sync_indicator: SyncStatusIndicator | None = None
        if self.sync_manager is not None:
            self.sync_indicator = SyncStatusIndicator()
            self.activity_toolbar.addWidget(self.sync_indicator)
            self.activity_toolbar.addSeparator()

        # ----- Catalog refresh (between the hub read-out and the user) -----
        # Picks up records saved outside this process (the headless
        # ``dynamat catalog|specimen|shpb|design`` CLIs, an agent), which
        # never reach this window's OntologyManager.
        self.refresh_catalog_action = QAction("Refresh Catalog", self)
        self.refresh_catalog_action.setToolTip(
            "Reload catalog, specimen and test records from disk and "
            "rebuild the open pages"
        )
        self.refresh_catalog_action.triggered.connect(self._refresh_catalog)
        self.activity_toolbar.addAction(self.refresh_catalog_action)
        self.activity_toolbar.addSeparator()

        # ----- User selector (left-aligned) -----
        self.activity_toolbar.addWidget(QLabel("User:"))
        self.user_selector = self._build_user_combo()
        self.activity_toolbar.addWidget(self.user_selector)
        self.activity_toolbar.addSeparator()

        # ----- Activity buttons -----
        # A 3-tuple is a flat activity button; a 4-tuple's last element
        # is a list of (id, name, tooltip) children rendered as a
        # drop-down submenu (File-menu style) — the parent button only
        # opens the menu, the children are the checkable activities.
        # Deliberate precedent: a domain with several tools gets one
        # ribbon entry + a submenu, not a chooser landing page.
        self.activity_group = QActionGroup(self)
        activities = [
            ("individual", "Individual Manager", "Create and manage class individuals (Users, Materials, etc.)"),
            ("specimen", "Specimen", "Manage specimen metadata and properties"),
            ("lattice_designs", "Lattice Designs", "Create and manage LatticeDesign / MonolithicDesign instances"),
            ("model_designer", "Model Designer", "Design manufacturing batches + attach FEA models to specimens"),
            ("mechanical", "Mechanical Test", "Configure and run mechanical tests"),
            ("calibration", "Calibration", "Strength-model calibration activities", [
                ("calibration", "Model Calibration",
                 "Fit a constitutive model (PINN / Simplified Fit) and export parameter cards"),
                ("bounds_derivation", "Material Bounds",
                 "Derive a versioned parameter-bounds card via an unbounded reference fit"),
            ]),
            ("fea_batch_runner", "FEA Batch Runner", "Assemble + solve LS-DYNA SHPB simulations for selected specimens"),
            ("shot_predictor", "Shot Predictor", "Plan SHPB shots: pressure, velocity, stress or strain in, the others out"),
            ("visualize", "Visualize", "View and analyze test data"),
            ("inspect", "Inspect", "Browse saved TTL metadata as a navigable graph"),
        ]

        for entry in activities:
            if len(entry) == 4:
                group_id, name, tooltip, children = entry
                parent_action = QAction(name, self)
                parent_action.setToolTip(tooltip)
                menu = QMenu(name, self)
                for child_id, child_name, child_tooltip in children:
                    child = QAction(child_name, self)
                    child.setCheckable(True)
                    child.setToolTip(child_tooltip)
                    child.setData(child_id)
                    child.triggered.connect(
                        lambda checked, aid=child_id: self._switch_activity(aid)
                    )
                    self.activity_group.addAction(child)
                    menu.addAction(child)
                parent_action.setMenu(menu)
                self.activity_toolbar.addAction(parent_action)
                button = self.activity_toolbar.widgetForAction(parent_action)
                if isinstance(button, QToolButton):
                    # Open the menu on plain click — without this the
                    # menu only opens via the tiny side arrow.
                    button.setPopupMode(
                        QToolButton.ToolButtonPopupMode.InstantPopup
                    )
                continue

            activity_id, name, tooltip = entry
            action = QAction(name, self)
            action.setCheckable(True)
            action.setToolTip(tooltip)
            action.setData(activity_id)
            action.triggered.connect(
                lambda checked, aid=activity_id: self._switch_activity(aid)
            )

            self.activity_group.addAction(action)
            self.activity_toolbar.addAction(action)

            if activity_id == "specimen":
                action.setChecked(True)

        self.addToolBar(self.activity_toolbar)

    def _build_user_combo(self) -> QComboBox:
        """
        Build the ``dyn:User`` combo embedded in the activity toolbar.

        Queries ``dyn:User`` individuals via
        ``domain_queries.get_instances_of_class``; the first entry is
        always a "Select User..." placeholder so :meth:`get_current_user`
        can distinguish "no user picked" from a real selection.
        """
        combo = QComboBox()
        combo.setMinimumWidth(180)
        combo.setToolTip("Select the current user for metadata tracking")
        self._populate_user_combo(combo)
        return combo

    def _populate_user_combo(self, combo: QComboBox) -> None:
        """
        Fill *combo* with the placeholder and every ``dyn:User``; keep the selection.

        Called at construction and again by :meth:`_refresh_catalog`.  A
        selected user that is still in the graph stays selected; one that
        is gone falls back to the placeholder.
        """
        selected = combo.currentData() if combo.currentIndex() > 0 else None
        combo.clear()
        combo.setEnabled(True)
        combo.addItem("Select User...")

        try:
            users = self.ontology_manager.domain_queries.get_instances_of_class(
                _USER_CLASS_URI
            )
            if users:
                for user in users:
                    user_uri = user["uri"]
                    user_label = user.get(
                        "label", NamespaceManager.extract_local_name(user_uri),
                    )
                    combo.addItem(user_label, user_uri)
                logger.info(f"Loaded {len(users)} user(s) into top-bar user selector")
            else:
                logger.warning("No User individuals found in ontology")
                combo.addItem("No users available")
                combo.setEnabled(False)
        except Exception as exc:
            logger.error(f"Failed to load users from ontology: {exc}")
            combo.addItem("Error loading users")
            combo.setEnabled(False)

        if selected is not None:
            index = combo.findData(selected)
            if index > 0:
                combo.setCurrentIndex(index)
    
    def _create_central_widget(self) -> None:
        """
        Build the central widget — a single content frame.

        Replaces the legacy two-pane splitter (left action panel +
        terminal | content frame).  The activity widget fills the entire
        client area; the title label above it identifies the current
        activity.
        """
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)

        self.content_frame = QFrame()
        self.content_frame.setFrameStyle(QFrame.Shape.StyledPanel)
        self.content_layout = QVBoxLayout(self.content_frame)
        self.content_layout.setContentsMargins(10, 10, 10, 10)

        self.content_title = QLabel("Specimen Management")
        title_font = QFont()
        title_font.setPointSize(12)
        title_font.setBold(True)
        self.content_title.setFont(title_font)
        self.content_title.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        self.content_layout.addWidget(self.content_title)

        self.content_widget = QWidget()
        self.content_layout.addWidget(self.content_widget)

        main_layout.addWidget(self.content_frame)
    
    def _create_status_bar(self) -> None:
        """Build the bottom status bar: the activity and the code version."""
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Ready")
        
        # Add permanent widgets
        self.activity_status = QLabel("Activity: Specimen")
        self.status_bar.addPermanentWidget(self.activity_status)

        # The release, and the commit every run computed in this session
        # records (dyn:hasAppCommit)
        code = config.CODE
        text = f"Version {config.VERSION}"
        if code is not None:
            text += f" \u00b7 {code.short}"
            self.version_status_tip = f"Code commit {code.commit}"
            if code.uncommitted:
                text += ": the code has uncommitted edits"
                self.version_status_tip += (
                    ". Runs computed now record that the code had uncommitted "
                    "edits: they are in no commit, so the exact code cannot "
                    "be recovered from a run."
                )
        else:
            self.version_status_tip = (
                "The code commit is not known (not a git checkout), so runs "
                "computed now do not record one."
            )
        self.version_status = QLabel(text)
        self.version_status.setToolTip(self.version_status_tip)
        self.status_bar.addPermanentWidget(self.version_status)

    def show_update_notice(self, notice: Notice) -> None:
        """
        Show what the launch-time code update did, or why it did nothing.

        The summary stays in the status bar for the session.  A notice that
        needs the user to act also opens a message box, which does not block
        the window behind it.

        Parameters
        ----------
        notice : dynamat.updater.Notice
            The launch's notice.
        """
        self.update_status = QLabel(notice.summary)
        self.status_bar.addPermanentWidget(self.update_status)
        if notice.detail:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Information)
            box.setWindowTitle("DynaMat Update")
            box.setText(notice.summary)
            box.setInformativeText(notice.detail)
            box.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.setModal(False)
            box.show()
    
    def _connect_signals(self) -> None:
        """Wire status / activity signals to handlers."""
        self.status_message.connect(self.status_bar.showMessage)
        self.activity_changed.connect(self._update_activity_status)
    
    def _prefetch_specimen_index(self) -> None:
        """
        Kick off the background specimen-index scan.

        Best-effort: a failure here costs nothing but the head start,
        because the first :meth:`OntologyManager.get_instance_index`
        caller rebuilds synchronously — exactly the pre-prefetch
        behaviour.
        """
        try:
            ns = NamespaceManager()
            self.ontology_manager.prefetch_instance_index(
                config.specimen_roots(),
                f"{ns.DYN}Specimen",
                "*_specimen.ttl",
            )
        except Exception as e:
            logger.warning(f"Could not start specimen index prefetch: {e}")

    def _initialize_specimen_activity(self) -> None:
        """
        Construct the specimen activity widget and cache it.

        Fallback path used by :meth:`_show_specimen_activity` when the
        specimen widget has not yet been cached. The eager-init path
        runs from :meth:`__init__` via the initial
        ``_switch_activity("specimen")`` call.
        """
        try:
            logger.info("Initializing specimen activity widget")
            self.activity_widgets["specimen"] = SpecimenFormWidget(self.ontology_manager, main_window=self)
            self.log_message("Specimen form widget created and cached")
        except Exception as e:
            logger.error(f"Failed to initialize specimen form: {e}", exc_info=True)
            self.log_message(f"Failed to create specimen form: {e}", "error")
            # Create error widget as fallback
            error_widget = QLabel(f"Failed to create specimen form:\n{str(e)}")
            error_widget.setStyleSheet("color: red; padding: 20px;")
            error_widget.setWordWrap(True)
            self.activity_widgets["specimen"] = error_widget
    
    def _switch_activity(self, activity_id: str):
        """Switch to a different activity with proper widget management"""
        if activity_id == self.current_activity:
            return
        
        try:
            logger.info(f"Switching from {self.current_activity} to {activity_id}")
            
            # Remove current content widget safely
            if self.content_widget:
                self.content_layout.removeWidget(self.content_widget)
                # Don't delete cached widgets, just hide them
                if not self._is_cached_widget(self.content_widget):
                    self.content_widget.deleteLater()
                else:
                    self.content_widget.hide()
                self.content_widget = None
            
            self.current_activity = activity_id
            
            # Update content based on activity
            if activity_id == "specimen":
                self._show_specimen_activity()
            elif activity_id == "individual":
                self._show_individual_activity()
            elif activity_id == "lattice_designs":
                self._show_lattice_designs_activity()
            elif activity_id == "model_designer":
                self._show_model_designer_activity()
            elif activity_id == "mechanical":
                self._show_mechanical_activity()
            elif activity_id == "calibration":
                self._show_calibration_activity()
            elif activity_id == "bounds_derivation":
                self._show_bounds_derivation_activity()
            elif activity_id == "fea_batch_runner":
                self._show_fea_batch_runner_activity()
            elif activity_id == "shot_predictor":
                self._show_shot_predictor_activity()
            elif activity_id == "visualize":
                self._show_visualize_activity()
            elif activity_id == "inspect":
                self._show_inspect_activity()
            
            # Emit signals
            self.activity_changed.emit(activity_id)
            self.log_message(f"Switched to {activity_id} activity")
            
        except Exception as e:
            logger.error(f"Failed to switch to {activity_id}: {e}", exc_info=True)
            self.log_message(f"Error switching to {activity_id}: {e}", "error")
    
    def _is_cached_widget(self, widget: QWidget) -> bool:
        """Check if widget is cached in activity_widgets"""
        return widget in self.activity_widgets.values()
    
    def _show_specimen_activity(self):
        """Show specimen management interface"""
        self.content_title.setText("Specimen Management")
        
        # Use cached specimen widget
        if "specimen" in self.activity_widgets:
            self.content_widget = self.activity_widgets["specimen"]
            self.content_widget.show()  # Make sure it's visible
            self.content_layout.addWidget(self.content_widget)
            logger.info("Specimen form widget restored from cache")
        else:
            # First display at launch, and again after _refresh_catalog
            # discarded the cached page.
            logger.info("Specimen widget not cached, creating new one")
            self._initialize_specimen_activity()
            if "specimen" in self.activity_widgets:
                self.content_widget = self.activity_widgets["specimen"]
                self.content_layout.addWidget(self.content_widget)

    def _show_individual_activity(self):
        """Show individual manager interface"""
        self.content_title.setText("Individual Manager")

        # Create or reuse individual manager widget
        if "individual" not in self.activity_widgets:
            try:
                logger.info("Creating Individual Manager widget")
                individual_manager = IndividualManagerWidget(
                    self.ontology_manager,
                    main_window=self,
                    parent=None
                )

                # Connect signals
                individual_manager.ontology_reloaded.connect(self._on_ontology_reloaded)

                self.activity_widgets["individual"] = individual_manager
                logger.info("Individual Manager widget created successfully")

            except Exception as e:
                logger.error(f"Failed to create Individual Manager widget: {e}", exc_info=True)
                error_label = QLabel(f"Error loading Individual Manager:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["individual"] = error_label

        self.content_widget = self.activity_widgets["individual"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _show_fea_batch_runner_activity(self):
        """Show the FEA Batch Runner (SHPB LS-DYNA simulation) widget."""
        self.content_title.setText("FEA Batch Runner")

        if "fea_batch_runner" not in self.activity_widgets:
            try:
                logger.info("Creating FEA Batch Runner widget")
                from .widgets.analysis.shpb_sim import FEABatchRunnerWidget
                widget = FEABatchRunnerWidget(
                    self.ontology_manager, main_window=self, parent=None,
                )
                self.activity_widgets["fea_batch_runner"] = widget
            except Exception as e:
                logger.error(
                    "Failed to create FEA Batch Runner widget: %s", e, exc_info=True
                )
                error_label = QLabel(f"Error loading FEA Batch Runner:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["fea_batch_runner"] = error_label

        self.content_widget = self.activity_widgets["fea_batch_runner"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _show_shot_predictor_activity(self):
        """Show the SHPB Shot Predictor widget."""
        self.content_title.setText("SHPB Shot Predictor")

        if "shot_predictor" not in self.activity_widgets:
            try:
                logger.info("Creating SHPB Shot Predictor widget")
                from .widgets.analysis.shot_predictor import ShotPredictorWidget
                self.activity_widgets["shot_predictor"] = ShotPredictorWidget(
                    self.ontology_manager)
            except Exception as e:
                logger.error(
                    "Failed to create SHPB Shot Predictor widget: %s", e,
                    exc_info=True,
                )
                error_label = QLabel(f"Error loading SHPB Shot Predictor:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["shot_predictor"] = error_label

        self.content_widget = self.activity_widgets["shot_predictor"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _show_lattice_designs_activity(self):
        """Show the LatticeDesign / MonolithicDesign management widget."""
        self.content_title.setText("Lattice Designs")

        if "lattice_designs" not in self.activity_widgets:
            try:
                logger.info("Creating LatticeDesignFormWidget")
                widget = LatticeDesignFormWidget(
                    self.ontology_manager, main_window=self, parent=None,
                )
                # When a new design is saved, refresh the manufacturing
                # widget's design combo (if it exists) so the user does
                # not need to F5 it manually.
                widget.design_saved.connect(self._on_design_saved)
                self.activity_widgets["lattice_designs"] = widget
                logger.info("LatticeDesignFormWidget created successfully")
            except Exception as e:
                logger.error(
                    f"Failed to create LatticeDesignFormWidget: {e}", exc_info=True,
                )
                error_label = QLabel(f"Error loading Lattice Designs:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["lattice_designs"] = error_label

        self.content_widget = self.activity_widgets["lattice_designs"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _show_model_designer_activity(self):
        """Show the Model Designer widget (Batch Manufacturing + Specimen FEA tabs)."""
        self.content_title.setText("Model Designer")

        if "model_designer" not in self.activity_widgets:
            try:
                logger.info("Creating ModelDesignerWidget")
                widget = ModelDesignerWidget(
                    self.ontology_manager, main_window=self, parent=None,
                )
                self.activity_widgets["model_designer"] = widget
                logger.info("ModelDesignerWidget created successfully")
            except Exception as e:
                logger.error(
                    f"Failed to create ModelDesignerWidget: {e}", exc_info=True,
                )
                error_label = QLabel(f"Error loading Model Designer:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["model_designer"] = error_label
        else:
            # Refresh the active sub-tab on re-entry so newly-created
            # designs / batches / specimens show up without restarting.
            widget = self.activity_widgets["model_designer"]
            if hasattr(widget, "refresh"):
                try:
                    widget.refresh()
                except Exception as e:
                    logger.warning(f"Failed to refresh Model Designer: {e}")

        self.content_widget = self.activity_widgets["model_designer"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _on_design_saved(self, name: str) -> None:
        """Refresh the Model Designer's batch combos after a new design save."""
        widget = self.activity_widgets.get("model_designer")
        if widget is None or not hasattr(widget, "refresh"):
            return
        try:
            widget.refresh()
            logger.debug("Refreshed Model Designer after design save: %s", name)
        except Exception as exc:
            logger.warning("Failed to refresh Model Designer: %s", exc)

    def _show_mechanical_activity(self):
        """Show mechanical test interface - SHPB Analysis Wizard"""
        self.content_title.setText("Mechanical Testing - SHPB Analysis")

        # Create or reuse SHPB wizard
        if "mechanical" not in self.activity_widgets:
            try:
                logger.info("Creating SHPB Analysis Wizard")
                wizard = SHPBAnalysisWizard(
                    self.ontology_manager,
                    main_window=self,
                    parent=None
                )

                # Connect signals
                wizard.analysis_completed.connect(self._on_analysis_completed)
                wizard.analysis_cancelled.connect(self._on_analysis_cancelled)

                self.activity_widgets["mechanical"] = wizard
                logger.info("SHPB Analysis Wizard created successfully")

            except Exception as e:
                logger.error(f"Failed to create SHPB Analysis Wizard: {e}", exc_info=True)
                error_label = QLabel(f"Error loading SHPB Analysis:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["mechanical"] = error_label

        self.content_widget = self.activity_widgets["mechanical"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _on_analysis_completed(self, file_path):
        """Handle SHPB analysis completion"""
        self.log_message(f"SHPB analysis saved: {file_path}")
        self.status_bar.showMessage(f"Analysis completed: {file_path}")

    def _on_analysis_cancelled(self):
        """Handle SHPB analysis cancellation"""
        self.log_message("SHPB analysis cancelled by user")
        self.status_bar.showMessage("Analysis cancelled")

    def _show_calibration_activity(self):
        """Show strength-model calibration wizard"""
        self.content_title.setText("Calibration - Strength Model")

        if "calibration" not in self.activity_widgets:
            try:
                # Reached via the ribbon's Calibration submenu (Model
                # Calibration entry); its sibling, the bounds-derivation
                # tool, is a separate activity — see
                # ``_show_bounds_derivation_activity``.
                logger.info("Creating Calibration Wizard")
                from .widgets.analysis.strength_model_calibration import (
                    CalibrationWizard,
                )
                from ..ontology.query import CalibrationBrowseQueries

                browse_queries = CalibrationBrowseQueries(self.ontology_manager)
                wizard = CalibrationWizard(
                    self.ontology_manager,
                    main_window=self,
                    parent=None,
                    query_fn=browse_queries.list_runs_for_material,
                )
                wizard.calibration_completed.connect(self._on_calibration_completed)
                wizard.calibration_cancelled.connect(self._on_calibration_cancelled)
                self.activity_widgets["calibration"] = wizard
                logger.info("Calibration Wizard created successfully")

            except Exception as e:
                logger.error(f"Failed to create Calibration Wizard: {e}", exc_info=True)
                error_label = QLabel(f"Error loading Calibration:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["calibration"] = error_label

        self.content_widget = self.activity_widgets["calibration"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _show_bounds_derivation_activity(self):
        """Show the bounds-derivation tool (Calibration submenu sibling)."""
        self.content_title.setText("Calibration - Material Bounds")

        if "bounds_derivation" not in self.activity_widgets:
            try:
                logger.info("Creating Bounds Derivation widget")
                from .widgets.analysis.bounds_derivation import (
                    BoundsDerivationWidget,
                )

                widget = BoundsDerivationWidget(
                    self.ontology_manager, main_window=self,
                )
                self.activity_widgets["bounds_derivation"] = widget
                logger.info("Bounds Derivation widget created successfully")

            except Exception as e:
                logger.error(
                    f"Failed to create Bounds Derivation widget: {e}",
                    exc_info=True,
                )
                error_label = QLabel(f"Error loading Material Bounds:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["bounds_derivation"] = error_label

        self.content_widget = self.activity_widgets["bounds_derivation"]
        # Re-scan the card folders on every visit — a derivation or a
        # data-repo pull may have added cards since the last one.
        if hasattr(self.content_widget, "refresh"):
            self.content_widget.refresh()
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def open_bounds_derivation(self, selection, card=None) -> None:
        """Open the Bounds Derivation Tool on a calibration wizard's tests.

        The calibration wizard's prompt before training (its bounds card
        was derived on other tests) calls this; the calibration activity
        is cached, so its session is there to come back to.

        Parameters
        ----------
        selection : TestSelection
            The tests to derive over
            (:class:`~.widgets.analysis.strength_model_calibration.state.bounds_span.TestSelection`).
        card : BoundsCardSummary, optional
            The card the derivation revises (it becomes the predecessor).
        """
        self._switch_activity("bounds_derivation")
        widget = self.activity_widgets.get("bounds_derivation")
        if hasattr(widget, "derive_on"):
            widget.derive_on(selection, card)

    def _on_calibration_completed(self, file_path):
        """Handle calibration completion"""
        self.log_message(f"Calibration saved: {file_path}")
        self.status_bar.showMessage(f"Calibration completed: {file_path}")

    def _on_calibration_cancelled(self):
        """Handle calibration cancellation"""
        self.log_message("Calibration cancelled by user")
        self.status_bar.showMessage("Calibration cancelled")

    def _show_visualize_activity(self):
        """Show visualization interface"""
        self.content_title.setText("Data Visualization")

        # Create or reuse visualization widget (cached like other activities)
        if "visualize" not in self.activity_widgets:
            try:
                self.activity_widgets["visualize"] = VisualizationWidget(
                    self.ontology_manager,
                    main_window=self,
                    parent=None,
                )
            except Exception as e:
                logger.error(f"Failed to create Visualization widget: {e}", exc_info=True)
                error_label = QLabel(f"Error loading Visualization:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["visualize"] = error_label
        elif isinstance(self.activity_widgets["visualize"], VisualizationWidget):
            # Tests saved or analysed since the last visit.
            self.activity_widgets["visualize"].refresh()

        self.content_widget = self.activity_widgets["visualize"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _show_inspect_activity(self):
        """Show the TTL metadata inspector."""
        self.content_title.setText("TTL Inspector")

        # Create or reuse the inspector widget (cached like other activities).
        if "inspect" not in self.activity_widgets:
            try:
                self.activity_widgets["inspect"] = TtlInspectorWidget(
                    self.ontology_manager,
                    main_window=self,
                    parent=None,
                )
            except Exception as e:
                logger.error(f"Failed to create TTL Inspector widget: {e}", exc_info=True)
                error_label = QLabel(f"Error loading TTL Inspector:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["inspect"] = error_label

        self.content_widget = self.activity_widgets["inspect"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    @staticmethod
    def _activity_name(activity_id: str) -> str:
        """Return the human-readable name of *activity_id* (title case if unlisted)."""
        activity_names = {
            "specimen": "Specimen",
            "individual": "Individual Manager",
            "mechanical": "Mechanical Test",
            "calibration": "Calibration",
            "fea_batch_runner": "FEA Batch Runner",
            "shot_predictor": "Shot Predictor",
            "visualize": "Visualize",
            "inspect": "Inspect",
        }
        return activity_names.get(activity_id, activity_id.title())

    def _update_activity_status(self, activity_id: str) -> None:
        """Update the activity indicator in the status bar."""
        self.activity_status.setText(f"Activity: {self._activity_name(activity_id)}")

    def get_current_user(self) -> Optional[str]:
        """
        Return the currently selected ``dyn:User`` URI.

        Used by activity widgets that stamp ``dyn:hasCreatedBy`` /
        ``dyn:hasModifiedBy`` provenance on save.  The combo's first
        entry is a placeholder, so index ``0`` maps to ``None``.

        Returns
        -------
        str or None
            User URI string, or ``None`` if the placeholder is active
            or the selector failed to populate.
        """
        combo = getattr(self, "user_selector", None)
        if combo is None or combo.currentIndex() <= 0:
            return None
        return combo.currentData()

    def _on_ontology_reloaded(self) -> None:
        """
        Offer a Catalog Editor save or delete on every open form, keeping what is typed.

        Connected to :attr:`IndividualManagerWidget.ontology_reloaded`,
        emitted after the editor reloaded the graph.  The forms fill their
        catalog dropdowns once, at construction, so each open page's are
        refilled in place (:func:`refresh_catalog_fields`, selections
        kept) and the dropdown filter rules re-applied
        (:func:`reapply_filters_on_open_forms`); the user selector is
        refilled too.  Unlike :meth:`_refresh_catalog` no page is
        rebuilt, so nothing typed is lost; dropdowns a page builds in its
        own code (outside the ontology forms) still need Refresh Catalog.
        A page whose refill raises is logged and skipped: an exception
        escaping a Qt slot aborts the process.
        """
        refilled = 0
        for activity_id, widget in self.activity_widgets.items():
            try:
                refilled += refresh_catalog_fields(widget, self.ontology_manager)
            except Exception as e:
                logger.error("Could not refill the catalog fields of %s: %s",
                             activity_id, e, exc_info=True)
        try:
            reapply_filters_on_open_forms()
        except Exception as e:
            logger.error("Could not re-apply the dropdown filters: %s", e, exc_info=True)
        self._populate_user_combo(self.user_selector)
        logger.info("Catalog change offered on open forms (%d dropdowns refilled)", refilled)

    def _refresh_catalog(self) -> None:
        """
        Reload catalog, specimen and test records from disk; rebuild the pages.

        For records saved outside this process while the app is open (the
        headless ``dynamat catalog|specimen|shpb|design`` CLIs, an agent),
        which never reach this window's :class:`OntologyManager`.  After a
        confirm, re-reads every ontology and catalog TTL
        (:meth:`OntologyManager.reload_ontology`, which also drops the
        specimen / test indices so they rescan), refills the user
        selector keeping its selection, and rebuilds the activity pages
        (:meth:`_rebuild_activity_pages`): the pages fill their dropdowns
        once, at construction, so a reloaded graph alone would not show.

        A reload that raises (most often a TTL file that does not parse,
        e.g. one an agent wrote by hand) is reported with the loader's
        message, which names the file; the app keeps serving the graph it
        had (see :meth:`OntologyLoader.reload_ontology`) and the pages are
        left untouched.  The error is caught here because an exception
        escaping a Qt slot aborts the process.
        """
        reply = QMessageBox.question(
            self,
            "Refresh Catalog",
            "Reload catalog, specimen and test records from disk and "
            "rebuild the open pages?\n\n"
            "Unsaved entries on those pages will be lost.  Pages with a "
            "job still running are kept as they are.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.ontology_manager.reload_ontology()
            self._prefetch_specimen_index()
            self._populate_user_combo(self.user_selector)
            kept = self._rebuild_activity_pages()
        except Exception as e:
            QApplication.restoreOverrideCursor()
            logger.error("Catalog refresh failed: %s", e, exc_info=True)
            QMessageBox.warning(
                self, "Refresh Failed",
                f"The catalog could not be reloaded:\n\n{e}\n\n"
                "The app keeps the records it had.  Fix the file named "
                "above, then refresh again.",
            )
            return
        QApplication.restoreOverrideCursor()

        message = "Catalog refreshed"
        if kept:
            names = ", ".join(self._activity_name(a) for a in kept)
            message += f"; kept with a job running: {names}"
        self.status_message.emit(message)
        logger.info(message)

    def _rebuild_activity_pages(self) -> list[str]:
        """
        Discard every cached activity page with no running worker; re-show the current one.

        Each discarded page is rebuilt from scratch on its next visit, the
        current one at once.  A page with a running worker thread is kept:
        destroying it would abort the process, and its run with it.

        Returns
        -------
        list of str
            Ids of the pages kept because a worker thread is running.
        """
        current = self.current_activity
        kept: list[str] = []
        for activity_id, widget in list(self.activity_widgets.items()):
            if _has_running_thread(widget):
                kept.append(activity_id)
                continue
            if widget is self.content_widget:
                self.content_layout.removeWidget(widget)
                self.content_widget = None
            del self.activity_widgets[activity_id]
            widget.hide()
            widget.deleteLater()
        if self.content_widget is None and current is not None:
            self.current_activity = None  # let _switch_activity re-enter it
            self._switch_activity(current)
        return kept

    def log_message(self, message: str, level: str = "info") -> None:
        """
        Log a message via the Python logger at the requested level.

        Was a dual-write to the in-window terminal widget; the terminal
        was removed when the left panel went away, so this is now a thin
        wrapper over the module logger (which the root handler routes to
        ``~/.dynamat/gui.log`` and, when available, stderr).
        """
        if level == "error":
            logger.error(message)
        elif level == "warning":
            logger.warning(message)
        else:
            logger.info(message)
    
    def _start_launch_sync(self) -> None:
        """
        Pull from the hub on startup, off the UI thread.

        Skips silently (rendering a neutral indicator state) when the data
        folder is not a synced clone — the app is fully usable offline /
        unlinked.  On a real sync, the indicator updates and any newly
        arrived specimens are announced once in the status bar.

        Also skips once the window is closing.  This runs from a
        ``singleShot(0)`` queued in ``__init__``, so a close that lands
        before the event loop's first spin — closing immediately after
        launch, or a test driving ``closeEvent`` directly — would
        otherwise start a pull worker that ``closeEvent`` has already
        finished waiting for.  That thread then outlives the window and
        is destroyed while still running, which aborts the process.
        """
        if self._closing:
            logger.debug("Window is closing; skipping the queued launch pull.")
            return
        if self.sync_manager is None:
            return
        status = self.sync_manager.status()
        if not status.ready:
            self.sync_indicator.set_disabled(status)
            return
        # Make git status fast (fsmonitor + untracked cache) so the
        # ignored multi-GB processed/ tree is not re-scanned on every
        # dirty check, each only where the drive supports it.  Idempotent;
        # cheap when already configured.
        self.sync_manager.configure_fast_status()
        # Calibration artefacts are many small LFS blobs, so pushes are
        # bound by per-object round trips; raise transfer concurrency.
        # Idempotent; cheap when already configured.
        self.sync_manager.configure_lfs_transfers()
        # Warm the daemon off-thread now (see _warm_fast_status) so the
        # first cold `git status` is paid here, in the background, and
        # never on the synchronous exit path.
        start_background_sync(self, self._warm_fast_status, self._on_warm_done)
        self.sync_indicator.set_checking()
        start_background_sync(self, self.sync_manager.pull, self._on_launch_synced)

    def _warm_fast_status(self) -> SyncReport:
        """
        Touch ``git status`` once, off the UI thread, to warm git's
        fsmonitor daemon + untracked cache for the syncable tree.

        The first status after the daemon is cold enumerates the ignored
        multi-GB ``processed/`` tree and takes ~11 s (warm: ~70 ms).  An
        online launch pull warms it as a side effect, but an offline/slow
        pull fails before its merge phase runs, leaving the cache cold —
        so the cost would otherwise land on the *synchronous*
        :meth:`_sync_on_exit` (via :meth:`SyncManager.is_dirty`) when the
        user closes right after a calibration run.  Paying it here keeps
        the close fast.  The returned report is a throwaway; only the side
        effect on the daemon matters.
        """
        from ..sync import SyncReport

        dirty = bool(self.sync_manager and self.sync_manager.is_dirty())
        return SyncReport(
            action="warm", ok=True, message=("dirty" if dirty else "clean")
        )

    def _on_warm_done(self, report) -> None:
        """No-op sink for the launch fsmonitor warm; never touches the UI."""

    def _on_launch_synced(self, report) -> None:
        """
        Render the launch-pull result; announce new specimens; retry any
        stranded local commits.

        After a successful pull, if the local branch still has commits the
        hub lacks (``ahead > 0``) — the signature of an earlier save/exit
        push that failed soft against an unreachable hub — push them now
        so they do not sit unsynced until the next clean exit.  This is the
        catch-all that prevents stalled pushes regardless of how the commit
        was made (in-app save, exit sync, or a manual ``git commit``).

        Skipped on a diverged pull (``conflict``) or an offline pull, where
        a push would also fail: those retry on the next launch, and
        divergence is the reconciliation path (handled elsewhere).
        """
        self.sync_indicator.set_report(report)
        if report.ok and report.new_specimen_count:
            self.status_message.emit(report.message)
        if self.sync_manager is None:
            return
        if report.ok:
            status = self.sync_manager.status()
            if status.ready and status.ahead > 0:
                logger.info("Launch: %d local commit(s) ahead; pushing.", status.ahead)
                self.sync_indicator.set_syncing()
                start_background_sync(
                    self, self.sync_manager.push, self._on_launch_push_retry
                )
        elif report.conflict:
            # Diverged from the hub (both sides committed).  Auto-reconcile
            # by rebasing local commits onto the hub: integrates the
            # incoming work AND republishes ours, so a fork does not stall
            # everyone's pushes.  A genuine overlapping-edit conflict
            # aborts cleanly and comes back as conflict=True (the red
            # "reconcile needed" indicator) for the human-judged path.
            logger.info("Launch: diverged from hub; reconciling via rebase.")
            self.sync_indicator.set_syncing()
            start_background_sync(
                self, self.sync_manager.reconcile, self._on_reconciled
            )

    def _on_launch_push_retry(self, report) -> None:
        """Render the result of the stranded-commit push retried at launch."""
        self.sync_indicator.set_report(report)
        if not report.ok:
            logger.warning("Launch push of stranded commits did not complete: %s",
                           report.message)

    def _on_reconciled(self, report) -> None:
        """Render the result of an auto-reconcile (rebase) run at launch."""
        self.sync_indicator.set_report(report)
        if report.new_specimen_count:
            self.status_message.emit(report.message)
        if not report.ok:
            level = logger.warning if report.conflict else logger.info
            level("Launch reconcile did not fully complete: %s", report.message)

    def push_data_change(
        self, message: str, paths: list[Path | str] | None = None
    ) -> None:
        """
        Commit and push touched data files to the hub, in the background.

        The save-time counterpart to the exit push: any form that writes
        to the syncable data tree calls this immediately after a
        successful save/delete, so the change reaches the hub without
        waiting for app exit — an exit that may be a force-kill or hit an
        unreachable hub, leaving the commit stranded.  Together with the
        launch push-if-ahead retry, this is how the platform avoids
        stalled pushes.

        Fail-soft and non-blocking: an offline hub leaves the change
        committed locally for the next launch/exit retry and never blocks
        the UI.  No-op when hub sync is disabled.

        Parameters
        ----------
        message : str
            Commit message for the change.
        paths : list[Path | str] | None, optional
            Specific paths to stage; ``None`` stages the whole tree.
            Paths outside the syncable repository (e.g. an
            export-controlled file in the restricted tree) are dropped —
            if that leaves nothing to stage, the push is skipped, since
            the restricted tree is never synced.
        """
        if self.sync_manager is None:
            return
        if paths is not None:
            repo = Path(self.sync_manager.repo_dir).resolve()
            in_repo: list[Path | str] = []
            for p in paths:
                try:
                    if Path(p).resolve().is_relative_to(repo):
                        in_repo.append(p)
                except (OSError, ValueError):
                    continue
            if not in_repo:
                return  # change was outside the synced tree (restricted)
            paths = in_repo
        self.sync_indicator.set_syncing()
        start_background_sync(
            self,
            lambda: self.sync_manager.sync_out(message, paths=paths),
            self._on_data_change_pushed,
        )

    def _on_data_change_pushed(self, report) -> None:
        """Render the result of a save-time data-change push."""
        self.sync_indicator.set_report(report)
        if not report.ok:
            logger.warning("Save-time push did not complete: %s", report.message)

    def closeEvent(self, event) -> None:
        """
        Save geometry, push to the hub (blocking), hide widgets, close.

        The exit push runs synchronously on the UI thread (per the chosen
        "wait for the push before closing" UX): brief by design — a small
        incremental push is seconds, and the network timeout bounds the
        worst case.  A synchronous call avoids both a nested modal event
        loop and a deferred async close, either of which races badly with
        Qt teardown.  Any still-running launch-pull thread is joined first
        so no worker outlives the window.

        The geometry write happens first and in its own try block: it is
        cheap and local, and a failing hub push must not cost the user
        their window layout.
        """
        # Latch before joining: a launch pull still sitting in the event
        # queue must not start a worker after the join has already run.
        self._closing = True

        try:
            view_settings.save_geometry(self.saveGeometry())
        except Exception as e:  # never block a close on a settings write
            logger.warning("Could not save window geometry: %s", e)

        try:
            self._join_background_syncs()
            self._sync_on_exit()

            # Clean up cached widgets properly
            for activity_id, widget in self.activity_widgets.items():
                if widget and not widget.isHidden():
                    widget.hide()

            # Accept the close event
            event.accept()
            logger.info("Main window closed")

        except Exception as e:
            logger.error(f"Error during window close: {e}")
            event.accept()  # Close anyway

    def _join_background_syncs(self) -> None:
        """
        Wait briefly for any in-flight sync worker (launch pull, launch
        push retry, save-time push) to finish.

        A worker that already finished has had its ``QThread`` torn down
        via ``deleteLater``; touching it raises ``RuntimeError`` ("wrapped
        C/C++ object ... has been deleted").  Such a thread needs no join,
        so swallow that case per-thread rather than aborting the close.
        """
        for thread, _task in list(getattr(self, "_sync_threads", [])):
            try:
                if thread.isRunning():
                    thread.quit()
                    thread.wait(2000)
            except RuntimeError:
                continue  # already finished and deleted — nothing to join
        self._sync_threads = []

    def _sync_on_exit(self) -> None:
        """
        Commit touched bundles before closing; publish at next launch.

        Deliberately local-only.  ``closeEvent`` runs on the UI thread, so
        anything here is a freeze the user feels — and a push is the one
        step whose duration nobody can bound: it scales with whatever LFS
        the session produced.  A campaign leaves hundreds of megabytes of
        checkpoints, which no close-time ceiling can publish, so the old
        exit push could only ever time out; worse, each timed-out attempt
        left git-lfs uploaders running (see
        :func:`~dynamat.sync.manager._terminate_group`) to contend with
        the next one, so the backlog drained slower the harder it tried.

        The commit is local, completes in milliseconds, and is the part
        that actually protects the work.  Publishing is left to the two
        paths that can afford to wait: each calibration export pushes
        itself as it lands, and the next launch's ahead-check (see
        :meth:`_on_launch_synced`) republishes whatever is still local,
        on a background thread.

        Skips entirely when the folder is not a synced clone or when there
        is nothing to save (clean tree, nothing ahead).  Fail-soft: a
        failed commit still lets the window close.
        """
        if self._exit_synced or self.sync_manager is None:
            return
        status = self.sync_manager.status()
        if not status.ready:
            return
        if not (self.sync_manager.is_dirty() or status.ahead > 0):
            return

        self._exit_synced = True
        self.sync_indicator.set_syncing()
        self.sync_indicator.repaint()  # synchronous paint; no event re-entrancy
        report = self.sync_manager.commit("Save data changes")
        self.sync_indicator.set_report(report)
        if not report.ok:
            logger.warning("Exit commit did not complete: %s", report.message)
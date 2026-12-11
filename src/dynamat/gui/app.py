"""
QApplication subclass and entry point for the DynaMat desktop UI.

Role
----
Owns the singleton :class:`OntologyManager`, applies the platform's
Fusion + dark-palette styling, and lazily constructs the
:class:`MainWindow` on :meth:`DynaMatApp.run`. Plain-text logging is
configured by the module-level :func:`main` so import-time consumers
don't double-configure handlers.

Related Modules
---------------
- :mod:`dynamat.gui.main_window` — top-level window the app displays
- :mod:`dynamat.gui.view_settings` — supplies the saved UI scale, which
  :func:`main` must export before ``QApplication`` is constructed
- :mod:`dynamat.ontology.manager` — supplies the ontology singleton
- :mod:`dynamat.config` — global configuration (paths, plot backend)
- :mod:`dynamat.updater` — its ``launch_notice`` is shown on the main window
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication, QStyleFactory

from .. import updater
from ..config import Config
from ..ontology import OntologyManager
from . import view_settings
from .main_window import MainWindow

logger = logging.getLogger(__name__)


def _relaunch() -> None:
    """Replace this process with a fresh DynaMat, applying the new scale.

    ``QT_SCALE_FACTOR`` is read once, when ``QApplication`` is built, so
    a scale change from the View menu can only take effect in a new
    process.  The child is started as ``python -m dynamat`` rather than
    through ``sys.argv[0]``: the console-script entry point is not
    portably re-executable (a ``.exe`` shim on Windows), while the module
    form reaches the same :func:`dynamat.__main__.main`.  Original flags
    are carried over; the environment is filtered so the child does not
    inherit — and therefore honour as an override — the scale factor this
    process exported.

    Failure is logged, not raised: by this point the event loop has
    exited and the worst case is that the user starts DynaMat again
    themselves.
    """
    argv = [sys.executable, "-m", "dynamat", *sys.argv[1:]]
    logger.info("Relaunching to apply the new UI scale: %s", " ".join(argv))
    try:
        os.execve(sys.executable, argv, view_settings.child_environment())
    except OSError as exc:
        logger.error(
            "Automatic relaunch failed (%s); start DynaMat again to apply "
            "the new interface scale.", exc,
        )


def _disable_power_throttling() -> None:
    """Opt out of Windows EcoQoS / process power throttling.

    By default since Windows 10 1709, processes whose foreground
    window isn't active are aggressively throttled — CPU clock is
    dropped and execution is migrated to efficiency cores.  For a
    calibration wizard that runs multi-minute training in a
    background ``QThread``, that throttling reads as "training
    stalls whenever I alt-tab" — the thread is alive but barely
    advancing.

    The opt-out is a single ``SetProcessInformation`` call with
    ``ProcessPowerThrottling.StateMask = 0`` (disable) under the
    ``ProcessPowerThrottlingExecutionSpeed`` control mask.  Skipped
    on non-Windows platforms (no equivalent throttling) and when
    :attr:`Config.DISABLE_POWER_THROTTLING` is False (user override).
    Failures are logged at WARNING but never raise — startup must
    survive an old Windows build or an unexpected ABI mismatch.

    See: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation
    """
    if sys.platform != "win32":
        return
    if not Config.DISABLE_POWER_THROTTLING:
        logger.info(
            "Power throttling opt-out disabled by Config; "
            "Windows default background throttling applies.",
        )
        return

    import ctypes
    from ctypes import wintypes

    class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    # Constants from <processthreadsapi.h>.
    _PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
    _PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x00000001
    _ProcessPowerThrottling = 4  # PROCESS_INFORMATION_CLASS enum

    state = _PROCESS_POWER_THROTTLING_STATE(
        Version=_PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask=_PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask=0,  # 0 under the execution-speed mask = opt OUT.
    )

    try:
        # ``use_last_error`` so ``get_last_error()`` actually reports
        # the SetProcessInformation failure code rather than always
        # returning 0 (default ``ctypes.windll`` doesn't capture it).
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,        # PROCESS_INFORMATION_CLASS (enum)
            ctypes.c_void_p,     # LPVOID payload
            wintypes.DWORD,      # payload size
        ]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        ok = kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            _ProcessPowerThrottling,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
        if ok:
            logger.info(
                "Disabled Windows process power throttling — "
                "background training will not be throttled on focus loss.",
            )
        else:
            err = ctypes.get_last_error()
            logger.warning(
                "SetProcessInformation returned 0 (Win32 error %d); "
                "power throttling opt-out failed.  Training may slow "
                "when the window loses focus.", err,
            )
    except (OSError, AttributeError) as exc:
        logger.warning(
            "Could not opt out of Windows power throttling: %s.  "
            "Training may slow when the window loses focus.", exc,
        )


class DynaMatApp(QApplication):
    """
    DynaMat platform Qt application.

    Configures application metadata (name / version / organisation),
    applies the Fusion style with a dark palette and the optional
    ``resources/styles.qss`` stylesheet, instantiates the singleton
    :class:`OntologyManager`, and exposes :meth:`run` to create and
    show the main window before entering the Qt event loop.

    Parameters
    ----------
    argv : list[str]
        Process command-line arguments forwarded to ``QApplication``.

    Attributes
    ----------
    ontology_manager : OntologyManager or None
        The shared ontology singleton; ``None`` if the load failed at
        construction time (the error is logged but does not raise).
    main_window : MainWindow or None
        The lazily constructed main window; ``None`` until
        :meth:`create_main_window` runs.
    """

    def __init__(self, argv: list[str]) -> None:
        super().__init__(argv)

        # Names shared with view_settings so the QSettings store this app
        # object implies and the one view_settings opens are the same file.
        self.setApplicationName(view_settings.APPLICATION_NAME)
        self.setApplicationVersion("1.0.0")
        self.setOrganizationName(view_settings.ORGANIZATION_NAME)
        self.setOrganizationDomain(view_settings.ORGANIZATION_DOMAIN)

        # Opt out of Windows EcoQoS / process power throttling so
        # calibration training keeps full clock when the window
        # loses focus.  Gated by ``Config.DISABLE_POWER_THROTTLING``;
        # no-op on non-Windows platforms.  See ``_disable_power_throttling``.
        _disable_power_throttling()

        self.ontology_manager: Optional[OntologyManager] = None
        self._init_ontology_manager()

        self._setup_style()

        self.main_window: Optional[MainWindow] = None

        logger.info("DynaMat application initialized")

    def _init_ontology_manager(self) -> None:
        """Load the ontology singleton; log and continue on failure."""
        try:
            self.ontology_manager = OntologyManager()
            logger.info("Ontology manager loaded successfully")
        except Exception as e:
            logger.error(f"Failed to initialize ontology manager: {e}")

    def _setup_style(self) -> None:
        """Apply the Fusion style + dark palette + custom stylesheet."""
        self.setStyle(QStyleFactory.create('Fusion'))

        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor(53, 53, 53))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(255, 255, 255))
        palette.setColor(QPalette.ColorRole.Base, QColor(25, 25, 25))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor(53, 53, 53))
        palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(0, 0, 0))
        palette.setColor(QPalette.ColorRole.ToolTipText, QColor(255, 255, 255))
        palette.setColor(QPalette.ColorRole.Text, QColor(255, 255, 255))
        palette.setColor(QPalette.ColorRole.Button, QColor(53, 53, 53))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(255, 255, 255))
        palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 0, 0))
        palette.setColor(QPalette.ColorRole.Link, QColor(42, 130, 218))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))

        self.setPalette(palette)

        self._load_stylesheet()

    def _load_stylesheet(self) -> None:
        """Apply the optional ``resources/styles.qss`` stylesheet."""
        style_file = Path(__file__).parent / "resources" / "styles.qss"
        if style_file.exists():
            with open(style_file, 'r') as f:
                self.setStyleSheet(f.read())

    def create_main_window(self) -> MainWindow:
        """
        Construct (if needed) and show the main window.

        Returns
        -------
        MainWindow
            The shared main-window instance.
        """
        if self.main_window is None:
            self.main_window = MainWindow(self.ontology_manager)

        self.main_window.show()
        return self.main_window

    def run(self) -> int:
        """
        Show the main window and enter the Qt event loop.

        Returns
        -------
        int
            The exit code returned by ``QApplication.exec``.

        Notes
        -----
        When the window asked for a restart (View ▸ UI Scale ▸ Restart
        Now), the process is replaced here — after the event loop has
        exited and ``closeEvent`` has pushed to the hub and saved the
        geometry — so :func:`_relaunch` never returns in that case.
        """
        window = self.create_main_window()
        if updater.launch_notice is not None:
            window.show_update_notice(updater.launch_notice)
        exit_code = self.exec()

        if getattr(window, "restart_requested", False):
            _relaunch()

        return exit_code


def main() -> int:
    """
    Process entry point: configure logging, run the Qt event loop.

    Returns
    -------
    int
        The exit code returned by :meth:`DynaMatApp.run`.
    """
    # Stream handler is opt-in: on Windows GUI launches the inherited
    # stderr can be in a state where WriteFile succeeds but flush() raises
    # OSError(errno 22).  Probe with a flush before wiring it up, and use a
    # subclass that swallows OSError in flush/emit — stderr can become
    # invalid mid-run (e.g. once a child process inherits/closes the
    # handle), and a late failure would otherwise trigger `handleError` and
    # print "--- Logging error ---" tracebacks even though the record was
    # already written.
    class _SafeStreamHandler(logging.StreamHandler):
        def flush(self) -> None:
            try:
                super().flush()
            except OSError:
                pass

        def emit(self, record: logging.LogRecord) -> None:
            try:
                super().emit(record)
            except OSError:
                pass

    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        try:
            sys.stderr.flush()
            handlers.append(_SafeStreamHandler(sys.stderr))
        except OSError:
            pass

    log_dir = Path.home() / ".dynamat"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.FileHandler(log_dir / "gui.log", encoding="utf-8")
        )
    except OSError:
        pass

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers,
    )

    # Must precede QApplication construction — Qt samples QT_SCALE_FACTOR
    # exactly once, there.  This is what makes the View ▸ UI Scale setting
    # stick across launches; without it Linux/X11 sessions that report a
    # flat 96 DPI render the whole UI at an unreadable size.
    view_settings.apply_ui_scale_env()

    app = DynaMatApp(sys.argv)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
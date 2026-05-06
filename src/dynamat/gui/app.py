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
- :mod:`dynamat.ontology.manager` — supplies the ontology singleton
- :mod:`dynamat.config` — global configuration (paths, plot backend)
"""

import logging
import sys
from pathlib import Path
from typing import Optional

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication, QStyleFactory

from ..ontology import OntologyManager
from .main_window import MainWindow

logger = logging.getLogger(__name__)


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

        self.setApplicationName("DynaMat Platform")
        self.setApplicationVersion("1.0.0")
        self.setOrganizationName("UTEP Dynamic Materials Laboratory")
        self.setOrganizationDomain("dynamat.utep.edu")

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
        """
        self.create_main_window()
        return self.exec()


def main() -> int:
    """
    Process entry point: configure logging, run the Qt event loop.

    Returns
    -------
    int
        The exit code returned by :meth:`DynaMatApp.run`.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )

    app = DynaMatApp(sys.argv)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
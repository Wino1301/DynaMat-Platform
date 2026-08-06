"""Calibration hub — activity chooser between calibration and bounds derivation.

Role
----
What the main-window ribbon's Calibration entry now shows: a chooser
between the two calibration-family activities — **Model Calibration**
(the existing PINN / SimplifiedFit wizard) and **Material Bounds**
(the unbounded-fit bounds derivation tool).  Each is built lazily on
first selection and kept alive across switches, exactly as the main
window keeps ``activity_widgets`` alive across ribbon switches.

This chooser is a deliberate precedent: future mechanical-test types get
the same treatment — one ribbon entry per domain, a hub page choosing
the concrete activity — instead of one ribbon button per tool.

Related Modules
---------------
- :mod:`.strength_model_calibration` — the wizard shown for Model
  Calibration; constructed with the same arguments the main window used
  to pass directly.
- :mod:`.bounds_derivation.landing_page` — the bounds card table shown
  for Material Bounds.
- :mod:`dynamat.gui.main_window` — ``_show_calibration_activity``
  constructs this hub instead of the wizard.

Public API
----------
- :class:`CalibrationHubWidget`
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

logger = logging.getLogger(__name__)

_IDX_CHOOSER = 0


class CalibrationHubWidget(QWidget):
    """Chooser + lazily-built activity stack.

    Signals
    -------
    calibration_completed, calibration_cancelled
        Re-emitted from the embedded calibration wizard so the main
        window's existing connections keep one target.
    """

    calibration_completed = pyqtSignal(dict)
    calibration_cancelled = pyqtSignal()

    def __init__(self, ontology_manager, main_window=None, query_fn=None,
                 parent=None):
        super().__init__(parent)
        self._om = ontology_manager
        self._main_window = main_window
        self._query_fn = query_fn
        self._wizard = None
        self._bounds = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Back-to-chooser bar, hidden while on the chooser itself.
        self._back_bar = QWidget()
        bar = QHBoxLayout(self._back_bar)
        bar.setContentsMargins(4, 2, 4, 2)
        back_btn = QPushButton("◀ Calibration activities")
        back_btn.clicked.connect(self._show_chooser)
        bar.addWidget(back_btn)
        bar.addStretch()
        layout.addWidget(self._back_bar)

        self._stack = QStackedWidget()
        layout.addWidget(self._stack, stretch=1)

        self._stack.addWidget(self._build_chooser())   # index 0
        self._show_chooser()

    # ------------------------------------------------------------------

    def _build_chooser(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.addStretch()
        title = QLabel("Calibration")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(title)

        row = QHBoxLayout()
        row.addStretch()
        for label, desc, slot in (
            ("Model Calibration",
             "Fit a constitutive model (PINN / Simplified Fit)\n"
             "and export parameter cards + FEA surrogates.",
             self._show_wizard),
            ("Material Bounds",
             "Derive a versioned parameter-bounds card from a\n"
             "dataset via an unbounded reference fit.",
             self._show_bounds),
        ):
            btn = QPushButton(f"{label}\n\n{desc}")
            btn.setMinimumSize(280, 120)
            btn.clicked.connect(slot)
            row.addWidget(btn)
            row.addSpacing(20)
        row.addStretch()
        v.addLayout(row)
        v.addStretch()
        return page

    def _show_chooser(self) -> None:
        self._back_bar.setVisible(False)
        self._stack.setCurrentIndex(_IDX_CHOOSER)

    def _show_wizard(self) -> None:
        if self._wizard is None:
            from .strength_model_calibration import CalibrationWizard
            self._wizard = CalibrationWizard(
                self._om,
                main_window=self._main_window,
                parent=None,
                query_fn=self._query_fn,
            )
            self._wizard.calibration_completed.connect(
                self.calibration_completed)
            self._wizard.calibration_cancelled.connect(
                self.calibration_cancelled)
            self._stack.addWidget(self._wizard)
        self._back_bar.setVisible(True)
        self._stack.setCurrentWidget(self._wizard)

    def _show_bounds(self) -> None:
        if self._bounds is None:
            from .bounds_derivation import BoundsDerivationWidget
            self._bounds = BoundsDerivationWidget(
                self._om, main_window=self._main_window, parent=self,
            )
            self._stack.addWidget(self._bounds)
        else:
            self._bounds.refresh()
        self._back_bar.setVisible(True)
        self._stack.setCurrentWidget(self._bounds)

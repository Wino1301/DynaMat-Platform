"""
Fitness assessment panel — DQV-driven fitness / diagnostic chip display.

Role
----
Reusable panel that renders the four fitness-assessment widgets used
by every analysis pathway that surfaces a Science Trust Card outcome:
a "stages completed" line, a critical-failure banner, a green-chip
fitness annotations row, and an orange-chip diagnostics row. The panel
owns its widgets; the caller adds them to a layout via
:meth:`FitnessAssessmentPanel.build` and refreshes them with
:meth:`update` whenever the underlying ``MetricsResult`` changes.

Pathway-specific extras (override checkbox, override notes, action
buttons) sit alongside the panel in the same group box and are
managed by the consuming page — this panel is concerned only with the
fitness-display surface.

Ontology Terms
--------------
- ``dqv:Metric`` — drives the underlying ``MetricsResult`` aggregation
- ``skos:Concept`` — fitness / diagnostic annotation classes whose
  labels appear in the chip rows
- ``dyn:ScienceTrustCard`` — the persistence shape downstream of this
  display

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.metrics.dataclasses` — supplies
  :class:`MetricsResult`
- :mod:`dynamat.gui.widgets.analysis.shared.components.trust_card_panel`
  — sibling panel that renders the per-stage metric breakdown
"""

from dataclasses import dataclass
from typing import Any, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QBoxLayout, QLabel


@dataclass
class FitnessAssessmentConfig:
    """Configuration for :class:`FitnessAssessmentPanel`.

    Attributes
    ----------
    total_stages : int
        Denominator for the "n / N stages completed" label.
    critical_message : str
        Banner text shown when ``MetricsResult.critical_failure`` is True.
    fitness_label_text : str
        Section heading shown above the fitness chips.
    diagnostics_label_text : str
        Section heading shown above the diagnostics chips.
    fitness_color : str
        Chip background colour (CSS hex) for fitness annotations.
    diagnostics_color : str
        Chip background colour (CSS hex) for diagnostic annotations.
    """

    total_stages: int = 8
    critical_message: str = "CRITICAL FAILURE — Signal integrity compromised"
    fitness_label_text: str = "Fitness for Purpose:"
    diagnostics_label_text: str = "Diagnostics:"
    fitness_color: str = "#2e7d32"  # green
    diagnostics_color: str = "#e65100"  # orange


_CRITICAL_BANNER_STYLE = (
    "background-color: #c62828; color: white; padding: 6px; "
    "font-weight: bold; border-radius: 4px;"
)


class FitnessAssessmentPanel:
    """Owns and refreshes the fitness-assessment widget cluster.

    Usage
    -----
    >>> panel = FitnessAssessmentPanel()
    >>> panel.build(my_layout)
    >>> panel.update(metrics_result)            # call whenever state changes
    >>> panel.update(None)                      # show the empty / "no result" state

    The four widgets are accessible after ``build()`` via
    :attr:`stages_label`, :attr:`critical_banner`, :attr:`fitness_label`,
    :attr:`diagnostics_label` for direct manipulation if needed.
    """

    def __init__(self, config: Optional[FitnessAssessmentConfig] = None):
        self.config = config or FitnessAssessmentConfig()

        self.stages_label: Optional[QLabel] = None
        self.critical_banner: Optional[QLabel] = None
        self.fitness_label: Optional[QLabel] = None
        self.diagnostics_label: Optional[QLabel] = None

    def build(self, layout: QBoxLayout) -> None:
        """Create the panel widgets and append them to ``layout``."""
        self.stages_label = QLabel("--")
        self.stages_label.setStyleSheet("color: gray;")
        layout.addWidget(self.stages_label)

        self.critical_banner = QLabel(self.config.critical_message)
        self.critical_banner.setStyleSheet(_CRITICAL_BANNER_STYLE)
        self.critical_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.critical_banner.setVisible(False)
        layout.addWidget(self.critical_banner)

        layout.addWidget(QLabel(self.config.fitness_label_text))
        self.fitness_label = QLabel("--")
        self.fitness_label.setTextFormat(Qt.TextFormat.RichText)
        self.fitness_label.setWordWrap(True)
        layout.addWidget(self.fitness_label)

        layout.addWidget(QLabel(self.config.diagnostics_label_text))
        self.diagnostics_label = QLabel("--")
        self.diagnostics_label.setTextFormat(Qt.TextFormat.RichText)
        self.diagnostics_label.setWordWrap(True)
        layout.addWidget(self.diagnostics_label)

    def update(self, result: Any) -> None:
        """Refresh the panel from a ``MetricsResult``-shaped object.

        Parameters
        ----------
        result : Any or None
            Object exposing ``evaluation_stages_completed: int``,
            ``critical_failure: bool``, ``fitness_annotations: list[str]``,
            and ``diagnostic_annotations: list[str]``. If ``None`` the
            panel resets to its empty state.
        """
        if self.stages_label is None:
            raise RuntimeError(
                "FitnessAssessmentPanel.update called before build()"
            )

        if result is None:
            self.stages_label.setText("No metrics available")
            self.fitness_label.setText("--")
            self.diagnostics_label.setText("--")
            self.critical_banner.setVisible(False)
            return

        self.stages_label.setText(
            f"{result.evaluation_stages_completed}/{self.config.total_stages} "
            "stages completed"
        )
        self.critical_banner.setVisible(bool(result.critical_failure))

        fitness = list(result.fitness_annotations or [])
        if fitness:
            self.fitness_label.setText(
                "  ".join(self._chip(a, self.config.fitness_color) for a in fitness)
            )
        else:
            self.fitness_label.setText(
                '<span style="color: gray;">No fitness annotations</span>'
            )

        diagnostics = list(result.diagnostic_annotations or [])
        if diagnostics:
            self.diagnostics_label.setText(
                "  ".join(
                    self._chip(a, self.config.diagnostics_color) for a in diagnostics
                )
            )
        else:
            self.diagnostics_label.setText(
                '<span style="color: gray;">No diagnostic flags</span>'
            )

    @staticmethod
    def _chip(text: str, color: str) -> str:
        """Render a single annotation as an HTML pill chip."""
        return (
            f'<span style="background-color: {color}; color: white; '
            f'padding: 2px 6px; border-radius: 3px;">{text}</span>'
        )

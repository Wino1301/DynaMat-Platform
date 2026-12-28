"""
Fitness assessment panel — stages line and critical-failure banner.

Role
----
Reusable panel that renders the outcome of a Science Trust Card
evaluation: a "stages completed" line and a critical-failure banner
(the label rows left with the quality labels, 2026-12-28). The panel
owns its widgets; the caller adds them to a layout via
:meth:`FitnessAssessmentPanel.build` and refreshes them with
:meth:`update` whenever the underlying ``MetricsResult`` changes.

Pathway-specific extras (action buttons) sit alongside the panel in the
same group box and are managed by the consuming page.

Ontology Terms
--------------
- ``dqv:Metric`` — drives the underlying ``MetricsResult`` aggregation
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
    """

    total_stages: int = 8
    critical_message: str = "CRITICAL FAILURE — Signal integrity compromised"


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

    Both widgets are accessible after ``build()`` via
    :attr:`stages_label` and :attr:`critical_banner` for direct
    manipulation if needed.
    """

    def __init__(self, config: Optional[FitnessAssessmentConfig] = None):
        self.config = config or FitnessAssessmentConfig()

        self.stages_label: Optional[QLabel] = None
        self.critical_banner: Optional[QLabel] = None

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

    def update(self, result: Any) -> None:
        """Refresh the panel from a ``MetricsResult``-shaped object.

        Parameters
        ----------
        result : Any or None
            Object exposing ``evaluation_stages_completed: int`` and
            ``critical_failure: bool``. If ``None`` the panel resets to
            its empty state.
        """
        if self.stages_label is None:
            raise RuntimeError(
                "FitnessAssessmentPanel.update called before build()"
            )

        if result is None:
            self.stages_label.setText("No metrics available")
            self.critical_banner.setVisible(False)
            return

        self.stages_label.setText(
            f"{result.evaluation_stages_completed}/{self.config.total_stages} "
            "stages completed"
        )
        self.critical_banner.setVisible(bool(result.critical_failure))

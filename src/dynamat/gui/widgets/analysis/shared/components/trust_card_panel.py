"""
Science Trust Card display — DQV metrics + fitness annotations panel.

Role
----
Renders a populated DQV trust card into a Qt layout: an optional
critical-failure banner, the stages-completed line, fitness chips
(green) and diagnostic chips (orange), then the per-stage metrics
grouped into colour-coded boxes with assessment tier badges.

Pure rendering — the function takes a ``MetricsResult``-shaped
object (any dataclass exposing ``metrics`` /
``fitness_annotations`` / ``diagnostic_annotations`` /
``critical_failure`` / ``evaluation_stages_completed``), a stage-
number → display-name dict, and a metric-name → tooltip dict, plus
a ``QVBoxLayout`` to populate. The layout is cleared before the
card is built so :func:`render_trust_card` can be called repeatedly
on the same layout to refresh after each evaluation.

Style is tunable via :class:`TrustCardConfig` for tier colours, chip
backgrounds, and the critical banner. Defaults match the existing
SHPB results page palette.

Ontology Terms
--------------
- ``dqv:Metric`` / ``dqv:hasQualityMeasurement`` — the DQV
  vocabulary the source ``MetricsResult`` represents
- ``dyn:ScienceTrustCard`` — the root TTL class this panel
  visualises

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.metrics.dataclasses` — supplies
  :class:`MetricsResult` and :class:`MetricValue`, the canonical
  source-data shapes; any other pathway producing duck-compatible
  dataclasses can render the same card
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.results_page` —
  primary consumer
"""

from dataclasses import dataclass, field
import math
from typing import Dict, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QGridLayout, QGroupBox, QLabel, QVBoxLayout


# Default tier colour palette — matches the historic results-page
# styling used since the trust card was introduced.
_DEFAULT_TIER_COLORS = {
    "Pass": "#2e7d32",
    "Acceptable": "#f9a825",
    "Failed": "#c62828",
    "Critical": "#6a1b9a",
    "Skipped": "#757575",
    "Informational": "#1565c0",
}


@dataclass
class TrustCardConfig:
    """
    Style configuration for :func:`render_trust_card`.

    Parameters
    ----------
    tier_colors : dict
        Map from display tier (``"Pass"`` / ``"Acceptable"`` /
        ``"Failed"`` / ``"Critical"`` / ``"Skipped"`` /
        ``"Informational"``) to hex colour applied to the tier
        badge. Unknown tiers fall back to the ``"Failed"`` colour.
    fitness_chip_bg : str
        Background colour for fitness annotation chips.
    diagnostic_chip_bg : str
        Background colour for diagnostic annotation chips.
    critical_banner_bg : str
        Background colour for the critical-failure banner.
    total_stages : int
        Stage count shown next to ``evaluation_stages_completed`` in
        the header line.
    """

    tier_colors: Dict[str, str] = field(
        default_factory=lambda: dict(_DEFAULT_TIER_COLORS)
    )
    fitness_chip_bg: str = "#2e7d32"
    diagnostic_chip_bg: str = "#e65100"
    critical_banner_bg: str = "#c62828"
    total_stages: int = 8


def _tier_color(config: TrustCardConfig, tier: str) -> str:
    return config.tier_colors.get(tier, config.tier_colors.get("Failed", "#c62828"))


def _format_value(metric) -> str:
    """Format a MetricValue's display string."""
    if metric.skipped:
        text = "Skipped"
        if getattr(metric, "skip_reason", None):
            text += f" ({metric.skip_reason})"
        return text
    if isinstance(metric.value, float) and math.isnan(metric.value):
        return "N/A"
    if isinstance(metric.value, float):
        if metric.unit == "unit:SEC":
            text = f"{metric.value * 1000:.4f} ms"
            if metric.uncertainty is not None:
                text += f" ± {metric.uncertainty * 1000:.4f}"
            return text
        text = f"{metric.value:.4f}"
        if metric.uncertainty is not None:
            text += f" ± {metric.uncertainty:.4f}"
        return text
    return str(metric.value)


def _clear_layout(layout: QVBoxLayout) -> None:
    while layout.count():
        child = layout.takeAt(0)
        if child.widget():
            child.widget().deleteLater()


def render_trust_card(
    layout: QVBoxLayout,
    *,
    result,
    stage_names: Dict[int, str],
    metric_tooltips: Dict[str, str],
    config: Optional[TrustCardConfig] = None,
) -> None:
    """
    Populate a layout with the Science Trust Card display.

    Clears ``layout`` first, then appends:

    1. Critical-failure banner (only when ``result.critical_failure``)
    2. Header line: ``"Evaluation: N/M stages completed"``
    3. Fitness annotations group (if any) — green chips
    4. Diagnostic annotations group (if any) — orange chips
    5. Per-stage metric groups, sorted by stage number, with a
       three-column grid (name + tooltip / value / tier badge)

    Parameters
    ----------
    layout : QVBoxLayout
        Target layout. Cleared before the card is built.
    result : MetricsResult-shaped object
        Must expose ``metrics`` (dict of name → ``MetricValue``-like
        with ``name`` / ``value`` / ``unit`` / ``stage`` / ``tier`` /
        ``assessment`` / ``skipped`` / ``skip_reason`` /
        ``uncertainty``), ``fitness_annotations`` (list of strings),
        ``diagnostic_annotations`` (list of strings),
        ``critical_failure`` (bool), and
        ``evaluation_stages_completed`` (int).
    stage_names : dict of int -> str
        Stage-number to display-name map. Missing stages fall back to
        ``"Stage N"``.
    metric_tooltips : dict of str -> str
        Metric-name to multiline tooltip map. Missing entries leave
        the metric label without a tooltip.
    config : TrustCardConfig or None, optional
        Style overrides. Defaults to :class:`TrustCardConfig()`.

    See Also
    --------
    TrustCardConfig : Style overrides.
    """
    cfg = config or TrustCardConfig()
    _clear_layout(layout)

    if result.critical_failure:
        banner = QLabel("CRITICAL FAILURE — Signal integrity compromised")
        banner.setStyleSheet(
            f"background-color: {cfg.critical_banner_bg}; color: white; "
            "padding: 8px; font-weight: bold; border-radius: 4px;"
        )
        banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(banner)

    stages_label = QLabel(
        f"Evaluation: {result.evaluation_stages_completed}/{cfg.total_stages} "
        "stages completed"
    )
    stages_label.setStyleSheet("color: gray; padding: 2px;")
    layout.addWidget(stages_label)

    if result.fitness_annotations:
        group = QGroupBox("Fitness for Purpose")
        group_layout = QVBoxLayout(group)
        text = "  ".join(
            f'<span style="background-color: {cfg.fitness_chip_bg}; '
            'color: white; padding: 2px 6px; border-radius: 3px;">'
            f"{a}</span>"
            for a in result.fitness_annotations
        )
        chip = QLabel(text)
        chip.setTextFormat(Qt.TextFormat.RichText)
        chip.setWordWrap(True)
        group_layout.addWidget(chip)
        layout.addWidget(group)

    if result.diagnostic_annotations:
        group = QGroupBox("Diagnostics")
        group_layout = QVBoxLayout(group)
        text = "  ".join(
            f'<span style="background-color: {cfg.diagnostic_chip_bg}; '
            'color: white; padding: 2px 6px; border-radius: 3px;">'
            f"{a}</span>"
            for a in result.diagnostic_annotations
        )
        chip = QLabel(text)
        chip.setTextFormat(Qt.TextFormat.RichText)
        chip.setWordWrap(True)
        group_layout.addWidget(chip)
        layout.addWidget(group)

    metrics_by_stage: Dict[int, list] = {}
    for metric in result.metrics.values():
        metrics_by_stage.setdefault(metric.stage, []).append(metric)

    for stage_num in sorted(metrics_by_stage.keys()):
        stage_metrics = metrics_by_stage[stage_num]
        stage_name = stage_names.get(stage_num, f"Stage {stage_num}")

        group = QGroupBox(f"Stage {stage_num}: {stage_name}")
        grid = QGridLayout(group)
        grid.setColumnStretch(1, 1)

        for row, metric in enumerate(stage_metrics):
            name_label = QLabel(metric.name)
            name_label.setStyleSheet("font-weight: bold;")
            tooltip = metric_tooltips.get(metric.name)
            if tooltip:
                name_label.setToolTip(tooltip)
            grid.addWidget(name_label, row, 0)

            grid.addWidget(QLabel(_format_value(metric)), row, 1)

            tier = metric.tier or ("Skipped" if metric.skipped else "Failed")
            badge = QLabel(tier)
            badge.setStyleSheet(
                f"color: {_tier_color(cfg, tier)}; font-weight: bold; "
                "padding: 1px 4px;"
            )
            badge.setToolTip(metric.assessment)
            grid.addWidget(badge, row, 2)

        layout.addWidget(group)

    layout.addStretch()

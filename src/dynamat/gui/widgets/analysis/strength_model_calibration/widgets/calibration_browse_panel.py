"""CalibrationBrowsePanel - run comparison table + per-run detail pane.

Role
----
Standalone presentation widget that lists trained calibration runs
for a single material and surfaces the selected run's parameters +
parameter-card TTL in a right-side detail pane.  Embedded by wizard
Page 0 (:class:`CalibrationLauncherPage`, titled "Model Browser") to
let users compare runs before invoking Load / Fork / Continue
Training / Merge toolbar actions.

Model-agnostic by construction
------------------------------
The cohort under one material now spans two constitutive models
(Johnson-Cook, Zerilli-Armstrong) crossed with two calibration
methods (PINN, SimplifiedFit), so the table cannot key off any one
model's parameter names.  Until 2026-08-10 it carried five
JC-specific columns (``A``/``B``/``n``/``C``/``m``) which rendered as
em-dashes on every ZA row.  Those moved into the detail pane's
per-run parameter table — where the row labels come from the run's
own model — and the freed columns now carry the six DQV fit metrics
every card writes regardless of model: :data:`METRIC_COLUMNS`.

**Basis column.**  Those six metrics are comparable across models but
not across methods without a qualifier: a PINN single-seed card
scores its *NN surface* against the data, while a SimplifiedFit card
and an ensemble consensus card score the *analytic model* (JC / ZA)
against the data.  Both are "how well does this run reproduce the
experiments", but a PINN row's CCC flatters the analytic parameters
it ships.  The Basis column (:data:`BASIS_NN_SURFACE` /
:data:`BASIS_MODEL`, resolved by the query function) states which,
so a row-to-row comparison stays honest.

The widget is *presentation only*.  All data fetching is delegated
to a ``query_fn: Callable[[str], list[CalibrationRunSummary]]``
injected at construction - the production on-disk + SPARQL lookup is
:class:`...ontology.query.CalibrationBrowseQueries`; tests mock it.
The widget never imports ``OntologyManager``, never touches the
filesystem outside the TTL inside a returned
``CalibrationRunSummary``, and never reads ``CalibrationState``.

Ontology Terms
--------------
None directly read or written.  Run summaries are pre-baked by the
injected query function.

Related Modules
---------------
- :mod:`dynamat.ontology.query.calibration_browse_queries` - the
  production ``query_fn``; owns the DQV-metric-URI -> metric-key map
  that fills :attr:`CalibrationRunSummary.metrics` and the
  method-to-basis rule behind
  :attr:`CalibrationRunSummary.metric_basis`.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.model_browser_page`
  - Page 7 of the wizard; shares the per-row-selects-detail-pane
  pattern but is coupled to ``CalibrationState`` and the trainer
  ``TrainingResult`` / ``EnsembleResult`` dataclasses rather than the
  on-disk run directory.
- :mod:`dynamat.gui.widgets.forms.individual_manager` - precedent for
  ``QPlainTextEdit`` monospaced TTL preview (no QSyntaxHighlighter is
  used in the project today; this widget follows the same shape).
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration._table_items`
  - home of ``NumericTableItem``, this module's numeric-sort cell.
  It lived here privately until the per-test metric tables on Pages
  5 / 6 / 11 needed the same behaviour.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages._metric_table`
  - the per-test metric schema on Pages 5 / 6 / 11.
  :data:`METRIC_COLUMNS` reuses its format specs so the same number
  reads identically on the launcher and inside the wizard.

Public API
----------
- :class:`CalibrationRunSummary` - frozen dataclass describing one run.
- :class:`CalibrationBrowsePanel` - table + detail QWidget.
- :data:`TABLE_COLUMNS` / :data:`METRIC_COLUMNS` - column schema.
- :data:`BASIS_NN_SURFACE` / :data:`BASIS_MODEL` - Basis-column values.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .._table_items import NumericTableItem

if TYPE_CHECKING:
    from dynamat.models.calibration.io.applicability import ApplicabilityRanges

logger = logging.getLogger(__name__)


#: ``(header, metric key, format spec)`` for the model-agnostic fit
#: metrics every parameter card carries in its DQV block.  The keys
#: are the ones :class:`CalibrationBrowseQueries` derives from the
#: ``dyn:*Metric`` URIs; the format specs mirror
#: :data:`...pages._metric_table.TABLE_METRICS` so a value reads the
#: same here and on the wizard's per-test tables.
METRIC_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("RMSE",    "RMSE",          "{:.2f}"),
    ("NRMSE",   "NRMSE",         "{:.4f}"),
    ("CCC",     "CCC",           "{:.4f}"),
    ("Bias",    "mean_bias",     "{:.2f}"),
    ("Max err", "max_abs_error", "{:.2f}"),
    ("rho_e",   "rho_e",         "{:.3f}"),
)

#: Column index -> (header label, sort hint).  ``sort_hint`` is
#: ``"numeric"`` for columns that must sort numerically and
#: ``"text"`` for everything else.  The metric block is spliced in
#: from :data:`METRIC_COLUMNS` so the two cannot drift.
TABLE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Run name",  "text"),
    ("Model",     "text"),
    ("Method",    "text"),
    ("Type",      "text"),
    ("Seeds",     "numeric"),
    ("Basis",     "text"),
    ("Gate",      "text"),
) + tuple(
    (header, "numeric") for header, _key, _fmt in METRIC_COLUMNS
) + (
    ("Tests",     "numeric"),
    ("Active",    "text"),
    ("Timestamp", "text"),
)

#: Basis-column values.  ``BASIS_NN_SURFACE`` marks a run whose card
#: metrics score the trained network's surface against the data
#: (PINN single-seed); ``BASIS_MODEL`` marks one whose metrics score
#: the analytic constitutive model (SimplifiedFit, and every ensemble
#: consensus card).  See the module header.
BASIS_NN_SURFACE = "NN surface"
BASIS_MODEL = "Model"

#: Gate-column values — the run's dyn:SurfaceGateMetric verdict
#: (Surface Physicality DQV).  PASS runs are ensemble-merge
#: candidates; FAIL runs are degenerate seeds the merge blocks;
#: em-dash means the card predates the gate (rebuild to certify).
GATE_PASS = "PASS"
GATE_FAIL = "FAIL"

_GATE_TOOLTIP = (
    "Surface Physicality gate (dyn:SurfaceGateMetric): PASS = the "
    "run's NN surface is rate-monotone with a live rate response and "
    "physically-signed branches — an ensemble-merge candidate.  FAIL "
    "= degenerate seed; the merge blocks it.  '—' = exported before "
    "the gate landed (rebuild the run's assessment to certify)."
)

#: Header tooltip for the six metric columns — one string, since the
#: caveat is identical on all of them.
_METRIC_TOOLTIP = (
    "Fit metric read from the run's parameter card. The Basis column "
    "says what was scored: '{nn}' for PINN single-seed runs (the "
    "trained network), '{model}' for SimplifiedFit runs and ensemble "
    "consensus cards (the analytic JC / ZA parameters). Compare "
    "within a basis first."
).format(nn=BASIS_NN_SURFACE, model=BASIS_MODEL)

#: Active / inactive glyphs for the Active column.  Unicode black /
#: white circle - readable in the default Qt monospace font and the
#: project default styling.
ACTIVE_GLYPH = "●"      # filled circle
INACTIVE_GLYPH = "○"    # open circle

#: Column positions resolved from :data:`TABLE_COLUMNS` by header so
#: the population loop never carries a bare literal index that a
#: schema edit would silently invalidate.
_COLUMN_INDEX: dict[str, int] = {
    header: idx for idx, (header, _hint) in enumerate(TABLE_COLUMNS)
}


@dataclass(frozen=True)
class CalibrationRunSummary:
    """One row of the calibration-run table.

    Frozen so callers can safely treat instances as hashable cache
    keys.  The production ``query_fn``
    (:class:`...ontology.query.CalibrationBrowseQueries`) hydrates
    these from the on-disk artefact tree; tests construct them inline.

    Parameters
    ----------
    run_dir : Path
        Filesystem root of the run artefact directory.  The TTL
        preview is resolved relative to this path
        (``*_parameter_card.ttl``).
    run_name : str
        Display name shown in column 1.  Typically the run-id slug
        used in the new artefact-restructure scheme
        (``PINN_<material>_<NNN>``).
    method : str
        Calibration method tag (``"PINN"``, ``"Hopkinson_fit"`` ...).
    is_ensemble : bool
        Drives the Type column (``"Single"`` vs ``"Ensemble"``).
    n_seeds : int
        Seeds in the run.  Always 1 for single-seed runs.
    jc_params : dict[str, float]
        Calibrated parameters keyed by the model's param names
        (Johnson-Cook ``A/B/n/C/m``; Zerilli-Armstrong ``C1…/m`` or
        ``C1…/n``), in the model's canonical order.  Drives the detail
        pane's parameter table.  The field keeps its ``jc_`` name for
        back-compat with the FEA resolver and the launcher's
        deck-readiness check; ``model_key`` says which set it holds.
    param_uncertainty : dict[str, float]
        Per-parameter ``qudt:standardUncertainty`` from the card, same
        keys as ``jc_params``.  Hessian standard error on a single-seed
        card, across-seed IQR on an ensemble consensus card.  Missing
        keys simply render without a ``±`` term.
    param_units : dict[str, str]
        Per-parameter unit symbol (``"MPa"``, ``""`` for
        dimensionless), same keys as ``jc_params``.  Resolved by the
        query function through :class:`QUDTManager` — never hard-coded.
    model_key : str
        Resolved constitutive-model registry key the card was read with
        (``"johnson_cook"`` / ``"zerilli_armstrong_fcc"`` /
        ``"zerilli_armstrong_bcc"``).  Lets downstream consumers (the FEA
        resolver) pick the right parameter set + builder.
    model_label : str
        Short display label for the Model column (``"JC"``,
        ``"ZA (FCC)"``).  Derived from the registry descriptor by the
        query function so the panel needs no registry import.
    metrics : dict[str, float]
        Model-agnostic fit metrics read off the card's DQV block,
        keyed by the metric keys in :data:`METRIC_COLUMNS`.  Missing
        keys render as an em-dash and sort to the bottom.
    metric_basis : str
        :data:`BASIS_NN_SURFACE` or :data:`BASIS_MODEL` — what
        ``metrics`` scored.  Empty string when the run carries no
        metrics at all.
    n_tests : int
        Number of dataset tests the run was calibrated against.
    is_active : bool
        Drives the Active column glyph (filled / open circle).
    timestamp : str
        Timestamp string.  Rendered truncated to the first 10
        characters when longer than that (assumed ``YYYY-MM-DD...``).
    card_uri : str
        Parameter-card URI; surfaced through the ``run_selected``
        signal payload for toolbar wiring.
    activity_uri : str
        Calibration-activity URI; same downstream consumer as
        ``card_uri``.
    reference_strain_rate : float or None
        The card's ``dyn:hasReferenceStrainRate`` in 1/s, or ``None``
        when the card carries none.  Load-bearing physics: a parameter
        set is only meaningful against the rate its rate term was
        calibrated at, so the two travel together on the card and the
        FEA resolver reads the rate from here rather than re-parsing
        the card TTL (see the note on :mod:`...shpb.sim.resolver`).
    card_digest : str
        The checksum of the card's values as read here
        (:func:`~dynamat.ontology.card_digest.card_value_digest`); a
        simulation records it with the card, and a fork or continuation
        with its parent card.  ``""`` when the card holds no value.
    applicability : ApplicabilityRanges or None
        The strain, strain-rate and T* ranges the card applies over
        (``dyn:hasApplicable*Range``), as
        :func:`~dynamat.models.calibration.io.applicability.read_ranges`
        reads them; ``None`` when the card states none.  The Shot Predictor
        and the FEA Batch Runner check what they ask of the card against
        them.
    """

    run_dir: Path
    run_name: str
    method: str
    is_ensemble: bool
    n_seeds: int
    jc_params: dict[str, float] = field(default_factory=dict)
    param_uncertainty: dict[str, float] = field(default_factory=dict)
    param_units: dict[str, str] = field(default_factory=dict)
    model_key: str = "johnson_cook"
    model_label: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    metric_basis: str = ""
    n_tests: int = 0
    is_active: bool = False
    timestamp: str = ""
    card_uri: str = ""
    activity_uri: str = ""
    reference_strain_rate: float | None = None
    card_digest: str = ""
    applicability: "ApplicabilityRanges | None" = None


class _ParameterTable(QWidget):
    """Parameter / value / unit table for the selected run.

    Replaces the epoch-loss thumbnail that occupied this slot until
    2026-08-10.  The thumbnail answered "did training converge",
    which the loss curves on wizard Page 4 answer in far more detail;
    what the launcher could not answer was "what parameters does this
    run actually ship" — the question the table now moved out of the
    run list needs a home for.

    Rows come from the run's own model, so a ZA run lists
    ``C1…C5 / m`` and a JC run lists ``A/B/n/C/m`` without the widget
    knowing either vocabulary.  A parameter carrying a
    ``qudt:standardUncertainty`` renders as ``value ± u`` — the same
    idiom :func:`...pages._metric_table.format_metric_cell` uses for
    ensemble cells.

    Parameters
    ----------
    parent : QWidget | None
        Standard Qt parent.
    """

    _HEADERS = ("Parameter", "Value", "Unit")

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._stack = QStackedWidget(self)
        layout.addWidget(self._stack)

        self._table = QTableWidget(0, len(self._HEADERS), self)
        self._table.setHorizontalHeaderLabels(list(self._HEADERS))
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._table.verticalHeader().setVisible(False)
        # No sorting: the row order is the model's canonical parameter
        # order (A before B before n …), which is how every other
        # parameter display in the wizard reads.  Alphabetising it
        # would be strictly worse.
        self._table.setSortingEnabled(False)
        self._table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents,
        )
        self._table.horizontalHeader().setStretchLastSection(True)

        self._placeholder = QLabel("No parameters on this card.", self)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet("color: gray; font-style: italic;")

        self._stack.addWidget(self._placeholder)  # index 0
        self._stack.addWidget(self._table)        # index 1
        self._stack.setCurrentIndex(0)

    def show_placeholder(self, message: str = "No parameters on this card.") -> None:
        """Switch to the centred grey italic placeholder label."""
        self._placeholder.setText(message)
        self._table.setRowCount(0)
        self._stack.setCurrentIndex(0)

    def show_params(
        self,
        params: dict[str, float],
        uncertainty: dict[str, float] | None = None,
        units: dict[str, str] | None = None,
        model_label: str = "",
    ) -> None:
        """Fill the table from one run's parameter set.

        Parameters
        ----------
        params : dict[str, float]
            ``param_name -> value`` in the model's canonical order
            (``CalibrationRunSummary.jc_params``).  Empty swaps in the
            placeholder.
        uncertainty : dict[str, float] or None
            ``param_name -> standard uncertainty``.  Parameters absent
            here render as a bare value.
        units : dict[str, str] or None
            ``param_name -> unit symbol``.  Absent / empty renders as
            an em-dash (dimensionless).
        model_label : str
            Short model label, appended to the Parameter header so the
            pane says *which* model's vocabulary is on screen.
        """
        if not params:
            self.show_placeholder()
            return
        uncertainty = uncertainty or {}
        units = units or {}

        # Em-dash rather than parentheses: a variant label is already
        # parenthesised ("ZA (FCC)") and nesting reads as a typo.
        header = "Parameter" if not model_label else f"Parameter — {model_label}"
        self._table.setHorizontalHeaderLabels([header, "Value", "Unit"])
        self._table.setRowCount(0)
        for name, value in params.items():
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._table.setItem(row, 0, QTableWidgetItem(name))
            self._table.setItem(
                row, 1,
                QTableWidgetItem(_format_param(value, uncertainty.get(name))),
            )
            self._table.setItem(row, 2, QTableWidgetItem(units.get(name) or "—"))
        self._table.resizeColumnsToContents()
        self._stack.setCurrentIndex(1)


def _format_param(value: float | None, uncertainty: float | None) -> str:
    """Render one parameter value, with ``± u`` when an uncertainty exists.

    ``:.6g`` rather than a fixed decimal count: one table holds
    parameters spanning six orders of magnitude (a ZA ``C2`` in the
    hundreds of MPa beside a ``C4`` around 1e-4), and a fixed ``.3f``
    prints the latter as ``0.000``.  The uncertainty follows the same
    spec so the two read on the same scale.
    """
    if value is None:
        return "—"
    try:
        text = f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)
    if uncertainty is None:
        return text
    try:
        return f"{text} ± {float(uncertainty):.6g}"
    except (TypeError, ValueError):
        return text


class CalibrationBrowsePanel(QWidget):
    """Splitter widget - calibration-run table (left) + detail pane (right).

    Construction takes a ``query_fn`` callable that maps a material
    URI to a list of :class:`CalibrationRunSummary` rows; the widget
    itself never queries ontology or filesystem state.  Selecting a
    row populates the right pane (the run's parameter table +
    parameter-card TTL preview) and fires :attr:`run_selected` so
    Page 0 can wire toolbar actions (Load / Fork / Continue Training
    / Merge / Set Active / Delete) to the current selection.

    Parameters
    ----------
    query_fn : Callable[[str], list[CalibrationRunSummary]]
        Material-URI -> run summaries.  Called from
        :meth:`set_material`.  Wave 3 production implementation
        walks the artefact tree + SPARQL parameter-card index; tests
        pass an in-memory stub.
    parent : QWidget | None
        Standard Qt parent.

    Signals
    -------
    run_selected : CalibrationRunSummary
        Fired with the selected run summary every time the active
        row changes.  Empty selections (no rows, or de-selection)
        do not fire - consumers can treat the signal as
        "there is a selection".

    Attributes
    ----------
    _table : QTableWidget
        Left-pane table.  Single-row, headers-clickable for sort,
        sorting toggled around the populate loop to dodge Qt
        only-1-row-survives bug.
    _ttl_preview : QPlainTextEdit
        Right-pane read-only monospace TTL view.  No syntax
        highlighter - matches the precedent set by
        ``IndividualManagerWidget``.
    _param_table : _ParameterTable
        Right-pane per-run parameter table.  Hidden behind a
        placeholder when the selected card carries no parameters.
    _placeholder : QLabel
        Stacked over the table area when the query returns zero
        rows.  Tracks the "No runs found for this material" state.
    _summaries : list[CalibrationRunSummary]
        Parallel to table rows (indexed by ``UserRole`` on cell 0).
        Single source of truth for the selection payload.
    """

    run_selected = pyqtSignal(object)  # CalibrationRunSummary
    #: Any change to the selected *set* of rows.  ``run_selected``
    #: carries only the row the cursor landed on, which is enough for
    #: the single-run actions but blind to a Ctrl-click that adds or
    #: removes a row; multi-row consumers (ensemble merge) track this
    #: and read :meth:`selected_summaries`.
    selection_changed = pyqtSignal()

    #: Qt user-data role storing the summary index in column 0 of
    #: each row.  ``UserRole`` survives sorts whereas row-index would
    #: not.
    _SUMMARY_ROLE = Qt.ItemDataRole.UserRole + 1

    def __init__(
        self,
        query_fn: Callable[[str], list[CalibrationRunSummary]],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._query_fn = query_fn
        self._summaries: list[CalibrationRunSummary] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._splitter = QSplitter(Qt.Orientation.Horizontal, self)
        outer.addWidget(self._splitter)

        self._build_left_pane()
        self._build_right_pane()

        # ~60 / 40 split - detail pane is "extra info", table is the
        # primary surface.  Sizes are advisory; QSplitter will
        # respect user drag overrides.
        self._splitter.setStretchFactor(0, 60)
        self._splitter.setStretchFactor(1, 40)
        self._splitter.setSizes([600, 400])

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_left_pane(self) -> None:
        """Build the table + empty-state placeholder, stacked."""
        left = QWidget(self._splitter)
        layout = QVBoxLayout(left)
        layout.setContentsMargins(0, 0, 0, 0)

        self._left_stack = QStackedWidget(left)
        layout.addWidget(self._left_stack)

        # Table view.
        self._table = QTableWidget(0, len(TABLE_COLUMNS), left)
        self._table.setHorizontalHeaderLabels([h for h, _ in TABLE_COLUMNS])
        # The six metrics only compare within a basis; the caveat lives
        # on the headers the user hovers to ask what a column means.
        for header in ("Basis",) + tuple(h for h, _k, _f in METRIC_COLUMNS):
            item = self._table.horizontalHeaderItem(_COLUMN_INDEX[header])
            if item is not None:
                item.setToolTip(_METRIC_TOOLTIP)
        gate_header = self._table.horizontalHeaderItem(_COLUMN_INDEX["Gate"])
        if gate_header is not None:
            gate_header.setToolTip(_GATE_TOOLTIP)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        # Extended, not Single: an ensemble is built by merging several
        # runs, so the launcher needs a multi-row selection.  A plain
        # click still selects exactly one row, which is what every
        # single-run action (Load / Fork / Continue / Delete / Set
        # Active) reads via ``current_summary``; Ctrl / Shift extend it
        # for the merge.
        self._table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self._table.setSortingEnabled(False)
        self._table.horizontalHeader().setStretchLastSection(True)
        # currentCellChanged fires *after* the row index updates;
        # itemSelectionChanged fires before currentRow() is refreshed,
        # which leaves current_summary() reading the stale row.  Same
        # signal choice as ModelBrowserPage for the same reason.
        self._table.currentCellChanged.connect(self._on_current_cell_changed)
        # Multi-row actions need every selection change, not just the
        # ones that move the current cell — a Ctrl-click that deselects
        # a row leaves ``current`` where it was.
        self._table.itemSelectionChanged.connect(self.selection_changed.emit)
        self._left_stack.addWidget(self._table)  # index 0

        # Placeholder shown when query returns empty.
        self._placeholder = QLabel("No runs found for this material.", left)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet("color: gray; font-style: italic;")
        self._left_stack.addWidget(self._placeholder)  # index 1

        self._left_stack.setCurrentIndex(1)
        self._splitter.addWidget(left)

    def _build_right_pane(self) -> None:
        """Build the parameter table + TTL preview stacked vertically.

        Parameters go on top: they are what the user came to compare
        once the run list stopped carrying model-specific columns.
        The TTL preview stays below as the full-provenance fallback.
        """
        right = QWidget(self._splitter)
        layout = QVBoxLayout(right)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Model Parameters"))
        self._param_table = _ParameterTable(right)
        layout.addWidget(self._param_table, stretch=2)

        layout.addWidget(QLabel("Parameter Card (TTL)"))
        self._ttl_preview = QPlainTextEdit(right)
        self._ttl_preview.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.TypeWriter)
        self._ttl_preview.setFont(mono)
        self._ttl_preview.setPlaceholderText(
            "Select a run to preview its parameter card."
        )
        layout.addWidget(self._ttl_preview, stretch=3)

        self._splitter.addWidget(right)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_material(self, material_uri: str) -> None:
        """Repopulate the table for ``material_uri``.

        Calls the injected ``query_fn`` and refills the table.
        Empty results swap the table out for the
        "No runs found for this material" placeholder.  TTL preview
        and log thumbnail are cleared either way.

        Parameters
        ----------
        material_uri : str
            Material URI in any form the ``query_fn`` accepts -
            typically prefixed (``dyn:A356``).
        """
        try:
            summaries = list(self._query_fn(material_uri))
        except Exception:
            logger.exception(
                "query_fn raised for material %s; treating as empty",
                material_uri,
            )
            summaries = []

        self._summaries = summaries
        self._populate_table(summaries)
        self._clear_detail()

        if summaries:
            self._left_stack.setCurrentIndex(0)
            # Auto-select row 0 for a useful default state.
            self._table.setCurrentCell(0, 0)
        else:
            self._left_stack.setCurrentIndex(1)

    def current_summary(self) -> CalibrationRunSummary | None:
        """Return the currently-selected summary, or ``None`` on no selection.

        Public mirror of :meth:`_summary_at` keyed off
        ``self._table.currentRow()`` — safe to call from outside the
        ``currentCellChanged`` slot since the property is settled
        between Qt event-loop iterations.
        """
        return self._summary_at(self._table.currentRow())

    # ------------------------------------------------------------------
    # Table population
    # ------------------------------------------------------------------

    def _populate_table(
        self, summaries: list[CalibrationRunSummary]
    ) -> None:
        """Refill the table.

        Sorting is disabled during the insert loop to dodge Qt
        only-1-row-survives bug when ``insertRow`` triggers a
        resort mid-insert (same trick used by
        :class:`ModelBrowserPage._build_table`).  Sorting is
        re-enabled afterwards so headers stay clickable.
        """
        self._table.setSortingEnabled(False)
        self._table.setRowCount(0)
        for idx, summary in enumerate(summaries):
            row = self._table.rowCount()
            self._table.insertRow(row)
            for col, item in enumerate(self._row_items(summary)):
                if col == 0:
                    item.setData(self._SUMMARY_ROLE, idx)
                self._table.setItem(row, col, item)
        self._table.resizeColumnsToContents()
        # Reset the header sort indicator before re-enabling so Qt
        # does not auto-sort by column 0 the moment sorting flips
        # back on (which would scramble the insertion-order row
        # mapping the user just saw).  Columns stay clickable for
        # sort, but rows render in insertion order until the user
        # explicitly picks a column.
        self._table.horizontalHeader().setSortIndicator(
            -1, Qt.SortOrder.AscendingOrder,
        )
        self._table.setSortingEnabled(True)

    def _row_items(
        self, summary: CalibrationRunSummary
    ) -> list[QTableWidgetItem]:
        """Build the column items for one summary, in :data:`TABLE_COLUMNS` order.

        Numeric columns use :class:`NumericTableItem` so header
        sorts compare floats instead of strings.  ``None`` /
        missing-key values render as em-dash and sort to the end.
        Every column here is model-agnostic — the run's own parameter
        values live in the detail pane, not in this table.
        """
        metrics = summary.metrics or {}
        type_label = "Ensemble" if summary.is_ensemble else "Single"
        active_glyph = ACTIVE_GLYPH if summary.is_active else INACTIVE_GLYPH

        # Truncate ISO-ish timestamps to the date prefix when long
        # ("2026-05-22T14:33:01" -> "2026-05-22").  Anything < 11
        # chars passes through untouched.
        ts = summary.timestamp or ""
        ts_display = ts[:10] if len(ts) > 10 else ts

        gate = metrics.get("surface_gate")
        gate_text = (
            GATE_PASS if gate == 1.0
            else GATE_FAIL if gate == 0.0
            else "—"
        )

        items: list[QTableWidgetItem] = [
            QTableWidgetItem(summary.run_name),
            QTableWidgetItem(summary.model_label or "—"),
            QTableWidgetItem(summary.method),
            QTableWidgetItem(type_label),
            NumericTableItem(str(summary.n_seeds), float(summary.n_seeds)),
            QTableWidgetItem(summary.metric_basis or "—"),
            QTableWidgetItem(gate_text),
        ]
        items += [
            self._metric_item(metrics.get(key), fmt)
            for _header, key, fmt in METRIC_COLUMNS
        ]
        items += [
            NumericTableItem(str(summary.n_tests), float(summary.n_tests)),
            QTableWidgetItem(active_glyph),
            QTableWidgetItem(ts_display),
        ]
        # Centre the Active glyph and the Gate verdict for visual scan.
        items[_COLUMN_INDEX["Active"]].setTextAlignment(
            Qt.AlignmentFlag.AlignCenter,
        )
        items[_COLUMN_INDEX["Gate"]].setTextAlignment(
            Qt.AlignmentFlag.AlignCenter,
        )
        return items

    @staticmethod
    def _metric_item(value: float | None, fmt: str) -> NumericTableItem:
        """Format one DQV metric cell - em-dash when missing.

        ``fmt`` comes from :data:`METRIC_COLUMNS`, which mirrors the
        per-test table's specs, so the same metric prints with the
        same precision here and inside the wizard.
        """
        if value is None:
            return NumericTableItem("—", None)
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return NumericTableItem(str(value), None)
        return NumericTableItem(fmt.format(numeric), numeric)

    # ------------------------------------------------------------------
    # Selection / detail population
    # ------------------------------------------------------------------

    def _on_current_cell_changed(
        self,
        current_row: int,
        current_col: int,
        previous_row: int,
        previous_col: int,
    ) -> None:
        """Repopulate detail pane and emit :attr:`run_selected`.

        ``currentCellChanged`` fires for row *and* column moves;
        column-only moves don't change the active summary so they're
        ignored.  The first time the table populates, Qt fires this
        with ``previous_row == -1`` — let that through so the
        auto-row-0 selection still propagates downstream.

        Reads the row index from the ``current_row`` slot argument
        rather than ``self._table.currentRow()`` — at this point in
        Qt's event ordering the property is not yet refreshed and
        the latter would return the stale (pre-change) row.
        """
        if current_row < 0:
            self._clear_detail()
            return
        if current_row == previous_row and previous_row >= 0:
            return  # column-only move, nothing for the detail pane
        summary = self._summary_at(current_row)
        if summary is None:
            self._clear_detail()
            return
        self._populate_detail(summary)
        self.run_selected.emit(summary)

    def selected_summaries(self) -> list[CalibrationRunSummary]:
        """Every selected run, in table order.

        The multi-row counterpart to the ``run_selected`` signal, which
        only ever carries the row the cursor landed on.  Ensemble
        merging is the consumer: it needs the whole selection, and the
        order it returns is the order the members are listed on the
        ensemble card.

        Returns
        -------
        list[CalibrationRunSummary]
            Empty when nothing is selected. A single-row selection
            returns one entry, so callers that only handle one run can
            use this too.
        """
        rows = sorted({idx.row() for idx in self._table.selectedIndexes()})
        return [s for s in (self._summary_at(r) for r in rows) if s is not None]

    def _summary_at(self, row: int) -> CalibrationRunSummary | None:
        """Resolve the summary for the row using the column-0 user-role index."""
        if row < 0:
            return None
        item = self._table.item(row, 0)
        if item is None:
            return None
        idx = item.data(self._SUMMARY_ROLE)
        if idx is None or idx >= len(self._summaries):
            return None
        return self._summaries[idx]

    def _populate_detail(self, summary: CalibrationRunSummary) -> None:
        """Load the parameter table + card TTL for ``summary``."""
        self._param_table.show_params(
            summary.jc_params or {},
            summary.param_uncertainty,
            summary.param_units,
            summary.model_label,
        )

        # Writer emits ``<run_name>_parameter_card.ttl`` (e.g.
        # ``PINN_A356_005_parameter_card.ttl``); match by glob so
        # the launcher stays agnostic to the run-name slug rule.
        run_dir = Path(summary.run_dir)
        ttl_matches = sorted(run_dir.glob("*_parameter_card.ttl"))
        if ttl_matches:
            ttl_path = ttl_matches[0]
            try:
                self._ttl_preview.setPlainText(
                    ttl_path.read_text(encoding="utf-8")
                )
            except OSError as exc:
                logger.debug("Cannot read TTL %s: %s", ttl_path, exc)
                self._ttl_preview.setPlainText(
                    f"# Could not read {ttl_path.name}: {exc}"
                )
        else:
            self._ttl_preview.setPlainText(
                f"# *_parameter_card.ttl not found under {run_dir}"
            )

    def _clear_detail(self) -> None:
        """Wipe the parameter table + TTL preview back to their empty states."""
        self._ttl_preview.clear()
        self._param_table.show_placeholder("Select a run to see its parameters.")
"""
Wizard page 6 — multi-criterion pulse alignment for equilibrium.

Role
----
Runs the platform's one shift search,
:func:`dynamat.mechanical.shpb.pipeline.search_shifts` (the two-pass
seeded ensemble of :class:`PulseAligner`, the headless service's search
too), over the operator's bounds to find the reflected / transmitted
shift values: a weighted fitness decided by the toe and equilibrium-timing
terms, with FBC (force balance), CCC (concordance correlation), SRCV
(strain rate coefficient of variation) and NRMSE (normalised RMSE) as
tie-breaks — the weights live on the ``dyn:AlignmentParams`` form; the
gauges' volts-to-strain factors put the pulses in strain for the
timing terms. Outputs the
aligned pulse arrays to :attr:`state.aligned_pulses` and the time
vector to :attr:`state.time_vector`.

The requested pass-1 box is two corridor widgets under the form (the
catalog editor's :class:`BoundsQuantityValueWidget`, in samples, lower <
upper).  Below it the operator's shifts (2026-10-19): a checkbox and one
spinbox per shift.  Checked, they are applied over the search's
(computed) shifts, which are still searched and recorded: each operator
shift that differs is stored beside its computed one (``dc:source
"User"``, ``prov:wasDerivedFrom`` it), one equal to it is stored once, as
computed; the computed pair is shown beside them.  A loaded record's
operator shifts open checked; unchecking (or typing the computed values)
accepts the method's shifts.  A re-run keeps the operator's shifts (a
reopened record must re-run, as its replay).  A new analysis
opens on the headless service's automatic box
(:func:`~dynamat.mechanical.shpb.pipeline.automatic_search_box`: around
the v2 rules' shift pair, region ``toe``, else around the geometric
pair, ``geometric``; widened once when pass 1 sits on a bound); a box
the operator edits is ``given`` (searched as typed, a bound hit is an
ask); a loaded record's box keeps its stored region.  The detection
parameters are not lent from the session as the CLI lends them (an
intended difference for a new analysis: the detection page opens on
the ontology defaults).

A re-run on a loaded record whose search inputs (box, weights,
k-linear) the operator left unchanged is the replay: one seeded search
on the stored choice's box and seed, the stored shifts exactly, as the
headless service replays an edit; a replay that reproduces the stored
search keeps its record (passes, uncertainties).  Once a search input
changes, the run is the ensemble on the form's inputs, as for a new
analysis.  :func:`dynamat.mechanical.shpb.pipeline.search_mode` is that
rule and :func:`~dynamat.mechanical.shpb.pipeline.align_shifts` its
execution, for both; they compare the form with
``state.loaded_alignment_form_data`` and replay
``state.loaded_shift_search`` (the record as the loader read it).  The
results and the search land on ``state.shift_search``; the page graph
is :func:`~dynamat.mechanical.shpb.io.record_writer.alignment_graph`,
the headless writer's.  A weight the loaded record does not carry is
shown at the value it was aligned with
(:func:`~dynamat.mechanical.shpb.pipeline.absent_weights`), not the
current default.

**The response end** (2026-12-10): ``dyn:hasResponseEndIndex``, in the
form's first group after Front Threshold, is the operator's end of the
specimen response, an exclusive sample index on the incident segment
(0, shown "full segment": none).  Set after a run, it shows as a line on
both plots with its time after t = 0 under the form; the pages after this
one show and evaluate the response up to it, while ``processed/`` keeps
the whole segment.  It moves with the windows and shifts; a change of the
shifts after it was set is flagged (log and status) for a second look, an
alignment in another segment length clears it
(:func:`~dynamat.mechanical.shpb.pipeline._finish_alignment`;
``dyn:hasCenteredSegmentPoints``, the length of the last alignment and
the frame the end belongs to, is kept on the state, not on the form).  Next refuses an end before t = 0 or past the
segment (:func:`~dynamat.mechanical.shpb.pipeline.response_end_problem`).
Hidden on an elastic bar-on-bar test.

Ontology Terms
--------------
- ``dyn:AlignmentParams`` — class targeted by the form
- ``dyn:hasToeWeight`` / ``dyn:hasTimingWeight`` — the deciding
  fitness terms (T's toe on the incident's; the crossing times of
  T + R against the incident); ``dyn:hasFBCWeight`` /
  ``dyn:hasCCCWeight`` / ``dyn:hasSRCVWeight`` / ``dyn:hasNRMSEWeight``
  — the equilibrium tie-breaks; ``dyn:hasRampMatchWeight`` /
  ``dyn:hasInitialLinearityWeight`` — the operator's criterion as shape,
  0 (off) by default.  Read by
  :func:`dynamat.mechanical.shpb.pipeline.alignment_weights`
- ``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift`` — the
  requested box (corridors on ``dyn:AlignmentParams``) and the shifts on
  the test: ``"Computed"`` from the ``dyn:ShiftSearchActivity``, and the
  operator's (``"User"``) beside it when set and different
- ``dyn:hasShiftSearchRegion`` — ``dyn:ToeSearchRegion`` /
  ``dyn:GivenSearchRegion`` (or the loaded record's)
- ``dyn:hasFrontThreshold`` — user-tuned fraction of peak
  |incident| that defines t=0; read from the form by
  :meth:`_get_front_threshold`; an operator value pair (the ontology
  default computed, the form's value the operator's when it differs)
- ``dyn:hasFrontIndex`` — the resulting t=0 sample index
- ``dyn:hasResponseEndIndex`` — the operator's end of the response
  (:mod:`~dynamat.mechanical.shpb.io.response_end`)
- ``dyn:hasCenteredSegmentPoints`` — the segment length of the last
  alignment (set by the pipeline, not a form field), the frame of the
  response end
- ``dyn:ShiftSearchActivity`` — the search, its passes and chosen run
  (the last pass's box and the run's seed replay the shifts)

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` — supplies
  :class:`PulseAligner` (scoring region, the ensemble)
- :mod:`dynamat.mechanical.shpb.pipeline` — supplies
  :func:`align_shifts`, :func:`search_mode`, :func:`automatic_search_box`,
  :func:`alignment_weights`, :func:`absent_weights`
- :mod:`dynamat.mechanical.shpb.io.shift_search` — the box in form data
  (:func:`box_dict`, :func:`box_of`), the region individuals
- :mod:`dynamat.mechanical.shpb.io.record_writer` — supplies
  :func:`alignment_graph`, the page graph
- :mod:`dynamat.ontology.query` — supplies
  :func:`extract_numeric_value` for QV-aware specimen / equipment
  property reads
"""

import logging
from typing import Optional, Dict

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QGridLayout, QTabWidget, QWidget,
    QPlainTextEdit, QFormLayout, QCheckBox, QSpinBox,
)

from PyQt6.QtGui import QFont
from rdflib import Graph

from .base_page import BaseSHPBPage
from ...shared.components import SignalSpec, multi_signal_specs
from ......mechanical.shpb.core.pulse_alignment import (
    PulseAligner,
    DEFAULT_FRONT_THRESHOLD,
    DEFAULT_SEARCH_SEED,
)
from ......mechanical.shpb.io import shift_search as SS
from ......mechanical.shpb.io.record_writer import alignment_graph
from ......mechanical.shpb.io import operator_values as OV
from ......mechanical.shpb.io import response_end as RE
from ......mechanical.shpb.io.record_writer import active_pulses
from ......mechanical.shpb.pipeline import (
    absent_weights, alignment_weights, align_shifts, apply_stored_shifts, automatic_search_box,
    computed_settings, form_number, note_operator_setting, response_end, response_end_problem,
    search_mode,
)
from ......ontology.query import extract_numeric_value
from .....builders.customizable_form_builder import CustomizableFormBuilder
from ....base.bounds_quantity_value_widget import BoundsQuantityValueWidget

logger = logging.getLogger(__name__)

from ..constants import DYN_NS

#: Range of the box spinboxes (samples): the ensemble never searches past
#: half a segment (+/- 12500 at the default 25000 points).
_BOX_LIMIT: float = 1e6


class _TextWidgetLogHandler(logging.Handler):
    """Logging handler that appends records to a QPlainTextEdit widget."""

    def __init__(self, widget: QPlainTextEdit) -> None:
        super().__init__()
        self._widget = widget
        self.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._widget.appendPlainText(self.format(record))
        except Exception:
            self.handleError(record)


class AlignmentPage(BaseSHPBPage):
    # KG-bridge slot declarations. Reads segmentation output + bar
    # properties (wave speed, length); writes the AlignmentParams sub-
    # instance link plus the resulting shift values on the test instance.
    REQUIRES: tuple[str, ...] = (
        "dyn:hasSegmentationParams",
        "dyn:hasIncidentBar",
        "dyn:hasTransmissionBar",
    )
    PROVIDES: tuple[str, ...] = (
        "dyn:hasAlignmentParams",
    )

    """Pulse alignment page for SHPB analysis.

    Features:
    - Configure alignment weights
    - Set k_linear parameter
    - Define search bounds for shifts
    - Visualize aligned pulses and equilibrium
    """

    _state_form_field = 'alignment_form_data'

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Align Pulses")
        self.setSubTitle("Optimize pulse alignment for stress equilibrium.")

        self.plot_tabs: Optional[QTabWidget] = None
        self.log_display: Optional[QPlainTextEdit] = None

        # Ontology-driven form
        self.form_builder = CustomizableFormBuilder(ontology_manager)
        self._form_widget: Optional[QWidget] = None
        # The requested search box: one corridor widget per shift, the
        # automatic box proposed for a new analysis and its region word.
        self._box_widgets: Dict[str, BoundsQuantityValueWidget] = {}
        self._box_labels: Dict[str, QLabel] = {}
        self._proposed_box: Optional[tuple] = None
        self._proposed_region: Optional[str] = None
        self._region_label: Optional[QLabel] = None
        # The operator's shifts, applied over the search's (computed) ones.
        self._override_check: Optional[QCheckBox] = None
        self._override_spins: Dict[str, QSpinBox] = {}
        self._override_labels: Dict[str, QLabel] = {}
        self._computed_label: Optional[QLabel] = None
        # The operator's response end: its field, the line under the form,
        # and the applied shifts it was set (or loaded) with, to flag a change.
        self._end_spin: Optional[QSpinBox] = None
        self._end_label: Optional[QLabel] = None
        self._end_shifts: Optional[tuple] = None

    def _setup_ui(self) -> None:
        """Setup page UI with ontology-driven form."""
        layout = self._create_base_layout()

        # Create splitter with left params / right plot panels
        splitter, params_layout, plot_layout = self._create_splitter_layout()

        # Left: Parameters (ontology-driven form)
        ALIGNMENT_CLASS = f"{DYN_NS}AlignmentParams"
        self._form_widget = self.form_builder.build_form(
            ALIGNMENT_CLASS, parent=None
        )
        params_layout.addWidget(self._form_widget)

        # The response end (a form field): 0 reads "full segment"; under the
        # form, where it falls in time.
        end_field = self._form_widget.form_fields.get(RE.RESPONSE_END)
        if end_field is not None and isinstance(end_field.widget, QSpinBox):
            self._end_spin = end_field.widget
            self._end_spin.setSpecialValueText("full segment")
            self._end_spin.setSingleStep(100)
            self._end_spin.setToolTip(
                "Where the specimen response ends: a sample on the incident segment (the aligned "
                "frame; exclusive). The pages after this one show and evaluate the response up to "
                "it; the processed files keep the whole segment. 0: the whole segment.")
            self._end_spin.valueChanged.connect(self._on_response_end_changed)
        self._end_label = QLabel("Response end: full segment")
        self._end_label.setStyleSheet("color: gray; font-size: 10px;")
        params_layout.addWidget(self._end_label)

        # The requested pass-1 search box (dyn:hasTransmittedShift /
        # dyn:hasReflectedShift corridors), built here: the properties carry
        # no gui: annotations (they are also the test's results).
        box_group = QGroupBox("Shift Search Box (samples)")
        box_layout = QFormLayout(box_group)
        for axis, label in (("transmitted", "Transmitted"), ("reflected", "Reflected")):
            widget = BoundsQuantityValueWidget(
                property_uri=SS.SHIFT_PROPERTIES[axis], quantity_kind=SS.DIMENSIONLESS,
            )
            widget.setRange(-_BOX_LIMIT, _BOX_LIMIT)
            widget.setDecimals(0)
            widget.setSingleStep(10)
            widget.setToolTip(
                f"Pass-1 search box of the {axis} shift (lower < upper, samples); "
                f"to set the shift, use the operator's shifts below"
            )
            self._box_widgets[axis] = widget
            self._box_labels[axis] = QLabel(label)
            box_layout.addRow(self._box_labels[axis], widget)
        self._region_label = QLabel("Region: --")
        self._region_label.setStyleSheet("color: gray; font-size: 10px;")
        box_layout.addRow(self._region_label)
        params_layout.addWidget(box_group)

        # The operator's shifts (an operator value outweighs a computed one):
        # applied over the search's, which are still searched and recorded.
        override_group = QGroupBox("Operator Shifts (samples)")
        override_layout = QFormLayout(override_group)
        self._override_check = QCheckBox("Apply these over the computed shifts")
        self._override_check.setToolTip(
            "Checked: the shifts below are the operator's, applied and recorded beside the "
            "search's (computed) shifts.  Unchecked, or equal to the computed shifts: the "
            "computed shifts alone.")
        override_layout.addRow(self._override_check)
        for axis, label in (("transmitted", "Transmitted"), ("reflected", "Reflected")):
            spin = QSpinBox()
            spin.setRange(-int(_BOX_LIMIT), int(_BOX_LIMIT))
            spin.setEnabled(False)
            self._override_spins[axis] = spin
            self._override_labels[axis] = QLabel(label)
            override_layout.addRow(self._override_labels[axis], spin)
            spin.valueChanged.connect(self._apply_operator_shifts)
        self._computed_label = QLabel("Computed: --")
        self._computed_label.setStyleSheet("color: gray; font-size: 10px;")
        override_layout.addRow(self._computed_label)
        self._override_check.toggled.connect(self._on_override_toggled)
        params_layout.addWidget(override_group)

        # "Linear Region" display label (not persisted, display-only)
        self.linear_label = QLabel("Linear Region: --")
        self.linear_label.setStyleSheet("color: gray; font-size: 10px;")
        params_layout.addWidget(self.linear_label)

        # Align button
        align_btn = QPushButton("Run Alignment")
        align_btn.clicked.connect(self._run_alignment)
        params_layout.addWidget(align_btn)

        # Log / results display — fills remaining left-panel space
        self.log_display = QPlainTextEdit()
        self.log_display.setReadOnly(True)
        self.log_display.setPlaceholderText(
            "Alignment log and results will appear here after running alignment."
        )
        log_font = QFont("Courier New", 8)
        self.log_display.setFont(log_font)
        self.log_display.setMinimumHeight(80)
        params_layout.addWidget(self.log_display, 1)  # stretch=1

        # Right: Plots
        self.plot_tabs = QTabWidget()

        # Aligned pulses plot
        self.aligned_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Aligned Pulses"
        )

        # Equilibrium plot
        self.equilibrium_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Equilibrium Check"
        )

        plot_layout.addWidget(self.plot_tabs)

        layout.addWidget(splitter)
        self._add_status_area()

    def _on_page_ready(self) -> None:
        # Repopulate the form first so a re-opened analysis shows the
        # parameters the alignment actually ran with — most importantly
        # hasFrontThreshold, which is now an input and would otherwise
        # silently revert to the ontology default.
        self._restore_params()
        self._propose_box()
        self._show_operator_shifts()
        self._configure_response_end()
        if self.state.has_aligned_pulses():
            self._update_results_display()
            self._restore_log_display()
            self._update_plots()

    def _clear_display(self) -> None:
        """Reset linear label, log display, and plots."""
        self.linear_label.setText("Linear Region: --")
        if self.log_display is not None:
            self.log_display.clear()
        if self.aligned_plot:
            self.aligned_plot.clear()
            self.aligned_plot.refresh()
        if self.equilibrium_plot:
            self.equilibrium_plot.clear()
            self.equilibrium_plot.refresh()

    def validatePage(self) -> bool:
        """Validate before allowing Next."""
        if not self.state.has_aligned_pulses():
            self.show_warning(
                "Alignment Required",
                "Please run alignment before continuing."
            )
            return False

        # Save parameters (the t = 0 threshold: the operator's when it
        # differs from the computed one)
        self._save_params()
        problem = response_end_problem(self.state)
        if problem:
            self.show_warning("Response End", f"{problem}. Set it after t = 0 and inside the segment, "
                                              f"or to 0 (the whole segment).")
            return False
        note_operator_setting(
            self.state, OV.FRONT_THRESHOLD, (self.state.alignment_form_data or {}).get(OV.FRONT_THRESHOLD),
            computed_settings(self.state, self.ontology_manager, active_pulses(self.state)))

        # Record the page's RDF contribution; SHACL validation runs at
        # write-time on the merged final graph (export page).
        page_graph = self._build_page_graph()
        if page_graph is not None:
            self._record_page_graph(page_graph, page_key="alignment")

        return True

    def _build_page_graph(self) -> Optional[Graph]:
        """The page's contribution to the record: the headless writer's alignment graph.

        :func:`~dynamat.mechanical.shpb.io.record_writer.alignment_graph`:
        the ``dyn:AlignmentParams`` inputs with the requested box and
        region, the shifts and front index on the test, and the
        ``dyn:ShiftSearchActivity`` from ``state.shift_search``.

        Returns:
            The graph, or None on error.
        """
        if not self.state.alignment_form_data:
            return None

        try:
            return alignment_graph(
                self.state, writer=self._instance_writer, ontology_manager=self.ontology_manager,
            )
        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    def _restore_params(self) -> None:
        """Restore the form from state, every weight shown at the value the search reads.

        A weight the form data lacks (a record aligned before the term
        existed) is filled with its legacy value
        (:func:`~dynamat.mechanical.shpb.pipeline.absent_weights`), so the
        form shows, and a re-run replays with, the record's fitness rather
        than the widgets' current defaults.

        See Also
        --------
        BaseWizardPage._restore_params
        """
        data = self.state.alignment_form_data
        if data:
            # A restore is not the operator's edit of the response end.
            if self._end_spin is not None:
                self._end_spin.blockSignals(True)
            try:
                self.form_builder.set_form_data(self._form_widget, {**absent_weights(data), **data})
            finally:
                if self._end_spin is not None:
                    self._end_spin.blockSignals(False)
        self._show_end(RE.response_end_of(data))
        self._show_box(data or {})

    def _save_params(self) -> None:
        """Save parameters from ontology form to state as form-data dict.

        Merges widget values with the values the form does not hold: the
        box and region the last run searched (set by :meth:`_run_alignment`,
        so the record's box is the one its search used).  The response end
        is the field's alone (0, "full segment": none, never the state's
        older value), the segment length the alignment's
        (:meth:`_with_alignment_frame`).
        """
        form_data = self._with_alignment_frame(self.form_builder.get_form_data(self._form_widget))
        # Preserve computed values already in state that the form may not capture
        if self.state.alignment_form_data:
            for key, value in self.state.alignment_form_data.items():
                if key not in form_data and key != RE.RESPONSE_END and value is not None:
                    form_data[key] = value
        self.state.alignment_form_data = form_data

    def _with_alignment_frame(self, form_data: Dict) -> Dict:
        """*form_data* with the field values the page owns: the response end (none at 0) and the frame.

        ``dyn:hasCenteredSegmentPoints`` is the segment length of the last
        alignment (``state.alignment_form_data``; the loaded record's
        before a run; not a form field): it is the frame the response end
        was set in, which an alignment in another length clears.
        """
        form_data = dict(form_data)
        if RE.response_end_of(form_data) is None:
            form_data.pop(RE.RESPONSE_END, None)
        frame = (self.state.alignment_form_data or {}).get(RE.SEGMENT_POINTS_COPY)
        if frame is None:
            form_data.pop(RE.SEGMENT_POINTS_COPY, None)
        else:
            form_data[RE.SEGMENT_POINTS_COPY] = frame
        return form_data

    # ------------------------------------------------------------------ #
    #  The response end                                                    #
    # ------------------------------------------------------------------ #

    def _configure_response_end(self) -> None:
        """Hide the field on an elastic test; remember the shifts a loaded end was set with."""
        field = self._form_widget.form_fields.get(RE.RESPONSE_END) if self._form_widget else None
        if field is not None:
            for widget in (field.widget, field.label_widget):
                if widget is not None:
                    widget.setVisible(not self.state.is_elastic)
        if self._end_label is not None:
            self._end_label.setVisible(not self.state.is_elastic)
        # The shifts an end on the state was set with: the record's for a
        # loaded end, kept across visits; none without an end.
        if response_end(self.state) is None:
            self._end_shifts = None
        elif self._end_shifts is None:
            search = self.state.loaded_shift_search or self.state.shift_search
            self._end_shifts = tuple(search.applied) if search is not None else None

    def _show_end(self, end: Optional[int]) -> None:
        """Put *end* in the field (0: none) without counting it as the operator's edit."""
        if self._end_spin is None:
            return
        self._end_spin.blockSignals(True)
        self._end_spin.setValue(int(end or 0))
        self._end_spin.blockSignals(False)
        self._show_end_label()

    def _field_end(self) -> Optional[int]:
        """The end the field holds (``None``: the whole segment)."""
        if self._end_spin is None:
            return None
        return RE.response_end_of({RE.RESPONSE_END: self._end_spin.value()})

    def _on_response_end_changed(self, _value: int) -> None:
        """The operator moved the end: into the state, the plots redrawn, the shifts it is set at kept.

        An end typed here is set in the segment on screen, so its frame is
        that segment's length, not a loaded record's stored
        ``dyn:hasCenteredSegmentPoints`` (records exported before 2026-12-10
        can store the form's stale 15000 beside a 25000-point segment: the
        next run would clear the end as set in another length).
        """
        data = dict(self.state.alignment_form_data or {})
        end = self._field_end()
        if end is None:
            data.pop(RE.RESPONSE_END, None)
        else:
            data[RE.RESPONSE_END] = end
            incident = (self.state.segmented_pulses or {}).get("incident")
            if incident is not None:
                data[RE.SEGMENT_POINTS_COPY] = int(len(incident))
        self.state.alignment_form_data = data
        search = self.state.shift_search
        self._end_shifts = tuple(search.applied) if search is not None and end is not None else None
        self._show_end_label()
        self._update_plots()

    def _show_end_label(self) -> None:
        """Under the form: where the end falls in time after t = 0, or why it cannot be used."""
        if self._end_label is None:
            return
        end = self._field_end()
        if end is None:
            self._end_label.setText("Response end: full segment")
            self._end_label.setStyleSheet("color: gray; font-size: 10px;")
            return
        time = self.state.time_vector
        problem = response_end_problem(self.state) if self.state.has_aligned_pulses() else None
        if problem:
            self._end_label.setText(f"Response end: {problem}")
            self._end_label.setStyleSheet("color: #c06000; font-size: 10px;")
        elif time is not None and end < len(time):
            self._end_label.setText(f"Response end: sample {end} of {len(time)}, "
                                    f"t = {float(time[end]) * 1e3:.1f} us after t = 0")
            self._end_label.setStyleSheet("color: #6a3d9a; font-size: 10px;")
        else:
            self._end_label.setText(f"Response end: sample {end}")
            self._end_label.setStyleSheet("color: gray; font-size: 10px;")

    def _after_alignment(self, end_before: Optional[int]) -> None:
        """After an alignment: tell the operator when it cleared the end or moved the shifts under it."""
        end_after = response_end(self.state)
        if end_before is not None and end_after is None:
            self._show_end(None)
            self._end_shifts = None
            message = (f"The response end ({end_before}) was set in another segment length and was "
                       f"cleared: set it again on this segment")
            self._append_log(f"\nNOTE: {message}")
            self.set_status(message, is_error=True)
            return
        search = self.state.shift_search
        if end_after is not None and search is not None and self._end_shifts is not None \
                and tuple(search.applied) != self._end_shifts:
            message = (f"The shifts changed since the response end was set (T, R "
                       f"{self._end_shifts} -> {tuple(search.applied)}): check that sample {end_after} "
                       f"still marks the end you want")
            self._append_log(f"\nNOTE: {message}")
            self.set_status(message, is_error=True)
        self._show_end_label()

    def _show_operator_shifts(self) -> None:
        """Fill the operator's shift row from ``state.shift_search`` (a loaded record's operator shifts open checked)."""
        if self._override_check is None:
            return
        for axis in self._override_spins:
            visible = axis in self._axes()
            self._override_spins[axis].setVisible(visible)
            self._override_labels[axis].setVisible(visible)
        search = self.state.shift_search
        user_t, user_r = SS.user_shifts(search, is_elastic=self.state.is_elastic)
        with_user = user_t is not None or user_r is not None
        for axis, value, computed in (("transmitted", user_t, search.shift_t if search else None),
                                      ("reflected", user_r, search.shift_r if search else None)):
            shown = value if value is not None else computed
            if shown is not None:
                self._override_spins[axis].blockSignals(True)
                self._override_spins[axis].setValue(int(shown))
                self._override_spins[axis].blockSignals(False)
        self._override_check.blockSignals(True)
        self._override_check.setChecked(with_user)
        self._override_check.blockSignals(False)
        for spin in self._override_spins.values():
            spin.setEnabled(with_user)
        self._show_computed()

    def _show_computed(self) -> None:
        """Show the search's (computed) pair beside the operator's."""
        search = self.state.shift_search
        if self._computed_label is None:
            return
        if search is None or "Computed" not in (search.source_t, search.source_r):
            self._computed_label.setText("Computed: --")
            return
        self._computed_label.setText(
            f"Computed: T {search.shift_t:+d}" + ("" if self.state.is_elastic else f", R {search.shift_r:+d}"))

    def _operator_shifts(self) -> tuple:
        """``(T, R)`` the operator's row holds (``(None, None)``: unchecked)."""
        if self._override_check is None or not self._override_check.isChecked():
            return None, None
        t = int(self._override_spins["transmitted"].value())
        r = None if self.state.is_elastic else int(self._override_spins["reflected"].value())
        return t, r

    def _on_override_toggled(self, checked: bool) -> None:
        for spin in self._override_spins.values():
            spin.setEnabled(checked)
        self._apply_operator_shifts()

    def _apply_operator_shifts(self) -> None:
        """Set the operator's shifts over the computed ones and re-apply the pair (after a run)."""
        search = self.state.shift_search
        if search is None or not self.state.segmented_pulses:
            return
        user_t, user_r = self._operator_shifts()
        self.state.shift_search = SS.with_overrides(search, user_t, user_r, is_elastic=self.state.is_elastic)
        end_before = response_end(self.state)
        try:
            apply_stored_shifts(self.state, (self.state.sampling_interval or 1.0) * 1e-3)
        except (ValueError, KeyError) as exc:
            self.logger.debug(f"Operator shifts not applied yet: {exc}")
            return
        self._after_alignment(end_before)
        self._update_results_display()
        self._update_plots()

    def _append_log(self, message: str) -> None:
        """Append a line to the log display."""
        if self.log_display is not None:
            self.log_display.appendPlainText(message)

    def _axes(self) -> tuple:
        """The searched shifts: the transmitted one, and the reflected one on a specimen test."""
        return ("transmitted",) if self.state.is_elastic else ("transmitted", "reflected")

    def _show_box(self, data: Dict) -> None:
        """Set the box widgets from *data*'s requested box and show its region."""
        for axis, widget in self._box_widgets.items():
            visible = axis in self._axes()
            widget.setVisible(visible)
            self._box_labels[axis].setVisible(visible)
            box = SS.box_of(data, axis)
            if box is not None:
                widget.setLowerBound(float(box[0]))
                widget.setUpperBound(float(box[1]))
        if self._region_label is not None:
            word = SS.region_word(data)
            self._region_label.setText(f"Region: {word}" if word else "Region: --")

    def _widget_box(self, axis: str) -> tuple:
        """``(lower, upper)`` the *axis* box widget holds, in whole samples."""
        widget = self._box_widgets[axis]
        return int(round(widget.getLowerBound())), int(round(widget.getUpperBound()))

    def _propose_box(self) -> None:
        """Open a new analysis on the headless service's automatic box.

        Only when the state holds no box (no loaded record, no earlier
        run): :func:`~dynamat.mechanical.shpb.pipeline.automatic_search_box`,
        the rule the CLI applies (the box around the v2 rules' shift pair,
        else around the geometric pair), shown in the box inputs.  Run
        untouched, it is searched as the CLI searches it (widened once,
        recorded with its region); edited, it is the operator's box.
        Without either (no gauge factors, no geometry) the operator types
        the box.
        """
        self._proposed_box = None
        self._proposed_region = None
        if SS.box_of(self.state.alignment_form_data, "transmitted") is not None:
            return
        try:
            auto = automatic_search_box(self.state, self.ontology_manager)
        except Exception as exc:  # the proposal is a convenience; a failure leaves the box to the operator
            self.logger.debug(f"No automatic search box: {exc}")
            auto = None
        if auto is None:
            if self._region_label is not None:
                self._region_label.setText("Region: no automatic box (type one)")
            return
        region, bounds_t, bounds_r, _ = auto
        self._proposed_box = (tuple(bounds_t), tuple(bounds_r))
        self._proposed_region = region
        data = {SS.TRANSMITTED_SHIFT: SS.box_dict(*bounds_t), SS.SHIFT_SEARCH_REGION: SS.REGION_INDIVIDUALS[region]}
        if not self.state.is_elastic:
            data[SS.REFLECTED_SHIFT] = SS.box_dict(*bounds_r)
        self._show_box(data)

    def _restore_log_display(self) -> None:
        """Repopulate log display from saved state when re-entering the page."""
        search = self.state.shift_search
        if not self.state.alignment_form_data or self.log_display is None or search is None:
            return

        d = self.state.alignment_form_data
        front_idx = search.front_index
        k_linear = d.get(f"{DYN_NS}hasKLinear", 0.35)

        (shift_t, shift_r), (source_t, source_r) = search.applied, search.applied_sources
        lines = ["=== Previous Alignment Results ===",
                 f"Transmitted shift: {shift_t:+d} samples ({source_t})"]
        if not self.state.is_elastic:
            lines.append(f"Reflected shift:   {shift_r:+d} samples ({source_r})")
        if search.overridden:
            lines.append(f"Computed shifts:   T {search.shift_t:+d}"
                         + ("" if self.state.is_elastic else f", R {search.shift_r:+d}"))
        if search.method:
            lines.append(f"Search:            {search.method}, chosen seed {search.seed}")

        incident = (self.state.aligned_pulses or {}).get('incident')
        if front_idx is not None and incident is not None:
            start, end = PulseAligner.scoring_region(incident, float(k_linear))
            lines += [f"Front index:       {int(front_idx)}",
                      f"Scoring region:    [{start}, {end}] ({end - start} samples)"]

        self.log_display.setPlainText("\n".join(lines))

    def _get_front_threshold(self, form_data: Dict) -> float:
        """Read the t=0 front threshold from form data.

        Absent (a TTL written while the field was read-only, or a
        cleared widget) falls back to
        :data:`~dynamat.mechanical.shpb.core.pulse_alignment.DEFAULT_FRONT_THRESHOLD`,
        which is the value such tests were actually processed with.

        Parameters
        ----------
        form_data : dict
            Property-URI keyed form data for ``dyn:AlignmentParams``.

        Returns
        -------
        float
            Fraction of peak |incident| that defines t=0.
        """
        value = form_number(form_data, "hasFrontThreshold")
        return DEFAULT_FRONT_THRESHOLD if value is None else float(value)

    def _run_alignment(self) -> None:
        """Run pulse alignment optimization."""
        self.show_progress()
        self.set_status("Running alignment optimization...")

        if self.log_display is not None:
            self.log_display.clear()
        self._append_log("Starting pulse alignment optimization...")

        try:
            # Get parameters from form
            form_data = self.form_builder.get_form_data(self._form_widget)

            k_linear = form_data.get(f"{DYN_NS}hasKLinear", 0.35)
            front_thresh = self._get_front_threshold(form_data)
            # The eight fitness weights (absent: the pre-2026-10-15 value).
            weights = alignment_weights(form_data)
            # The requested box (the widgets) and where it came from: the
            # proposed automatic box untouched -> toe (may widen); the loaded
            # record's box untouched -> its stored region; else given.
            search_bounds_t = self._widget_box("transmitted")
            search_bounds_r = (0, 0) if self.state.is_elastic else self._widget_box("reflected")
            for axis, box in zip(self._axes(), (search_bounds_t, search_bounds_r)):
                if box[0] >= box[1]:
                    raise ValueError(f"The {axis} search box needs its lower bound below its upper "
                                     f"bound (to set the shift, use the operator's shifts)")
                form_data[SS.SHIFT_PROPERTIES[axis]] = SS.box_dict(*box)
            loaded = self.state.loaded_alignment_form_data or {}
            loaded_box = (SS.box_of(loaded, "transmitted"),
                          (0, 0) if self.state.is_elastic else SS.box_of(loaded, "reflected"))
            if self._proposed_box is not None and (search_bounds_t, search_bounds_r) == self._proposed_box:
                region = self._proposed_region
                form_data[SS.SHIFT_SEARCH_REGION] = SS.REGION_INDIVIDUALS[region]
            elif loaded and (search_bounds_t, search_bounds_r) == loaded_box:
                region = "stored"
                if loaded.get(SS.SHIFT_SEARCH_REGION):
                    form_data[SS.SHIFT_SEARCH_REGION] = loaded[SS.SHIFT_SEARCH_REGION]
            else:
                region = "given"
                form_data[SS.SHIFT_SEARCH_REGION] = SS.REGION_INDIVIDUALS["given"]
            # The search's first seed: the loaded search's, else the default.
            stored = self.state.loaded_shift_search
            stored_seed = stored.first_seed if stored is not None else None
            seed = int(stored_seed if stored_seed is not None else DEFAULT_SEARCH_SEED)
            # Replay (a loaded record, search inputs unchanged) or the
            # ensemble: the headless service's rule.
            mode = search_mode(
                self.state.loaded_alignment_form_data, form_data, is_elastic=self.state.is_elastic,
                stored_seed=stored_seed, seed=seed,
            )
            replay = mode == "replay"

            self._append_log(f"\n=== Parameters ===")
            self._append_log(f"k_linear:      {k_linear}")
            self._append_log(f"front_thresh:  {front_thresh}")
            self._append_log(
                f"Weights:       fbc={weights['fbc']:.2f}  ccc={weights['ccc']:.2f}"
                f"  srcv={weights['srcv']:.2f}  nrmse={weights['nrmse']:.2f}"
            )
            self._append_log(
                f"Timing:        toe={weights['toe']:.3f}  timing={weights['timing']:.3f}"
            )
            if weights['ramp'] or weights['linearity']:
                self._append_log(
                    f"Criterion:     ramp={weights['ramp']:.2f}  "
                    f"linearity={weights['linearity']:.2f}"
                )
            self._append_log(
                f"Bounds T:      [{search_bounds_t[0]}, {search_bounds_t[1]}]"
            )
            if not self.state.is_elastic:
                self._append_log(
                    f"Bounds R:      [{search_bounds_r[0]}, {search_bounds_r[1]}]"
                )
            self._append_log(f"Region:        {region}")
            self._append_log(f"Seed:          {seed}")

            # Get equipment properties
            equipment = self.state.equipment_properties
            if not equipment:
                raise ValueError("Equipment properties not available")

            # Get bar wave speed and specimen height
            bar_wave_speed = extract_numeric_value(
                equipment.get('incident_bar', {}).get('wave_speed')
            )
            if not bar_wave_speed:
                raise ValueError("Bar wave speed not available")

            # Get segmented pulses
            incident = self.state.segmented_pulses.get('incident')
            transmitted = self.state.segmented_pulses.get('transmitted')

            if incident is None or transmitted is None:
                raise ValueError("Segmented pulses not available")

            # Time step in ms (PulseAligner convention: mm/ms, mm, ms)
            dt_ms = (self.state.sampling_interval or 1.0) * 1e-3  # μs → ms

            if not self.state.is_elastic:
                if self.state.segmented_pulses.get('reflected') is None:
                    raise ValueError("Reflected segmented pulse not available")
                specimen_data = self.state.specimen_data or {}
                specimen_height = extract_numeric_value(
                    specimen_data.get(f'{DYN_NS}hasOriginalHeight')
                )
                if not specimen_height:
                    raise ValueError("Specimen height not available")

            # The search reads its inputs (weights, k-linear, front
            # threshold) from the alignment form data, as the headless
            # service's does: one search, pipeline.search_shifts.  The
            # response end and its frame go with them (the alignment clears
            # an end set in another segment length).
            form_data = self._with_alignment_frame(form_data)
            end_before = RE.response_end_of(form_data)
            self.state.alignment_form_data = dict(form_data)

            # Attach a temporary log handler for the aligner's messages
            log_handler = _TextWidgetLogHandler(self.log_display)
            log_handler.setLevel(logging.DEBUG)
            aligner_logger = logging.getLogger(
                'dynamat.mechanical.shpb.core.pulse_alignment'
            )
            aligner_logger.addHandler(log_handler)

            self._append_log(
                "\n=== Replay (one seeded search on the stored choice's box and seed) ===" if replay
                else "\n=== Optimization (two-pass seeded ensemble) ===")
            try:
                # An operator's box is searched as given: a pass-1 median on
                # a bound is reported (an ask), not widened.  The automatic
                # box widens once, as the headless service's does.
                result = align_shifts(
                    self.state, mode=mode, bounds_t=tuple(search_bounds_t),
                    bounds_r=tuple(search_bounds_r), seed=seed, widen=region in ("toe", "geometric"),
                    stored=stored, dt_ms=dt_ms,
                )
            finally:
                aligner_logger.removeHandler(log_handler)
            # The operator's shifts (the row, checked) over the computed ones.
            user_t, user_r = self._operator_shifts()
            if user_t is not None or user_r is not None:
                self.state.shift_search = SS.with_overrides(self.state.shift_search, user_t, user_r,
                                                            is_elastic=self.state.is_elastic)
                apply_stored_shifts(self.state, dt_ms)
            search = self.state.shift_search
            shift_t, shift_r = search.applied
            for k, search_pass in enumerate(result.passes, start=1):
                (t0, t1), (r0, r1) = search_pass.bounds_t, search_pass.bounds_r
                med_t, med_r = search_pass.median
                std_t, std_r = search_pass.spread
                line = (f"Pass {k}: T [{t0}, {t1}]"
                        + ("" if self.state.is_elastic else f" R [{r0}, {r1}]")
                        + f"  seeds {search_pass.seeds[0]}-{search_pass.seeds[-1]}"
                        + f"  median {med_t:.0f}" + ("" if self.state.is_elastic else f", {med_r:.0f}")
                        + f"  spread {std_t:.1f}" + ("" if self.state.is_elastic else f", {std_r:.1f}"))
                self._append_log(line)
            for ask in result.asks:
                self._append_log(f"ASK: {ask.message}; {ask.answer}")

            # The region the aligner actually scored (the incident is never
            # shifted, so the segmented and aligned frames agree).  Until
            # 2026-10-13 this showed front_idx + k_linear * len, a range
            # the fitness never saw.
            aligned_inc_arr = self.state.aligned_pulses['incident']
            region_start, region_end = PulseAligner.scoring_region(aligned_inc_arr, k_linear)

            # The inputs the record stores: the form, the box and region the
            # search used, the segment length (set by the alignment).  The
            # shifts, front index and the search's evidence are on
            # state.shift_search.
            form_data = dict(self.state.alignment_form_data)
            front_idx = search.front_index
            self._show_box(form_data)
            self._after_alignment(end_before)

            # Show results summary in log
            self._append_log("\n=== Results ===")
            source_t, source_r = search.applied_sources
            self._append_log(f"Transmitted shift: {shift_t:+d} samples ({source_t})")
            if not self.state.is_elastic:
                self._append_log(f"Reflected shift:   {shift_r:+d} samples ({source_r})")
            if search.overridden:
                self._append_log(f"Computed shifts:   T {search.shift_t:+d}"
                                 + ("" if self.state.is_elastic else f", R {search.shift_r:+d}"))
            self._show_operator_shifts_after_run()
            if search.method:
                kept = replay and search.method != SS.SINGLE_METHOD
                self._append_log(f"Recorded search:   {search.method}, chosen seed {search.seed}"
                                 + (" (the stored search, reproduced)" if kept else ""))
            self._append_log(f"Front index:       {front_idx}")
            self._append_log(
                f"Scoring region:    [{region_start}, {region_end}] "
                f"({region_end - region_start} samples)"
            )

            # Update display
            self._update_results_display()
            self._update_plots()

            if result.asks:
                self.set_status("Alignment completed with a pass-1 median on a bound: "
                                "widen the bounds or set the operator's shifts", is_error=True)
            elif replay:
                self.set_status("Alignment replayed from the record's stored box and seed")
            else:
                self.set_status("Alignment completed successfully")
            self.logger.info(f"Alignment: shift_t={shift_t}, shift_r={shift_r}")

        except Exception as e:
            self.logger.error(f"Alignment failed: {e}")
            self._append_log(f"\nERROR: {e}")
            self.set_status(f"Error: {e}", is_error=True)
            self.show_error("Alignment Failed", str(e))

        finally:
            self.hide_progress()

    def _show_operator_shifts_after_run(self) -> None:
        """After a run: the computed pair shown; an unchecked row follows the computed shifts."""
        search = self.state.shift_search
        if self._override_check is not None and not self._override_check.isChecked() and search is not None:
            for axis, value in (("transmitted", search.shift_t), ("reflected", search.shift_r)):
                self._override_spins[axis].blockSignals(True)
                self._override_spins[axis].setValue(int(value))
                self._override_spins[axis].blockSignals(False)
        self._show_computed()

    def _update_results_display(self) -> None:
        """Update the display-only label with the region the aligner scores, and the response end's line."""
        self._show_end_label()
        k_linear = self.state.get_alignment_param('hasKLinear')
        if k_linear is not None:
            incident = self.state.aligned_pulses.get('incident')
            if incident is not None:
                start, end = PulseAligner.scoring_region(incident, float(k_linear))
                self.linear_label.setText(
                    f"Linear Region: [{start}, {end}] ({end - start} samples)"
                )
                return
        self.linear_label.setText("Linear Region: --")

    def _update_plots(self) -> None:
        """Update plots with aligned pulses."""
        self._update_aligned_plot()
        self._update_equilibrium_plot()

    def _update_aligned_plot(self) -> None:
        """Update aligned pulses plot."""
        if not self.aligned_plot:
            return

        try:
            # clear(), not plot_traces' own clear_traces: that one keeps the
            # reference lines, so every redraw (each step of the response
            # end's spin box) would add another t = 0 and end line.
            self.aligned_plot.clear()
            time = self.state.time_vector
            if time is None:
                self.aligned_plot.plot_traces([])
                return

            colors = {
                'incident': 'blue',
                'transmitted': 'red',
                'reflected': 'green',
            }
            signals = [
                SignalSpec(
                    label=pulse_type.capitalize(), y=signal,
                    color=colors.get(pulse_type, 'gray'),
                )
                for pulse_type, signal in self.state.aligned_pulses.items()
                if signal is not None
            ]

            self.aligned_plot.plot_traces(multi_signal_specs(
                signals, default_x=time, x_series_uri='dyn:Time',
            ))
            self._voltage_ylabel(self.aligned_plot)
            # Reference line at t = 0 (added after plot_traces, which
            # draws traces only).
            self.aligned_plot.add_reference_line(
                orientation='v', value=0.0,
                color='k', linestyle='--', linewidth=1, alpha=0.5,
            )
            self._add_end_line(self.aligned_plot, time)
            self.aligned_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update aligned plot: {e}")

    def _update_equilibrium_plot(self) -> None:
        """Update equilibrium check plot."""
        if not self.equilibrium_plot:
            return

        try:
            self.equilibrium_plot.clear()   # the reference lines too (see the aligned plot)
            incident = self.state.aligned_pulses.get('incident')
            transmitted = self.state.aligned_pulses.get('transmitted')
            reflected = self.state.aligned_pulses.get('reflected')
            time = self.state.time_vector

            if incident is None or transmitted is None or reflected is None:
                self.equilibrium_plot.plot_traces([])
                return

            t_minus_r = transmitted - reflected

            signals = [
                SignalSpec(label='Incident', y=incident, color='blue'),
                SignalSpec(label='Transmitted \u2212 Reflected', y=t_minus_r, color='red'),
            ]

            self.equilibrium_plot.plot_traces(multi_signal_specs(
                signals, default_x=time, x_series_uri='dyn:Time',
            ))
            self._voltage_ylabel(self.equilibrium_plot)
            self.equilibrium_plot.add_reference_line(
                orientation='v', value=0.0,
                color='k', linestyle='--', linewidth=1, alpha=0.5,
            )
            self._add_end_line(self.equilibrium_plot, time)
            self.equilibrium_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update equilibrium plot: {e}")

    def _add_end_line(self, plot, time) -> None:
        """The response end as a line at its time (the plots show the whole segment)."""
        end = response_end(self.state)
        if end is None or time is None or end >= len(time):
            return
        plot.add_reference_line(
            orientation='v', value=float(time[end]),
            color='#6a3d9a', linestyle='-', linewidth=1.5, alpha=0.9,
        )

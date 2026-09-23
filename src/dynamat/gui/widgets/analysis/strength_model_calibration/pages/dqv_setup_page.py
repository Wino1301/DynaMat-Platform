"""DQV Setup Page — Filter, quality gates, parameter-bounds preview, calibration config.

Page 1 of the Strength-Model Calibration Wizard.  The user picks a
material, optionally narrows the specimens by manufacturing method
and/or by specimen batch (the two intersect — see
``_resolve_batch_filter``), configures DQV
gates (metric + assessment-label), picks the bounds card the run will
consume (the card selector — Auto resolves the newest live versioned
card; an explicit pick pins that card through the loader's Level-0
resolution), previews the resolved corridor for either constitutive
family (Johnson-Cook or Zerilli-Armstrong, via the bounds-preview
toggle), and fills in the ``dyn:CalibrationConfig`` form (DataWindow
knobs the loader consumes).  No data is loaded here — that happens on
Page 2.

Outputs persisted to :class:`CalibrationState` for the
:class:`DatasetExplorationPage` to consume on Next:

- ``material_uri`` / ``material_name``
- ``selected_method_uris``
- ``quality_measurement_criteria``
- ``quality_assessment_criteria``
- ``batch_uris`` — the intersection of the two filters; ``None`` when
  neither constrains anything.  Written to the run's
  ``dyn:CalibrationConfig`` as ``dyn:hasSpecimenBatchFilter``, so
  Load / Fork restores the checklist and a reloaded run rediscovers the
  same test set.
- ``calibration_config_form_data`` — merged, not replaced.  Later
  pages pin ontology-backed values onto the same dict that have no
  widget here (Page 9's ``dyn:hasSurfaceTstarRef``, Page 10's
  ``dyn:hasForwardEvalPoints`` / ``dyn:hasForwardCheckpoint``, the
  Export page's ``dyn:hasExportSnapshot``), and Back-navigation
  through this page must not drop them.  See
  :meth:`DQVSetupPage._merged_config_form_data`.
- ``selected_bounds_uri`` — the card selector's pin (``None`` = Auto),
  written directly by the selection handler rather than at
  save-state time, and consumed by the Page-2 loader worker and the
  Page-3 model rebind.
"""

import logging
from pathlib import Path
from typing import Any

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QTableWidget, QTableWidgetItem, QWidget,
    QScrollArea, QAbstractItemView, QListWidget, QListWidgetItem,
)
from PyQt6.QtCore import Qt

from ....base.base_wizard_page import BaseWizardPage
from .....builders.customizable_form_builder import CustomizableFormBuilder
from ......ontology.query.binding_helpers import bind_uri, finalize
from ...shared.gates import AssessmentGateWidget, MetricGateWidget
from ..constants import (
    CALIBRATION_CONFIG_URI, MATERIAL_URI,
    MODEL_JOHNSON_COOK, MODEL_ZERILLI_ARMSTRONG,
)

logger = logging.getLogger(__name__)


class DQVSetupPage(BaseWizardPage):
    """DQV setup page — material/method filters, gates, bounds, calibration config.

    Sets up everything the loader needs but does not call it.  The
    Next button advances to :class:`DatasetExplorationPage`, which
    invokes the loader with the state populated here.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("DQV Setup")
        self.setSubTitle(
            "Pick a material, configure quality gates, "
            "and set calibration windowing parameters."
        )

        self._material_combo: QComboBox | None = None
        self._mfg_method_list: QListWidget | None = None
        self._batch_list: QListWidget | None = None
        self._metric_gate: MetricGateWidget | None = None
        self._assessment_gate: AssessmentGateWidget | None = None
        self._bounds_table: QTableWidget | None = None
        self._bounds_model_combo: QComboBox | None = None
        self._bounds_card_combo: QComboBox | None = None
        # Guards the card-combo change handler while the combo is being
        # repopulated (material / family change) — only a user pick may
        # write ``state.selected_bounds_uri``.
        self._populating_cards = False
        # Material whose bounds are currently previewed — retained so the
        # bounds-model toggle can re-resolve without another material pick.
        self._bounds_material_uri: str | None = None
        self._calib_config_form: QWidget | None = None
        self._calib_config_builder: CustomizableFormBuilder | None = None
        self._materials: list[dict[str, Any]] = []

        # Cache: material_uri -> [{batch_uri, label, methods: [{uri, label}]}]
        self._batch_cache: dict[str, list[dict[str, Any]]] = {}

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(4, 4, 4, 4)
        content_layout.setSpacing(6)

        self._build_filter_group(content_layout)
        self._build_assessment_gate_group(content_layout)
        self._build_metric_gate_group(content_layout)
        self._build_bounds_group(content_layout)
        self._build_calibration_config_group(content_layout)

        content_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll)

        self._add_status_area()

    def _build_filter_group(self, parent_layout: QVBoxLayout) -> None:
        """Material selector + manufacturing-method multi-select."""
        group = self._create_group_box("Specimen Filters")
        gl = QVBoxLayout(group)

        gl.addWidget(QLabel("Material:"))
        self._material_combo = QComboBox()
        self._material_combo.currentIndexChanged.connect(self._on_material_changed)
        gl.addWidget(self._material_combo)

        gl.addWidget(QLabel("Manufacturing Method:"))
        self._mfg_method_list = QListWidget()
        self._mfg_method_list.setMaximumHeight(120)
        self._mfg_method_list.setToolTip(
            "Check one or more methods to narrow the batch list below.\n"
            "Leave all unchecked to consider every batch."
        )
        self._mfg_method_list.itemChanged.connect(self._on_method_checked)
        gl.addWidget(self._mfg_method_list)

        gl.addWidget(QLabel("Specimen Batch:"))
        self._batch_list = QListWidget()
        self._batch_list.setMaximumHeight(120)
        self._batch_list.setToolTip(
            "Check one or more batches to restrict the calibration to them.\n"
            "Leave all unchecked to include every batch allowed by the "
            "method filter.\n"
            "The two filters intersect: a batch must satisfy both to be used."
        )
        gl.addWidget(self._batch_list)

        parent_layout.addWidget(group)

    def _build_assessment_gate_group(self, parent_layout: QVBoxLayout) -> None:
        """DQV assessment-label gates (annotation presence / absence)."""
        group = self._create_group_box("Assessment Label Gates")
        gl = QVBoxLayout(group)
        self._assessment_gate = AssessmentGateWidget(self.ontology_manager)
        gl.addWidget(self._assessment_gate)
        parent_layout.addWidget(group)

    def _build_metric_gate_group(self, parent_layout: QVBoxLayout) -> None:
        """DQV metric gates (numeric thresholds on dyn:Metric_* values)."""
        group = self._create_group_box("Quality Metric Gates")
        gl = QVBoxLayout(group)
        self._metric_gate = MetricGateWidget(self.ontology_manager)
        gl.addWidget(self._metric_gate)
        parent_layout.addWidget(group)

    def _build_bounds_group(self, parent_layout: QVBoxLayout) -> None:
        """Bounds card selector + read-only corridor preview.

        A model toggle lets the user preview the resolved bounds — and the
        discovered tier (Level 1 class-fallback vs Level 2 material-specific)
        reported in the status line — for either constitutive family before
        the configuration page commits to one.  The preview table is
        informational only; Page 3's model selector remains authoritative
        for the run.

        The **card selector** is not: it pins which bounds card the run
        consumes (``state.selected_bounds_uri``, threaded into the
        loader as its Level-0 resolution).  Auto keeps the default
        behaviour — newest live versioned card, legacy graph walk as
        fallback.  Fork / Continue restore the parent's card here via
        the recorded ``dyn:usedJCBounds`` / ``dyn:usedZABounds`` link.
        """
        group = self._create_group_box("Parameter Bounds")
        gl = QVBoxLayout(group)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Preview model:"))
        self._bounds_model_combo = QComboBox()
        self._bounds_model_combo.addItem("Johnson-Cook", MODEL_JOHNSON_COOK)
        self._bounds_model_combo.addItem("Zerilli-Armstrong", MODEL_ZERILLI_ARMSTRONG)
        self._bounds_model_combo.currentIndexChanged.connect(
            self._on_bounds_model_changed
        )
        model_row.addWidget(self._bounds_model_combo)
        model_row.addStretch()
        gl.addLayout(model_row)

        card_row = QHBoxLayout()
        card_row.addWidget(QLabel("Card:"))
        self._bounds_card_combo = QComboBox()
        self._bounds_card_combo.setToolTip(
            "Which bounds card this run consumes.  Auto resolves the "
            "newest live versioned card (falling back to the legacy "
            "hand-authored individuals); picking a card pins it — the "
            "run uses exactly that corridor and reference strain rate, "
            "and Fork / Continue of this run will replay the same card."
        )
        self._bounds_card_combo.currentIndexChanged.connect(
            self._on_bounds_card_changed
        )
        card_row.addWidget(self._bounds_card_combo, stretch=1)
        gl.addLayout(card_row)

        self._bounds_table = QTableWidget(5, 3)
        self._bounds_table.setHorizontalHeaderLabels(["Parameter", "Lower", "Upper"])
        self._bounds_table.horizontalHeader().setStretchLastSection(True)
        self._bounds_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._bounds_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        row_h = self._bounds_table.verticalHeader().defaultSectionSize()
        header_h = self._bounds_table.horizontalHeader().height() or 25
        self._bounds_table.setFixedHeight(header_h + row_h * 5 + 4)
        for row, param in enumerate(["A (MPa)", "B (MPa)", "n", "C", "m"]):
            self._bounds_table.setItem(row, 0, QTableWidgetItem(param))
            self._bounds_table.setItem(row, 1, QTableWidgetItem("—"))
            self._bounds_table.setItem(row, 2, QTableWidgetItem("—"))
        gl.addWidget(self._bounds_table)
        parent_layout.addWidget(group)

    def _build_calibration_config_group(self, parent_layout: QVBoxLayout) -> None:
        """CalibrationConfig form auto-built from the ontology.

        The ``dyn:CalibrationConfig`` class declares 3 DataWindow
        properties (``hasStressDropFraction`` +
        ``hasMinStressThreshold`` + ``hasMinStrainThreshold``) — the
        knobs the loader consumes.  The form's field set is whatever
        the ontology declares — adding a new property +
        ``gui:hasFormGroup`` annotation extends this form
        automatically (no GUI edit needed).
        """
        group = self._create_group_box("Calibration Config")
        gl = QVBoxLayout(group)

        self._calib_config_builder = CustomizableFormBuilder(self.ontology_manager)
        try:
            # use_scroll_area=False — the page already provides one
            # outer scroll area (see _setup_ui); nesting another inside
            # collapses the form to a small viewport and hides fields
            # under the inner scrollbar.
            self._calib_config_form = self._calib_config_builder.build_form(
                CALIBRATION_CONFIG_URI, parent=self, use_scroll_area=False,
            )
            gl.addWidget(self._calib_config_form)
        except Exception as e:
            logger.warning("Failed to build CalibrationConfig form: %s", e)
            fallback = QLabel(f"CalibrationConfig form unavailable: {e}")
            fallback.setStyleSheet("color: gray;")
            gl.addWidget(fallback)

        parent_layout.addWidget(group)

    def initializePage(self) -> None:
        super().initializePage()
        if not self._materials:
            self._populate_materials()
        self._restore_state()

    def _populate_materials(self) -> None:
        """Fill the material combo from ``dyn:Material`` individuals."""
        try:
            instances = self.ontology_manager.domain_queries.get_instances_of_class(
                MATERIAL_URI, include_subclasses=True,
            )
            self._materials = instances
            self._material_combo.blockSignals(True)
            self._material_combo.clear()
            self._material_combo.addItem("— Select Material —", None)
            for inst in instances:
                label = inst.get("label") or inst.get("name") or inst["uri"].split("#")[-1]
                self._material_combo.addItem(label, inst["uri"])
            self._material_combo.blockSignals(False)
        except Exception as e:
            logger.error("Failed to load materials: %s", e)
            self.set_status(f"Error loading materials: {e}", is_error=True)

    def _restore_state(self) -> None:
        """Restore user-facing widgets from state on Back navigation."""
        if self.state.material_uri:
            for i in range(self._material_combo.count()):
                if self._material_combo.itemData(i) == self.state.material_uri:
                    self._material_combo.setCurrentIndex(i)
                    break

        # Restore manufacturing-method check states from previously
        # selected URIs.  The list itself was populated by the material-
        # change handler when the user originally picked a material.
        selected = set(self.state.selected_method_uris or [])
        for i in range(self._mfg_method_list.count()):
            item = self._mfg_method_list.item(i)
            uri = item.data(Qt.ItemDataRole.UserRole)
            if uri:
                state = Qt.CheckState.Checked if uri in selected else Qt.CheckState.Unchecked
                item.setCheckState(state)

        # Restore the batch checklist from the resolved filter.  A run
        # loaded from disk carries batch_uris but no method selection —
        # the methods were only ever a way to pick batches, and the
        # activity TTL pins the batches — so the batch list is restored
        # against the full (unnarrowed) roster and the checks land on
        # exactly the batches the run used.
        if self._batch_list is not None and self.state.material_uri:
            restored = set(self.state.batch_uris or [])
            for i in range(self._batch_list.count()):
                item = self._batch_list.item(i)
                uri = item.data(Qt.ItemDataRole.UserRole)
                if uri:
                    item.setCheckState(
                        Qt.CheckState.Checked if uri in restored
                        else Qt.CheckState.Unchecked
                    )

        # Restore the CalibrationConfig form data.
        if self.state.calibration_config_form_data and self._calib_config_builder and self._calib_config_form:
            self._calib_config_builder.set_form_data(
                self._calib_config_form, self.state.calibration_config_form_data,
            )

        # Restore DQV metric + assessment gates so a Fork / Continue
        # launch (which seeds state from the parent run) pre-populates
        # the two gate widgets without the user having to re-tick them.
        # Back-navigation from a later page hits the same code path —
        # the widgets are otherwise empty on each visit.
        if self._metric_gate is not None and self.state.quality_measurement_criteria:
            self._metric_gate.set_criteria(self.state.quality_measurement_criteria)
        if self._assessment_gate is not None and self.state.quality_assessment_criteria:
            self._assessment_gate.set_criteria(self.state.quality_assessment_criteria)

    def _on_material_changed(self, index: int) -> None:
        """Material picked → repopulate manufacturing-method list + bounds preview."""
        uri = self._material_combo.currentData()
        if uri is None:
            self._mfg_method_list.clear()
            if self._batch_list is not None:
                self._batch_list.clear()
            self._clear_bounds()
            return

        # A pin targets one material's cards — switching materials
        # invalidates it.  A restore / Fork re-selects the *same*
        # material, so the inherited pin survives this guard.
        if self.state.material_uri and self.state.material_uri != uri:
            self.state.selected_bounds_uri = None

        self.state.material_uri = uri
        self.state.material_name = self._material_combo.currentText()
        self._populate_manufacturing_methods(uri)
        self._populate_batches(uri)
        self._update_bounds_display(uri)

    def _query_batches_for_material(self, material_uri: str) -> list[dict[str, Any]]:
        """Query SpecimenBatchID individuals for a material.

        Returns list of dicts: ``{uri, label, methods: [{uri, label}]}``.
        Results are cached on the page instance so repeated material
        switching avoids re-issuing the SPARQL query.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``material_uri`` → ``URIRef`` in ``dyn:hasMaterial`` object
          position.
        """
        if material_uri in self._batch_cache:
            return self._batch_cache[material_uri]

        bindings: dict = {}
        material_ref = bind_uri(bindings, material_uri)
        query = f"""
        SELECT ?batch ?batchLabel ?method ?methodLabel WHERE {{
            ?batch a dyn:SpecimenBatchID .
            ?batch dyn:hasMaterial {material_ref} .
            ?batch dyn:hasManufacturingMethod ?method .
            OPTIONAL {{ ?batch rdfs:label ?batchLabel }}
            OPTIONAL {{ ?method rdfs:label ?methodLabel }}
        }}
        ORDER BY ?batchLabel ?methodLabel
        """
        try:
            rows = self.ontology_manager.sparql_executor.execute_query(
                query, bindings=finalize(bindings)
            )
        except Exception as e:
            logger.error("Failed to query batches: %s", e)
            self._batch_cache[material_uri] = []
            return []

        batches_map: dict[str, dict[str, Any]] = {}
        for row in rows:
            b_uri = str(row["batch"])
            if b_uri not in batches_map:
                b_label = str(row.get("batchLabel") or b_uri.split("#")[-1])
                batches_map[b_uri] = {"uri": b_uri, "label": b_label, "methods": []}
            m_uri = str(row["method"])
            m_label = str(row.get("methodLabel") or m_uri.split("#")[-1])
            if not any(m["uri"] == m_uri for m in batches_map[b_uri]["methods"]):
                batches_map[b_uri]["methods"].append({"uri": m_uri, "label": m_label})

        result = list(batches_map.values())
        self._batch_cache[material_uri] = result
        return result

    def _populate_manufacturing_methods(self, material_uri: str) -> None:
        """Populate the manufacturing-method checklist from the material's batches."""
        self._mfg_method_list.clear()
        batches = self._query_batches_for_material(material_uri)

        seen: dict[str, str] = {}
        for batch in batches:
            for method in batch["methods"]:
                if method["uri"] not in seen:
                    seen[method["uri"]] = method["label"]

        if not seen:
            item = QListWidgetItem("No manufacturing methods found")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self._mfg_method_list.addItem(item)
            return

        for uri, label in sorted(seen.items(), key=lambda x: x[1]):
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, uri)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self._mfg_method_list.addItem(item)

    def _populate_batches(self, material_uri: str) -> None:
        """Fill the batch checklist, narrowed to the checked methods.

        Called on material change and whenever a method checkbox moves.
        Check states of batches that survive the method filter are
        preserved, so narrowing and re-widening the method list does not
        silently drop a batch the user had picked.
        """
        if self._batch_list is None:
            return

        previously_checked = set(self._get_selected_batch_uris())
        allowed = self._resolve_batch_uris_for_methods(
            material_uri, self._get_selected_method_uris(),
        )

        # Repopulating fires itemChanged per row; block it so the method
        # handler does not re-enter through the batch list's own signal.
        self._batch_list.blockSignals(True)
        try:
            self._batch_list.clear()
            batches = self._query_batches_for_material(material_uri)
            visible = [
                b for b in batches
                if allowed is None or b["uri"] in set(allowed)
            ]
            if not visible:
                item = QListWidgetItem("No batches found")
                item.setFlags(Qt.ItemFlag.NoItemFlags)
                self._batch_list.addItem(item)
                return

            for batch in sorted(visible, key=lambda b: b["label"]):
                item = QListWidgetItem(batch["label"])
                item.setData(Qt.ItemDataRole.UserRole, batch["uri"])
                item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
                )
                item.setCheckState(
                    Qt.CheckState.Checked if batch["uri"] in previously_checked
                    else Qt.CheckState.Unchecked
                )
                self._batch_list.addItem(item)
        finally:
            self._batch_list.blockSignals(False)

    def _on_method_checked(self, _item: QListWidgetItem) -> None:
        """A manufacturing method was (un)checked — renarrow the batch list."""
        if self.state.material_uri:
            self._populate_batches(self.state.material_uri)

    def _get_selected_batch_uris(self) -> list[str]:
        """Return URIs of checked batches (empty = no explicit batch filter)."""
        if self._batch_list is None:
            return []
        selected = []
        for i in range(self._batch_list.count()):
            item = self._batch_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                uri = item.data(Qt.ItemDataRole.UserRole)
                if uri:
                    selected.append(uri)
        return selected

    def _resolve_batch_filter(
        self, material_uri: str, method_uris: list[str], batch_uris: list[str]
    ) -> list[str] | None:
        """Intersect the method-derived batches with the explicitly checked ones.

        Both controls narrow: a batch is used only if it satisfies the
        method filter *and* the batch filter, with an empty control
        meaning "no constraint from me".

        Parameters
        ----------
        material_uri : str
            Material whose batches are being filtered.
        method_uris : list of str
            Checked manufacturing methods; empty = every method.
        batch_uris : list of str
            Checked batches; empty = every batch the methods allow.

        Returns
        -------
        list of str or None
            ``None`` when neither control constrains anything, which the
            loader reads as "every batch for this material".  An empty
            **list** is different: it means the two filters contradict
            each other, and :meth:`validatePage` blocks on it rather than
            letting it reach the loader, where a falsy value would widen
            back to every batch.
        """
        from_methods = self._resolve_batch_uris_for_methods(material_uri, method_uris)
        if not batch_uris:
            return from_methods
        if from_methods is None:
            return sorted(batch_uris)
        return sorted(set(batch_uris) & set(from_methods))

    def _get_selected_method_uris(self) -> list[str]:
        """Return URIs of checked manufacturing methods (empty = no filter)."""
        selected = []
        for i in range(self._mfg_method_list.count()):
            item = self._mfg_method_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                uri = item.data(Qt.ItemDataRole.UserRole)
                if uri:
                    selected.append(uri)
        return selected

    def _resolve_batch_uris_for_methods(
        self, material_uri: str, method_uris: list[str]
    ) -> list[str] | None:
        """Find batch URIs whose methods include ANY of the selected methods.

        Returns ``None`` if no methods are selected (meaning "all batches").
        """
        if not method_uris:
            return None

        batches = self._query_batches_for_material(material_uri)
        method_set = set(method_uris)
        matching = [b["uri"] for b in batches if {m["uri"] for m in b["methods"]} & method_set]
        return matching or None

    def _on_bounds_model_changed(self, _index: int) -> None:
        """Re-render the bounds preview for the toggled model family."""
        if self._bounds_material_uri:
            self._update_bounds_display(self._bounds_material_uri)

    def _on_bounds_card_changed(self, _index: int) -> None:
        """A card was picked — pin it on state and re-render the table.

        Only user picks arrive here (``_populating_cards`` guards the
        programmatic repopulation), so selecting Auto genuinely clears
        the pin rather than a material switch clearing it as a side
        effect.
        """
        if self._populating_cards or self._bounds_card_combo is None:
            return
        self.state.selected_bounds_uri = self._bounds_card_combo.currentData()
        if self._bounds_material_uri:
            self._render_bounds_table(self._bounds_material_uri)

    def _update_bounds_display(self, material_uri: str) -> None:
        """Refresh the card selector + bounds table for a material.

        Called on material change and on the preview-family toggle; the
        card-combo change handler re-renders only the table (see
        :meth:`_on_bounds_card_changed`), which is what keeps the two
        from re-entering each other.
        """
        self._bounds_material_uri = material_uri
        self._populate_bounds_cards(material_uri)
        self._render_bounds_table(material_uri)

    @staticmethod
    def _card_date(card) -> str | None:
        """Date (YYYY-MM-DD) from the folder's derivation JSON, if readable."""
        import json
        try:
            json_files = sorted(
                Path(card.folder).glob("*_derivation_card.json"))
            if not json_files:
                return None
            stamp = json.loads(
                json_files[0].read_text(encoding="utf-8")).get("timestamp")
            return stamp[:10] if stamp else None
        except Exception:
            return None

    def _card_label(self, card) -> str:
        """Combo-row text for one card: name, reference rate, date."""
        bits = [card.card_uri.rsplit("#", 1)[-1]]
        if card.edot_ref is not None:
            bits.append(f"ε̇_ref {card.edot_ref:g}/s")
        date = self._card_date(card)
        if date:
            bits.append(date)
        return " — ".join(bits)

    @staticmethod
    def _card_tooltip(card) -> str:
        """Hover text for one card: corridors + derivation rate span."""
        lines = [
            f"{prop.replace('has', '')}: [{lo:g}, {hi:g}]"
            for prop, (lo, hi) in sorted(card.bounds.items())
        ]
        span = card.derivation_ranges.get("strain_rate")
        if span:
            lines.append(
                f"derived over rate [{span[0]:g}, {span[1]:g}] /s")
        return "\n".join(lines)

    def _populate_bounds_cards(self, material_uri: str) -> None:
        """Fill the card selector for the previewed family.

        Entries: **Auto** (the loader's default resolution — newest live
        versioned card, then the legacy graph walk), then every live
        folder card newest-first.  When ``state.selected_bounds_uri``
        pins a card absent from that roster — a Fork / Continue
        replaying a superseded, deprecated, other-family, or legacy
        graph card — a ``(pinned)`` entry is appended and selected, so
        the parent's card survives repopulation instead of silently
        jumping to the newest.
        """
        if self._bounds_card_combo is None:
            return
        from dynamat.config import config
        from dynamat.ontology.query.bounds_card_index import list_bounds_cards
        from dynamat.ontology.query.calibration_browse_queries import (
            _material_slug,
        )

        if self._bounds_model_combo is not None:
            family = self._bounds_model_combo.currentData()
        else:
            family = getattr(self.state, "model_family", MODEL_JOHNSON_COOK)

        slugs = []
        for candidate in (self.state.material_name,
                          material_uri.rsplit("#", 1)[-1]):
            slug = _material_slug(candidate)
            if slug != "unknown" and slug not in slugs:
                slugs.append(slug)
        cards = []
        for slug in slugs:
            cards = list_bounds_cards(
                config.calibration_roots(), slug, material_uri, family,
            )
            if cards:
                break

        combo = self._bounds_card_combo
        self._populating_cards = True
        try:
            combo.clear()
            combo.addItem("Auto — newest live card", None)
            for card in reversed([c for c in cards if c.is_live]):
                combo.addItem(self._card_label(card), card.card_uri)
                combo.setItemData(
                    combo.count() - 1, self._card_tooltip(card),
                    Qt.ItemDataRole.ToolTipRole,
                )
            pinned = self.state.selected_bounds_uri
            target_idx = 0
            if pinned:
                idx = combo.findData(pinned)
                if idx < 0:
                    extra = next(
                        (c for c in cards if c.card_uri == pinned), None)
                    label = (self._card_label(extra) if extra is not None
                             else pinned.rsplit("#", 1)[-1])
                    combo.addItem(f"{label} (pinned)", pinned)
                    idx = combo.count() - 1
                target_idx = idx
            combo.setCurrentIndex(target_idx)
        finally:
            self._populating_cards = False

    def _render_bounds_table(self, material_uri: str) -> None:
        """Populate the parameter-bounds table from the resolved card.

        Resolves bounds for the model family chosen in the bounds-preview
        combo (Johnson-Cook or Zerilli-Armstrong), honouring the card
        selector's pin (``state.selected_bounds_uri``); the resolved
        :class:`ParameterBounds` reports its own parameter names, so the
        table renders JC's five or ZA's six/seven and the status line names
        the discovered tier (Level 1 vs Level 2).  A ZA family on a material
        with no crystal structure raises during resolution and falls through
        to the clear path below.
        """
        try:
            from dynamat.ontology.query import CalibrationExperimentLoader
            loader = CalibrationExperimentLoader(self.ontology_manager)
            if self._bounds_model_combo is not None:
                family = self._bounds_model_combo.currentData()
            else:
                family = getattr(self.state, "model_family", MODEL_JOHNSON_COOK)
            model = loader._resolve_model(family, material_uri)
            bounds = loader._resolve_bounds(
                material_uri, model,
                material_name=self.state.material_name,
                bounds_uri=self.state.selected_bounds_uri,
            )
            if bounds:
                names = bounds.names()
                self._bounds_table.setRowCount(len(names))
                # Re-fit the scrollbar-less height to the actual row count
                # (ZA carries 6/7 rows vs the JC-sized 5 built initially).
                row_h = self._bounds_table.verticalHeader().defaultSectionSize()
                header_h = self._bounds_table.horizontalHeader().height() or 25
                self._bounds_table.setFixedHeight(header_h + row_h * len(names) + 4)
                for row, name in enumerate(names):
                    lo, hi = bounds[name]
                    self._bounds_table.setItem(row, 0, QTableWidgetItem(name))
                    self._bounds_table.setItem(row, 1, QTableWidgetItem(f"{lo:.4g}"))
                    self._bounds_table.setItem(row, 2, QTableWidgetItem(f"{hi:.4g}"))
                # Surface the card's reference-strain-rate convention —
                # the C corridor is meaningless without it.  Cards
                # without the annotation are quasi-static (1.0 /s).
                edot_ref = loader._extract_reference_strain_rate(
                    bounds.source_uri
                )
                model_label = (
                    self._bounds_model_combo.currentText()
                    if self._bounds_model_combo is not None else "model"
                )
                pin_note = ""
                if self.state.selected_bounds_uri:
                    if bounds.source_uri == self.state.selected_bounds_uri:
                        pin_note = ", pinned"
                    else:
                        # Pin failed to resolve for this family/material
                        # — the loader warned and fell back.
                        pin_note = ", pin not applicable — automatic"
                self.set_status(
                    f"{model_label} bounds loaded (Level {bounds.level}, "
                    f"reference strain rate {edot_ref or 1.0:g} /s"
                    f"{pin_note})"
                )
            else:
                self._clear_bounds()
                self.set_status("No bounds found for this material", is_error=True)
        except Exception as e:
            logger.warning("Could not resolve bounds: %s", e)
            self._clear_bounds()

    def _clear_bounds(self) -> None:
        if not self._bounds_table:
            return
        for row in range(self._bounds_table.rowCount()):
            self._bounds_table.setItem(row, 1, QTableWidgetItem("—"))
            self._bounds_table.setItem(row, 2, QTableWidgetItem("—"))

    def _save_state(self) -> None:
        """Persist user-facing selections + form data to state.

        Called before navigation away from this page (Next or Back) so
        :class:`DatasetExplorationPage` can build the loader call from
        state and :class:`DQVSetupPage` can restore the UI on re-entry.
        """
        if not self.state.material_uri:
            return

        self.state.selected_method_uris = self._get_selected_method_uris()
        self.state.batch_uris = self._resolve_batch_filter(
            self.state.material_uri,
            self.state.selected_method_uris,
            self._get_selected_batch_uris(),
        )

        self.state.quality_measurement_criteria = (
            self._metric_gate.get_criteria() if self._metric_gate else None
        ) or None
        self.state.quality_assessment_criteria = (
            self._assessment_gate.get_criteria() if self._assessment_gate else None
        ) or None

        # CalibrationConfig form data (consumed by the writer at export time).
        if self._calib_config_builder and self._calib_config_form:
            try:
                self.state.calibration_config_form_data = (
                    self._merged_config_form_data()
                )
            except Exception as e:
                logger.warning("Failed to read CalibrationConfig form: %s", e)

    def _merged_config_form_data(self) -> dict[str, Any]:
        """This page's form fields, over the pins other pages left behind.

        ``state.calibration_config_form_data`` is not this page's
        private dict.  It is the payload the TTL writer emits onto the
        ``dyn:CalibrationConfig`` BNode, and later pages pin
        ontology-backed values onto it that have no widget here on
        purpose — ``dyn:hasSurfaceTstarRef`` from Page 9's T*_ref
        control, ``dyn:hasForwardEvalPoints`` and
        ``dyn:hasForwardCheckpoint`` from Page 10's Compute click,
        ``dyn:hasExportSnapshot`` from the Export page.  (These are the
        same properties whose absence from this form logs the benign
        "not found in form" warning on a Fork.)

        Replacing the dict wholesale therefore silently dropped every
        one of them the moment the user navigated Back to this page and
        forward again — the run exported without the T*_ref it was
        sliced at or the checkpoint its curves came from.

        Merging cannot be a plain ``update``: ``extract_form_data``
        omits empty fields rather than reporting them as ``None``, so a
        field the user *cleared* would keep its old value. The split is
        by ownership instead — every property this form renders is
        taken from the form (present or cleared), and only keys it does
        not render survive from the previous payload.  Ownership is the
        form's ``form_fields``, which every ``build_form`` result
        carries (the form-widget contract); :meth:`_save_state` calls
        this only once the form has been built.

        Returns
        -------
        dict[str, Any]
            Property-URI → value, ready for
            :attr:`CalibrationState.calibration_config_form_data`.
        """
        form_data = self._calib_config_builder.get_form_data(
            self._calib_config_form,
        )
        owned = set(self._calib_config_form.form_fields)
        preserved = {
            uri: value
            for uri, value in (self.state.calibration_config_form_data or {}).items()
            if uri not in owned
        }
        if preserved:
            logger.debug(
                "Preserving %d non-form CalibrationConfig pin(s): %s",
                len(preserved), sorted(preserved),
            )
        return {**preserved, **form_data}

    def validatePage(self) -> bool:
        """Require a material, and a filter that selects at least one batch."""
        if not self.state.material_uri:
            self.show_warning(
                "No Material",
                "Please select a material before continuing.",
            )
            return False

        self._save_state()

        # An empty list (as opposed to None) means the method and batch
        # filters intersect to nothing.  Letting it through would reach
        # the loader as a falsy value and silently widen to every batch —
        # the opposite of what the user asked for.
        if self.state.batch_uris is not None and not self.state.batch_uris:
            self.show_warning(
                "No Batches Selected",
                "The manufacturing-method and specimen-batch filters have "
                "no batch in common, so no tests would be loaded.\n\n"
                "Widen either filter, or uncheck one of them entirely to "
                "stop it constraining the selection.",
            )
            return False

        return True

    def cleanupPage(self) -> None:
        """Save state on Back navigation too."""
        self._save_state()
        super().cleanupPage()

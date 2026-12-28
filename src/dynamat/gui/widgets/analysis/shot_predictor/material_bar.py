"""Pick the specimen material and where its flow stress comes from.

Role
----
:class:`MaterialBar` sits above both pages of the shot predictor.  For the
chosen material it lists the calibration runs (Johnson-Cook, Zerilli-
Armstrong, any later registry model) and the catalog's power laws, one per
reference, and says what the choice means, with the ranges a run's card
was trained over.  :class:`FlowChoice` is that choice as a value the
worker thread can turn into the solver's inputs; its ``ranges`` are what
both pages check a shot or a test against.

Ontology Terms
--------------
- ``dyn:Material`` — the materials offered
- ``dyn:hasYieldStrength``, ``dyn:hasHardeningConstant``,
  ``dyn:hasHardeningExponent`` — the power laws, grouped by
  ``dc:bibliographicCitation`` (read by
  :mod:`dynamat.mechanical.shpb.planning.catalog`)

Related Modules
---------------
- :mod:`dynamat.ontology.query.calibration_browse_queries` — the runs.
- :mod:`dynamat.mechanical.shpb.planning.catalog` — ``flow_stress``.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` — a run's network.
- :func:`...strength_model_calibration.state._run_folder_loader.network_checkpoint`
  — which network: the run's own, or an ensemble's median member's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QGridLayout, QLabel, QSizePolicy, QWidget,
)

from dynamat.gui.widgets.base.tasks import TaskRunner
from dynamat.mechanical.shpb.planning import CatalogPowerLaw, flow_stress, power_laws
from dynamat.ontology.query import CalibrationBrowseQueries

from ..strength_model_calibration.state._run_folder_loader import (
    network_checkpoint,
)
from .display import describe_error, fill_combo, instance_items

if TYPE_CHECKING:
    from dynamat.models.calibration.io.applicability import ApplicabilityRanges
    from dynamat.models.calibration.pinn.forward.inputs import MaterialProperties
    from dynamat.models.constitutive import StressSource

    from ..strength_model_calibration.widgets.calibration_browse_panel import (
        CalibrationRunSummary,
    )

_POWER_LAW = "Catalog power law"
#: Longest reference shown in the flow-stress list; the line below has it whole.
_SHORT_REFERENCE = 60


@dataclass(frozen=True)
class FlowChoice:
    """A material and the source of its flow stress.

    Attributes
    ----------
    material : str
        Material URI.
    run : CalibrationRunSummary or None
        The calibration run; ``None`` for a catalog power law.
    network : bool
        Solve on the network behind the run's card instead of the card: the
        run's own, or for an ensemble its median member's.
    reference : str or None
        Without a run: which power law
        (:attr:`~dynamat.mechanical.shpb.planning.CatalogPowerLaw.reference`);
        ``None`` when the catalog has none to offer.
    """

    material: str
    run: "CalibrationRunSummary | None" = None
    network: bool = False
    reference: str | None = None

    @property
    def ranges(self) -> "ApplicabilityRanges | None":
        """The ranges the run's card applies over; ``None`` for a power law.

        Also for the network behind the card: it was trained on the same
        tests.
        """
        return None if self.run is None else self.run.applicability

    @property
    def name(self) -> str:
        """What the choice is called in tables and files."""
        if self.run is None:
            return _POWER_LAW + ("" if self.reference is None else f" ({self.reference})")
        return self.run.run_name + (" (network)" if self.network else "")

    def resolve(self, om: Any) -> "tuple[MaterialProperties, StressSource]":
        """Return the solver's material and flow stress.

        Slow for a network.  Raises what
        :func:`~dynamat.mechanical.shpb.planning.flow_stress` and
        :func:`network_checkpoint` raise.
        """
        material, law = flow_stress(om, self.material, self.run, self.reference)
        if not self.network:
            return material, law
        from dynamat.models.calibration.pinn.forward.checkpoint import (
            load_constitutive_model,
        )
        from dynamat.models.calibration.pinn.forward.solver import NetworkStress
        checkpoint = network_checkpoint(self.run.run_dir, is_ensemble=self.run.is_ensemble)
        network, _ = load_constitutive_model(checkpoint, model=law.model, ctx=law.ctx)
        return material, NetworkStress(network)


def _run_order(run: "CalibrationRunSummary") -> tuple:
    """Active run first, then ensembles, newest first."""
    return run.is_active, run.is_ensemble, run.timestamp


def _run_text(run: "CalibrationRunSummary") -> str:
    ccc = run.metrics.get("CCC")
    parts = [run.model_label, f"{run.n_seeds} seeds" if run.is_ensemble else "",
             "" if ccc is None else f"CCC {ccc:.3f}", "active" if run.is_active else ""]
    return f"{run.run_name}  ({', '.join(p for p in parts if p)})"


def _key(data: "CalibrationRunSummary | CatalogPowerLaw | None") -> str:
    """What remembers an entry of the flow-stress list across refills."""
    if isinstance(data, CatalogPowerLaw):
        return FlowChoice("", reference=data.reference).name
    return _POWER_LAW if data is None else data.run_name


def _law_text(law: CatalogPowerLaw) -> str:
    reference = law.reference
    if len(reference) > _SHORT_REFERENCE:
        reference = reference[:_SHORT_REFERENCE - 1].rstrip() + "…"
    return f"{_POWER_LAW}: {reference}"


class MaterialBar(QWidget):
    """Material and flow-stress selectors with a line saying what they mean.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    runner : TaskRunner
        Lists the runs off the GUI thread (seconds for a large campaign).
    parent : QWidget or None, optional
        Qt parent.

    Signals
    -------
    material_changed : pyqtSignal[str]
        The new material's URI, ``""`` for none.
    flow_changed : pyqtSignal
        The flow stress changed, with or without the material.
    """

    material_changed = pyqtSignal(str)
    flow_changed = pyqtSignal()

    def __init__(self, om: Any, runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._om = om
        self._runner = runner
        self._queries = CalibrationBrowseQueries(om)
        self._runs: dict[str, list["CalibrationRunSummary"]] = {}
        self._picked: dict[str, str] = {}       # last flow stress per material
        self._law_error = ""                     # why the power law cannot be read

        self.material_combo = QComboBox()
        self._fill_materials()
        self.flow_combo = QComboBox()
        self.flow_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.network_check = QCheckBox("Use its trained network (slow)")
        self.network_check.setToolTip(
            "Solve on the trained network instead of the parameter card: about "
            "30 times slower.  An ensemble's network is its median member's.  "
            "Least-squares fits have none.")
        self.law_label = QLabel()
        self.law_label.setWordWrap(True)

        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(QLabel("Material:"), 0, 0)
        grid.addWidget(self.material_combo, 0, 1)
        grid.addWidget(QLabel("Flow stress:"), 0, 2)
        grid.addWidget(self.flow_combo, 0, 3)
        grid.addWidget(self.network_check, 0, 4)
        grid.addWidget(self.law_label, 1, 1, 1, 4)
        grid.setColumnStretch(3, 1)

        self.material_combo.currentIndexChanged.connect(self._on_material)
        self.flow_combo.currentIndexChanged.connect(self._on_flow)
        self.network_check.toggled.connect(lambda _on: self._on_network())
        self._fill_flow([])

    # ------------------------------------------------------------------
    # The choice
    # ------------------------------------------------------------------

    @property
    def material(self) -> str:
        """URI of the chosen material, ``""`` for none."""
        return self.material_combo.currentData() or ""

    def choice(self) -> FlowChoice | None:
        """Return the current choice, ``None`` until one is made."""
        if not self.material or self.flow_combo.count() == 0:
            return None
        return self._choice_of(self.flow_combo.currentData())

    def _choice_of(self, data: "CalibrationRunSummary | CatalogPowerLaw | None") -> FlowChoice:
        """The choice an entry of the flow-stress list stands for."""
        if isinstance(data, CatalogPowerLaw):
            return FlowChoice(self.material, reference=data.reference)
        return FlowChoice(self.material, data,
                          self.network_check.isEnabled() and self.network_check.isChecked())

    @staticmethod
    def _offers_network(run: "CalibrationRunSummary | CatalogPowerLaw | None") -> bool:
        """Whether *run* has a network: every ensemble does (they are all
        PINN; their median member is found on the worker thread), a
        single-seed run when its checkpoint is on disk."""
        if run is None or isinstance(run, CatalogPowerLaw):
            return False
        if run.is_ensemble:
            return True
        try:
            network_checkpoint(run.run_dir, is_ensemble=False)
        except ValueError:
            return False
        return True

    # ------------------------------------------------------------------
    # Changes
    # ------------------------------------------------------------------

    def reload(self) -> None:
        """Read materials, runs and catalog values again; keep the choices."""
        self._runs.clear()
        self._fill_materials()
        self._on_material()

    def _fill_materials(self) -> None:
        fill_combo(self.material_combo, [
            ("Select a material", ""), *instance_items(self._om, "dyn:Material")])

    def _on_material(self) -> None:
        material = self.material
        self.material_changed.emit(material)
        if not material or material in self._runs:
            self._fill_flow(self._runs.get(material, []))
            return
        self._fill_flow(None)
        self._runner.run(
            "runs", "Listing the calibration runs ...",
            lambda _worker: self._queries.list_runs_for_material(material),
            lambda runs: self._on_runs(material, runs))

    def _on_runs(self, material: str, runs: list["CalibrationRunSummary"]) -> None:
        self._runs[material] = sorted(runs, key=_run_order, reverse=True)
        if material == self.material:
            self._fill_flow(self._runs[material])

    def _fill_flow(self, runs: list["CalibrationRunSummary"] | None) -> None:
        """Offer *runs* and the power laws; nothing while the runs are listed.

        A material whose power law cannot be read still gets one entry,
        whose line says why.
        """
        self.flow_combo.blockSignals(True)
        self.flow_combo.clear()
        self._law_error = ""
        if self.material and runs is not None:
            for run in runs:
                self.flow_combo.addItem(_run_text(run), run)
            try:
                for law in power_laws(self._om, self.material):
                    self.flow_combo.addItem(_law_text(law), law)
            except ValueError as exc:
                self._law_error = describe_error(self._om, exc)
                self.flow_combo.addItem(_POWER_LAW, None)
            names = [_key(self.flow_combo.itemData(i))
                     for i in range(self.flow_combo.count())]
            picked = self._picked.get(self.material)
            self.flow_combo.setCurrentIndex(names.index(picked) if picked in names else 0)
        self.flow_combo.blockSignals(False)
        self.flow_combo.setEnabled(self.flow_combo.count() > 0)
        self._on_flow()

    def _on_flow(self) -> None:
        run = self.flow_combo.currentData()
        if self.flow_combo.count():
            self._picked[self.material] = _key(run)
        has_network = self._offers_network(run)
        self.network_check.setEnabled(has_network)
        if not has_network:
            self.network_check.blockSignals(True)
            self.network_check.setChecked(False)
            self.network_check.blockSignals(False)
        self._on_network()

    def _on_network(self) -> None:
        self.law_label.setText(self._describe(self.flow_combo.currentData()))
        self.flow_changed.emit()

    def _describe(self, run: "CalibrationRunSummary | CatalogPowerLaw | None") -> str:
        if self.flow_combo.count() == 0:
            return ""
        if run is None:
            return self._law_error
        if isinstance(run, CatalogPowerLaw):
            return self._describe_law(run)
        values = ", ".join(
            f"{name} {value:.4g} {run.param_units.get(name, '')}".rstrip()
            for name, value in run.jc_params.items())
        rate = run.reference_strain_rate
        text = f"{values}; reference strain rate " + (
            "missing: this card cannot be used" if rate is None else f"{rate:g} 1/s")
        if run.applicability:
            text += f".  Trained over {run.applicability.describe()}"
        if self.network_check.isEnabled() and self.network_check.isChecked():
            text += (".  Solved on the network of the median member, not on these "
                     "values" if run.is_ensemble else ".  Solved on the network the "
                     "card was exported from, not on these values")
        return text

    @staticmethod
    def _describe_law(power: CatalogPowerLaw) -> str:
        law = power.law
        whose = (f"K and n from {power.reference}; yield strength from "
                 f"{power.yield_reference}" if power.yield_reference
                 else f"all three from {power.reference}")
        return (f"σ = {law.yield_strength:.4g} + {law.hardening_constant:.4g} "
                f"ε^{law.hardening_exponent:.3g} MPa ({whose}).  No strain-rate or "
                f"temperature effect: compare it with recorded tests before relying on "
                f"a strain.")

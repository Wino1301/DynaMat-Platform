"""
``FEAModelDialog`` — attach an FEA model to an existing specimen.

Role
----
Modal dialog opened from the :class:`SpecimenFormWidget` toolbar
("Add FEA Model"). Drives :class:`FEAModelWriter` to produce a
:class:`dyn:LatticeFEAInstance` or :class:`dyn:MonolithicFEAInstance`
bundle (instance + activity + artifact ttl, plus k-file / npz / stl
sidecars) under the specimen folder. Specimen geometry is *not*
edited here — the writer derives it from the specimen's own
``dyn:hasOriginalLength/Width/Height/Diameter`` triples per D9.

Lattice / Monolithic tabs share the same shell. Inputs collected:

- design (combo of files under ``user_data/lattice_designs/``)
- voxel pitch (mm)
- seed
- porosity targets (interface + per-phase bulk for lattice;
  single bulk for monolithic)
- optional batch link (``prov:wasInformedBy``)

Generation runs synchronously — matches the manufacturing widget's
Phase 7B behaviour; worker-thread support will land separately.

Ontology Terms
--------------
- :class:`dyn:LatticeFEAInstance`,
  :class:`dyn:MonolithicFEAInstance` — written classes
- :class:`dyn:LatticeDesign`,
  :class:`dyn:MonolithicDesign` — picked by the user
- :class:`dyn:SpecimenBatchID` — optional ``prov:wasInformedBy``
  target

Related Modules
---------------
- :mod:`dynamat.gui.parsers.model_writer` — :class:`FEAModelWriter`
- :mod:`dynamat.gui.parsers.lattice_writer_helpers` — design loaders
- :mod:`dynamat.gui.widgets.forms.specimen_form` — owns the toolbar
  action that opens this dialog
"""
from __future__ import annotations

import logging
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ....config import config as app_config
from ....lattice_generation import (
    ExportConfig,
    LatticeConfig,
    PorosityConfig,
)
from ....lattice_generation.monolithic import (
    MonolithicConfig,
    MonolithicPorosityConfig,
)
from ....ontology import OntologyManager
from ....ontology.core.namespace_manager import NamespaceManager
from ...parsers import FEAModelWriter
from ...parsers.lattice_writer_helpers import (
    DesignFileInfo,
    load_lattice_design_fields,
    load_monolithic_design_material,
    scan_design_files,
)
from .generation_worker import GenerationWorker

logger = logging.getLogger(__name__)

_LATTICE_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#LatticeDesign"
_MONOLITHIC_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#MonolithicDesign"
_BATCH_CLASS_URI = "https://dynamat.utep.edu/ontology#SpecimenBatchID"
_DYN_NS = "https://dynamat.utep.edu/ontology#"


class _FEASubForm(QWidget):
    """
    Per-family FEA sub-form (lattice or monolithic).

    Owns its design combo + porosity inputs + voxel / seed spinboxes.
    Parent dialog reads :meth:`build_kwargs` to dispatch to the writer.

    Parameters
    ----------
    design_class_uri : str
        Full URI used to filter the design-file scan.
    family : str
        ``"lattice"`` or ``"monolithic"`` — toggles which porosity
        fields render.
    ontology_manager : OntologyManager
        Loaded ontology singleton; consumed only for the batch combo
        population.
    parent : QWidget or None
    """

    def __init__(
        self,
        *,
        design_class_uri: str,
        family: str,
        ontology_manager: OntologyManager,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.design_class_uri = design_class_uri
        self.family = family
        self.ontology_manager = ontology_manager

        self._design_files: list[DesignFileInfo] = []

        self.design_combo: QComboBox | None = None
        self.batch_combo: QComboBox | None = None
        self.voxel_spin: QDoubleSpinBox | None = None
        self.seed_spin: QSpinBox | None = None

        # Lattice porosity widgets
        self.interface_fraction: QDoubleSpinBox | None = None
        self.interface_width_pct: QDoubleSpinBox | None = None
        self.interface_depth_mm: QDoubleSpinBox | None = None
        self.interface_cluster: QDoubleSpinBox | None = None
        self.bulk_phase1: QDoubleSpinBox | None = None
        self.bulk_phase2: QDoubleSpinBox | None = None
        self.bulk_cluster: QDoubleSpinBox | None = None

        # Monolithic porosity widgets
        self.mono_bulk: QDoubleSpinBox | None = None
        self.mono_cluster: QDoubleSpinBox | None = None

        # Export-format checkboxes (kfile/stl/obj/npz). Defaults preserve
        # the prior hardcoded behaviour: kfile + npz for FEA, plus stl
        # opt-in for users who want a printable surface mesh.
        self.format_checkboxes: dict[str, QCheckBox] = {}

        self._build_ui()
        self._populate_design_combo()
        self._populate_batch_combo()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        layout.addWidget(self._build_design_box())
        layout.addWidget(self._build_runtime_box())
        layout.addWidget(self._build_porosity_box())
        layout.addWidget(self._build_formats_box())
        layout.addStretch(1)

    def _build_design_box(self) -> QGroupBox:
        box = QGroupBox("Design + Batch")
        form = QFormLayout(box)

        self.design_combo = QComboBox()
        self.design_combo.setToolTip(
            f"Pick a {self.family} design from user_data/lattice_designs/."
        )
        form.addRow("Design:", self.design_combo)

        self.batch_combo = QComboBox()
        self.batch_combo.setToolTip(
            "Optional — pick a SpecimenBatchID whose observed porosity "
            "informed these FEA targets. Adds prov:wasInformedBy on the "
            "model bundle."
        )
        form.addRow("Batch (optional):", self.batch_combo)

        return box

    def _build_runtime_box(self) -> QGroupBox:
        box = QGroupBox("Runtime")
        form = QFormLayout(box)

        self.voxel_spin = QDoubleSpinBox()
        self.voxel_spin.setDecimals(4)
        self.voxel_spin.setRange(0.001, 10.0)
        self.voxel_spin.setSingleStep(0.01)
        self.voxel_spin.setValue(0.05)
        self.voxel_spin.setSuffix(" mm")
        form.addRow("Voxel pitch:", self.voxel_spin)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.setValue(42)
        form.addRow("Seed:", self.seed_spin)

        return box

    def _build_porosity_box(self) -> QGroupBox:
        box = QGroupBox("Porosity (all default 0 — disabled)")
        form = QFormLayout(box)

        if self.family == "lattice":
            self.interface_fraction = self._frac_spin()
            form.addRow("Interface fraction:", self.interface_fraction)

            # PorosityConfig rejects interface_width_pct <= 0 unconditionally,
            # so the minimum stays at 0.001 — but when interface_fraction is
            # 0 the width and cluster fields are inert, so disable them
            # visually to make that clear to the user.
            self.interface_width_pct = self._frac_spin(default=0.05)
            self.interface_width_pct.setMinimum(0.001)
            self.interface_width_pct.setToolTip(
                "TPMS: half-width of the iso-surface band as a fraction of "
                "the topology field's value range (in (0, 1]). Strut "
                "topologies use Interface shell depth (mm) instead."
            )
            form.addRow("Interface width (frac, TPMS):", self.interface_width_pct)

            self.interface_depth_mm = QDoubleSpinBox()
            self.interface_depth_mm.setDecimals(3)
            self.interface_depth_mm.setRange(0.0, 10.0)
            self.interface_depth_mm.setSingleStep(0.01)
            self.interface_depth_mm.setValue(0.0)
            self.interface_depth_mm.setSuffix(" mm")
            self.interface_depth_mm.setToolTip(
                "Strut: physical depth (mm) of the interface band centred on "
                "the strut surface. Re-voxelises the cell at rod_thickness "
                "± this depth (3-lattice trick) to define where the porosity "
                "injector carves voids. 0 disables. TPMS topologies use the "
                "interface-width fraction instead."
            )
            form.addRow("Interface shell depth (mm, strut):", self.interface_depth_mm)

            self.interface_cluster = self._cluster_spin()
            form.addRow("Interface cluster σ:", self.interface_cluster)

            self.bulk_phase1 = self._frac_spin()
            form.addRow("Bulk phase 1 fraction:", self.bulk_phase1)

            self.bulk_phase2 = self._frac_spin()
            form.addRow("Bulk phase 2 fraction:", self.bulk_phase2)

            self.bulk_cluster = self._cluster_spin()
            form.addRow("Bulk cluster σ:", self.bulk_cluster)

            # Wire dependent-field gating.
            self.interface_fraction.valueChanged.connect(self._sync_interface_gates)
            self.bulk_phase1.valueChanged.connect(self._sync_bulk_gates)
            self.bulk_phase2.valueChanged.connect(self._sync_bulk_gates)
            self._sync_interface_gates()
            self._sync_bulk_gates()
        else:
            self.mono_bulk = self._frac_spin()
            form.addRow("Bulk fraction:", self.mono_bulk)

            self.mono_cluster = self._cluster_spin()
            form.addRow("Bulk cluster σ:", self.mono_cluster)

            self.mono_bulk.valueChanged.connect(self._sync_mono_bulk_gates)
            self._sync_mono_bulk_gates()

        return box

    # ------------------------------------------------------------------
    # Dependent-field gating
    # ------------------------------------------------------------------

    def _sync_interface_gates(self, *_args) -> None:
        """Enable interface width / depth / cluster spinboxes only when fraction > 0."""
        active = bool(self.interface_fraction and self.interface_fraction.value() > 0)
        for w in (
            self.interface_width_pct,
            self.interface_depth_mm,
            self.interface_cluster,
        ):
            if w is not None:
                w.setEnabled(active)

    def _sync_bulk_gates(self, *_args) -> None:
        """Enable lattice bulk cluster spinbox only when at least one phase fraction > 0."""
        p1 = self.bulk_phase1.value() if self.bulk_phase1 else 0.0
        p2 = self.bulk_phase2.value() if self.bulk_phase2 else 0.0
        if self.bulk_cluster is not None:
            self.bulk_cluster.setEnabled(p1 > 0 or p2 > 0)

    # ------------------------------------------------------------------
    # Export formats
    # ------------------------------------------------------------------

    def _build_formats_box(self) -> QGroupBox:
        """Build a small QGroupBox of export-format checkboxes."""
        box = QGroupBox("Export Formats")
        row = QHBoxLayout(box)
        # FEA default: kfile + npz. STL / OBJ opt-in for users who want
        # a printable surface mesh alongside the simulation-ready k-file.
        defaults = {"kfile": True, "stl": False, "obj": False, "npz": True}
        for fmt, on in defaults.items():
            cb = QCheckBox(fmt)
            cb.setChecked(on)
            row.addWidget(cb)
            self.format_checkboxes[fmt] = cb
        row.addStretch(1)
        return box

    def selected_formats(self) -> tuple[str, ...]:
        """Return the user's selected export formats; falls back to k-file only when empty."""
        chosen = tuple(fmt for fmt, cb in self.format_checkboxes.items() if cb.isChecked())
        return chosen or ("kfile",)

    def _sync_mono_bulk_gates(self, *_args) -> None:
        """Enable monolithic bulk cluster spinbox only when bulk fraction > 0."""
        active = bool(self.mono_bulk and self.mono_bulk.value() > 0)
        if self.mono_cluster is not None:
            self.mono_cluster.setEnabled(active)

    @staticmethod
    def _frac_spin(default: float = 0.0) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setDecimals(4)
        s.setRange(0.0, 1.0)
        s.setSingleStep(0.01)
        s.setValue(default)
        return s

    @staticmethod
    def _cluster_spin() -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setDecimals(2)
        s.setRange(0.0, 100.0)
        s.setSingleStep(0.5)
        s.setValue(0.0)
        s.setSuffix(" vox")
        return s

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _populate_design_combo(self) -> None:
        if self.design_combo is None:
            return
        self.design_combo.clear()
        self.design_combo.addItem("Select Design...", None)

        designs_dir = app_config.USER_DATA_DIR / "lattice_designs"
        try:
            all_designs = scan_design_files(designs_dir)
        except Exception as exc:
            logger.warning("Failed to scan designs dir: %s", exc)
            all_designs = []

        self._design_files = [
            d for d in all_designs if d.class_uri == self.design_class_uri
        ]
        for d in self._design_files:
            self.design_combo.addItem(d.name, d.design_uri)

        if not self._design_files:
            self.design_combo.addItem(
                f"(no {self.family} designs found in {designs_dir})", None,
            )

    def _populate_batch_combo(self) -> None:
        if self.batch_combo is None:
            return
        self.batch_combo.clear()
        self.batch_combo.addItem("(none)", None)
        try:
            batches = self.ontology_manager.domain_queries.get_instances_of_class(
                _BATCH_CLASS_URI
            )
            for b in batches or ():
                uri = b["uri"]
                label = b.get(
                    "name", b.get("label", NamespaceManager.extract_local_name(uri))
                )
                self.batch_combo.addItem(label, uri)
        except Exception as exc:
            logger.warning("Failed to populate batch combo: %s", exc)

    def refresh(self) -> None:
        """Rescan designs + reload batches. Public hook for parent dialog."""
        self._populate_design_combo()
        self._populate_batch_combo()

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def selected_design(self) -> DesignFileInfo | None:
        if self.design_combo is None:
            return None
        idx = self.design_combo.currentIndex()
        if idx <= 0 or idx - 1 >= len(self._design_files):
            return None
        return self._design_files[idx - 1]

    def selected_batch_uri(self) -> str | None:
        if self.batch_combo is None:
            return None
        return self.batch_combo.currentData()

    def voxel_size_mm(self) -> float:
        return float(self.voxel_spin.value()) if self.voxel_spin else 0.05

    def seed(self) -> int:
        return int(self.seed_spin.value()) if self.seed_spin else 42

    def interface_depth_mm_value(self) -> float:
        """Return the lattice interface shell depth (mm), 0 disabled."""
        if self.interface_depth_mm is None:
            return 0.0
        return float(self.interface_depth_mm.value())

    def build_lattice_porosity(self) -> PorosityConfig:
        """Build a :class:`PorosityConfig` from the lattice porosity widgets."""
        return PorosityConfig(
            interface_fraction=float(self.interface_fraction.value()),
            interface_width_pct=float(self.interface_width_pct.value()),
            interface_cluster_size=float(self.interface_cluster.value()),
            interface_seed=self.seed(),
            bulk_fraction_phase1=float(self.bulk_phase1.value()),
            bulk_fraction_phase2=float(self.bulk_phase2.value()),
            bulk_cluster_size=float(self.bulk_cluster.value()),
            bulk_seed_phase1=self.seed(),
            bulk_seed_phase2=self.seed() + 1,
        )

    def build_monolithic_porosity(self) -> MonolithicPorosityConfig:
        """Build a :class:`MonolithicPorosityConfig` from the monolithic widgets."""
        return MonolithicPorosityConfig(
            bulk_fraction=float(self.mono_bulk.value()),
            bulk_cluster_size=float(self.mono_cluster.value()),
            bulk_seed=self.seed(),
        )


class FEAModelDialog(QDialog):
    """
    Modal dialog for attaching an FEA model to an existing specimen.

    Parameters
    ----------
    specimen_uri : str
        Full URI of the specimen this model belongs to.
    specimen_id : str
        Local id (e.g. ``"DYNML-A356-00001"``) — used as the model
        filename prefix.
    specimen_folder : Path
        Folder where the model ttl + sidecar artifacts are written.
    ontology_manager : OntologyManager
        Loaded ontology singleton.
    parent : QWidget or None

    Signals
    -------
    model_created : pyqtSignal[str, str]
        Emitted on a successful generation with
        ``(model_uri, model_ttl_path)``. The specimen form listens
        on this and appends ``dyn:hasModel`` onto the specimen ttl.
    """

    model_created = pyqtSignal(str, str)  # (model_uri, model_ttl_path)

    def __init__(
        self,
        *,
        specimen_uri: str,
        specimen_id: str,
        specimen_folder: Path,
        ontology_manager: OntologyManager,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.specimen_uri = specimen_uri
        self.specimen_id = specimen_id
        self.specimen_folder = Path(specimen_folder)
        self.ontology_manager = ontology_manager
        self.writer = FEAModelWriter(ontology_manager)

        self.setWindowTitle(f"Add FEA Model — {specimen_id}")
        self.setModal(True)
        self.resize(560, 620)

        self.tabs: QTabWidget | None = None
        self.lattice_form: _FEASubForm | None = None
        self.monolithic_form: _FEASubForm | None = None
        self.status_label: QLabel | None = None
        self.run_btn: QPushButton | None = None
        self.progress_bar: QProgressBar | None = None
        self._worker: GenerationWorker | None = None

        self._build_ui()

    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        header = QLabel(
            f"Specimen <b>{self.specimen_id}</b> — geometry will be derived "
            f"from the specimen's hasOriginalLength/Width/Height + hasShape."
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        self.tabs = QTabWidget()
        self.lattice_form = _FEASubForm(
            design_class_uri=_LATTICE_DESIGN_CLASS_URI,
            family="lattice",
            ontology_manager=self.ontology_manager,
            parent=self,
        )
        self.monolithic_form = _FEASubForm(
            design_class_uri=_MONOLITHIC_DESIGN_CLASS_URI,
            family="monolithic",
            ontology_manager=self.ontology_manager,
            parent=self,
        )
        self.tabs.addTab(self.lattice_form, "Lattice")
        self.tabs.addTab(self.monolithic_form, "Monolithic")
        layout.addWidget(self.tabs, stretch=1)

        status_row = QHBoxLayout()
        self.status_label = QLabel("Ready")
        status_row.addWidget(self.status_label, stretch=1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumWidth(180)
        status_row.addWidget(self.progress_bar)
        layout.addLayout(status_row)

        buttons = QDialogButtonBox()
        self.run_btn = buttons.addButton(
            "Generate", QDialogButtonBox.ButtonRole.AcceptRole,
        )
        self.run_btn.clicked.connect(self._on_run)
        close_btn = buttons.addButton(QDialogButtonBox.StandardButton.Close)
        close_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

    # ------------------------------------------------------------------

    def _active_form(self) -> _FEASubForm | None:
        if self.tabs is None:
            return None
        idx = self.tabs.currentIndex()
        return self.lattice_form if idx == 0 else self.monolithic_form

    def _on_run(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(
                self, "Already Running",
                "A generation is already in progress; wait for it to finish.",
            )
            return
        sub = self._active_form()
        if sub is None:
            return
        try:
            design_info = sub.selected_design()
            if design_info is None:
                QMessageBox.warning(self, "No Design", "Please pick a design.")
                return

            if sub.family == "lattice":
                target, kwargs = self._build_lattice_call(sub, design_info)
            else:
                target, kwargs = self._build_monolithic_call(sub, design_info)
        except Exception as exc:
            logger.error("FEA run setup failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Run Failed", str(exc))
            if self.status_label:
                self.status_label.setText(f"Failed: {exc}")
            return

        self._dispatch_worker(target, kwargs)

    # ------------------------------------------------------------------
    # Worker dispatch
    # ------------------------------------------------------------------

    def _dispatch_worker(self, target, kwargs: dict[str, Any]) -> None:
        self._worker = GenerationWorker(target=target, kwargs=kwargs)
        self._worker.progress.connect(self._on_progress)
        self._worker.succeeded.connect(self._on_success)
        self._worker.failed.connect(self._on_failure)
        self._worker.finished.connect(self._on_worker_finished)

        if self.run_btn:
            self.run_btn.setEnabled(False)
        if self.progress_bar:
            self.progress_bar.setVisible(True)
        if self.status_label:
            self.status_label.setText("Starting...")
        self._worker.start()

    def _on_progress(self, msg: str) -> None:
        if self.status_label:
            self.status_label.setText(msg)

    def _on_success(self, artifacts: object) -> None:
        if not isinstance(artifacts, dict):
            return
        ttl_path = artifacts.get("ttl")
        if ttl_path is None:
            return
        ttl_path = Path(str(ttl_path))
        model_uri = _model_uri_from_ttl_path(ttl_path)
        if self.status_label:
            self.status_label.setText(f"Saved: {ttl_path.name}")
        self.model_created.emit(model_uri, str(ttl_path))
        QMessageBox.information(
            self, "Done",
            f"FEA model written:\n{ttl_path}\n\n"
            + "\n".join(
                f"{fmt}: {p}"
                for fmt, p in artifacts.items() if fmt != "ttl"
            ),
        )
        self.accept()

    def _on_failure(self, msg: str) -> None:
        if self.status_label:
            self.status_label.setText(f"Failed: {msg}")
        QMessageBox.critical(self, "Run Failed", msg)

    def _on_worker_finished(self) -> None:
        if self.run_btn:
            self.run_btn.setEnabled(True)
        if self.progress_bar:
            self.progress_bar.setVisible(False)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

    # ------------------------------------------------------------------
    # Call-builders (no I/O — return (target, kwargs) for the worker)
    # ------------------------------------------------------------------

    def _build_lattice_call(
        self, sub: _FEASubForm, design_info: DesignFileInfo,
    ) -> tuple[Any, dict[str, Any]]:
        design_fields = load_lattice_design_fields(
            design_info.path, self.ontology_manager.graph,
        )
        # Build a LatticeConfig — specimen size / shape / cylinder are
        # overridden by FEAModelWriter from the specimen ttl. Interface
        # shell depth comes from the FEA dialog (per-realisation porosity
        # geometry — moved off the design 2026-05-22).
        base_config = LatticeConfig(
            voxel_size_mm=sub.voxel_size_mm(),
            seed=sub.seed(),
            interface_depth_mm=sub.interface_depth_mm_value(),
            **design_fields,
        )
        porosity_config = sub.build_lattice_porosity()
        export_cfg = ExportConfig(formats=sub.selected_formats(), symmetry="full")

        kwargs = dict(
            specimen_uri=self.specimen_uri,
            specimen_id=self.specimen_id,
            specimen_folder=self.specimen_folder,
            base_config=base_config,
            porosity_config=porosity_config,
            design_uri=design_info.design_uri,
            export_config=export_cfg,
            wasinformedby_batch_uri=sub.selected_batch_uri(),
        )
        return self.writer.write_lattice_fea_model, kwargs

    def _build_monolithic_call(
        self, sub: _FEASubForm, design_info: DesignFileInfo,
    ) -> tuple[Any, dict[str, Any]]:
        design_uri, mat_uri = load_monolithic_design_material(design_info.path)
        material_name = NamespaceManager.extract_local_name(mat_uri)
        base_config = MonolithicConfig(
            voxel_size_mm=sub.voxel_size_mm(),
            material_name=material_name,
            seed=sub.seed(),
        )
        porosity_config = sub.build_monolithic_porosity()
        export_cfg = ExportConfig(formats=sub.selected_formats(), symmetry="full")

        kwargs = dict(
            specimen_uri=self.specimen_uri,
            specimen_id=self.specimen_id,
            specimen_folder=self.specimen_folder,
            base_config=base_config,
            porosity_config=porosity_config,
            design_uri=design_uri,
            export_config=export_cfg,
            wasinformedby_batch_uri=sub.selected_batch_uri(),
        )
        return self.writer.write_monolithic_fea_model, kwargs


def _model_uri_from_ttl_path(ttl_path: Path) -> str:
    """
    Reverse the ``{id}_model_{NNN}.ttl`` filename → ``dyn:`` URI mapping.

    Delegates to :func:`rdf_core.create_instance_uri` so the
    hyphen → underscore normalisation rule lives in exactly one place.
    Adding any normalisation step there (Unicode, etc.) propagates
    here automatically.
    """
    from ...parsers import rdf_core
    return str(rdf_core.create_instance_uri(Path(ttl_path).stem))

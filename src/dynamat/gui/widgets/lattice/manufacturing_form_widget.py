"""
``ManufacturingFormWidget`` — orchestrates manufacturing-model generation.

Role
----
GUI surface for running the manufacturing pipeline:

1. User picks an existing :class:`dyn:LatticeDesign` or
   :class:`dyn:MonolithicDesign` from
   ``user_data/lattice_designs/``.
2. User picks an existing :class:`dyn:SpecimenBatchID` from the
   ontology graph (catalog individuals + any user_data batches).
3. User configures runtime parameters (specimen size, shape,
   ring features, voxel pitch, symmetry, output formats, mesh
   decimation) via :class:`OntologyFormBuilder` for the relevant
   :class:`dyn:LatticeManufacturingInstance` /
   :class:`dyn:MonolithicManufacturingInstance` class. Form groups
   render in order Geometry (1) → RingFeatures (2) → Porosity (4,
   FEA-only, not shown here) → ExportConfig (99). The ExportConfig
   group bundles ``dyn:hasOutputFormat`` (multi-valued, replaces
   the prior inline checkboxes), ``dyn:hasSymmetryMode``,
   ``dyn:hasVoxelSize``, ``dyn:hasMeshStepSize`` / ``dyn:hasMeshSimplify``
   (the last two only visible when STL is in the selected formats).
4. User hits "Run Generation"; the widget loads the design fields
   from the chosen ttl, merges with the runtime form, builds the
   appropriate config dataclass, and fires
   :class:`ManufacturingModelWriter` synchronously.

Lives alongside :class:`LatticeDesignFormWidget`; registered as a
separate "Lattice Manufacturing" activity in the main window.

Ontology Terms
--------------
- :class:`dyn:LatticeManufacturingInstance`,
  :class:`dyn:MonolithicManufacturingInstance` — runtime forms
- :class:`dyn:LatticeDesign`, :class:`dyn:MonolithicDesign` —
  loaded via :func:`scan_design_files`
- :class:`dyn:SpecimenBatchID` — batch picker source

Related Modules
---------------
- :mod:`dynamat.gui.parsers.model_writer` —
  :class:`ManufacturingModelWriter` does the heavy lifting
- :mod:`dynamat.gui.parsers.lattice_writer_helpers` — design
  loading + config-field extraction helpers
- :mod:`dynamat.gui.widgets.lattice.design_form_widget` — sibling
  widget that creates the designs this widget consumes

Notes
-----
Phase 7B ships with synchronous generation — clicking Run blocks the
UI until the pipeline returns. Worker-thread / progress-streaming
support will land separately when generation times warrant it
(production lattice runs can take minutes; smoke configs are
near-instant).
"""
from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QFont
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

try:
    import numpy as np
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    _MATPLOTLIB_AVAILABLE = True

    # Three-phase discrete colormap so void / phase1 / phase2 stand
    # apart in the preview. The default 'gray' cmap with vmin=0/vmax=2
    # mapped phase 1 to mid-gray and made cylinder-clipped slices
    # (mostly void) read as solid black. Using primary colors instead.
    _PHASE_COLORS = ("#101010", "#6688cc", "#cc6644")
    _PHASE_LABELS = ("Void", "Phase 1", "Phase 2")
    _PHASE_CMAP = ListedColormap(_PHASE_COLORS)
except ImportError:
    _MATPLOTLIB_AVAILABLE = False
    _PHASE_CMAP = None
    _PHASE_COLORS = ()
    _PHASE_LABELS = ()

from ....config import config as app_config
from ....lattice_generation import ExportConfig, LatticeConfig, PorosityConfig
from ....lattice_generation.monolithic import MonolithicConfig, MonolithicPorosityConfig
from ....ontology import OntologyManager
from ....ontology.core.namespace_manager import NamespaceManager
from ....ontology.query import InstanceQueryBuilder
from ...builders import OntologyFormBuilder
from ...sync_ui import push_saved_paths
from ...parsers import (
    FEAModelWriter,
    GenerationResult,
    ManufacturingModelWriter,
    rdf_core,
)
from ...parsers.lattice_writer_helpers import (
    DesignFileInfo,
    load_lattice_design_fields,
    load_monolithic_design_material,
    scan_design_files,
    shape_uri_to_pipeline,
    uri_to_code_name,
)
from ..base.entity_selector import EntitySelectorConfig, EntitySelectorDialog
from .generation_worker import GenerationWorker

logger = logging.getLogger(__name__)


_LATTICE_INSTANCE_CLASS_URI = "https://dynamat.utep.edu/ontology#LatticeManufacturingInstance"
_MONOLITHIC_INSTANCE_CLASS_URI = "https://dynamat.utep.edu/ontology#MonolithicManufacturingInstance"
# Per-realisation FEA model class — family-agnostic (lattice vs monolithic
# is carried by the referenced design). Same class the per-specimen FEA
# widget renders; the batch-FEA variant mode re-roots it at a batch.
_MODEL_INSTANCE_CLASS_URI = "https://dynamat.utep.edu/ontology#ModelInstance"
_LATTICE_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#LatticeDesign"
_MONOLITHIC_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#MonolithicDesign"
_BATCH_CLASS_URI = "https://dynamat.utep.edu/ontology#SpecimenBatchID"

_DYN_NS = "https://dynamat.utep.edu/ontology#"

#: Form-facing predicate for the user's model label.  The FEA-variant form
#: renders this; the writer stores its value as rdfs:label on the Model node.
#: Edit-reopen maps the stored rdfs:label back onto this field.
_MODEL_LABEL_PRED = f"{_DYN_NS}hasModelLabel"
_RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"

# Model-kind toggle values — drives which class the sub-form renders +
# which writer it dispatches to (manufacturing as-built vs FEA mesh variant).
_KIND_MANUFACTURING = "manufacturing"
_KIND_FEA = "fea"


def _form_value(form_data: dict[str, Any], local_name: str) -> Any:
    """Return form_data value for a ``dyn:`` property identified by local name."""
    return form_data.get(_DYN_NS + local_name)


def _scalar_value(form_data: dict[str, Any], local_name: str, cast):
    """Cast a plain-scalar ``dyn:`` form field, or ``None`` when absent/blank.

    Mirrors the helper in the per-specimen FEA widget — used by the
    batch-FEA porosity / export builders to read float / int knobs.
    """
    raw = form_data.get(_DYN_NS + local_name)
    if raw is None or raw == "":
        return None
    try:
        return cast(raw)
    except (TypeError, ValueError):
        return None


def _qv_value(form_data: dict[str, Any], local_name: str) -> float | None:
    """Extract the numeric value from a QuantityValueDict in form_data."""
    raw = _form_value(form_data, local_name)
    if isinstance(raw, dict) and "value" in raw:
        return float(raw["value"])
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


class _VoxelPreviewPanel(QWidget):
    """
    Right-side visualization pane for the manufacturing widget.

    Hosts a :class:`QTabWidget` with two tabs, each backed by a
    :class:`MatplotlibPlotWidget` (the platform's standard plot widget,
    so the user gets the same matplotlib toolbar / save / settings UX
    they see in every other analysis page):

    - **Cross-sectional view (2×2):** four top-down Z-slices evenly
      spaced along Z. X-Y plane.
    - **Longitudinal view (2×1):** two cross-sections perpendicular to
      the Y axis at the 25th and 75th percentile of ``ny``, showing
      the X-Z plane. Lets the user see the vertical lattice structure
      (struts through Z, ring features on the ends).

    A shared phase legend (Void / Phase 1 / Phase 2) sits on each
    figure so the colour mapping is unambiguous regardless of which
    tab is active. The panel stays empty (placeholder text) until a
    generation run succeeds and :meth:`update_from_npz` is called with
    the NPZ artifact path.

    Notes
    -----
    Intermediate pipeline stages (bulk voxel grid → porosity injection
    → cylinder clip) are not yet exposed because the worker only
    carries the final artifacts in its ``succeeded`` payload; capturing
    intermediates needs writer-side plumbing (planned follow-up). The
    NPZ is always written when ``"npz"`` is in the export formats — if
    the user disables NPZ the panel reports it and surfaces nothing.
    """

    def __init__(
        self,
        ontology_manager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.logger = logging.getLogger(__name__)
        self.ontology_manager = ontology_manager
        self.tabs: QTabWidget | None = None
        self.cross_plot = None  # MatplotlibPlotWidget
        self.longitudinal_plot = None  # MatplotlibPlotWidget
        self.ttl_edit: QPlainTextEdit | None = None
        self.summary_edit: QPlainTextEdit | None = None
        self.placeholder: QLabel | None = None
        self._material_uris: list[str | None] = []     # of the rendered model
        self._build_ui()

    def _controlled_materials(self) -> list[str]:
        """Export-controlled materials of the rendered model."""
        from ....ontology.query import export_controlled_names

        return export_controlled_names(self.ontology_manager, self._material_uris)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        if not _MATPLOTLIB_AVAILABLE:
            self.placeholder = QLabel(
                "matplotlib is not installed — install it to enable\n"
                "the voxel preview panel."
            )
            self.placeholder.setStyleSheet("color: gray; padding: 24px;")
            self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(self.placeholder, stretch=1)
            return

        # Reuse the platform's standard MatplotlibPlotWidget for each
        # tab — it carries the navigation toolbar + plot-settings dialog
        # the user already knows from the SHPB / calibration analysis
        # surfaces, even though the content here is image-based rather
        # than line-plot-based. We render imshow heatmaps directly onto
        # each widget's ``.figure``.
        from ..plotting import create_plot_widget

        self.tabs = QTabWidget()
        try:
            self.cross_plot = create_plot_widget(
                self.ontology_manager,
                self.ontology_manager.qudt_manager,
                show_toolbar=True,
            )
            self.longitudinal_plot = create_plot_widget(
                self.ontology_manager,
                self.ontology_manager.qudt_manager,
                show_toolbar=True,
            )
        except Exception as exc:
            self.logger.error("Failed to create plot widgets: %s", exc, exc_info=True)
            err = QLabel(f"Plot widget creation failed:\n{exc}")
            err.setStyleSheet("color: red; padding: 12px;")
            err.setWordWrap(True)
            layout.addWidget(err, stretch=1)
            return

        for plot in (self.cross_plot, self.longitudinal_plot):
            plot.controlled_materials = self._controlled_materials
        self.tabs.addTab(self.cross_plot, "Cross-sectional view")
        self.tabs.addTab(self.longitudinal_plot, "Longitudinal view")

        # TTL preview tab — populated by Run (Preview) via the writer's
        # build_preview_graph helper. Read-only monospace text editor;
        # mirrors the IndividualManager preview pattern.
        self.ttl_edit = QPlainTextEdit()
        self.ttl_edit.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.ttl_edit.setFont(mono)
        self.ttl_edit.setPlaceholderText(
            "Run a generation to render the staged Instance + Activity + "
            "Artifact bundle as Turtle. Updates on every successful Run."
        )
        self.tabs.addTab(self.ttl_edit, "TTL Preview")

        # Summary tab — voxel statistics from the staged VoxelResult.
        self.summary_edit = QPlainTextEdit()
        self.summary_edit.setReadOnly(True)
        self.summary_edit.setFont(mono)
        self.summary_edit.setPlaceholderText(
            "Voxel-grid statistics appear here after a successful Run."
        )
        self.tabs.addTab(self.summary_edit, "Summary")

        layout.addWidget(self.tabs, stretch=1)

        self.placeholder = QLabel(
            "Run a generation to render the final specimen.\n"
            "Requires the NPZ format to be selected."
        )
        self.placeholder.setStyleSheet("color: gray; padding: 6px;")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.placeholder)

        self._draw_placeholder_axes()

    def _draw_placeholder_axes(self) -> None:
        """Render empty axes on each tab's figure so they aren't blank."""
        for plot in (self.cross_plot, self.longitudinal_plot):
            if plot is None:
                continue
            fig = plot.figure
            fig.clear()
            ax = fig.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, "(no data yet)", ha="center", va="center",
                    fontsize=10, color="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            plot.canvas.draw_idle()

    def update_from_npz(
        self,
        npz_path: Path,
        *,
        extra_summary_lines: list[str] | None = None,
        material_uris: list[str | None] | None = None,
    ) -> None:
        """Load *npz_path* and render both tabs' figures.

        Silently bails (with a status update) when matplotlib is
        unavailable or the file does not exist.

        ``extra_summary_lines`` are appended to the Summary tab below
        the standard VoxelResult stats — used by the FEA Run-preview
        path to surface MeshStats (element/node counts) and porosity
        targets when the GenerationResult carries them.

        Parameters
        ----------
        npz_path : pathlib.Path
            The saved voxel archive to render. A missing file is a
            no-op with a status update, not an error.
        extra_summary_lines : list of str or None, keyword-only, optional
            Appended to the Summary tab below the standard VoxelResult
            stats.
        material_uris : list of (str or None) or None, keyword-only, optional
            The model's batch or materials; exporting a figure's data warns
            when one is export controlled.
        """
        if (not _MATPLOTLIB_AVAILABLE
                or self.cross_plot is None or self.longitudinal_plot is None):
            return
        try:
            from ....lattice_generation import load_voxels
        except ImportError as exc:
            self.logger.warning("Cannot import load_voxels: %s", exc)
            return
        if not Path(npz_path).exists():
            self.logger.warning("NPZ artefact missing: %s", npz_path)
            return
        try:
            result = load_voxels(Path(npz_path))
        except Exception as exc:
            self.logger.error("Failed to load NPZ %s: %s", npz_path, exc, exc_info=True)
            if self.placeholder is not None:
                self.placeholder.setText(f"Failed to load NPZ:\n{exc}")
            return

        phases = result.phases
        nx, ny, nz = phases.shape

        self._render_cross_section(phases, nz, Path(npz_path).stem)
        self._render_longitudinal(phases, ny)
        self._material_uris = list(material_uris or [])
        self.cross_plot.canvas.draw_idle()
        self.longitudinal_plot.canvas.draw_idle()
        self._update_summary(result, npz_path, extra_lines=extra_summary_lines)

        if self.placeholder is not None:
            total = phases.size
            void_count = int((phases == 0).sum())
            p1_count = int((phases == 1).sum())
            p2_count = int((phases == 2).sum())
            self.placeholder.setText(
                f"{Path(npz_path).name}  "
                f"{nx}×{ny}×{nz} voxels  |  "
                f"void {void_count/total:.0%}  "
                f"p1 {p1_count/total:.0%}  "
                f"p2 {p2_count/total:.0%}"
            )

    def set_ttl_preview(self, ttl_text: str) -> None:
        """Set the TTL Preview tab contents to *ttl_text*.

        Called by the parent sub-form after Run (Preview) succeeds —
        the writer's ``build_preview_graph`` produces the staged
        Instance + Activity + Artifact bundle and the parent
        serialises it to Turtle for display here.
        """
        if self.ttl_edit is not None:
            self.ttl_edit.setPlainText(ttl_text)

    def _update_summary(
        self,
        voxel_result,
        npz_path: Path,
        *,
        extra_lines: list[str] | None = None,
    ) -> None:
        """Populate the Summary tab from a loaded :class:`VoxelResult`.

        ``extra_lines`` are appended verbatim below the standard
        voxel-stats block — typically MeshStats + porosity targets
        from the calling widget.  Empty / None → no extras.
        """
        if self.summary_edit is None:
            return
        phases = voxel_result.phases
        nx, ny, nz = phases.shape
        # Physical extents — voxel_to_mm is a 3-tuple of mm-per-voxel
        # pitches. Multiply pointwise to get the bounding box in mm.
        vx, vy, vz = getattr(voxel_result, "voxel_to_mm", (1.0, 1.0, 1.0))
        mm_x, mm_y, mm_z = nx * vx, ny * vy, nz * vz

        total = phases.size
        void_count = int((phases == 0).sum())
        p1_count = int((phases == 1).sum())
        p2_count = int((phases == 2).sum())
        solid_count = p1_count + p2_count
        volume_fraction = solid_count / total if total > 0 else 0.0

        lines = [
            f"VoxelResult: ({nx}, {ny}, {nz}) voxels "
            f"({mm_x:.2f} x {mm_y:.2f} x {mm_z:.2f} mm)",
            f"  Phase 1: {p1_count:,} voxels",
            f"  Phase 2: {p2_count:,} voxels",
            f"  Void:    {void_count:,} voxels",
            f"  Volume fraction: {volume_fraction:.2%}",
            "",
            f"Source: {Path(npz_path).name}",
        ]
        if extra_lines:
            lines.append("")
            lines.extend(extra_lines)
        self.summary_edit.setPlainText("\n".join(lines))

    def _render_cross_section(self, phases, nz: int, title: str) -> None:
        """Render the 2×2 Z-slice grid (cross-sectional view) with phase legend."""
        # 4 evenly-spaced Z indices including endpoints; dedupe so
        # tiny grids collapse gracefully without raising on duplicates.
        z_indices = list(dict.fromkeys(
            int(round(i)) for i in np.linspace(0, max(nz - 1, 0), 4)
        ))
        # Pad with -1 sentinels so we always have 4 slots for the 2×2.
        while len(z_indices) < 4:
            z_indices.append(-1)
        labels = ["Bottom", "Lower-Mid", "Upper-Mid", "Top"]

        fig = self.cross_plot.figure
        fig.clear()
        axes = fig.subplots(2, 2)
        for ax, zi, label in zip(axes.flat, z_indices, labels):
            if zi < 0:
                ax.set_visible(False)
                continue
            ax.imshow(
                phases[:, :, zi].T,
                cmap=_PHASE_CMAP,
                vmin=0, vmax=2,
                origin="lower",
                interpolation="nearest",
            )
            ax.set_title(f"{label}  Z={zi}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(title, fontsize=10)
        legend_handles = [
            Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=lab)
            for c, lab in zip(_PHASE_COLORS, _PHASE_LABELS)
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=9,
            labelcolor="white",
            bbox_to_anchor=(0.5, -0.02),
        )

    def _render_longitudinal(self, phases, ny: int) -> None:
        """Render the 2×1 Y-slice longitudinal view at y = 25% and 75% of ``ny``.

        Two stacked panels (rows), each a slice perpendicular to Y
        showing the Z–X plane with Z reading horizontally so the long
        axis of the specimen spans the canvas width and Y=25% / Y=75%
        stack vertically for easy side-by-side comparison.
        """
        y_indices = (
            max(0, int(round(0.25 * (ny - 1)))),
            max(0, int(round(0.75 * (ny - 1)))),
        )
        labels = ("Y 25%", "Y 75%")

        fig = self.longitudinal_plot.figure
        fig.clear()
        axes = fig.subplots(2, 1, squeeze=False)
        for ax, yi, label in zip(axes[:, 0], y_indices, labels):
            # phases[x, y, z] sliced at fixed y → 2-D array indexed
            # (x, z). No transpose: imshow draws rows top-to-bottom and
            # columns left-to-right, so passing (x, z) with origin
            # "lower" puts Z horizontal (columns) and X vertical (rows).
            # The specimen's long Z axis then runs across the canvas
            # width, which is what the user asked for.
            ax.imshow(
                phases[:, yi, :],
                cmap=_PHASE_CMAP,
                vmin=0, vmax=2,
                origin="lower",
                interpolation="nearest",
                aspect="auto",
            )
            ax.set_title(f"{label}  Y={yi}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle("Longitudinal view (Z–X plane)", fontsize=10)
        legend_handles = [
            Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=lab)
            for c, lab in zip(_PHASE_COLORS, _PHASE_LABELS)
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=9,
            labelcolor="white",
            bbox_to_anchor=(0.5, -0.02),
        )

    def reset(self) -> None:
        """Restore the empty placeholder state."""
        if self.placeholder is not None:
            self.placeholder.setText(
                "Run a generation to render the final specimen.\n"
                "Requires the NPZ format to be selected."
            )
        self._draw_placeholder_axes()


class _ManufacturingSubForm(QWidget):
    """
    Manufacturing sub-form for one design family (Lattice or Monolithic).

    Composes a design-picker + batch-picker + runtime form +
    Run button. Encapsulates the per-family flow so the parent
    widget's tab widget is just a thin host.

    Parameters
    ----------
    instance_class_uri : str
        Full URI of the manufacturing instance class
        (``LatticeManufacturingInstance`` /
        ``MonolithicManufacturingInstance``); drives form
        rendering.
    design_class_uri : str
        Full URI of the matching design class; used to filter the
        design-picker combo.
    family : str
        Either ``"lattice"`` or ``"monolithic"`` — switches the
        Run-button branch.
    ontology_manager : OntologyManager
        Loaded ontology singleton.
    """

    run_completed = pyqtSignal(dict)  # emits the writer's artifact dict

    def __init__(
        self,
        *,
        instance_class_uri: str,
        design_class_uri: str,
        family: str,
        ontology_manager: OntologyManager,
        main_window=None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.instance_class_uri = instance_class_uri
        self.design_class_uri = design_class_uri
        self.family = family
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.writer = ManufacturingModelWriter(ontology_manager)
        # FEA-variant writer — the model-kind toggle re-roots the FEA
        # per-realisation flow at this batch (geometry user-input, model
        # back-linked by dyn:hasModelBatch, bundle under batches/{id}/).
        self.fea_writer = FEAModelWriter(ontology_manager)
        # "manufacturing" (as-built, default) | "fea" (mesh variant).
        self.model_kind = _KIND_MANUFACTURING

        self.form_builder = OntologyFormBuilder(ontology_manager)
        self.model_kind_combo: QComboBox | None = None
        self.design_combo: QComboBox | None = None
        self.batch_combo: QComboBox | None = None
        self.form_scroll: QScrollArea | None = None
        self.form_widget: QWidget | None = None
        self.run_btn: QPushButton | None = None
        self.save_btn: QPushButton | None = None
        self.status_label: QLabel | None = None
        self.progress_bar: QProgressBar | None = None
        self.preview_panel: _VoxelPreviewPanel | None = None
        self.content_splitter: QSplitter | None = None
        self._design_files: list[DesignFileInfo] = []
        self._worker: GenerationWorker | None = None

        # Staged-run state — Run produces a GenerationResult held in
        # memory + a temp folder; Save promotes them to user_data and
        # writes the TTL with SHACL validation. Mirrors the calibration
        # wizard's iterate-then-export pattern.
        self._pending_run: GenerationResult | None = None
        self._temp_dir: Path | None = None
        self._current_op: str | None = None  # "generate" | "save"

        # Load-existing state — shared index over
        # batches/*/*_ModelGen_NNN/*.ttl for this sub-form's instance
        # class.  Fetched from the OntologyManager registry on first
        # Load click; rescans automatically when the model writer bumps
        # ``disk_reload_count``.
        self.instance_query_builder: InstanceQueryBuilder | None = None
        self._loaded_model_uri: str | None = None
        self._loaded_bundle_path: Path | None = None
        # Edit-existing (overwrite) state — set by load_existing, consumed
        # by _on_save (force_model_number + preserved/modified provenance).
        self._edit_model_number: int | None = None
        self._edit_created: dict[str, Any] | None = None

        self._build_ui()
        # Batch first — the design list filters on the selected batch.
        self._populate_batch_combo()
        self._populate_design_combo()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # Horizontal splitter: left frame (Structure Metadata aux panel
        # + ontology-driven form) | right frame (voxel preview tabs).
        # The aux panel sits *inside* the left frame so the Structure
        # Metadata group + the form's other groups all live together on
        # the left and the right pane is purely the preview surface.
        left_frame = QWidget()
        left_layout = QVBoxLayout(left_frame)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)
        left_layout.addWidget(self._build_aux_panel())

        # Ontology-driven form for the runtime fields. The export-format
        # selector (dyn:hasOutputFormat), mesh decimation knobs
        # (hasMeshStepSize / hasMeshSimplify), symmetry crop, and voxel
        # pitch live in the ExportConfig form group (replaces the prior
        # inline QCheckBox row).
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.form_scroll = scroll
        self._rebuild_form()
        left_layout.addWidget(scroll, stretch=1)

        self.preview_panel = _VoxelPreviewPanel(self.ontology_manager, self)
        self.content_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.content_splitter.addWidget(left_frame)
        self.content_splitter.addWidget(self.preview_panel)
        self.content_splitter.setSizes([600, 400])
        self.content_splitter.setCollapsible(0, False)
        self.content_splitter.setCollapsible(1, True)
        layout.addWidget(self.content_splitter, stretch=1)

        # Bottom: Run (preview) + Save (persist) + status + progress.
        # Run stages artifacts to a temp folder and renders the
        # preview; nothing lands in user_data and no SHACL fires. Save
        # promotes the staged run to ``user_data/batches/{batch_id}/``
        # with SHACL validation and TTL emission. Save is disabled
        # until a Run completes.
        bottom = QHBoxLayout()
        self.run_btn = QPushButton("Run (Preview)")
        self.run_btn.setToolTip(
            "Run the manufacturing pipeline with the chosen design + "
            "runtime parameters. Artifacts are staged to a temporary "
            "folder and rendered in the preview; nothing is persisted "
            "until you click Save."
        )
        self.run_btn.clicked.connect(self._on_run)
        bottom.addWidget(self.run_btn)

        self.save_btn = QPushButton("Save to Batch")
        self.save_btn.setToolTip(
            "Validate the staged run against SHACL and persist it to "
            "user_data/batches/{batch_id}/. Disabled until a Run "
            "succeeds."
        )
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._on_save)
        bottom.addWidget(self.save_btn)

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("padding-left: 16px;")
        bottom.addWidget(self.status_label, stretch=1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # Indeterminate
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumWidth(180)
        bottom.addWidget(self.progress_bar)
        layout.addLayout(bottom)

    def _active_class_uri(self) -> str:
        """Form-render target for the current model kind.

        FEA variants render the family-agnostic ``dyn:ModelInstance``
        (porosity + transform groups, editable geometry); the
        manufacturing kind renders this sub-form's manufacturing
        instance class (ring features, no porosity).
        """
        if self.model_kind == _KIND_FEA:
            return _MODEL_INSTANCE_CLASS_URI
        return self.instance_class_uri

    def _rebuild_form(self) -> None:
        """(Re)build the ontology form against the active model kind's class.

        Called once at construction and again whenever the model-kind
        toggle flips. Swaps the scroll-area's inner widget so the form
        groups match the selected class.
        """
        if self.form_scroll is None:
            return
        class_uri = self._active_class_uri()
        try:
            self.form_widget = self.form_builder.build_form(class_uri, self.form_scroll)
            self.form_scroll.setWidget(self.form_widget)
            self._filter_unsupported_shapes()
        except Exception as exc:
            logger.error("Failed to build %s form: %s", class_uri, exc, exc_info=True)
            err = QLabel(f"Failed to build form for {class_uri}:\n{exc}")
            err.setStyleSheet("color: red; padding: 12px;")
            err.setWordWrap(True)
            self.form_scroll.setWidget(err)
            self.form_widget = None

    def _on_model_kind_changed(self) -> None:
        """Swap form class + writer target when the model-kind toggle flips.

        Discards any staged run (its config no longer matches the new
        form), rebuilds the form, resets the preview, and relabels the
        Save button. Both kinds persist to the batch folder — the
        manufacturing kind as the single as-built model, the FEA kind as
        one of N mesh variants.
        """
        if self.model_kind_combo is None:
            return
        self.model_kind = self.model_kind_combo.currentData() or _KIND_MANUFACTURING
        self._clear_edit_context()
        self._discard_staged_run()
        self._rebuild_form()
        if self.preview_panel is not None:
            self.preview_panel.reset()
            self.preview_panel.set_ttl_preview("")
        is_fea = self.model_kind == _KIND_FEA
        if self.save_btn is not None:
            self.save_btn.setText("Save FEA Variant" if is_fea else "Save to Batch")
        if self.status_label is not None:
            self.status_label.setText(
                "FEA mesh variant mode — geometry is user input; each "
                "Run then Save adds a variant to the batch."
                if is_fea else "Ready"
            )

    def _build_aux_panel(self) -> QGroupBox:
        """Build the Structure Metadata group — design + batch selectors.

        Labels come from each property's ``gui:hasDisplayName`` annotation
        (or ``rdfs:label`` fallback) so they match the visual conventions
        the rest of the ontology-driven form uses. The combos themselves
        stay hand-coded — the design picker is filesystem-driven
        (scans ``user_data/lattice_designs/``) and the batch picker
        already pulls from the ontology graph via
        ``domain_queries.get_instances_of_class``; neither shape fits
        the form-builder's class-domain auto-discovery cleanly.
        """
        box = QGroupBox("Structure Metadata")
        form = QFormLayout(box)

        # Model-kind toggle — swaps the whole sub-form between the
        # as-built manufacturing model (one per batch) and FEA mesh
        # variants (N per batch; porosity + transform groups, geometry
        # user-input). See _on_model_kind_changed.
        self.model_kind_combo = QComboBox()
        self.model_kind_combo.addItem("Manufacturing (as-built)", _KIND_MANUFACTURING)
        self.model_kind_combo.addItem("FEA mesh variant", _KIND_FEA)
        self.model_kind_combo.setToolTip(
            "Manufacturing: the single as-built model for this batch.\n"
            "FEA mesh variant: a porosity x transform sweep variant — each "
            "Run -> Save adds one variant under the batch folder."
        )
        self.model_kind_combo.currentIndexChanged.connect(self._on_model_kind_changed)
        form.addRow("Model Kind:", self.model_kind_combo)

        design_label = self._ontology_display_label(
            "https://dynamat.utep.edu/ontology#usedDesign",
            fallback="Design",
        )
        batch_label = self._ontology_display_label(
            "https://dynamat.utep.edu/ontology#hasSpecimenBatchID",
            fallback="Batch ID",
        )

        # Batch first — the design list is filtered by the selected
        # batch's already-attributed designs, so the user picks a batch
        # before a design.
        self.batch_combo = QComboBox()
        self.batch_combo.setToolTip(
            "Pick the SpecimenBatchID this run is for. Catalog batches plus "
            "any user-defined batches in the ontology graph. The Design list "
            "below filters to the designs already attributed to this batch."
        )
        self.batch_combo.currentIndexChanged.connect(self._on_batch_changed)
        form.addRow(f"{batch_label}:", self.batch_combo)

        self.design_combo = QComboBox()
        self.design_combo.setToolTip(
            f"Pick a {self.family} design. Filtered to designs already used by "
            "the selected batch's models; an empty/new batch shows all "
            f"{self.family} designs so the first model attributes one."
        )
        form.addRow(f"{design_label}:", self.design_combo)

        return box

    def _on_batch_changed(self) -> None:
        """Re-filter the design combo when the selected batch changes.

        The design list is constrained to designs already attributed to
        the batch (its models' ``dyn:usedDesign``) — see
        :meth:`_populate_design_combo`. A batch switch also drops any
        edit-existing context (the loaded model belonged to the prior
        batch).
        """
        self._clear_edit_context()
        self._populate_design_combo()

    def _ontology_display_label(self, property_uri: str, *, fallback: str) -> str:
        """Resolve a property's user-visible label from its ontology annotations.

        Looks up ``gui:hasDisplayName`` first, then ``rdfs:label``. Returns
        *fallback* if neither annotation exists (e.g. for a property whose
        GUI annotations were intentionally stripped).
        """
        try:
            from rdflib import URIRef
            from rdflib.namespace import RDFS
            graph = self.ontology_manager.graph
            gui_display = URIRef("https://dynamat.utep.edu/ontology/gui#hasDisplayName")
            for _, _, lit in graph.triples((URIRef(property_uri), gui_display, None)):
                return str(lit)
            for _, _, lit in graph.triples((URIRef(property_uri), RDFS.label, None)):
                return str(lit)
        except Exception as exc:
            logger.debug("Label lookup failed for %s: %s", property_uri, exc)
        return fallback

    def _filter_unsupported_shapes(self) -> None:
        """Strip :class:`dyn:DogboneShape` from the shape combo.

        The lattice / monolithic pipelines do not support dogbone
        geometry (``SHAPE_URI_TO_PIPELINE`` enumerates only block +
        cylinder). The :class:`dyn:Shape` catalog still carries the
        Dogbone individual because the SHPB specimen form uses it,
        so the GUI form-builder picks it up automatically when it
        renders the :class:`dyn:hasModelShape` combo. Remove it
        here so the user can't pick an option that would raise on
        save. Tactical fix scoped to this widget; a SHACL ``sh:in``
        on the property shape would enforce it ontologically but
        does not affect dropdown population — that's a separate
        widget-factory feature.
        """
        if self.form_widget is None:
            return
        form_fields = self.form_widget.form_fields
        shape_uri = f"{_DYN_NS}hasModelShape"
        field = form_fields.get(shape_uri)
        if field is None:
            return
        combo = getattr(field, "widget", None)
        if not isinstance(combo, QComboBox):
            return
        for i in range(combo.count() - 1, -1, -1):
            data = combo.itemData(i)
            if data and "DogboneShape" in str(data):
                combo.removeItem(i)

    def _selected_formats_from_form(self, form_data: dict[str, Any]) -> tuple[str, ...]:
        """Translate the multi-valued ``hasOutputFormat`` form field into pipeline codes.

        The form-builder hands back a list of URIs (LatticeExportFormat
        individuals) for the multi-select object widget. Each URI is
        resolved to its ``dyn:hasCodeName`` string ("kfile" / "stl" /
        "obj" / "npz") so the pipeline's :class:`ExportConfig` accepts
        them directly.

        Falls back to ``("kfile",)`` when the user leaves the selector
        empty so a missed click doesn't silently produce a no-artefact
        run.
        """
        raw = _form_value(form_data, "hasOutputFormat")
        if not raw:
            return ("kfile",)
        items = raw if isinstance(raw, list) else [raw]
        codes: list[str] = []
        for item in items:
            if not item:
                continue
            code = uri_to_code_name(str(item), self.ontology_manager.graph)
            if code:
                codes.append(code)
        return tuple(codes) or ("kfile",)

    def _build_export_config(self, form_data: dict[str, Any]) -> ExportConfig:
        """Build the pipeline's :class:`ExportConfig` from form data.

        Reads ``hasOutputFormat`` (multi-valued), ``hasSymmetryMode``,
        ``hasMeshStepSize``, ``hasMeshSimplify``. Symmetry defaults to
        ``"full"`` (no crop) when unset; mesh decimation defaults pass
        through to ExportConfig (``step_size=1``, ``simplify=None``).
        """
        formats = self._selected_formats_from_form(form_data)
        kwargs: dict[str, Any] = {"formats": formats}

        sym_uri = _form_value(form_data, "hasSymmetryMode")
        if sym_uri:
            sym_code = uri_to_code_name(str(sym_uri), self.ontology_manager.graph)
            if sym_code:
                kwargs["symmetry"] = sym_code
        kwargs.setdefault("symmetry", "full")

        step = _form_value(form_data, "hasMeshStepSize")
        if step not in (None, ""):
            try:
                kwargs["mesh_step_size"] = int(step)
            except (TypeError, ValueError):
                pass

        simplify = _form_value(form_data, "hasMeshSimplify")
        if simplify not in (None, ""):
            try:
                simplify_val = float(simplify)
                # 1.0 is the no-op; let the pipeline skip QEM entirely
                # rather than calling it with a target of 100%.
                if 0.0 < simplify_val < 1.0:
                    kwargs["mesh_simplify"] = simplify_val
            except (TypeError, ValueError):
                pass

        return ExportConfig(**kwargs)

    def _batch_design_uris(self, batch_uri: str | None) -> set[str]:
        """Designs already attributed to a batch — its models' ``dyn:usedDesign``.

        Scans the batch folder's ``_ModelGen_{NNN}/`` bundles (both
        manufacturing and FEA variants) for ``dyn:usedDesign`` objects.
        Returns an empty set when no batch is selected or the batch has
        no models yet — the caller treats that as "no constraint" so the
        first model can attribute a design to the batch.
        """
        if not batch_uri:
            return set()
        folder, _ = self._batch_folder_for(batch_uri)
        if not folder.exists():
            return set()
        from rdflib import Graph, URIRef
        used = URIRef(f"{_DYN_NS}usedDesign")
        uris: set[str] = set()
        for ttl in folder.glob("*_ModelGen_*/*_ModelGen_*.ttl"):
            try:
                g = Graph()
                g.parse(ttl, format="turtle")
                for _, _, o in g.triples((None, used, None)):
                    uris.add(str(o))
            except Exception as exc:
                logger.debug("Design scan failed for %s: %s", ttl, exc)
        return uris

    def _populate_design_combo(self) -> None:
        """Populate the design combo, filtered to the selected batch's designs.

        The list is constrained to designs already attributed to the
        selected batch (its models' ``dyn:usedDesign``) so an unrelated
        design can't be saved against a batch. A batch with no models yet
        (or no batch selected) shows all designs of this family — that's
        the legitimate moment the first manufacturing model attributes a
        design to the batch.
        """
        if self.design_combo is None:
            return
        self.design_combo.blockSignals(True)
        self.design_combo.clear()
        self.design_combo.addItem("Select Design...", None)

        # Both design roots — restricted-material designs are listed
        # like any other on the local machine.
        all_designs = []
        for designs_dir in app_config.lattice_designs_roots():
            try:
                all_designs.extend(scan_design_files(designs_dir))
            except Exception as exc:
                logger.warning("Failed to scan designs dir %s: %s", designs_dir, exc)

        family_designs = [
            d for d in all_designs if d.class_uri == self.design_class_uri
        ]

        batch_uri = self.batch_combo.currentData() if self.batch_combo else None
        allowed = self._batch_design_uris(batch_uri)
        if allowed:
            self._design_files = [
                d for d in family_designs if d.design_uri in allowed
            ]
        else:
            self._design_files = family_designs

        for d in self._design_files:
            self.design_combo.addItem(d.name, d.design_uri)

        if not self._design_files:
            if allowed:
                # Batch has models, but none of this family — e.g. a
                # lattice batch viewed under the Monolithic sub-tab.
                self.design_combo.addItem(
                    f"(no {self.family} design attributed to this batch)", None,
                )
            else:
                self.design_combo.addItem(
                    f"(no {self.family} designs found in "
                    f"{app_config.LATTICE_DESIGNS_DIR})", None,
                )
        self.design_combo.blockSignals(False)

    def _populate_batch_combo(self) -> None:
        """Populate the batch combo from `domain_queries.get_instances_of_class`."""
        if self.batch_combo is None:
            return
        # Block signals during repopulation so the per-item churn doesn't
        # fire _on_batch_changed (and rescan batch folders) on every add;
        # the caller refreshes the design combo explicitly afterwards.
        self.batch_combo.blockSignals(True)
        self.batch_combo.clear()
        self.batch_combo.addItem("Select Batch...", None)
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
        self.batch_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Public refresh
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Refresh batch + design combos. Call on activity re-entry."""
        # Batch first — the design list filters on the selected batch.
        self._populate_batch_combo()
        self._populate_design_combo()
        # Force a rescan of saved bundles on next Load Existing —
        # external file drops, manual cleanup, etc.  Writers bump on
        # save themselves so this is only the manual-refresh path.
        self.ontology_manager.bump_disk_reload_count()

    # ------------------------------------------------------------------
    # Load existing — saved-bundle round-trip
    # ------------------------------------------------------------------

    def _selector_source_for_kind(self, kind: str):
        """Build ``(EntitySelectorConfig, InstanceQueryBuilder)`` for a model kind.

        Indexes the batch folders for the kind's class (manufacturing
        instance vs ``dyn:ModelInstance``) — both families' bundles
        share the batch folder, so the class filter is what separates
        as-built models from FEA variants. Used both for the initial
        Load Existing source and for the in-dialog kind swap.
        """
        class_uri = (
            _MODEL_INSTANCE_CLASS_URI if kind == _KIND_FEA else self.instance_class_uri
        )
        qb = self.ontology_manager.get_instance_index(
            app_config.batches_roots(), class_uri, "*.ttl", recursive=True,
        )
        config = EntitySelectorConfig.from_ontology(
            class_uri=class_uri,
            ontology_manager=self.ontology_manager,
            show_details_panel=True,
        )
        return config, qb

    def _set_model_kind(self, kind: str) -> None:
        """Set the panel model-kind toggle (fires :meth:`_on_model_kind_changed`)."""
        if self.model_kind_combo is None:
            self.model_kind = kind
            return
        idx = self.model_kind_combo.findData(kind)
        if idx >= 0:
            self.model_kind_combo.setCurrentIndex(idx)

    def load_existing(self) -> bool:
        """Open the selector and load a saved Model bundle for editing.

        The dialog carries a Manufacturing/FEA **kind chooser** on its
        search bar so the user can flip between as-built models and FEA
        mesh variants without reopening — picking a model switches the
        panel's model-kind to match before populating the form. Syncs
        the Structure Metadata combos + voxel preview, then arms the
        edit-overwrite flow (Run → Save Changes overwrites the slot).

        Returns
        -------
        bool
            ``True`` when a model was loaded; ``False`` on cancel /
            empty index / load failure.
        """
        # Kind chooser on the dialog's search bar.
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.addWidget(QLabel("Model Kind:"))
        kind_combo = QComboBox()
        kind_combo.addItem("Manufacturing (as-built)", _KIND_MANUFACTURING)
        kind_combo.addItem("FEA mesh variant", _KIND_FEA)
        kind_combo.setCurrentIndex(1 if self.model_kind == _KIND_FEA else 0)
        header_layout.addWidget(kind_combo)
        header_layout.addStretch(1)

        try:
            selector_config, qb = self._selector_source_for_kind(self.model_kind)
        except Exception as exc:
            logger.error("Could not build selector config: %s", exc, exc_info=True)
            QMessageBox.warning(
                self, "Load Failed",
                f"Could not configure the model selector: {exc}",
            )
            return False
        self.instance_query_builder = qb

        dialog = EntitySelectorDialog(
            config=selector_config,
            query_builder=qb,
            ontology_manager=self.ontology_manager,
            title="Load Existing Model",
            parent=self,
            header_widget=header,
        )

        def _on_dialog_kind_changed() -> None:
            k = kind_combo.currentData() or _KIND_MANUFACTURING
            try:
                cfg2, qb2 = self._selector_source_for_kind(k)
            except Exception as exc:
                logger.warning("Could not switch selector to %s: %s", k, exc)
                return
            self.instance_query_builder = qb2
            dialog.rebuild_selector(cfg2, qb2, self.ontology_manager)

        kind_combo.currentIndexChanged.connect(_on_dialog_kind_changed)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        data = dialog.get_selected_data()
        if not data:
            return False
        chosen_kind = kind_combo.currentData() or _KIND_MANUFACTURING

        model_uri = data.get("uri")
        if not model_uri:
            logger.warning("Selector returned data without a uri: %r", data)
            return False

        bundle_path = self.instance_query_builder.get_instance_file_path(
            str(model_uri)
        )
        if bundle_path is None:
            QMessageBox.warning(
                self, "Load Failed",
                f"Could not resolve bundle file path for {model_uri}.",
            )
            return False
        bundle_path = Path(bundle_path)

        # Switch the panel to the loaded model's kind BEFORE populating the
        # form so the form groups (porosity / rings) match. _set_model_kind
        # rebuilds the form via _on_model_kind_changed.
        if chosen_kind != self.model_kind:
            self._set_model_kind(chosen_kind)

        # The user label is stored as rdfs:label on the Model node, but the
        # form field is keyed by the form-facing dyn:hasModelLabel predicate.
        # Remap so the saved label repopulates the text field on reopen
        # (FEA-variant forms only — manufacturing forms have no label field).
        if chosen_kind == _KIND_FEA:
            label = data.get(_RDFS_LABEL)
            if isinstance(label, list):
                label = label[0] if label else None
            if label:
                data[_MODEL_LABEL_PRED] = str(label)

        if self.form_widget is not None:
            self.form_builder.clear_form(self.form_widget)
            try:
                self.form_builder.set_form_data(self.form_widget, data)
            except Exception as exc:
                logger.error(
                    "Failed to populate form for %s: %s",
                    model_uri, exc, exc_info=True,
                )
                QMessageBox.warning(
                    self, "Partial Load",
                    f"Loaded {model_uri} but some fields could not be "
                    f"populated:\n\n{exc}",
                )

        # Batch first — setting it re-filters the design list to that
        # batch's designs (via _on_batch_changed); then select the
        # model's design within that filtered list.
        self._sync_batch_combo_from_bundle(bundle_path)
        self._sync_design_combo_from_model(data)
        self._render_preview_from_bundle(bundle_path)

        self._loaded_model_uri = str(model_uri)
        self._loaded_bundle_path = bundle_path

        # Arm edit mode — Run (Preview) then Save will overwrite this
        # bundle's _ModelGen_{NNN} slot, preserving the original creation
        # provenance and stamping dyn:hasModifiedBy / hasModifiedDate.
        self._enter_edit_mode(bundle_path)

        # Save stays disabled until a Run stages fresh artifacts.
        if self.save_btn is not None:
            self.save_btn.setEnabled(False)
        if self.status_label is not None:
            self.status_label.setText(
                f"Loaded {NamespaceManager.extract_local_name(str(model_uri))} — "
                "edit, Run (Preview), then Save Changes to overwrite."
            )
        return True

    # ------------------------------------------------------------------
    # Edit-existing (overwrite) state
    # ------------------------------------------------------------------

    def _enter_edit_mode(self, bundle_path: Path) -> None:
        """Arm overwrite-on-save for a loaded bundle.

        Records the bundle's ``_ModelGen_{NNN}`` slot number and reads
        its original creation provenance so the overwrite can preserve
        ``dyn:hasCreatedBy`` / ``hasCreatedDate`` and add the
        modification stamp. Relabels Save to make the overwrite explicit.
        """
        self._edit_model_number = self._parse_model_number(bundle_path)
        self._edit_created = self._read_activity_created(bundle_path)
        if self.save_btn is not None and self._edit_model_number is not None:
            self.save_btn.setText("Save Changes (Overwrite)")

    def _clear_edit_context(self) -> None:
        """Drop edit-existing state so the next Save mints a new slot."""
        self._edit_model_number = None
        self._edit_created = None
        self._loaded_model_uri = None
        self._loaded_bundle_path = None
        if self.save_btn is not None:
            self.save_btn.setText(
                "Save FEA Variant" if self.model_kind == _KIND_FEA else "Save to Batch"
            )

    @staticmethod
    def _parse_model_number(bundle_path: Path) -> int | None:
        """Extract ``NNN`` from a ``..._ModelGen_{NNN}/...ttl`` bundle path."""
        try:
            return int(bundle_path.parent.name.rsplit("_", 1)[-1])
        except (ValueError, AttributeError):
            return None

    def _read_activity_created(self, bundle_path: Path) -> dict[str, Any]:
        """Read original creation provenance off the bundle's Activity.

        Returns ``{dyn:hasCreatedBy, dyn:hasCreatedDate, dyn:hasAppVersion}``
        (only the keys present) so an overwrite re-emits them verbatim
        instead of re-minting creation provenance.
        """
        out: dict[str, Any] = {}
        try:
            from rdflib import Graph, URIRef
            from rdflib.namespace import RDF
            g = Graph()
            g.parse(bundle_path, format="turtle")
            activity_cls = URIRef(f"{_DYN_NS}ModelGenerationActivity")
            activity = next(g.subjects(RDF.type, activity_cls), None)
            if activity is None:
                return out
            for local in ("hasCreatedBy", "hasCreatedDate", "hasAppVersion"):
                val = next(g.objects(activity, URIRef(f"{_DYN_NS}{local}")), None)
                if val is not None:
                    out[f"dyn:{local}"] = str(val)
        except Exception as exc:
            logger.debug("Could not read creation provenance from %s: %s", bundle_path, exc)
        return out

    def _sync_design_combo_from_model(self, model_data: dict[str, Any]) -> None:
        """Set the design combo to match the loaded model's ``dyn:usedDesign``."""
        if self.design_combo is None:
            return
        design_uri = model_data.get(f"{_DYN_NS}usedDesign")
        if not design_uri:
            return
        design_uri = str(design_uri)
        # Combo data slots hold the design URI strings.
        for i in range(self.design_combo.count()):
            if self.design_combo.itemData(i) == design_uri:
                self.design_combo.setCurrentIndex(i)
                return
        logger.debug(
            "Loaded model references design %s, not in current scan",
            design_uri,
        )

    def _sync_batch_combo_from_bundle(self, bundle_path: Path) -> None:
        """Resolve the batch from the bundle's Activity + set the combo.

        Reads ``prov:wasInformedBy`` off the
        :class:`dyn:ModelGenerationActivity` in the bundle TTL.  Falls
        back to deriving the batch URI from the grandparent folder name
        when the triple is missing (e.g. a bundle generated before the
        prov:wasInformedBy contract was introduced).
        """
        if self.batch_combo is None:
            return
        batch_uri: str | None = None
        try:
            from rdflib import Graph, URIRef
            from rdflib.namespace import RDF, PROV
            graph = Graph()
            graph.parse(bundle_path, format="turtle")
            activity_cls = URIRef(f"{_DYN_NS}ModelGenerationActivity")
            for activity in graph.subjects(RDF.type, activity_cls):
                for batch in graph.objects(activity, PROV.wasInformedBy):
                    batch_uri = str(batch)
                    break
                if batch_uri:
                    break
        except Exception as exc:
            logger.debug(
                "Failed to read prov:wasInformedBy from %s: %s",
                bundle_path, exc,
            )

        if not batch_uri:
            # Fall back to folder-derived batch URI.
            try:
                batch_id = bundle_path.parent.parent.name
                batch_uri = f"{_DYN_NS}{batch_id}"
            except Exception:
                return

        for i in range(self.batch_combo.count()):
            if self.batch_combo.itemData(i) == batch_uri:
                self.batch_combo.setCurrentIndex(i)
                return
        logger.debug(
            "Loaded bundle references batch %s, not in current scan",
            batch_uri,
        )

    def _render_preview_from_bundle(self, bundle_path: Path) -> None:
        """Re-render the voxel preview tabs from the bundle's NPZ artifact.

        Finds the ``.npz`` file in the same folder as *bundle_path*
        (the activity folder owns every artifact via
        ``dyn:hasAnalysisFile`` + folder-relative ``dyn:hasFilePath``)
        and delegates to :meth:`_VoxelPreviewPanel.update_from_npz`.
        Also reseeds the TTL Preview tab with the bundle's contents so
        the user can inspect what they just loaded.
        """
        if self.preview_panel is None:
            return
        activity_folder = bundle_path.parent
        npz_candidates = list(activity_folder.glob("*.npz"))
        if npz_candidates:
            try:
                self.preview_panel.update_from_npz(
                    npz_candidates[0],
                    material_uris=[self.batch_combo.currentData()],
                )
            except Exception as exc:
                logger.warning(
                    "Failed to render preview from %s: %s",
                    npz_candidates[0], exc,
                )
        else:
            logger.debug("No NPZ artifact in %s", activity_folder)

        # Seed the TTL preview tab with what we just loaded.
        try:
            ttl_text = bundle_path.read_text(encoding="utf-8")
            self.preview_panel.set_ttl_preview(ttl_text)
        except Exception as exc:
            logger.debug("Failed to seed TTL preview: %s", exc)

    # ------------------------------------------------------------------
    # Run handler
    # ------------------------------------------------------------------

    def _selected_design_info(self) -> DesignFileInfo | None:
        """Return the currently-selected design's metadata, or None."""
        if self.design_combo is None:
            return None
        idx = self.design_combo.currentIndex()
        if idx <= 0 or idx - 1 >= len(self._design_files):
            return None
        return self._design_files[idx - 1]

    def _read_model_label(self) -> str | None:
        """Read the dyn:hasModelLabel text field (FEA-variant forms only).

        Returns the stripped label string, or ``None`` when blank /
        absent — the writer drops the rdfs:label triple on ``None`` so
        unlabelled models fall back to the local-name in legends.
        """
        if self.form_widget is None:
            return None
        try:
            fd = self.form_builder.get_form_data(self.form_widget) or {}
        except Exception as exc:
            logger.warning("Form read failed reading model label: %s", exc)
            return None
        raw = (
            fd.get(f"{_DYN_NS}hasModelLabel")
            or fd.get("dyn:hasModelLabel")
        )
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        text = str(raw).strip() if raw else ""
        return text or None

    def _on_run(self) -> None:
        """Stage a generation run to a temp folder and render the preview.

        No SHACL validation and no writes to ``user_data/`` — that's
        the Save button's job. A successful Run enables Save; a fresh
        Run discards any prior staged result (with its temp folder).
        """
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(
                self, "Busy",
                "An operation is already in progress; wait for it to finish.",
            )
            return
        try:
            design_info = self._selected_design_info()
            if design_info is None:
                QMessageBox.warning(self, "No Design", "Please pick a design.")
                return
            batch_uri = self.batch_combo.currentData() if self.batch_combo else None
            if not batch_uri:
                QMessageBox.warning(self, "No Batch", "Please pick a batch.")
                return

            form_data = self.form_builder.get_form_data(self.form_widget) if self.form_widget else {}

            # Clear any prior staged run before starting a new one — the
            # old preview / artifacts become stale the moment the user
            # re-runs against changed form inputs.
            self._discard_staged_run()
            self._temp_dir = Path(tempfile.mkdtemp(prefix=f"dynamat_{self.family}_"))

            if self.model_kind == _KIND_FEA:
                if self.family == "lattice":
                    target, kwargs = self._build_lattice_fea_generate_call(
                        design_info, batch_uri, form_data,
                    )
                else:
                    target, kwargs = self._build_monolithic_fea_generate_call(
                        design_info, batch_uri, form_data,
                    )
            elif self.family == "lattice":
                target, kwargs = self._build_lattice_generate_call(
                    design_info, batch_uri, form_data,
                )
            else:
                target, kwargs = self._build_monolithic_generate_call(
                    design_info, batch_uri, form_data,
                )

        except Exception as exc:
            logger.error("Run setup failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Run Failed", str(exc))
            if self.status_label:
                self.status_label.setText(f"Failed: {exc}")
            self._discard_staged_run()
            return

        self._dispatch_worker(target, kwargs, op="generate")

    def _on_save(self) -> None:
        """Finalize the staged run: SHACL validate, move artifacts, write TTL."""
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(
                self, "Busy",
                "An operation is already in progress; wait for it to finish.",
            )
            return
        if self._pending_run is None:
            QMessageBox.warning(
                self, "Nothing to Save",
                "Run a generation first — Save promotes the staged artifacts "
                "to user_data/batches/.",
            )
            return

        # Block save when no user is selected — mirrors specimen_form and
        # catalog editor. The provenance stamps (dyn:hasCreatedBy /
        # hasCreatedDate / hasAppVersion) need an authoring user, and a
        # save without one would land an underspecified bundle.
        operator_uri = self._current_user_uri()
        if not operator_uri:
            QMessageBox.warning(
                self, "No User Selected",
                "Select a user from the action panel before saving — "
                "the model generation activity needs an authoring "
                "user for provenance.",
            )
            return

        # Refresh the staged GenerationResult's operator with the current
        # user. The user may have changed since Run fired; the finalize
        # call reads operator_uri off the GenerationResult.
        self._pending_run.operator_uri = operator_uri

        # Edit-existing: overwrite the loaded slot. Confirm, then stamp
        # the modification provenance (preserving the original creation
        # provenance) onto the staged result and pass force_model_number.
        editing = self._edit_model_number is not None
        if editing:
            confirm = QMessageBox.question(
                self, "Overwrite existing model?",
                f"Overwrite ModelGen_{self._edit_model_number:03d} with the "
                "edited run?\n\nThe bundle TTL + artifacts in that slot are "
                "replaced; the original creation provenance is preserved and "
                "the change is stamped with dyn:hasModifiedBy / hasModifiedDate."
                "\n\nThis cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if confirm != QMessageBox.StandardButton.Yes:
                return
            self._pending_run.modified_by_uri = operator_uri
            self._pending_run.preserved_created = self._edit_created

        batch_folder, _ = self._batch_folder_for(self._pending_run.batch_uri)

        # Discriminate FEA variant vs manufacturing off the staged result
        # itself (porosity_config is FEA-only) rather than the live toggle,
        # so a mid-run toggle flip can't misroute the save.
        is_fea = self._pending_run.porosity_config is not None
        if is_fea:
            # FEA-variant forms render dyn:hasModelLabel; capture it so the
            # writer can store it as rdfs:label (manufacturing forms omit the
            # field).  Edit-reopen repopulation is handled in load_existing,
            # which remaps the bundle's rdfs:label back onto the field.
            self._pending_run.model_label = self._read_model_label()
            target_method = (
                self.fea_writer.finalize_lattice_batch_fea_model
                if self._pending_run.family == "lattice"
                else self.fea_writer.finalize_monolithic_batch_fea_model
            )
        else:
            target_method = (
                self.writer.finalize_lattice_model
                if self._pending_run.family == "lattice"
                else self.writer.finalize_monolithic_model
            )
        kwargs = dict(
            generation_result=self._pending_run,
            batch_folder=batch_folder,
        )
        if editing:
            kwargs["force_model_number"] = self._edit_model_number
        self._dispatch_worker(target_method, kwargs, op="save")

    # ------------------------------------------------------------------
    # Worker dispatch
    # ------------------------------------------------------------------

    def _dispatch_worker(
        self,
        target: Any,
        kwargs: dict[str, Any],
        *,
        op: str,
    ) -> None:
        """Spin up a :class:`GenerationWorker` and wire its signals.

        *op* is ``"generate"`` or ``"save"`` — drives the on-success
        branching so the same worker shape can handle both halves of
        the staged flow without sub-classing.
        """
        self._current_op = op
        self._worker = GenerationWorker(target=target, kwargs=kwargs)
        self._worker.progress.connect(self._on_progress)
        self._worker.succeeded.connect(self._on_success)
        self._worker.failed.connect(self._on_failure)
        self._worker.finished.connect(self._on_worker_finished)

        if self.run_btn:
            self.run_btn.setEnabled(False)
        if self.save_btn:
            self.save_btn.setEnabled(False)
        if self.progress_bar:
            self.progress_bar.setVisible(True)
        if self.status_label:
            self.status_label.setText("Generating..." if op == "generate" else "Saving...")
        self._worker.start()

    def _on_progress(self, msg: str) -> None:
        if self.status_label:
            self.status_label.setText(msg)

    def _on_success(self, payload: object) -> None:
        """Branch on the current op — generate produces a GenerationResult; save returns a paths dict."""
        if self._current_op == "generate":
            self._on_success_generate(payload)
        elif self._current_op == "save":
            self._on_success_save(payload)
        else:
            logger.warning("Unexpected success with no current op: %r", payload)

    def _on_success_generate(self, payload: object) -> None:
        """Cache the staged GenerationResult and render its NPZ + TTL preview."""
        if not isinstance(payload, GenerationResult):
            logger.warning("Generate succeeded with non-GenerationResult: %r", payload)
            return
        self._pending_run = payload
        # FEA variants carry a porosity_config (manufacturing runs don't),
        # which both selects the porosity summary block and routes the TTL
        # preview to the batch-FEA bundle builder.
        is_fea = payload.porosity_config is not None
        npz_entries = payload.export_paths.get("npz") or []
        if self.preview_panel is not None and npz_entries:
            # Surface MeshStats, porosity targets (FEA only), and any
            # specimen transform on the Summary tab.
            from ...parsers.lattice_writer_helpers import (
                format_run_summary_lines,
            )
            kfile_stats = (payload.export_stats.get("kfile") or [None])[0]
            extras = format_run_summary_lines(
                porosity_config=payload.porosity_config if is_fea else None,
                mesh_stats=kfile_stats,
                specimen_transform=getattr(payload, "specimen_transform", None),
            )
            try:
                self.preview_panel.update_from_npz(
                    Path(str(npz_entries[0])),
                    extra_summary_lines=extras,
                    material_uris=[payload.batch_uri],
                )
            except Exception as exc:
                logger.warning("Preview render failed: %s", exc, exc_info=True)

        # TTL preview — render the staged Instance + Activity + Artifact
        # bundle into the right pane's TTL Preview tab. Mirrors what
        # Save would write to disk, minus the validation + persistence.
        if self.preview_panel is not None:
            try:
                graph = (
                    self.fea_writer.build_batch_fea_preview_graph(payload)
                    if is_fea
                    else self.writer.build_preview_graph(payload)
                )
                ttl = graph.serialize(format="turtle")
                self.preview_panel.set_ttl_preview(ttl)
            except Exception as exc:
                logger.warning("TTL preview render failed: %s", exc, exc_info=True)
                self.preview_panel.set_ttl_preview(f"# TTL preview failed: {exc}")

        if self.status_label:
            self.status_label.setText(
                "Generated (not saved) — click Save to persist."
            )

    def _on_success_save(self, payload: object) -> None:
        """Surface the saved artifacts dict and clear staged state."""
        if not isinstance(payload, dict):
            logger.warning("Save succeeded with non-dict payload: %r", payload)
            return
        ttl = payload.get("ttl")
        if self.status_label and ttl is not None:
            self.status_label.setText(f"Saved: {Path(str(ttl)).name}")
        self.run_completed.emit(payload)
        QMessageBox.information(
            self, "Saved",
            f"Model written:\n{ttl}\n\n"
            + "\n".join(
                f"{fmt}: {p}" for fmt, p in payload.items() if fmt != "ttl"
            ),
        )
        # Validated, persisted save → push the model's batch-bundle folder
        # to the hub now (fail-soft, background; restricted bundles dropped).
        # Reached only on worker success, never on a failed/cancelled run.
        if ttl is not None:
            model_folder = Path(str(ttl)).parent
            push_saved_paths(
                self.main_window,
                f"model: save {model_folder.name}",
                [model_folder],
            )
        # Staged artifacts were moved into the batch folder — the temp
        # folder is now empty and the GenerationResult points at the
        # old (now non-existent) paths. Discard staged state so a
        # subsequent Save without a Re-Run is blocked.
        self._discard_staged_run()
        # An overwrite is done — drop edit context so the next Save mints
        # a fresh slot unless the user loads another model.
        self._clear_edit_context()

    def _on_failure(self, msg: str) -> None:
        title = "Save Failed" if self._current_op == "save" else "Run Failed"
        if self.status_label:
            self.status_label.setText(f"Failed: {msg}")
        QMessageBox.critical(self, title, msg)
        if self._current_op == "generate":
            # Generation failed → no staged artifacts to keep.
            self._discard_staged_run()

    def _on_worker_finished(self) -> None:
        """Re-enable controls based on whether a staged run is held."""
        if self.run_btn:
            self.run_btn.setEnabled(True)
        if self.save_btn:
            self.save_btn.setEnabled(self._pending_run is not None)
        if self.progress_bar:
            self.progress_bar.setVisible(False)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        self._current_op = None

    def _discard_staged_run(self) -> None:
        """Drop the staged GenerationResult and clean up its temp folder."""
        self._pending_run = None
        if self._temp_dir is not None and self._temp_dir.exists():
            try:
                shutil.rmtree(self._temp_dir, ignore_errors=True)
            except Exception as exc:
                logger.warning("Temp cleanup failed for %s: %s", self._temp_dir, exc)
        self._temp_dir = None
        if self.save_btn:
            self.save_btn.setEnabled(False)

    def closeEvent(self, event) -> None:  # noqa: N802 — Qt method
        """Clean up any staged temp folder on widget close."""
        self._discard_staged_run()
        super().closeEvent(event)

    def _runtime_kwargs(self, form_data: dict[str, Any]) -> dict[str, Any]:
        """Common runtime kwargs from the form (specimen size, shape, voxel)."""
        kwargs: dict[str, Any] = {}
        sx = _qv_value(form_data, "hasModelSizeX")
        sy = _qv_value(form_data, "hasModelSizeY")
        sz = _qv_value(form_data, "hasModelSizeZ")
        if sx is None or sy is None or sz is None:
            raise ValueError("Specimen size X / Y / Z are all required.")
        kwargs["specimen_size_mm"] = (sx, sy, sz)

        shape_val = _form_value(form_data, "hasModelShape")
        if shape_val:
            kwargs["specimen_shape"] = shape_uri_to_pipeline(str(shape_val))
        else:
            kwargs["specimen_shape"] = "block"

        radius = _qv_value(form_data, "hasModelCylinderRadius")
        if radius is not None:
            kwargs["cylinder_radius_mm"] = radius

        voxel = _qv_value(form_data, "hasVoxelSize")
        if voxel is None:
            raise ValueError("Voxel size is required.")
        kwargs["voxel_size_mm"] = voxel

        return kwargs

    def _ring_kwargs(self, form_data: dict[str, Any]) -> dict[str, Any]:
        """Lattice manufacturing ring features from the form.

        The on/off booleans (``add_outer_ring`` / ``add_ring_extension``)
        are derived from the two spinbox values: a positive value flips
        the boolean true. Zero / empty / missing means "not enabled" and
        the corresponding pipeline knob is left at its default.
        """
        kwargs: dict[str, Any] = {}
        thickness = _qv_value(form_data, "hasRingThickness")
        if thickness is not None and thickness > 0:
            kwargs["add_outer_ring"] = True
            kwargs["outer_ring_thickness_mm"] = thickness
        depth = _qv_value(form_data, "hasRingExtensionDepth")
        if depth is not None and depth > 0:
            kwargs["add_ring_extension"] = True
            kwargs["ring_extension_mm"] = depth
        return kwargs

    def _batch_folder_for(self, batch_uri: str) -> tuple[Path, str]:
        """Resolve the batch folder + local id from a batch URI.

        An existing folder (either root) wins so re-runs append bundles
        where the batch already lives; a new batch routes by its
        ``dyn:hasMaterial`` link — controlled material → restricted
        batches root, never synced.
        """
        from dynamat.ontology.query import batches_root_for_batch

        batch_id = NamespaceManager.extract_local_name(batch_uri)
        existing = app_config.resolve_batch_dir(batch_id)
        if existing.exists():
            return existing, batch_id
        folder = batches_root_for_batch(self.ontology_manager, batch_uri) / batch_id
        return folder, batch_id

    def _build_lattice_generate_call(
        self, design_info: DesignFileInfo, batch_uri: str, form_data: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        """Return ``(target, kwargs)`` for a staged lattice generation run.

        Target is :meth:`ManufacturingModelWriter.generate_lattice_artifacts`
        — produces artifacts in ``self._temp_dir`` without touching
        ``user_data/`` or running SHACL. The finalize step happens on
        Save via :meth:`_on_save`.
        """
        design_fields = load_lattice_design_fields(
            design_info.path, self.ontology_manager.graph,
        )
        runtime_kwargs = self._runtime_kwargs(form_data)
        ring_kwargs = self._ring_kwargs(form_data)

        config_kwargs = {**design_fields, **runtime_kwargs, **ring_kwargs}
        config = LatticeConfig(**config_kwargs)

        _, batch_id = self._batch_folder_for(batch_uri)
        export_cfg = self._build_export_config(form_data)

        kwargs = dict(
            config=config,
            design_uri=design_info.design_uri,
            batch_id=batch_id,
            batch_uri=batch_uri,
            export_config=export_cfg,
            temp_dir=self._temp_dir,
            operator_uri=self._current_user_uri(),
        )
        return self.writer.generate_lattice_artifacts, kwargs

    def _build_monolithic_generate_call(
        self, design_info: DesignFileInfo, batch_uri: str, form_data: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        """Return ``(target, kwargs)`` for a staged monolithic generation run."""
        design_uri, mat_uri = load_monolithic_design_material(design_info.path)
        material_name = NamespaceManager.extract_local_name(mat_uri)

        runtime_kwargs = self._runtime_kwargs(form_data)
        config = MonolithicConfig(
            material_name=material_name,
            **runtime_kwargs,
        )

        _, batch_id = self._batch_folder_for(batch_uri)
        export_cfg = self._build_export_config(form_data)

        kwargs = dict(
            config=config,
            design_uri=design_uri,
            batch_id=batch_id,
            batch_uri=batch_uri,
            export_config=export_cfg,
            temp_dir=self._temp_dir,
            operator_uri=self._current_user_uri(),
        )
        return self.writer.generate_monolithic_artifacts, kwargs

    # ------------------------------------------------------------------
    # FEA mesh-variant generate calls (batch-scoped)
    #
    # NOTE: the porosity / transform builders below mirror the
    # per-specimen FEA widget (`specimen_fea_model_widget._FEASubForm`).
    # They are pure form_data -> config transforms; a future pass should
    # converge both into a shared module (single source of truth). Kept
    # local for now so the live per-specimen path stays untouched while
    # the batch path is proven. See [[batch-mesh-models-migration]].
    # ------------------------------------------------------------------

    def _build_lattice_fea_generate_call(
        self, design_info: DesignFileInfo, batch_uri: str, form_data: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        """Return ``(target, kwargs)`` for a staged batch lattice-FEA run.

        Unlike the per-specimen FEA flow, geometry is read from the form
        (user input — a batch has no single precise specimen size) via
        :meth:`_runtime_kwargs`. Porosity + per-specimen-style transform
        come from the FEA form groups.
        """
        design_fields = load_lattice_design_fields(
            design_info.path, self.ontology_manager.graph,
        )
        runtime_kwargs = self._runtime_kwargs(form_data)  # geometry from form
        config_kwargs = {**design_fields, **runtime_kwargs}

        interface_depth = _qv_value(form_data, "hasInterfaceShellDepth")
        if interface_depth is not None:
            config_kwargs["interface_depth_mm"] = interface_depth
        self._compose_transform_offset(config_kwargs, form_data)
        config = LatticeConfig(**config_kwargs)

        _, batch_id = self._batch_folder_for(batch_uri)
        kwargs = dict(
            batch_id=batch_id,
            batch_uri=batch_uri,
            base_config=config,
            porosity_config=self._build_lattice_porosity(form_data),
            design_uri=design_info.design_uri,
            export_config=self._build_export_config(form_data),
            temp_dir=self._temp_dir,
            operator_uri=self._current_user_uri(),
            specimen_transform=self._build_specimen_transform(form_data),
        )
        return self.fea_writer.generate_lattice_batch_fea_artifacts, kwargs

    def _build_monolithic_fea_generate_call(
        self, design_info: DesignFileInfo, batch_uri: str, form_data: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        """Return ``(target, kwargs)`` for a staged batch monolithic-FEA run."""
        design_uri, mat_uri = load_monolithic_design_material(design_info.path)
        material_name = NamespaceManager.extract_local_name(mat_uri)

        runtime_kwargs = self._runtime_kwargs(form_data)  # geometry from form
        config = MonolithicConfig(material_name=material_name, **runtime_kwargs)

        _, batch_id = self._batch_folder_for(batch_uri)
        kwargs = dict(
            batch_id=batch_id,
            batch_uri=batch_uri,
            base_config=config,
            porosity_config=self._build_monolithic_porosity(form_data),
            design_uri=design_uri,
            export_config=self._build_export_config(form_data),
            temp_dir=self._temp_dir,
            operator_uri=self._current_user_uri(),
            specimen_transform=self._build_specimen_transform(form_data),
        )
        return self.fea_writer.generate_monolithic_batch_fea_artifacts, kwargs

    def _compose_transform_offset(
        self, config_kwargs: dict[str, Any], form_data: dict[str, Any],
    ) -> None:
        """Fold the per-specimen translation (mm) into ``origin_offset_frac``.

        Converts ``hasSpecimenTranslation{X,Y,Z}`` (mm) to a
        cell-fractional offset (``tx / cell_length``) ``mod 1`` and sums
        it with the design's ``origin_offset_frac``. No-op when no
        translation is set or the design carries no cell lengths.
        Orientation is design-owned (hasOrientationH/K/L); no rotation.
        """
        cell_lengths = config_kwargs.get("cell_lengths_mm")
        if cell_lengths is None:
            return
        spec_tx_mm = tuple(
            _qv_value(form_data, f"hasSpecimenTranslation{axis}") or 0.0
            for axis in ("X", "Y", "Z")
        )
        if not any(v != 0.0 for v in spec_tx_mm):
            return
        design_offset = config_kwargs.get("origin_offset_frac", (0.0, 0.0, 0.0))
        config_kwargs["origin_offset_frac"] = tuple(
            ((d + (tx / cell)) % 1.0) if cell else d
            for d, tx, cell in zip(design_offset, spec_tx_mm, cell_lengths)
        )

    def _build_specimen_transform(
        self, form_data: dict[str, Any],
    ) -> dict[str, tuple[float, float, float]]:
        """Raw ``translation_mm`` triple for TTL round-trip (default identity)."""
        translation = tuple(
            _qv_value(form_data, f"hasSpecimenTranslation{axis}") or 0.0
            for axis in ("X", "Y", "Z")
        )
        return {"translation_mm": translation}

    def _build_lattice_porosity(self, form_data: dict[str, Any]) -> PorosityConfig:
        """Translate the lattice porosity form fields into a PorosityConfig."""
        kwargs: dict[str, Any] = {}
        for predicate, field in [
            ("hasInterfaceFraction", "interface_fraction"),
            ("hasInterfaceWidthFraction", "interface_width_pct"),
            ("hasInterfaceClusterSigma", "interface_cluster_size"),
            ("hasBulkFractionPhase1", "bulk_fraction_phase1"),
            ("hasBulkFractionPhase2", "bulk_fraction_phase2"),
            ("hasBulkClusterSigma", "bulk_cluster_size"),
        ]:
            v = _scalar_value(form_data, predicate, float)
            if v is not None:
                kwargs[field] = v
        for predicate, field in [
            ("hasInterfaceSeed", "interface_seed"),
            ("hasBulkSeedPhase1", "bulk_seed_phase1"),
            ("hasBulkSeedPhase2", "bulk_seed_phase2"),
        ]:
            v = _scalar_value(form_data, predicate, int)
            if v is not None:
                kwargs[field] = v
        return PorosityConfig(**kwargs)

    def _build_monolithic_porosity(
        self, form_data: dict[str, Any],
    ) -> MonolithicPorosityConfig:
        """Monolithic reuses Phase-1 bulk fraction as the single porosity."""
        kwargs: dict[str, Any] = {}
        bulk = _scalar_value(form_data, "hasBulkFractionPhase1", float)
        if bulk is not None:
            kwargs["bulk_fraction"] = bulk
        cluster = _scalar_value(form_data, "hasBulkClusterSigma", float)
        if cluster is not None:
            kwargs["bulk_cluster_size"] = cluster
        seed = _scalar_value(form_data, "hasBulkSeedPhase1", int)
        if seed is not None:
            kwargs["bulk_seed"] = seed
        return MonolithicPorosityConfig(**kwargs)

    def _current_user_uri(self) -> str | None:
        """Return the active user URI via the main window, or ``None`` when unavailable."""
        if self.main_window is not None and hasattr(self.main_window, "get_current_user"):
            user = self.main_window.get_current_user()
            return user if user else None
        return None


class ManufacturingFormWidget(QWidget):
    """
    Top-level "Lattice Manufacturing" activity widget.

    Hosts a :class:`QTabWidget` with two tabs — Lattice and Monolithic
    — each owning a :class:`_ManufacturingSubForm` for its design
    family. The toolbar has a single Refresh action that re-scans the
    designs folder + reloads the batch combo on the active sub-form
    (useful after the user just created a new design or batch).

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology singleton.
    main_window : QMainWindow, optional
        Parent main window. Currently unused; kept for parity.

    Signals
    -------
    run_completed : pyqtSignal[dict]
        Forwarded from the active sub-form when generation succeeds;
        carries the writer's artifact dict (``{"ttl": Path, ...}``).
    """

    run_completed = pyqtSignal(dict)

    def __init__(
        self,
        ontology_manager: OntologyManager,
        main_window=None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.logger = logging.getLogger(__name__)

        self.lattice_form: _ManufacturingSubForm | None = None
        self.monolithic_form: _ManufacturingSubForm | None = None
        self.tabs: QTabWidget | None = None

        self._build_ui()
        self.logger.info("ManufacturingFormWidget initialized")

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        toolbar = QToolBar()
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        load_action = QAction("Load Existing", self)
        load_action.setShortcut("Ctrl+O")
        load_action.setToolTip(
            "Load a previously saved manufacturing-Model bundle. "
            "Repopulates the form + Structure Metadata combos and "
            "re-renders the preview from the saved NPZ. Read-only round-trip — "
            "Save stays disabled until you Run again."
        )
        load_action.triggered.connect(self._on_load_existing)
        toolbar.addAction(load_action)

        toolbar.addSeparator()

        refresh_action = QAction("Refresh Designs / Batches", self)
        refresh_action.setShortcut("F5")
        refresh_action.triggered.connect(self._refresh_active)
        toolbar.addAction(refresh_action)

        toolbar.addSeparator()

        delete_action = QAction("Delete Model", self)
        delete_action.setToolTip(
            "Permanently delete the loaded model bundle (its _ModelGen_NNN/ "
            "folder under the batch). Load Existing a model first."
        )
        delete_action.triggered.connect(self._on_delete)
        toolbar.addAction(delete_action)
        layout.addWidget(toolbar)

        self.tabs = QTabWidget()
        self.lattice_form = _ManufacturingSubForm(
            instance_class_uri=_LATTICE_INSTANCE_CLASS_URI,
            design_class_uri=_LATTICE_DESIGN_CLASS_URI,
            family="lattice",
            ontology_manager=self.ontology_manager,
            main_window=self.main_window,
            parent=self,
        )
        self.monolithic_form = _ManufacturingSubForm(
            instance_class_uri=_MONOLITHIC_INSTANCE_CLASS_URI,
            design_class_uri=_MONOLITHIC_DESIGN_CLASS_URI,
            family="monolithic",
            ontology_manager=self.ontology_manager,
            main_window=self.main_window,
            parent=self,
        )
        self.lattice_form.run_completed.connect(self.run_completed)
        self.monolithic_form.run_completed.connect(self.run_completed)
        self.tabs.addTab(self.lattice_form, "Lattice Manufacturing")
        self.tabs.addTab(self.monolithic_form, "Monolithic Manufacturing")
        layout.addWidget(self.tabs, stretch=1)

    def _refresh_active(self) -> None:
        """Refresh the currently active sub-form's design + batch combos."""
        if self.tabs is None:
            return
        sub = self.lattice_form if self.tabs.currentIndex() == 0 else self.monolithic_form
        if sub is not None:
            sub.refresh()

    def _on_delete(self) -> None:
        """Permanently delete the loaded manufacturing-model bundle.

        Acts on the model loaded via Load Existing on the active tab.
        Removes the whole ``{BatchID}_ModelGen_NNN/`` folder (TTL, mesh
        NPZ, k-file, artefacts). A manufacturing model is a leaf — it
        points at a design via ``dyn:usedDesign`` but nothing references
        it back — so no referential check is needed.
        """
        if self.tabs is None:
            return
        sub = self.lattice_form if self.tabs.currentIndex() == 0 else self.monolithic_form
        if sub is None:
            return

        bundle_path = sub._loaded_bundle_path
        if not bundle_path:
            QMessageBox.information(
                self, "No Model Loaded",
                "Load an existing model bundle (Load Existing) before deleting.",
            )
            return
        model_dir = Path(bundle_path).parent

        reply = QMessageBox.question(
            self, "Confirm Delete Model",
            f"Permanently delete model bundle {model_dir.name}?\n\n"
            f"Folder: {model_dir}\n\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            rdf_core.safe_delete_path(model_dir)
        except Exception as exc:
            self.logger.error("Failed to delete model %s: %s", model_dir, exc, exc_info=True)
            QMessageBox.critical(self, "Delete Failed", str(exc))
            return

        push_saved_paths(
            self.main_window, f"manufacturing model: delete {model_dir.name}", [model_dir],
        )

        self.ontology_manager.bump_disk_reload_count()
        sub._loaded_model_uri = None
        sub._loaded_bundle_path = None
        sub.refresh()
        QMessageBox.information(
            self, "Deleted", f"Model bundle {model_dir.name} was permanently deleted.",
        )

    def _on_load_existing(self) -> None:
        """Delegate to the active sub-form's :meth:`_ManufacturingSubForm.load_existing`."""
        if self.tabs is None:
            return
        sub = self.lattice_form if self.tabs.currentIndex() == 0 else self.monolithic_form
        if sub is None:
            return
        try:
            sub.load_existing()
        except Exception as exc:
            self.logger.error("Load Existing failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Load Failed", str(exc))

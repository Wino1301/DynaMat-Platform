"""
``SpecimenFEAModelWidget`` — two-step Specimen FEA Model authoring flow.

Role
----
Tab 2 of :class:`ModelDesignerWidget`. Lets the user attach an
FEA-side :class:`dyn:ModelInstance` to a specimen.  Splits into two
internal pages via :class:`QStackedWidget`:

1. **Specimen picker** — full-width :class:`EntitySelectorWidget`
   over :class:`dyn:Specimen`.  Next button enables on selection.
2. **FEA config** — inner :class:`QTabWidget` with Lattice /
   Monolithic per-family sub-forms.  Each sub-form composes:
   left = chain-resolved context block (design + phases + geometry,
   all read-only) + ontology-driven form for the per-realisation
   knobs (porosity, voxel pitch, seed, mesh decimation);
   right = the standard
   :class:`_VoxelPreviewPanel` (reused from the manufacturing widget,
   cross / longitudinal / TTL / summary tabs).
   Bottom row: Back / Run (Preview) / Save / status / progress.

The picker → config transition walks the chain
``Specimen → SpecimenBatchID → ManufacturingInstance → LatticeDesign``
to seed Step 2 with the design + family + phase materials that the
specimen was actually printed from.  Fallback: when the chain is
unresolvable (specimen not in a batch, batch has no models, ...) the
config step opens with manual pickers.

Save calls :meth:`FEAModelWriter.finalize_lattice_fea_model` /
:meth:`finalize_monolithic_fea_model` and then appends a
``dyn:hasModel`` triple onto the specimen's TTL.

Ontology Terms
--------------
- :class:`dyn:Specimen` — picker target.
- :class:`dyn:hasSpecimenBatchID` — specimen → batch membership link
  walked at Step 1 → Step 2 transition.
- :class:`dyn:hasModelBatch` — predicate stamped on
  :class:`dyn:LatticeManufacturingInstance` /
  :class:`dyn:MonolithicManufacturingInstance` by the manufacturing
  writer; walked here to enumerate Models for a batch.
- :class:`dyn:usedDesign` — manufacturing Model → design link;
  walked to seed the FEA tab's design.
- :class:`dyn:ModelInstance` — form-render target for both family
  tabs (the lattice / monolithic split is at the design level; the
  per-specimen instance class itself is family-agnostic).
- :class:`dyn:LatticeDesign`, :class:`dyn:MonolithicDesign` —
  resolved-design display.
- :class:`dyn:PhaseDescription` — resolves phase 1 / phase 2
  materials for the lattice family.
- :class:`dyn:hasModel` — appended to the specimen TTL after a
  successful save.

Related Modules
---------------
- :mod:`dynamat.gui.parsers.model_writer` —
  :class:`FEAModelWriter` (staged generate / finalize API).
- :mod:`dynamat.gui.widgets.base.entity_selector` — specimen picker
  primitive.
- :mod:`dynamat.gui.widgets.lattice.manufacturing_form_widget` —
  source of the reused :class:`_VoxelPreviewPanel`.
- :mod:`dynamat.gui.widgets.lattice.generation_worker` —
  :class:`GenerationWorker` for off-GUI-thread execution.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import re
import shutil
from dataclasses import dataclass, replace as dc_replace
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from ....config import config as app_config
from ....lattice_generation import ExportConfig, LatticeConfig, PorosityConfig
from ....lattice_generation.monolithic import (
    MonolithicConfig,
    MonolithicPorosityConfig,
)
from ....ontology import OntologyManager
from ....ontology.core.namespace_manager import NamespaceManager
from ....ontology.query import InstanceQueryBuilder
from ...builders import OntologyFormBuilder
from ...sync_ui import push_saved_paths
from ...parsers import FEAModelWriter, GenerationResult, rdf_core
from ...parsers.lattice_writer_helpers import (
    DesignFileInfo,
    activity_folder_name,
    activity_ttl_filename,
    load_lattice_design_fields,
    load_monolithic_design_material,
    pipeline_to_shape_uri,
    scan_design_files,
)
from ..base.entity_selector import EntitySelectorConfig, EntitySelectorDialog, EntitySelectorWidget
from .generation_worker import GenerationWorker
from .manufacturing_form_widget import _VoxelPreviewPanel  # reuse preview panel

logger = logging.getLogger(__name__)

_SPECIMEN_CLASS_URI = "https://dynamat.utep.edu/ontology#Specimen"
_MODEL_INSTANCE_CLASS_URI = "https://dynamat.utep.edu/ontology#ModelInstance"
_LATTICE_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#LatticeDesign"
_MONOLITHIC_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#MonolithicDesign"
_LATTICE_MFG_CLASS_URI = "https://dynamat.utep.edu/ontology#LatticeManufacturingInstance"
_MONOLITHIC_MFG_CLASS_URI = "https://dynamat.utep.edu/ontology#MonolithicManufacturingInstance"

_DYN_NS = "https://dynamat.utep.edu/ontology#"
_DYN = lambda local: URIRef(_DYN_NS + local)

#: Form-facing predicate for the user's model label.  The form renders this
#: field; the FEA writer stores its value as rdfs:label on the Model node
#: (see model_writer._promote_fea_bundle), and the edit round-trip maps the
#: stored rdfs:label back onto this field.
_MODEL_LABEL_PRED = f"{_DYN_NS}hasModelLabel"
_RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"

#: qudt:numericValue, for reading scalars out of QuantityValue BNodes.
_QUDT_NUMERIC = URIRef("http://qudt.org/schema/qudt/numericValue")
#: g/cm^3 -> tonne/mm^3 (k-file mm-tonne-s-MPa density unit).
_GCC_TO_TONNE_MM3 = 1.0e-9
#: Poisson fallback for a material individual carrying no dyn:hasPoissonsRatio.
_MONO_DEFAULT_POISSON = 0.3


def _material_kfile_props(
    graph: Graph, material_uri: str,
) -> tuple[float, float, float] | None:
    """Return ``(ro, e, pr)`` k-file placeholder props for a material.

    Reads ``dyn:hasDensity`` (g/cm^3) + ``dyn:hasElasticModulus`` (MPa) +
    ``dyn:hasPoissonsRatio`` (dimensionless) QuantityValue BNodes from the
    ontology graph and converts to the k-file's mm-tonne-s-MPa units
    (density tonne/mm^3, modulus MPa, Poisson dimensionless). Poisson
    defaults to :data:`_MONO_DEFAULT_POISSON` when unset. Returns ``None``
    when density or modulus is absent, so the exporter keeps its generic
    placeholder rather than writing a half-populated card.
    """
    ref = URIRef(material_uri)

    def _qv(pred_local: str) -> float | None:
        for qv in graph.objects(ref, _DYN(pred_local)):
            for val in graph.objects(qv, _QUDT_NUMERIC):
                try:
                    return float(val.toPython())
                except (TypeError, ValueError, AttributeError):
                    return None
        return None

    density_gcc = _qv("hasDensity")
    modulus_mpa = _qv("hasElasticModulus")
    if density_gcc is None or modulus_mpa is None:
        return None
    poisson = _qv("hasPoissonsRatio")
    if poisson is None:
        poisson = _MONO_DEFAULT_POISSON
    return (density_gcc * _GCC_TO_TONNE_MM3, modulus_mpa, poisson)


# ---------------------------------------------------------------------------
# Chain-walk helper
# ---------------------------------------------------------------------------


class ResolvedChain:
    """
    Result of walking ``Specimen → Batch → Mfg Model → Design → Phases``.

    Plain container — attributes are ``None`` when a link could not
    be resolved.  Consumed by :class:`_FEAConfigStep` to seed the
    Step 2 family + design + phase-material display.
    """

    __slots__ = (
        "specimen_uri",
        "specimen_id",
        "specimen_folder",
        "batch_uri",
        "batch_id",
        "manufacturing_uri",
        "design_uri",
        "design_class_uri",
        "design_name",
        "phase1_material_uri",
        "phase2_material_uri",
        "family",
        "notes",
    )

    def __init__(self) -> None:
        self.specimen_uri: str | None = None
        self.specimen_id: str | None = None
        self.specimen_folder: Path | None = None
        self.batch_uri: str | None = None
        self.batch_id: str | None = None
        self.manufacturing_uri: str | None = None
        self.design_uri: str | None = None
        self.design_class_uri: str | None = None
        self.design_name: str | None = None
        self.phase1_material_uri: str | None = None
        self.phase2_material_uri: str | None = None
        self.family: str | None = None  # "lattice" | "monolithic"
        self.notes: list[str] = []

    def add_note(self, msg: str) -> None:
        """Append one human-readable note about how the chain resolved."""
        self.notes.append(msg)


def _resolve_chain(
    *,
    specimen_uri: str,
    specimen_data: dict,
    ontology_manager: OntologyManager,
) -> ResolvedChain:
    """Walk Specimen → Batch → Mfg Model → Design → Phases.

    Returns a :class:`ResolvedChain` with whatever could be resolved.
    Best-effort: any missing link gets recorded in ``notes`` and the
    rest stays ``None``.
    """
    chain = ResolvedChain()
    chain.specimen_uri = specimen_uri

    # Canonical specimen_id is the hyphen-form literal stored in
    # dyn:hasSpecimenID — the folder + filename scheme on disk uses
    # hyphens, while the URI local-name normalises to underscores per
    # rdf_core.create_instance_uri.  Prefer the literal; fall back to
    # swapping underscores → hyphens, then to the raw local-name.
    raw_id = specimen_data.get(f"{_DYN_NS}hasSpecimenID")
    if isinstance(raw_id, list):
        raw_id = raw_id[0] if raw_id else None
    if raw_id:
        specimen_id = str(raw_id)
    else:
        local = NamespaceManager.extract_local_name(specimen_uri)
        # Try the hyphen-form folder first; fall back to the raw local
        # form for any future specimen whose folder name happens to use
        # underscores.
        hyphen_form = local.replace("_", "-")
        if app_config.resolve_specimen_dir(hyphen_form).exists():
            specimen_id = hyphen_form
        else:
            specimen_id = local
    chain.specimen_id = specimen_id
    # Resolved across both specimen roots (syncable + restricted).
    chain.specimen_folder = app_config.resolve_specimen_dir(specimen_id)

    # 1) Specimen → SpecimenBatchID via dyn:hasSpecimenBatchID. The
    # selector populates specimen_data with a flat dict; the value may
    # be a string URI or a list of one URI depending on cardinality.
    batch_raw = specimen_data.get(f"{_DYN_NS}hasSpecimenBatchID")
    if isinstance(batch_raw, list):
        batch_raw = batch_raw[0] if batch_raw else None
    if not batch_raw:
        chain.add_note("Specimen has no dyn:hasSpecimenBatchID — manual design picker.")
        return chain
    chain.batch_uri = str(batch_raw)
    chain.batch_id = NamespaceManager.extract_local_name(chain.batch_uri)

    # 2) Batch → ManufacturingInstance via parsing the batch's ModelGen
    # bundles. Multiple bundles may exist (sensitivity sweep); pick the
    # most recent by file mtime.  Resolved across both batch roots
    # (syncable + restricted).
    batches_dir = app_config.resolve_batch_dir(chain.batch_id)
    if not batches_dir.exists():
        chain.add_note(
            f"Batch folder {batches_dir} not on disk — no manufacturing models indexed."
        )
        return chain

    bundle_paths = sorted(
        batches_dir.glob("*_ModelGen_*/*_ModelGen_*.ttl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not bundle_paths:
        chain.add_note(f"No ModelGen bundles under {batches_dir} — manual design picker.")
        return chain

    # 3) Read most-recent bundle → find the Model + its dyn:usedDesign.
    # The bundle has three subjects (Activity, Model, AnalysisFile);
    # the Model is the one carrying dyn:usedDesign.
    most_recent = bundle_paths[0]
    try:
        g = Graph()
        g.parse(most_recent, format="turtle")
    except Exception as exc:
        chain.add_note(f"Failed to parse {most_recent.name}: {exc}")
        return chain

    used_design = _DYN("usedDesign")
    model_subject = None
    design_uri = None
    for s, _, o in g.triples((None, used_design, None)):
        model_subject = str(s)
        design_uri = str(o)
        break
    if not design_uri:
        chain.add_note(
            f"Bundle {most_recent.name} has no dyn:usedDesign — manual design picker."
        )
        return chain
    chain.manufacturing_uri = model_subject
    chain.design_uri = design_uri

    # 4) Resolve design class + name from the main ontology graph + the
    # design's own TTL. The design ttl lives at
    # {designs_root}/{name}.ttl — searched in both design roots
    # (syncable + restricted).
    chain.design_name = NamespaceManager.extract_local_name(design_uri)
    design_ttl = next(
        (
            root / f"{chain.design_name}.ttl"
            for root in app_config.lattice_designs_roots()
            if (root / f"{chain.design_name}.ttl").exists()
        ),
        app_config.LATTICE_DESIGNS_DIR / f"{chain.design_name}.ttl",
    )
    design_graph = Graph()
    if design_ttl.exists():
        try:
            design_graph.parse(design_ttl, format="turtle")
        except Exception as exc:
            chain.add_note(f"Failed to parse design TTL {design_ttl.name}: {exc}")
    # Union with the main ontology graph so we can read class triples
    # for PhaseDescription / Material individuals declared in catalogs.
    design_ref = URIRef(design_uri)
    types = [
        str(t) for t in design_graph.objects(design_ref, RDF.type)
    ] or [
        str(t) for t in ontology_manager.graph.objects(design_ref, RDF.type)
    ]
    for t in types:
        if t == _LATTICE_DESIGN_CLASS_URI:
            chain.design_class_uri = t
            chain.family = "lattice"
            break
        if t == _MONOLITHIC_DESIGN_CLASS_URI:
            chain.design_class_uri = t
            chain.family = "monolithic"
            break

    # 5) PhaseDescription → phase 1 / phase 2 materials (lattice only).
    if chain.family == "lattice":
        has_pd = _DYN("hasPhaseDescription")
        pd_uri = None
        for _, _, o in design_graph.triples((design_ref, has_pd, None)):
            pd_uri = o
            break
        if pd_uri is None:
            for _, _, o in ontology_manager.graph.triples((design_ref, has_pd, None)):
                pd_uri = o
                break
        if pd_uri is not None:
            phase1 = _DYN("hasPhase1Material")
            phase2 = _DYN("hasPhase2Material")
            # Catalog PhaseDescriptions live in the main ontology graph.
            for _, _, o in ontology_manager.graph.triples((pd_uri, phase1, None)):
                chain.phase1_material_uri = str(o)
                break
            for _, _, o in ontology_manager.graph.triples((pd_uri, phase2, None)):
                chain.phase2_material_uri = str(o)
                break

    return chain


# ---------------------------------------------------------------------------
# Existing-model discovery (load / edit-existing flow)
# ---------------------------------------------------------------------------


@dataclass
class ExistingModelInfo:
    """Locator for a previously-saved FEA model on this specimen.

    Built by :func:`_discover_existing_models` by walking the
    specimen's ``dyn:hasModel`` list and mapping each URI back to its
    on-disk ``_ModelGen_{NNN}/`` bundle subfolder.  Consumed by the
    edit-existing prompt + the overwrite-aware save path.
    """

    model_uri: str
    bundle_ttl: Path
    activity_folder: Path
    n_gen: int


_MODEL_LOCAL_SUFFIX_RE = re.compile(r"_Model_(\d{3})$")


def _discover_existing_models(
    specimen_data: dict,
    specimen_folder: Path | None,
    specimen_id: str | None,
) -> list[ExistingModelInfo]:
    """Find on-disk bundles for every model linked from this specimen.

    Reads ``specimen_data['dyn:hasModel']`` (scalar or list, prefixed
    or full URI), extracts the ``_Model_{NNN}`` suffix from each
    local-name, and locates the matching
    ``{specimen_id}_ModelGen_{NNN}/{specimen_id}_ModelGen_{NNN}.ttl``
    bundle in *specimen_folder*.  Entries whose bundle is missing on
    disk are dropped silently — the user can't edit what isn't there.

    Returns an empty list when *specimen_folder* / *specimen_id* are
    missing, when the specimen has no ``dyn:hasModel`` triple, or
    when none of the listed model URIs match the expected suffix.
    """
    if specimen_folder is None or specimen_id is None:
        return []
    raw = (
        specimen_data.get(f"{_DYN_NS}hasModel")
        or specimen_data.get("dyn:hasModel")
        or specimen_data.get("hasModel")
    )
    if not raw:
        return []
    model_uris = raw if isinstance(raw, list) else [raw]

    out: list[ExistingModelInfo] = []
    for uri in model_uris:
        if not uri:
            continue
        local = NamespaceManager.extract_local_name(str(uri))
        match = _MODEL_LOCAL_SUFFIX_RE.search(local or "")
        if not match:
            continue
        n = int(match.group(1))
        folder = specimen_folder / activity_folder_name(specimen_id, n)
        bundle = folder / activity_ttl_filename(specimen_id, n)
        if folder.exists() and bundle.exists():
            out.append(ExistingModelInfo(
                model_uri=str(uri),
                bundle_ttl=bundle,
                activity_folder=folder,
                n_gen=n,
            ))
    # Stable order: by model number ascending so the picker reads
    # naturally (oldest first).
    out.sort(key=lambda m: m.n_gen)
    return out


def _load_bundle_form_data(
    bundle_ttl: Path,
    model_uri: str,
    ontology_manager: OntologyManager,
) -> dict[str, Any]:
    """Read a bundle TTL and return the ModelInstance's property dict.

    Wraps :class:`InstanceQueryBuilder.load_full_instance_data` over a
    folder-scoped temporary index built just for *bundle_ttl* so the
    returned shape matches what the form-builder's ``set_form_data``
    consumes (literals as Python values, URIs as strings,
    ``qudt:QuantityValue`` BNodes as :class:`QuantityValueDict`).
    Returns an empty dict on any failure — callers fall back to the
    fresh flow defaults.
    """
    try:
        qb = InstanceQueryBuilder(ontology_manager)
        qb.scan_and_index(
            bundle_ttl.parent,
            _MODEL_INSTANCE_CLASS_URI,
            bundle_ttl.name,
            recursive=False,
        )
        return qb.load_full_instance_data(model_uri) or {}
    except Exception as exc:
        logger.warning(
            "Failed to load bundle %s for %s: %s",
            bundle_ttl, model_uri, exc,
        )
        return {}


def _bundle_design_family(
    bundle_ttl: Path,
    ontology_manager: OntologyManager,
) -> str | None:
    """Resolve ``"lattice"`` or ``"monolithic"`` from a bundle TTL's design.

    Parses *bundle_ttl* for ``dyn:usedDesign``, then looks up the
    target's ``rdf:type`` against the ontology graph to classify.
    Returns ``None`` when the lookup fails — caller should fall back
    to the chain-walk resolved family.
    """
    try:
        g = Graph()
        g.parse(bundle_ttl, format="turtle")
    except Exception as exc:
        logger.warning("Failed to parse bundle %s: %s", bundle_ttl, exc)
        return None

    used_design_pred = URIRef(f"{_DYN_NS}usedDesign")
    lattice_cls = URIRef(_LATTICE_DESIGN_CLASS_URI)
    monolithic_cls = URIRef(_MONOLITHIC_DESIGN_CLASS_URI)
    onto_graph = ontology_manager.graph

    for _, _, design_ref in g.triples((None, used_design_pred, None)):
        if not isinstance(design_ref, URIRef):
            continue
        for _, _, type_obj in onto_graph.triples((design_ref, RDF.type, None)):
            if type_obj == lattice_cls:
                return "lattice"
            if type_obj == monolithic_cls:
                return "monolithic"
    return None


# ---------------------------------------------------------------------------
# Step 1 — specimen picker
# ---------------------------------------------------------------------------


class _SpecimenPickerStep(QWidget):
    """Full-width specimen picker.  Emits ``next_requested`` on a valid pick."""

    next_requested = pyqtSignal(str, dict)  # (specimen_uri, specimen_data)

    def __init__(
        self,
        *,
        ontology_manager: OntologyManager,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.query_builder = InstanceQueryBuilder(ontology_manager)
        self._index_built = False
        self._selected_uri: str | None = None
        self._selected_data: dict | None = None

        self.entity_selector: EntitySelectorWidget | None = None
        self.next_btn: QPushButton | None = None
        self.status_label: QLabel | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        header = QLabel(
            "Pick a specimen to attach an FEA model.  The Next step "
            "auto-loads the specimen's manufacturing context (design, "
            "phase materials, geometry) from its batch chain."
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        config = EntitySelectorConfig.from_ontology(
            class_uri=_SPECIMEN_CLASS_URI,
            ontology_manager=self.ontology_manager,
            show_details_panel=True,
            show_search_box=True,
            show_refresh_button=True,
        )
        self.entity_selector = EntitySelectorWidget(
            config=config,
            ontology_manager=self.ontology_manager,
            parent=self,
        )
        self.entity_selector.selection_changed.connect(self._on_selection_changed)
        self.entity_selector.entity_selected.connect(self._on_entity_selected)
        layout.addWidget(self.entity_selector, stretch=1)

        bottom = QHBoxLayout()
        self.status_label = QLabel("Select a specimen…")
        self.status_label.setStyleSheet("padding-left: 4px;")
        bottom.addWidget(self.status_label, stretch=1)
        self.next_btn = QPushButton("Next →")
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self._on_next)
        bottom.addWidget(self.next_btn)
        layout.addLayout(bottom)

        # Build the index + bind the selector now — without this, the
        # widget shows an empty table on first creation (refresh() only
        # fires later on activity re-entry from the parent container).
        self.refresh()

    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """(Re)build the specimen index and rebind it to the selector."""
        try:
            for specimens_root in app_config.specimen_roots():
                if specimens_root.exists():
                    self.query_builder.scan_and_index(
                        specimens_root, _SPECIMEN_CLASS_URI, "*_specimen.ttl",
                    )
            self._index_built = True
        except Exception as exc:
            logger.warning("Failed to index specimens: %s", exc, exc_info=True)
        if self.entity_selector and self.query_builder:
            self.entity_selector.set_query_builder(self.query_builder)
            if self.entity_selector._filter_panel:
                self.entity_selector._filter_panel.load_filter_options_from_ontology()
                self.entity_selector._filter_panel.load_filter_options_from_index(
                    self.query_builder,
                )

    # ------------------------------------------------------------------

    def _on_selection_changed(self, data: dict) -> None:
        self._selected_data = data or None
        self._selected_uri = (data or {}).get("uri")
        if self.next_btn is not None:
            self.next_btn.setEnabled(bool(self._selected_uri))
        if self.status_label is not None and self._selected_uri:
            self.status_label.setText(
                f"Selected: {NamespaceManager.extract_local_name(self._selected_uri)}"
            )

    def _on_entity_selected(self, data: dict) -> None:
        """Double-click on a row jumps straight to Step 2."""
        self._on_selection_changed(data)
        if self._selected_uri:
            self._on_next()

    def _on_next(self) -> None:
        if not self._selected_uri:
            return
        # Load the full instance data so the chain-walk has the
        # specimen's predicates (hasSpecimenBatchID etc.). The selector's
        # row data is a minimal projection.
        try:
            full = self.query_builder.load_full_instance_data(self._selected_uri)
        except Exception as exc:
            logger.error(
                "Failed to load full data for %s: %s",
                self._selected_uri, exc, exc_info=True,
            )
            full = dict(self._selected_data or {})
        if full and "uri" not in full:
            full["uri"] = self._selected_uri
        self.next_requested.emit(self._selected_uri, full)


# ---------------------------------------------------------------------------
# Step 2 — FEA config (Lattice / Monolithic sub-forms)
# ---------------------------------------------------------------------------


class _FEASubForm(QWidget):
    """Per-family FEA config form + voxel preview + staging state."""

    model_created = pyqtSignal(str, str)  # (model_uri, model_ttl_path)
    model_deleted = pyqtSignal(str)  # (model_uri)

    def __init__(
        self,
        *,
        family: str,
        instance_class_uri: str,
        design_class_uri: str,
        ontology_manager: OntologyManager,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.family = family
        self.instance_class_uri = instance_class_uri
        self.design_class_uri = design_class_uri
        self.ontology_manager = ontology_manager
        self.writer = FEAModelWriter(ontology_manager)
        self.form_builder = OntologyFormBuilder(ontology_manager)

        # Chain context — set by :meth:`configure_for_specimen`.
        self._specimen_uri: str | None = None
        self._specimen_id: str | None = None
        self._specimen_folder: Path | None = None
        self._specimen_data: dict | None = None
        self._resolved_chain: ResolvedChain | None = None

        # Staged-run state — Run produces a GenerationResult held in
        # memory + a temp folder; Save promotes it.
        self._pending_run: GenerationResult | None = None
        self._temp_dir: Path | None = None
        self._worker: GenerationWorker | None = None

        # Edit-existing state — when set, the form was loaded from a
        # prior save; Save overwrites the same _Model_{NNN} slot
        # instead of minting the next free one.
        self._edit_target: ExistingModelInfo | None = None

        # UI handles
        self.context_box: QGroupBox | None = None
        self.context_design_label: QLabel | None = None
        self.context_phase1_label: QLabel | None = None
        self.context_phase2_label: QLabel | None = None
        self.context_geometry_label: QLabel | None = None
        self.context_status_label: QLabel | None = None
        self.design_combo: QComboBox | None = None
        self.form_widget: QWidget | None = None
        self.preview_panel: _VoxelPreviewPanel | None = None
        self.run_btn: QPushButton | None = None
        self.save_btn: QPushButton | None = None
        self.delete_model_btn: QPushButton | None = None
        self.status_label: QLabel | None = None
        self.progress_bar: QProgressBar | None = None
        self._design_files: list[DesignFileInfo] = []

        self._build_ui()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # Splitter — left frame (chain context + form) | right (preview).
        left_frame = QWidget()
        left_layout = QVBoxLayout(left_frame)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        left_layout.addWidget(self._build_context_panel())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        try:
            self.form_widget = self.form_builder.build_form(
                self.instance_class_uri, scroll,
            )
            scroll.setWidget(self.form_widget)
        except Exception as exc:
            logger.error(
                "Failed to build %s form: %s",
                self.instance_class_uri, exc, exc_info=True,
            )
            err = QLabel(f"Failed to build form:\n{exc}")
            err.setStyleSheet("color: red; padding: 12px;")
            err.setWordWrap(True)
            scroll.setWidget(err)
        left_layout.addWidget(scroll, stretch=1)

        self.preview_panel = _VoxelPreviewPanel(self.ontology_manager, self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_frame)
        splitter.addWidget(self.preview_panel)
        splitter.setSizes([580, 420])
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, True)
        layout.addWidget(splitter, stretch=1)

        # Bottom row — Run + Save + status + progress.
        bottom = QHBoxLayout()
        self.run_btn = QPushButton("Run (Preview)")
        self.run_btn.setToolTip(
            "Run the FEA pipeline with the staged config.  Artifacts "
            "stage to a temp folder; nothing is persisted until Save."
        )
        self.run_btn.clicked.connect(self._on_run)
        bottom.addWidget(self.run_btn)

        self.save_btn = QPushButton("Save to Specimen")
        self.save_btn.setToolTip(
            "Validate the staged run against SHACL and persist it to "
            "user_data/specimens/{specimen_id}/.  Disabled until a Run "
            "succeeds."
        )
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._on_save)
        bottom.addWidget(self.save_btn)

        self.delete_model_btn = QPushButton("Delete Model")
        self.delete_model_btn.setToolTip(
            "Permanently delete the loaded model's bundle folder and "
            "unlink it from the specimen. Enabled only when editing an "
            "existing model."
        )
        self.delete_model_btn.setEnabled(False)
        self.delete_model_btn.clicked.connect(self._on_delete_model)
        bottom.addWidget(self.delete_model_btn)

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("padding-left: 16px;")
        bottom.addWidget(self.status_label, stretch=1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumWidth(180)
        bottom.addWidget(self.progress_bar)
        layout.addLayout(bottom)

    def _build_context_panel(self) -> QGroupBox:
        """Chain-resolved context block (design + phases + geometry, read-only)."""
        box = QGroupBox("Manufacturing Context")
        form = QFormLayout(box)

        self.context_design_label = QLabel("—")
        self.design_combo = QComboBox()
        self.design_combo.setToolTip(
            "Resolved from the specimen's batch chain.  Override if "
            "the auto-resolved design is wrong."
        )
        form.addRow("Design:", self.design_combo)

        if self.family == "lattice":
            self.context_phase1_label = QLabel("—")
            self.context_phase2_label = QLabel("—")
            form.addRow("Phase 1:", self.context_phase1_label)
            form.addRow("Phase 2:", self.context_phase2_label)

        self.context_geometry_label = QLabel("—")
        self.context_geometry_label.setStyleSheet("font-family: Consolas, monospace;")
        form.addRow("Specimen Geometry:", self.context_geometry_label)

        self.context_status_label = QLabel("")
        self.context_status_label.setStyleSheet("color: gray; padding-top: 4px;")
        self.context_status_label.setWordWrap(True)
        form.addRow(self.context_status_label)

        return box

    # ------------------------------------------------------------------
    # Specimen hand-off
    # ------------------------------------------------------------------

    def configure_for_specimen(
        self,
        *,
        specimen_uri: str,
        specimen_data: dict,
        resolved: ResolvedChain,
        edit_target: ExistingModelInfo | None = None,
    ) -> None:
        """Seed Step 2 state from the picker + chain walk.

        When *edit_target* is supplied, the form loads the bundle TTL
        into its widgets and switches into edit mode — the design
        combo locks, the Save button label changes to indicate
        overwrite, and Save will land the new bundle in the
        edit_target's existing ``_ModelGen_{NNN}/`` slot (after a
        confirmation prompt).  When *edit_target* is ``None``, the
        form runs the normal fresh flow.

        Parameters
        ----------
        specimen_uri : str, keyword-only
            The ``dyn:Specimen`` this model is being built for.
        specimen_data : dict
            The specimen's measured geometry + material payload, as
            loaded by the picker.
        resolved : ResolvedChain
            Result of the design/batch chain walk, carrying the design
            URI and any notes accumulated while resolving it.
        edit_target : ExistingModelInfo or None, keyword-only, optional
            When given, load that saved bundle into the form and switch
            to overwrite mode instead of preparing a fresh run.
        """
        self._specimen_uri = specimen_uri
        self._specimen_id = resolved.specimen_id
        self._specimen_folder = resolved.specimen_folder
        self._specimen_data = specimen_data
        self._resolved_chain = resolved
        self._edit_target = edit_target
        self._discard_staged_run()

        # If editing, prefer the bundle's actual design over the
        # chain-walk default so the combo lands on the right one.
        preselect_uri = resolved.design_uri
        bundle_form_data: dict[str, Any] | None = None
        if edit_target is not None:
            bundle_form_data = _load_bundle_form_data(
                edit_target.bundle_ttl,
                edit_target.model_uri,
                self.ontology_manager,
            )
            if bundle_form_data:
                bundle_design = bundle_form_data.get(f"{_DYN_NS}usedDesign")
                if bundle_design:
                    preselect_uri = str(bundle_design)

        # Populate design combo from the file system (filtered to this
        # family's class) — same as the manufacturing widget.
        self._populate_design_combo(preselect_uri=preselect_uri)
        # Lock the design combo in edit mode — design swaps would
        # invalidate the overwrite semantic.
        if self.design_combo is not None:
            self.design_combo.setEnabled(edit_target is None)

        # Phase / geometry summary.
        if self.context_design_label is not None and resolved.design_name:
            self.context_design_label.setText(resolved.design_name)

        if self.family == "lattice":
            if self.context_phase1_label is not None:
                self.context_phase1_label.setText(
                    self._label_for_uri(resolved.phase1_material_uri) or "—"
                )
            if self.context_phase2_label is not None:
                self.context_phase2_label.setText(
                    self._label_for_uri(resolved.phase2_material_uri) or "—"
                )

        geom_lines: list[str] = []
        try:
            geom = self.writer._extract_specimen_geometry(
                specimen_uri,
                self._specimen_folder / f"{self._specimen_id}_specimen.ttl"
                if self._specimen_folder and self._specimen_id else None,
            )
            sx, sy, sz = geom["size"]
            shape = geom["shape"]
            radius = geom["cylinder_radius_mm"]
            geom_lines.append(f"shape: {shape}")
            geom_lines.append(f"size: {sx:.3f} x {sy:.3f} x {sz:.3f} mm")
            if radius is not None:
                geom_lines.append(f"cylinder radius: {radius:.3f} mm")
            # Push the resolved geometry into the form fields + lock
            # them — they come from the specimen and the writer
            # overrides them at generate-time, so user edits have no
            # effect.  Locking is the honest signal.
            self._apply_geometry_to_form(geom)
        except Exception as exc:
            geom_lines.append(f"(failed to derive geometry: {exc})")
        if self.context_geometry_label is not None:
            self.context_geometry_label.setText("\n".join(geom_lines))

        if self.context_status_label is not None:
            if edit_target is not None:
                self.context_status_label.setText(
                    f"Editing existing model {edit_target.activity_folder.name} — "
                    "Save will overwrite the bundle in place."
                )
            elif resolved.notes:
                self.context_status_label.setText(
                    "Chain notes:  " + "  •  ".join(resolved.notes)
                )
            elif resolved.family == self.family and resolved.design_uri:
                self.context_status_label.setText(
                    "Chain resolved cleanly from specimen → batch → manufacturing → design."
                )
            elif resolved.family and resolved.family != self.family:
                self.context_status_label.setText(
                    f"Chain resolved a {resolved.family} design — switch to that tab to use it."
                )
            else:
                self.context_status_label.setText(
                    "No chain resolution — pick a design manually."
                )

        # If editing, push the bundle's porosity / voxel / export
        # config / etc. into the form so the user sees what they're
        # about to overwrite (and can tweak before re-running).
        # Geometry was already pushed by _apply_geometry_to_form above
        # — that always wins, since geometry comes from the specimen
        # and the writer overrides at generate-time.
        if bundle_form_data:
            self._apply_bundle_data_to_form(bundle_form_data)

        # Delete is only meaningful for a model already on disk.
        if self.delete_model_btn is not None:
            self.delete_model_btn.setEnabled(edit_target is not None)

        # Save button label reflects the mode.
        if self.save_btn is not None:
            if edit_target is not None:
                self.save_btn.setText("Save Changes (Overwrite)")
                self.save_btn.setToolTip(
                    f"Overwrite {edit_target.activity_folder.name} with the "
                    "staged run.  Existing bundle TTL + artifacts are replaced; "
                    "the specimen TTL's dyn:hasModel link stays the same."
                )
            else:
                self.save_btn.setText("Save to Specimen")
                self.save_btn.setToolTip(
                    "Validate the staged run against SHACL and persist it to "
                    "user_data/specimens/{specimen_id}/.  Disabled until a Run "
                    "succeeds."
                )

        if edit_target is not None:
            self._update_status(
                f"Loaded {edit_target.activity_folder.name} — adjust knobs, "
                "Run (Preview), then Save Changes (Overwrite)."
            )
        else:
            self._update_status("Ready — click Run (Preview) to stage a generation.")

    def _label_for_uri(self, uri: str | None) -> str | None:
        if not uri:
            return None
        # Try rdfs:label / dyn:hasName on the catalog graph; fallback to local.
        from rdflib.namespace import RDFS
        ref = URIRef(uri)
        for _, _, o in self.ontology_manager.graph.triples((ref, RDFS.label, None)):
            return str(o)
        return NamespaceManager.extract_local_name(uri)

    def _apply_bundle_data_to_form(self, bundle_data: dict[str, Any]) -> None:
        """Push a loaded bundle's properties into the per-realisation form.

        Skips geometry (size / shape / cylinder radius) — those come
        from the specimen, are already locked read-only by
        :meth:`_apply_geometry_to_form`, and overwriting them here
        would visually contradict that lock.  Also skips
        ``wasDerivedFromSpecimen``, ``prov:wasGeneratedBy``, and the
        provenance stamps (``hasCreatedBy`` / ``hasCreatedDate`` /
        ``hasAppVersion``) — those are minted by the writer at finalize
        time and would be re-minted on the overwrite save.
        """
        if self.form_widget is None or not bundle_data:
            return

        # Predicates the writer owns or that the specimen owns — skip
        # so the form mirrors only the user-editable knobs.
        skip_predicates = {
            f"{_DYN_NS}hasModelSizeX",
            f"{_DYN_NS}hasModelSizeY",
            f"{_DYN_NS}hasModelSizeZ",
            f"{_DYN_NS}hasModelShape",
            f"{_DYN_NS}hasModelCylinderRadius",
            f"{_DYN_NS}wasDerivedFromSpecimen",
            f"{_DYN_NS}hasModelBatch",
            f"{_DYN_NS}hasCreatedBy",
            f"{_DYN_NS}hasCreatedDate",
            f"{_DYN_NS}hasAppVersion",
            f"{_DYN_NS}hasModifiedBy",
            f"{_DYN_NS}hasModifiedDate",
            f"{_DYN_NS}hasUser",
            "http://www.w3.org/ns/prov#wasGeneratedBy",
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
            "uri",
        }
        partial = {
            k: v for k, v in bundle_data.items()
            if k not in skip_predicates and not k.startswith("prov:")
        }
        # The user label is stored as rdfs:label on the Model node but the
        # form field is keyed by the form-facing dyn:hasModelLabel predicate.
        # Remap so the saved label repopulates the text field on reopen.
        label = partial.pop(_RDFS_LABEL, None)
        if isinstance(label, list):
            label = label[0] if label else None
        if label:
            partial[_MODEL_LABEL_PRED] = str(label)
        if not partial:
            return
        try:
            self.form_builder.set_form_data(self.form_widget, partial)
        except Exception as exc:
            logger.warning(
                "Could not push bundle data onto form: %s", exc, exc_info=True,
            )

    def _apply_geometry_to_form(self, geom: dict[str, Any]) -> None:
        """Push specimen-derived geometry into the form + lock those widgets.

        The writer overrides ``specimen_size_mm`` / ``specimen_shape`` /
        ``cylinder_radius_mm`` at generate-time, so user edits are
        silently discarded.  Locking the widgets read-only makes that
        contract visible.
        """
        if self.form_widget is None:
            return

        sx, sy, sz = geom["size"]
        shape_uri = geom.get("shape_uri") or pipeline_to_shape_uri(geom["shape"])
        radius = geom.get("cylinder_radius_mm")

        # Form values mirror the QV / object-property shape the form
        # builder expects.  Lengths use unit:MilliM (the property's
        # gui-default unit); shape is the URI of the dyn:Shape individual.
        partial: dict[str, Any] = {
            f"{_DYN_NS}hasModelSizeX": {
                "value": float(sx),
                "unit": "unit:MilliM",
                "quantity_kind": "qkdv:Length",
            },
            f"{_DYN_NS}hasModelSizeY": {
                "value": float(sy),
                "unit": "unit:MilliM",
                "quantity_kind": "qkdv:Length",
            },
            f"{_DYN_NS}hasModelSizeZ": {
                "value": float(sz),
                "unit": "unit:MilliM",
                "quantity_kind": "qkdv:Length",
            },
            f"{_DYN_NS}hasModelShape": shape_uri,
        }
        if radius is not None:
            partial[f"{_DYN_NS}hasModelCylinderRadius"] = {
                "value": float(radius),
                "unit": "unit:MilliM",
                "quantity_kind": "qkdv:Length",
            }

        try:
            self.form_builder.set_form_data(self.form_widget, partial)
        except Exception as exc:
            logger.warning("Could not set geometry on form: %s", exc, exc_info=True)
            return

        # Lock the geometry widgets — values come from the specimen,
        # not the user.  Iterate the same URIs we just wrote; if the
        # form-builder didn't render one (e.g. CylinderRadius on a
        # cubic specimen), the lookup returns None and we skip.
        form_fields = self.form_widget.form_fields
        for uri in (
            f"{_DYN_NS}hasModelSizeX",
            f"{_DYN_NS}hasModelSizeY",
            f"{_DYN_NS}hasModelSizeZ",
            f"{_DYN_NS}hasModelShape",
            f"{_DYN_NS}hasModelCylinderRadius",
        ):
            field = form_fields.get(uri)
            if field is None:
                continue
            widget = getattr(field, "widget", None)
            if widget is None:
                continue
            # QuantityValueWidget exposes setReadOnly; QComboBox uses
            # setEnabled(False).  Mirror WidgetFactory._apply_common_properties.
            if hasattr(widget, "setReadOnly"):
                try:
                    widget.setReadOnly(True)
                except Exception:
                    widget.setEnabled(False)
            else:
                widget.setEnabled(False)

    def _populate_design_combo(self, *, preselect_uri: str | None = None) -> None:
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
        self._design_files = [
            d for d in all_designs if d.class_uri == self.design_class_uri
        ]
        for d in self._design_files:
            self.design_combo.addItem(d.name, d.design_uri)

        if preselect_uri:
            for i in range(self.design_combo.count()):
                if self.design_combo.itemData(i) == preselect_uri:
                    self.design_combo.setCurrentIndex(i)
                    break

        if not self._design_files:
            self.design_combo.addItem(
                f"(no {self.family} designs found in {designs_dir})", None,
            )
        self.design_combo.blockSignals(False)

    def _selected_design_info(self) -> DesignFileInfo | None:
        if self.design_combo is None:
            return None
        uri = self.design_combo.currentData()
        if not uri:
            return None
        for d in self._design_files:
            if d.design_uri == uri:
                return d
        return None

    # ------------------------------------------------------------------
    # Run / Save
    # ------------------------------------------------------------------

    def _update_status(self, msg: str) -> None:
        if self.status_label is not None:
            self.status_label.setText(msg)

    def _on_run(self) -> None:
        """Stage a generation to a temp folder."""
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(
                self, "Busy",
                "An operation is already in progress; wait for it to finish.",
            )
            return
        if not self._specimen_uri or not self._specimen_id or not self._specimen_folder:
            QMessageBox.warning(self, "No Specimen", "Pick a specimen on the previous step.")
            return
        design_info = self._selected_design_info()
        if design_info is None:
            QMessageBox.warning(self, "No Design", "Please pick a design.")
            return

        try:
            target, kwargs = self._build_call(design_info)
        except Exception as exc:
            logger.error("FEA run setup failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Run Failed", str(exc))
            return

        self._discard_staged_run()
        self._temp_dir = Path(tempfile.mkdtemp(prefix=f"dynamat_{self.family}_fea_"))
        kwargs["temp_dir"] = self._temp_dir
        self._dispatch_worker("generate", target, kwargs)

    def _on_save(self) -> None:
        """Finalize the staged run — SHACL + write + dyn:hasModel append.

        In edit mode, prompts to confirm overwrite of the loaded
        model's ``_ModelGen_{NNN}/`` folder, then passes
        ``force_model_number`` to the writer so the new bundle lands
        in the same slot (the writer ``rmtree``s the existing folder
        first).  The specimen TTL's ``dyn:hasModel`` triple is
        unchanged on overwrite — same URI, same target.
        """
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(
                self, "Busy",
                "An operation is already in progress; wait for it to finish.",
            )
            return
        if self._pending_run is None:
            QMessageBox.information(self, "No Staged Run", "Click Run (Preview) first.")
            return

        # Block save when no user is selected — mirrors the Batch
        # Manufacturing tab and specimen_form.  The activity provenance
        # stamps (dyn:hasUser / hasCreatedBy / hasCreatedDate /
        # hasAppVersion) need an authoring user.  Capture it at save time
        # (the user may have been picked after Run fired) and refresh the
        # staged GenerationResult that the finalize call reads from.
        operator_uri = self._current_user_uri()
        if not operator_uri:
            QMessageBox.warning(
                self, "No User Selected",
                "Select a user from the action panel before saving — "
                "the model generation activity needs an authoring user "
                "for provenance.",
            )
            return
        self._pending_run.operator_uri = operator_uri
        # Capture the user label at save-time (the form may have been edited
        # after Run staged the GenerationResult).  Stored as rdfs:label by
        # the writer; empty → no label triple.
        self._pending_run.model_label = self._read_model_label()

        if self.family == "lattice":
            target = self.writer.finalize_lattice_fea_model
        else:
            target = self.writer.finalize_monolithic_fea_model
        kwargs: dict[str, Any] = {"generation_result": self._pending_run}

        if self._edit_target is not None:
            confirm = QMessageBox.question(
                self,
                "Overwrite existing model?",
                f"Overwrite <b>{self._edit_target.activity_folder.name}</b>?<br><br>"
                f"The existing bundle TTL and artifact files in that folder "
                f"will be replaced.  The specimen TTL's dyn:hasModel link "
                f"({NamespaceManager.extract_local_name(self._edit_target.model_uri)}) "
                f"will be preserved.<br><br>This cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if confirm != QMessageBox.StandardButton.Yes:
                return
            kwargs["force_model_number"] = self._edit_target.n_gen

        self._dispatch_worker("save", target, kwargs)

    def _build_call(self, design_info: DesignFileInfo) -> tuple:
        """Translate the form + design into a generate_*_fea_artifacts call."""
        form_data = self._read_form_data()
        if self.family == "lattice":
            base_config = self._build_lattice_config(design_info, form_data)
            porosity = self._build_lattice_porosity(form_data)
            target = self.writer.generate_lattice_fea_artifacts
        else:
            base_config = self._build_monolithic_config(design_info, form_data)
            porosity = self._build_monolithic_porosity(form_data)
            target = self.writer.generate_monolithic_fea_artifacts

        export = self._build_export_config(form_data)
        operator_uri = self._current_user_uri()
        specimen_transform = self._build_specimen_transform(form_data)
        kwargs = {
            "specimen_uri": self._specimen_uri,
            "specimen_id": self._specimen_id,
            "specimen_folder": self._specimen_folder,
            "base_config": base_config,
            "porosity_config": porosity,
            "design_uri": design_info.design_uri,
            "export_config": export,
            "operator_uri": operator_uri,
            "wasinformedby_batch_uri": (
                self._resolved_chain.batch_uri if self._resolved_chain else None
            ),
            "specimen_transform": specimen_transform,
        }
        return target, kwargs

    def _read_form_data(self) -> dict[str, Any]:
        """Pull the OntologyFormBuilder form into a flat dict."""
        if self.form_widget is None:
            return {}
        try:
            return self.form_builder.get_form_data(self.form_widget) or {}
        except Exception as exc:
            logger.warning("Form read failed: %s", exc)
            return {}

    def _read_model_label(self) -> str | None:
        """Read the user's model-label text field from the form.

        Looks up the dyn:hasModelLabel field under both the full-URI and
        prefixed key shapes the form-builder may emit.  Returns the
        stripped string, or ``None`` when blank — the writer drops the
        rdfs:label triple on ``None`` so unlabelled models fall back to
        the local-name in legends.
        """
        form_data = self._read_form_data()
        raw = form_data.get(_MODEL_LABEL_PRED) or form_data.get("dyn:hasModelLabel")
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        text = str(raw).strip() if raw else ""
        return text or None

    def _build_specimen_transform(
        self, form_data: dict[str, Any],
    ) -> dict[str, tuple[float, float, float]]:
        """Extract the per-specimen lattice translation (mm) from form data.

        Returns the canonical shape consumed by
        :class:`GenerationResult.specimen_transform` — a ``translation_mm``
        triple defaulting to ``(0.0, 0.0, 0.0)`` when the form fields
        aren't set.  The widget composes the translation into
        ``LatticeConfig.origin_offset_frac`` upstream of the writer call;
        this helper is the raw-value carrier used for TTL round-trip +
        edit-existing replay.  Orientation is design-owned
        (hasOrientationH/K/L); there is no per-specimen rotation.
        """
        translation = tuple(
            self._qv_value(form_data, f"hasSpecimenTranslation{axis}") or 0.0
            for axis in ("X", "Y", "Z")
        )
        return {
            "translation_mm": translation,
        }

    def _build_lattice_config(
        self,
        design_info: DesignFileInfo,
        form_data: dict[str, Any],
    ) -> LatticeConfig:
        """Load design fields + write per-realisation knobs into a LatticeConfig."""
        design_fields = load_lattice_design_fields(
            design_info.path, self.ontology_manager.graph,
        )
        config_kwargs = dict(design_fields)
        # Per-realisation knobs (voxel, interface shell depth). Master
        # seed is *not* set here — the porosity-stream seeds on
        # PorosityConfig drive reproducibility for FEA.
        voxel = self._qv_value(form_data, "hasVoxelSize")
        if voxel is not None:
            config_kwargs["voxel_size_mm"] = voxel
        interface_depth = self._qv_value(form_data, "hasInterfaceShellDepth")
        if interface_depth is not None:
            config_kwargs["interface_depth_mm"] = interface_depth

        # Specimen-transform composition.  Per-specimen translation
        # (mm) is converted to a cell-fractional offset
        # (translation_mm / cell_length_mm) mod 1 and summed with the
        # design's hasOriginOffsetFracX/Y/Z so the as-machined
        # surface phase matches what was cut from the stock.  Defaults
        # to identity (0,0,0) when no specimen transform is set.
        # Orientation is design-owned (hasOrientationH/K/L); there is no
        # per-specimen rotation override.
        cell_lengths = config_kwargs.get("cell_lengths_mm")
        if cell_lengths is not None:
            spec_tx_mm = (
                self._qv_value(form_data, "hasSpecimenTranslationX") or 0.0,
                self._qv_value(form_data, "hasSpecimenTranslationY") or 0.0,
                self._qv_value(form_data, "hasSpecimenTranslationZ") or 0.0,
            )
            if any(v != 0.0 for v in spec_tx_mm):
                design_offset = config_kwargs.get(
                    "origin_offset_frac", (0.0, 0.0, 0.0),
                )
                composed = tuple(
                    ((d + (tx / cell)) % 1.0) if cell else d
                    for d, tx, cell in zip(design_offset, spec_tx_mm, cell_lengths)
                )
                config_kwargs["origin_offset_frac"] = composed

        # Geometry comes from the specimen — writer overrides at run-time.
        config_kwargs.setdefault("specimen_size_mm", (1.0, 1.0, 1.0))
        config_kwargs.setdefault("specimen_shape", "block")
        return LatticeConfig(**config_kwargs)

    def _build_monolithic_config(
        self,
        design_info: DesignFileInfo,
        form_data: dict[str, Any],
    ) -> MonolithicConfig:
        design_uri, mat_uri = load_monolithic_design_material(design_info.path)
        # MonolithicConfig carries a human-readable material *name* for
        # k-file comments / mesh-file suffixes; material provenance is
        # re-derived writer-side from design_uri's hasDesignMaterial.
        kwargs: dict[str, Any] = {}
        if mat_uri:
            kwargs["material_name"] = NamespaceManager.extract_local_name(mat_uri)
            # Resolve the real elastic props for the placeholder *MAT_ELASTIC
            # so the standalone mesh is faithful; the SHPB deck still replaces
            # this card with the calibrated material at run time.
            props = _material_kfile_props(self.ontology_manager.graph, mat_uri)
            if props is not None:
                kwargs["material_properties"] = props
        voxel = self._qv_value(form_data, "hasVoxelSize")
        if voxel is not None:
            kwargs["voxel_size_mm"] = voxel
        kwargs.setdefault("specimen_size_mm", (1.0, 1.0, 1.0))
        kwargs.setdefault("specimen_shape", "block")
        return MonolithicConfig(**kwargs)

    def _build_lattice_porosity(self, form_data: dict[str, Any]) -> PorosityConfig:
        """Translate porosity form fields into a PorosityConfig.

        Ontology predicate names → dataclass fields:
          hasInterfaceFraction     → interface_fraction
          hasInterfaceWidthFraction→ interface_width_pct
          hasInterfaceClusterSigma → interface_cluster_size
          hasInterfaceSeed         → interface_seed
          hasBulkFractionPhase1    → bulk_fraction_phase1
          hasBulkFractionPhase2    → bulk_fraction_phase2
          hasBulkClusterSigma      → bulk_cluster_size
          hasBulkSeedPhase1        → bulk_seed_phase1
          hasBulkSeedPhase2        → bulk_seed_phase2
        """
        kwargs: dict[str, Any] = {}
        for predicate, field in [
            ("hasInterfaceFraction", "interface_fraction"),
            ("hasInterfaceWidthFraction", "interface_width_pct"),
            ("hasInterfaceClusterSigma", "interface_cluster_size"),
            ("hasBulkFractionPhase1", "bulk_fraction_phase1"),
            ("hasBulkFractionPhase2", "bulk_fraction_phase2"),
            ("hasBulkClusterSigma", "bulk_cluster_size"),
        ]:
            v = self._scalar_value(form_data, predicate, float)
            if v is not None:
                kwargs[field] = v
        for predicate, field in [
            ("hasInterfaceSeed", "interface_seed"),
            ("hasBulkSeedPhase1", "bulk_seed_phase1"),
            ("hasBulkSeedPhase2", "bulk_seed_phase2"),
        ]:
            v = self._scalar_value(form_data, predicate, int)
            if v is not None:
                kwargs[field] = v
        return PorosityConfig(**kwargs)

    def _build_monolithic_porosity(
        self,
        form_data: dict[str, Any],
    ) -> MonolithicPorosityConfig:
        """Monolithic reuses Phase-1 bulk fraction as the single-material porosity."""
        kwargs: dict[str, Any] = {}
        bulk = self._scalar_value(form_data, "hasBulkFractionPhase1", float)
        if bulk is not None:
            kwargs["bulk_fraction"] = bulk
        cluster = self._scalar_value(form_data, "hasBulkClusterSigma", float)
        if cluster is not None:
            kwargs["bulk_cluster_size"] = cluster
        seed = self._scalar_value(form_data, "hasBulkSeedPhase1", int)
        if seed is not None:
            kwargs["bulk_seed"] = seed
        return MonolithicPorosityConfig(**kwargs)

    def _build_export_config(self, form_data: dict[str, Any]) -> ExportConfig:
        """Read hasOutputFormat + mesh decimation knobs into ExportConfig."""
        from ...parsers.lattice_writer_helpers import uri_to_code_name

        raw = form_data.get(f"{_DYN_NS}hasOutputFormat")
        items = raw if isinstance(raw, list) else ([raw] if raw else [])
        codes: list[str] = []
        for item in items:
            if not item:
                continue
            code = uri_to_code_name(str(item), self.ontology_manager.graph)
            if code:
                codes.append(code)
        if not codes:
            codes = ["kfile", "npz"]
        kwargs: dict[str, Any] = {"formats": tuple(codes)}

        sym = form_data.get(f"{_DYN_NS}hasSymmetryMode")
        if sym:
            sym_code = uri_to_code_name(str(sym), self.ontology_manager.graph)
            if sym_code:
                kwargs["symmetry"] = sym_code
        kwargs.setdefault("symmetry", "full")

        step = self._scalar_value(form_data, "hasMeshStepSize", int)
        if step is not None:
            kwargs["mesh_step_size"] = step
        simplify = self._scalar_value(form_data, "hasMeshSimplify", float)
        if simplify is not None and 0.0 < simplify < 1.0:
            kwargs["mesh_simplify"] = simplify

        return ExportConfig(**kwargs)

    def _scalar_value(
        self,
        form_data: dict[str, Any],
        local_name: str,
        cast,
    ):
        raw = form_data.get(_DYN_NS + local_name)
        if raw is None or raw == "":
            return None
        try:
            return cast(raw)
        except (TypeError, ValueError):
            return None

    def _qv_value(self, form_data: dict[str, Any], local_name: str) -> float | None:
        raw = form_data.get(_DYN_NS + local_name)
        if isinstance(raw, dict) and "value" in raw:
            try:
                return float(raw["value"])
            except (TypeError, ValueError):
                return None
        return self._scalar_value(form_data, local_name, float)

    def _current_user_uri(self) -> str | None:
        # Walk up to main_window via parent chain.
        widget = self
        while widget is not None:
            mw = getattr(widget, "main_window", None)
            if mw is not None:
                getter = getattr(mw, "get_current_user", None)
                if callable(getter):
                    try:
                        u = getter()
                        if u:
                            return u
                    except Exception:
                        logger.debug(
                            "Operator-URI getter on %s raised; trying parent",
                            type(widget).__name__, exc_info=True,
                        )
            widget = widget.parent()
        return None

    def _find_main_window(self):
        """Walk the parent chain to the app main window, or None.

        This sub-form is not constructed with a ``main_window`` reference
        (only the outer :class:`SpecimenFEAModelWidget` carries it), so
        hub-sync push-on-save resolves it through the Qt parent chain —
        same approach as :meth:`_current_user_uri`.
        """
        widget = self
        while widget is not None:
            mw = getattr(widget, "main_window", None)
            if mw is not None:
                return mw
            widget = widget.parent()
        return None

    # ------------------------------------------------------------------
    # Worker dispatch
    # ------------------------------------------------------------------

    def _dispatch_worker(self, op: str, target, kwargs: dict[str, Any]) -> None:
        self._current_op = op
        self._worker = GenerationWorker(target=target, kwargs=kwargs)
        self._worker.progress.connect(self._update_status)
        if op == "generate":
            self._worker.succeeded.connect(self._on_generate_succeeded)
        else:
            self._worker.succeeded.connect(self._on_save_succeeded)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.finished.connect(self._on_worker_finished)

        for btn in (self.run_btn, self.save_btn):
            if btn is not None:
                btn.setEnabled(False)
        if self.progress_bar is not None:
            self.progress_bar.setVisible(True)
        self._update_status("Starting…")
        self._worker.start()

    def _on_generate_succeeded(self, result: object) -> None:
        if not isinstance(result, GenerationResult):
            self._update_status("Run finished with unexpected result type.")
            return
        self._pending_run = result
        # Preview tabs.
        if self.preview_panel is not None:
            npz_paths = result.export_paths.get("npz") or []
            if npz_paths:
                # Build extra-summary lines from the GenerationResult —
                # MeshStats (when k-file ran), porosity targets, and
                # any non-identity specimen transform.  Empty list is
                # fine — Summary tab just shows the standard voxel
                # stats in that case.
                from ...parsers.lattice_writer_helpers import (
                    format_run_summary_lines,
                )
                kfile_stats = (result.export_stats.get("kfile") or [None])[0]
                extras = format_run_summary_lines(
                    porosity_config=result.porosity_config,
                    mesh_stats=kfile_stats,
                    specimen_transform=result.specimen_transform,
                )
                try:
                    self.preview_panel.update_from_npz(
                        npz_paths[0], extra_summary_lines=extras,
                        material_uris=[
                            self._resolved_chain.batch_uri,
                            self._resolved_chain.phase1_material_uri,
                            self._resolved_chain.phase2_material_uri,
                        ],
                    )
                except Exception as exc:
                    logger.warning("Preview render failed: %s", exc)
            try:
                graph = self.writer.build_fea_preview_graph(result)
                self.preview_panel.set_ttl_preview(
                    graph.serialize(format="turtle"),
                )
            except Exception as exc:
                logger.warning("TTL preview build failed: %s", exc)
        if self.save_btn is not None:
            self.save_btn.setEnabled(True)
        self._update_status("Run staged — click Save to Specimen to persist.")

    def _on_save_succeeded(self, artifacts: object) -> None:
        if not isinstance(artifacts, dict):
            self._update_status("Save finished but artifacts dict was missing.")
            return
        ttl_path = artifacts.get("ttl")
        if ttl_path is None:
            self._update_status("Save finished but TTL path was missing.")
            return
        ttl_path = Path(ttl_path)
        model_uri = self._model_uri_from_ttl(ttl_path)
        if model_uri and self._specimen_uri:
            try:
                self._append_has_model(model_uri)
            except Exception as exc:
                logger.error(
                    "Failed to append dyn:hasModel on specimen: %s", exc, exc_info=True,
                )
        # Cleanup the staged temp folder; the saved run lives in user_data now.
        self._discard_staged_run()
        if self.save_btn is not None:
            self.save_btn.setEnabled(False)
        self._update_status(f"Saved: {ttl_path.name}")
        if model_uri:
            self.model_created.emit(model_uri, str(ttl_path))

        # Validated, persisted save → push the FEA model bundle folder plus
        # the specimen TTL the hasModel append just touched. Fail-soft and
        # background; reached only on worker success.
        push_paths = [ttl_path.parent]
        if self._specimen_folder and self._specimen_id:
            push_paths.append(
                self._specimen_folder / f"{self._specimen_id}_specimen.ttl"
            )
        push_saved_paths(
            self._find_main_window(),
            f"fea model: save {ttl_path.parent.name}",
            push_paths,
        )

    def _on_delete_model(self) -> None:
        """Delete the loaded existing model's bundle folder and unlink the specimen.

        Only reachable in edit mode (``self._edit_target`` set). Removes
        the ``_ModelGen_{NNN}/`` bundle via the guarded
        :func:`rdf_core.safe_delete_path` and strips the specimen's
        ``dyn:hasModel`` link. FEA models carry no calibration referrers,
        so no block-on-referrer check is needed.
        """
        target = self._edit_target
        if target is None:
            return

        folder = target.activity_folder
        model_uri = target.model_uri
        reply = QMessageBox.question(
            self, "Confirm Delete Model",
            f"Permanently delete model {folder.name}?\n\n"
            f"Folder: {folder}\n\n"
            "The whole bundle (TTL, mesh NPZ, k-file, artifacts) is "
            "removed and the specimen's dyn:hasModel link is dropped.\n\n"
            "This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        push_paths = [folder]
        try:
            rdf_core.safe_delete_path(folder)
            if self._specimen_folder and self._specimen_id and self._specimen_uri:
                specimen_ttl = (
                    self._specimen_folder / f"{self._specimen_id}_specimen.ttl"
                )
                rdf_core.remove_triple(
                    specimen_ttl, self._specimen_uri,
                    f"{_DYN_NS}hasModel", model_uri,
                    self.ontology_manager.namespace_manager,
                )
                push_paths.append(specimen_ttl)
        except Exception as exc:
            logger.error("Failed to delete model: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Delete Failed", str(exc))
            return

        push_saved_paths(
            self._find_main_window(), f"fea model: delete {folder.name}", push_paths,
        )

        self.ontology_manager.bump_disk_reload_count()
        self._edit_target = None
        if self.delete_model_btn is not None:
            self.delete_model_btn.setEnabled(False)
        if self.save_btn is not None:
            self.save_btn.setEnabled(False)
        self._update_status(f"Deleted model {folder.name}.")
        self.model_deleted.emit(model_uri)

    def _on_worker_failed(self, msg: str) -> None:
        logger.error("FEA worker failed: %s", msg)
        self._update_status(f"Failed: {msg}")
        QMessageBox.critical(self, "Run Failed", msg)

    def _on_worker_finished(self) -> None:
        if self.progress_bar is not None:
            self.progress_bar.setVisible(False)
        if self.run_btn is not None:
            self.run_btn.setEnabled(True)
        # Save button enable state is owned by _on_generate_succeeded /
        # _on_save_succeeded — leave it alone here.
        self._worker = None

    def _model_uri_from_ttl(self, ttl_path: Path) -> str | None:
        """Read the saved bundle and find the dyn:ModelInstance subject."""
        target_cls = URIRef(self.instance_class_uri)
        try:
            g = Graph()
            g.parse(ttl_path, format="turtle")
        except Exception as exc:
            logger.warning("Failed to parse saved bundle %s: %s", ttl_path, exc)
            return None
        for s in g.subjects(RDF.type, target_cls):
            return str(s)
        return None

    def _append_has_model(self, model_uri: str) -> None:
        """Add ``<specimen> dyn:hasModel <model_uri>`` to the specimen TTL, editing its text in place."""
        if not self._specimen_folder or not self._specimen_id:
            return
        specimen_ttl = self._specimen_folder / f"{self._specimen_id}_specimen.ttl"
        if not specimen_ttl.exists():
            logger.warning("Specimen TTL not on disk: %s", specimen_ttl)
            return
        rdf_core.add_triple(
            specimen_ttl, self._specimen_uri, f"{_DYN_NS}hasModel", model_uri,
            self.ontology_manager.namespace_manager,
        )

    def _discard_staged_run(self) -> None:
        if self._temp_dir and self._temp_dir.exists():
            try:
                shutil.rmtree(self._temp_dir, ignore_errors=True)
            except Exception:
                logger.debug(
                    "Staged temp dir %s could not be removed", self._temp_dir,
                    exc_info=True,
                )
        self._temp_dir = None
        self._pending_run = None
        if self.save_btn is not None:
            self.save_btn.setEnabled(False)


class _FEAConfigStep(QWidget):
    """Step 2 — inner Lattice / Monolithic tabs + Back button."""

    back_requested = pyqtSignal()
    model_created = pyqtSignal(str, str)
    model_deleted = pyqtSignal(str)

    def __init__(
        self,
        *,
        ontology_manager: OntologyManager,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.tabs: QTabWidget | None = None
        self.lattice_form: _FEASubForm | None = None
        self.monolithic_form: _FEASubForm | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Top bar — Back navigation.
        nav = QHBoxLayout()
        back_btn = QPushButton("← Back to Specimen Picker")
        back_btn.clicked.connect(self.back_requested.emit)
        nav.addWidget(back_btn)
        nav.addStretch(1)
        layout.addLayout(nav)

        self.tabs = QTabWidget()
        self.lattice_form = _FEASubForm(
            family="lattice",
            instance_class_uri=_MODEL_INSTANCE_CLASS_URI,
            design_class_uri=_LATTICE_DESIGN_CLASS_URI,
            ontology_manager=self.ontology_manager,
            parent=self,
        )
        self.monolithic_form = _FEASubForm(
            family="monolithic",
            instance_class_uri=_MODEL_INSTANCE_CLASS_URI,
            design_class_uri=_MONOLITHIC_DESIGN_CLASS_URI,
            ontology_manager=self.ontology_manager,
            parent=self,
        )
        self.lattice_form.model_created.connect(self.model_created)
        self.monolithic_form.model_created.connect(self.model_created)
        self.lattice_form.model_deleted.connect(self.model_deleted)
        self.monolithic_form.model_deleted.connect(self.model_deleted)
        self.tabs.addTab(self.lattice_form, "Lattice")
        self.tabs.addTab(self.monolithic_form, "Monolithic")
        layout.addWidget(self.tabs, stretch=1)

    # ------------------------------------------------------------------

    def configure_for_specimen(
        self,
        *,
        specimen_uri: str,
        specimen_data: dict,
        resolved: ResolvedChain,
        edit_target: ExistingModelInfo | None = None,
    ) -> None:
        """Push the chain context into both sub-forms; auto-select the family tab.

        When ``edit_target`` is supplied, the matching family sub-form
        loads the bundle TTL into its config widgets and switches its
        Save button to overwrite mode; the other sub-form is configured
        for a fresh run as usual (so the user can flip tabs without
        losing the option).  The active tab is forced to the
        edit_target's family — overriding the chain-resolved family
        when the user is editing a model whose design is in a different
        family than the chain walk found.

        Parameters
        ----------
        specimen_uri : str, keyword-only
            The ``dyn:Specimen`` this model is being built for.
        specimen_data : dict
            The specimen's measured geometry + material payload, as
            loaded by the picker.
        resolved : ResolvedChain
            Result of the design/batch chain walk, carrying the design
            URI and any notes accumulated while resolving it.
        edit_target : ExistingModelInfo or None, keyword-only, optional
            When given, load that saved bundle into the form and switch
            to overwrite mode instead of preparing a fresh run.
        """
        edit_family: str | None = None
        if edit_target is not None:
            edit_family = _bundle_design_family(
                edit_target.bundle_ttl, self.ontology_manager,
            )

        if self.lattice_form is not None:
            self.lattice_form.configure_for_specimen(
                specimen_uri=specimen_uri,
                specimen_data=specimen_data,
                resolved=resolved,
                edit_target=edit_target if edit_family == "lattice" else None,
            )
        if self.monolithic_form is not None:
            self.monolithic_form.configure_for_specimen(
                specimen_uri=specimen_uri,
                specimen_data=specimen_data,
                resolved=resolved,
                edit_target=edit_target if edit_family == "monolithic" else None,
            )
        if self.tabs is not None:
            active = edit_family or resolved.family
            if active == "monolithic":
                self.tabs.setCurrentIndex(1)
            else:
                self.tabs.setCurrentIndex(0)


# ---------------------------------------------------------------------------
# Outer two-step container
# ---------------------------------------------------------------------------


class SpecimenFEAModelWidget(QWidget):
    """
    Two-step Specimen FEA Model authoring widget.

    Embed as the second tab of :class:`ModelDesignerWidget`.

    Parameters
    ----------
    ontology_manager : OntologyManager
    main_window : QMainWindow, optional
        Used to resolve the active user URI for provenance stamping.

    Signals
    -------
    model_created : pyqtSignal[str, str]
        ``(model_uri, model_ttl_path)`` after a successful Save.  Phase 4
        will hook this into the specimen form's listing of attached
        models.
    model_deleted : pyqtSignal[str]
        ``(model_uri)`` after a model bundle is deleted; the widget
        returns to the specimen picker and re-scans so the dropped model
        disappears.
    """

    model_created = pyqtSignal(str, str)
    model_deleted = pyqtSignal(str)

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

        self.stack: QStackedWidget | None = None
        self.picker_step: _SpecimenPickerStep | None = None
        self.config_step: _FEAConfigStep | None = None

        self._build_ui()

    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.stack = QStackedWidget()
        self.picker_step = _SpecimenPickerStep(
            ontology_manager=self.ontology_manager,
            parent=self,
        )
        self.picker_step.next_requested.connect(self._on_next_from_picker)

        self.config_step = _FEAConfigStep(
            ontology_manager=self.ontology_manager,
            parent=self,
        )
        self.config_step.back_requested.connect(self._on_back_from_config)
        self.config_step.model_created.connect(self.model_created)
        self.config_step.model_deleted.connect(self._on_model_deleted)

        self.stack.addWidget(self.picker_step)
        self.stack.addWidget(self.config_step)
        layout.addWidget(self.stack, stretch=1)

    # ------------------------------------------------------------------
    # Public hooks
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Re-scan specimens.  Called on activity re-entry."""
        if self.picker_step is not None:
            self.picker_step.refresh()

    # ------------------------------------------------------------------
    # Internal navigation
    # ------------------------------------------------------------------

    def _on_next_from_picker(self, specimen_uri: str, specimen_data: dict) -> None:
        try:
            resolved = _resolve_chain(
                specimen_uri=specimen_uri,
                specimen_data=specimen_data,
                ontology_manager=self.ontology_manager,
            )
        except Exception as exc:
            self.logger.error("Chain resolution failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Resolution Failed", str(exc))
            return

        # Existing-model fork.  Mirrors the SHPB specimen_selection_page
        # pattern: if this specimen already has FEA models linked, give
        # the user the option to edit one in place rather than always
        # starting a fresh _Model_{NNN+1}.
        existing = _discover_existing_models(
            specimen_data, resolved.specimen_folder, resolved.specimen_id,
        )
        edit_target: ExistingModelInfo | None = None
        if existing:
            choice = self._offer_load_or_fresh(existing)
            if choice == "cancel":
                return
            if isinstance(choice, ExistingModelInfo):
                edit_target = choice
            # choice == "new" → falls through with edit_target=None

        if self.config_step is not None:
            self.config_step.configure_for_specimen(
                specimen_uri=specimen_uri,
                specimen_data=specimen_data,
                resolved=resolved,
                edit_target=edit_target,
            )
        if self.stack is not None:
            self.stack.setCurrentWidget(self.config_step)

    def _offer_load_or_fresh(
        self, existing: list[ExistingModelInfo],
    ) -> "ExistingModelInfo | str":
        """Prompt to start fresh or edit one of the existing models.

        Returns one of:
        - ``ExistingModelInfo`` — user picked a model to edit
        - ``"new"`` — user picked Start Fresh
        - ``"cancel"`` — dialog dismissed; caller should stay on Step 1
        """
        n = len(existing)
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle("Existing FEA Models Found")
        msg.setText(
            f"This specimen already has {n} FEA model{'s' if n > 1 else ''}.\n\n"
            "Would you like to edit one in place (overwrite on Save), "
            "or start a fresh model?"
        )
        # ActionRole on both Edit + Fresh so neither auto-fires on Esc;
        # Cancel uses RejectRole so Esc cleanly maps to it.
        fresh_btn = msg.addButton("Start Fresh", QMessageBox.ButtonRole.ActionRole)
        edit_btn = msg.addButton("Edit Existing…", QMessageBox.ButtonRole.ActionRole)
        cancel_btn = msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        msg.exec()

        clicked = msg.clickedButton()
        if clicked is None or clicked == cancel_btn:
            return "cancel"
        if clicked == fresh_btn:
            return "new"
        # Edit branch — short-circuit for a single model, picker otherwise.
        if n == 1:
            return existing[0]
        picked = self._pick_existing_model(existing)
        if picked is None:
            return "cancel"
        return picked

    def _pick_existing_model(
        self, existing: list[ExistingModelInfo],
    ) -> "ExistingModelInfo | None":
        """Open an EntitySelectorDialog filtered to this specimen's models.

        Builds a folder-scoped :class:`InstanceQueryBuilder` over the
        specimen's ``_ModelGen_*/`` subfolders so the entity-selector
        table is naturally constrained to this specimen's
        :class:`dyn:ModelInstance` subjects.  Returns the picked
        :class:`ExistingModelInfo` (matched back by URI) or ``None``
        on cancel.
        """
        if not existing:
            return None
        # All entries share the same specimen_folder; lift it once.
        specimen_folder = existing[0].activity_folder.parent
        try:
            qb = InstanceQueryBuilder(self.ontology_manager)
            qb.scan_and_index(
                specimen_folder,
                _MODEL_INSTANCE_CLASS_URI,
                "*_ModelGen_*.ttl",
                recursive=True,
            )
        except Exception as exc:
            self.logger.error(
                "Failed to index existing models: %s", exc, exc_info=True,
            )
            QMessageBox.critical(
                self, "Indexing Failed",
                f"Could not index existing FEA models:\n\n{exc}",
            )
            return None

        config = EntitySelectorConfig.from_ontology(
            class_uri=_MODEL_INSTANCE_CLASS_URI,
            ontology_manager=self.ontology_manager,
            show_details_panel=True,
            show_search_box=True,
            show_refresh_button=False,
        )
        data = EntitySelectorDialog.select_entity(
            config=config,
            query_builder=qb,
            ontology_manager=self.ontology_manager,
            title=f"Select Model to Edit ({len(existing)} available)",
            parent=self,
        )
        if not data:
            return None
        picked_uri = data.get("uri")
        if not picked_uri:
            return None
        # Match back to the ExistingModelInfo so we keep the validated
        # on-disk paths rather than re-deriving from the URI.
        for info in existing:
            if info.model_uri == picked_uri:
                return info
        # Shouldn't happen — selector index was scoped to this folder.
        self.logger.warning(
            "Picked model URI %s did not match any known existing model",
            picked_uri,
        )
        return None

    def _on_back_from_config(self) -> None:
        if self.stack is not None and self.picker_step is not None:
            self.stack.setCurrentWidget(self.picker_step)

    def _on_model_deleted(self, model_uri: str) -> None:
        """Return to the picker and re-scan after a model bundle was deleted."""
        self.model_deleted.emit(model_uri)
        if self.picker_step is not None:
            self.picker_step.refresh()
        if self.stack is not None and self.picker_step is not None:
            self.stack.setCurrentWidget(self.picker_step)

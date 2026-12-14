"""Integration test: export_control_boundary.

Exercises the export-control routing layer end-to-end with a fake
controlled material (``dyn:FakeControlledAlloy``, code ``FCX``): flag
lookup, restricted-root write routing, dual-root read union, specimen
sequence numbering across roots, and the standalone boundary
validator's clean / leak verdicts.  Spans ``config`` root helpers +
``ontology.query.export_control`` + ``GenerationEngine`` +
``OntologyManager.get_instance_index`` + ``ConsensusRunner`` routing +
``tools/validate_export_boundary.py`` in one workflow.

Workflow steps:
  1. Patch every open/restricted data root to an isolated tmp tree.
  2. Build a graph holding a flagged material (``FCX``) and an open
     material; wrap it in a stub manager for the routing helpers.
  3. Flag lookup + writer routing: specimens / calibration /
     individuals route to the restricted twin iff flagged.
  4. ``resolve_specimen_dir`` finds existing bundles in either root.
  5. ``GenerationEngine._get_next_specimen_sequence`` takes the max
     over BOTH roots so restricted bundles advance the counter.
  6. ``get_instance_index`` with a directory tuple unions specimens
     from both roots into one builder.
  7. ``ConsensusRunner._resolve_target_file`` routes controlled →
     restricted file (also over a stray open copy, and for a shaper
     made of a controlled material), user-declared → the open user file
     that holds it, an entry only in the loaded graph → the class's
     open user file; never the in-package ``class_individuals/``.
  8. The boundary validator exits 0 on a clean tree and 1 when a
     controlled bundle or URI reference leaks into the syncable tree.
  9. Derived artifacts: ``references_export_controlled_material``
     walks one object hop (batches via ``dyn:hasMaterial``, phase
     descriptions via ``hasPhase1/2Material``); design and batch
     bundle roots route accordingly; ``resolve_batch_dir`` finds
     existing bundles in either root; the validator flags a design
     TTL in the syncable tree that references the controlled material.

Fixtures used:
  - ``ontology_manager`` (session) — namespace registry + the
    InstanceQueryBuilder construction path inside
    ``get_instance_index``.
  - ``ss316_0040_specimen_ttl`` (session) — frozen golden specimen TTL
    used as the template for staged specimen bundles.

Validates that:
- A material flagged ``dyn:isExportControlled true`` routes every
  derived artefact into ``RESTRICTED_*`` roots while unflagged
  materials keep the pre-flag behaviour byte-for-byte.
- Readers see restricted data (union semantics) — the restriction is
  a sync boundary, not a local visibility boundary.
- The leak detector catches both folder-name and URI-reference leaks
  in the syncable tree.

What this test proves end-to-end:
A student can create a fake controlled material, mint specimens and
runs against it, and nothing derived from it ever lands under the
syncable ``USER_DATA_DIR`` — while the app still lists, numbers, and
analyses those specimens exactly like open ones.  This is the
contract the Gitea hub migration relies on.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from rdflib import Graph

import dynamat.config as _cfg
from dynamat.ontology.rules.generation_engine import GenerationEngine
from dynamat.ontology.consensus import ConsensusRunner
from dynamat.ontology.query.export_control import (
    batches_root_for_batch,
    calibration_root_for_material,
    controlled_material_codes,
    controlled_material_uris,
    export_controlled_names,
    individuals_dir_for_flag,
    is_material_export_controlled,
    lattice_designs_root_for_materials,
    references_export_controlled_material,
    specimens_root_for_material,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALIDATOR = PROJECT_ROOT / "tools" / "validate_export_boundary.py"

DYN = "https://dynamat.utep.edu/ontology#"
SPECIMEN_CLASS = f"{DYN}Specimen"
CONTROLLED_URI = f"{DYN}FakeControlledAlloy"
OPEN_URI = f"{DYN}OpenAlloy"

MATERIALS_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:FakeControlledAlloy a owl:NamedIndividual, dyn:Material ;
    dyn:hasMaterialName "Fake Controlled Alloy" ;
    dyn:hasMaterialCode "FCX" ;
    dyn:isExportControlled true .
"""

OPEN_MATERIAL_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:OpenAlloy a owl:NamedIndividual, dyn:Material ;
    dyn:hasMaterialName "Open Alloy" ;
    dyn:hasMaterialCode "OPN" ;
    dyn:isExportControlled false .
"""

# Derived-individual anchors: a batch and a phase description linking
# (one object hop) to the controlled / open materials.
DERIVED_INDIVIDUALS_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

dyn:Batch_FCX_001 a owl:NamedIndividual, dyn:SpecimenBatchID ;
    dyn:hasMaterial dyn:FakeControlledAlloy .

dyn:Batch_OPN_001 a owl:NamedIndividual, dyn:SpecimenBatchID ;
    dyn:hasMaterial dyn:OpenAlloy .

dyn:PD_FCX_OPN a owl:NamedIndividual, dyn:PhaseDescription ;
    dyn:hasPhase1Material dyn:OpenAlloy ;
    dyn:hasPhase2Material dyn:FakeControlledAlloy .

dyn:PD_OPN_only a owl:NamedIndividual, dyn:PhaseDescription ;
    dyn:hasPhase1Material dyn:OpenAlloy .
"""


class _StubOM:
    """Minimal stand-in for OntologyManager: graph + namespace registry.

    The export-control helpers only touch ``.graph`` and
    ``.namespace_manager``; using a stub keeps the session-scoped
    real manager's graph unpolluted by the fake materials.
    """

    def __init__(self, graph: Graph, namespace_manager):
        self.graph = graph
        self.namespace_manager = namespace_manager


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def routed_roots(tmp_path, monkeypatch):
    """Patch every open/restricted root pair onto an isolated tmp tree."""
    roots = {
        "USER_DATA_DIR": tmp_path / "data",
        "SPECIMENS_DIR": tmp_path / "data" / "specimens",
        "USER_INDIVIDUALS_DIR": tmp_path / "data" / "individuals",
        "CALIBRATION_DIR": tmp_path / "data" / "calibration",
        "LATTICE_DESIGNS_DIR": tmp_path / "data" / "lattice_designs",
        "BATCHES_DIR": tmp_path / "data" / "batches",
        "RESTRICTED_DATA_DIR": tmp_path / "data_restricted",
        "RESTRICTED_SPECIMENS_DIR": tmp_path / "data_restricted" / "specimens",
        "RESTRICTED_INDIVIDUALS_DIR": tmp_path / "data_restricted" / "individuals",
        "RESTRICTED_CALIBRATION_DIR": tmp_path / "data_restricted" / "calibration",
        "RESTRICTED_LATTICE_DESIGNS_DIR": tmp_path / "data_restricted" / "lattice_designs",
        "RESTRICTED_BATCHES_DIR": tmp_path / "data_restricted" / "batches",
    }
    for attr, path in roots.items():
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(_cfg.config, attr, path)
        monkeypatch.setattr(_cfg.Config, attr, path)
    return roots


@pytest.fixture
def stub_om(ontology_manager):
    """Stub manager whose graph holds one flagged + one open material
    plus the derived batch / phase-description anchors."""
    g = Graph()
    g.parse(data=MATERIALS_TTL, format="turtle")
    g.parse(data=OPEN_MATERIAL_TTL, format="turtle")
    g.parse(data=DERIVED_INDIVIDUALS_TTL, format="turtle")
    return _StubOM(g, ontology_manager.namespace_manager)


def _stage_specimen(specimens_root: Path, golden_ttl: Path, specimen_id: str) -> Path:
    """Copy the golden specimen TTL into a bundle folder under *specimens_root*,
    rewriting its ID/URI so each staged specimen is distinct."""
    folder = specimens_root / specimen_id
    folder.mkdir(parents=True)
    text = golden_ttl.read_text(encoding="utf-8")
    text = text.replace("SS316-0040", specimen_id.replace("DYNML-", "", 1))
    text = text.replace("SS316_0040", specimen_id.replace("DYNML-", "", 1).replace("-", "_"))
    target = folder / f"{specimen_id}_specimen.ttl"
    target.write_text(text, encoding="utf-8")
    return target


# ============================================================================
# Step 2-3: flag lookup + writer routing
# ============================================================================

def test_step_2_flag_lookup_true_for_controlled(stub_om):
    """Explicit boolean-true flag reads as controlled, prefixed or full URI."""
    assert is_material_export_controlled(stub_om, CONTROLLED_URI)
    assert is_material_export_controlled(stub_om, "dyn:FakeControlledAlloy")


def test_step_2_flag_lookup_false_for_open_and_absent(stub_om):
    """Explicit false, absent flag, and empty URI all read as not-controlled."""
    assert not is_material_export_controlled(stub_om, OPEN_URI)
    assert not is_material_export_controlled(stub_om, f"{DYN}NeverDeclared")
    assert not is_material_export_controlled(stub_om, "")


def test_step_2_controlled_enumeration(stub_om):
    """Enumeration helpers surface exactly the flagged material + its code."""
    assert controlled_material_uris(stub_om) == [CONTROLLED_URI]
    assert controlled_material_codes(stub_om) == ["FCX"]


def test_step_2_names_for_the_plot_warning(stub_om):
    """Materials, batches and specimens resolve to the material's name, once.

    A specimen counts by its ID, its URI local name or a file named after
    it; a code that merely starts like a controlled one does not.
    """
    assert export_controlled_names(
        stub_om, [None, OPEN_URI, CONTROLLED_URI, f"{DYN}Batch_OPN_001"],
        specimens=["DYNML-FCX-0001"],
    ) == ["FakeControlledAlloy"]
    assert export_controlled_names(stub_om, [f"{DYN}Batch_FCX_001"]) == ["Batch_FCX_001"]
    for name in ("DYNML_FCX_0001", "DYNML-FCX-0001_SHPBTest_raw"):
        assert export_controlled_names(stub_om, specimens=[name]) == ["FakeControlledAlloy"]
    assert export_controlled_names(
        stub_om, specimens=[None, "DYNML-FCXA356-0001", "DYNML-OPN-0001", "ELASTIC_1"]) == []


def test_step_3_specimen_root_routing(stub_om, routed_roots):
    """Flagged material → restricted specimens root; open / None → syncable."""
    assert (
        specimens_root_for_material(stub_om, CONTROLLED_URI)
        == routed_roots["RESTRICTED_SPECIMENS_DIR"]
    )
    assert specimens_root_for_material(stub_om, OPEN_URI) == routed_roots["SPECIMENS_DIR"]
    assert specimens_root_for_material(stub_om, None) == routed_roots["SPECIMENS_DIR"]


def test_step_3_calibration_root_routing(stub_om, routed_roots):
    """Flagged material → restricted calibration root; open → syncable."""
    assert (
        calibration_root_for_material(stub_om, CONTROLLED_URI)
        == routed_roots["RESTRICTED_CALIBRATION_DIR"]
    )
    assert (
        calibration_root_for_material(stub_om, OPEN_URI)
        == routed_roots["CALIBRATION_DIR"]
    )


def test_step_3_individuals_dir_routing(routed_roots):
    """Checkbox-state routing for catalog individual files."""
    assert individuals_dir_for_flag(True) == routed_roots["RESTRICTED_INDIVIDUALS_DIR"]
    assert individuals_dir_for_flag(False) == routed_roots["USER_INDIVIDUALS_DIR"]


# ============================================================================
# Step 4: existence-based resolution
# ============================================================================

def test_step_4_resolve_specimen_dir_prefers_existing(routed_roots):
    """A bundle existing in the restricted root resolves there; an open
    bundle resolves to the open root; a missing one defaults to open."""
    (routed_roots["RESTRICTED_SPECIMENS_DIR"] / "DYNML-FCX-00001").mkdir()
    (routed_roots["SPECIMENS_DIR"] / "DYNML-OPN-00001").mkdir()

    assert (
        _cfg.config.resolve_specimen_dir("DYNML-FCX-00001")
        == routed_roots["RESTRICTED_SPECIMENS_DIR"] / "DYNML-FCX-00001"
    )
    assert (
        _cfg.config.resolve_specimen_dir("DYNML-OPN-00001")
        == routed_roots["SPECIMENS_DIR"] / "DYNML-OPN-00001"
    )
    assert (
        _cfg.config.resolve_specimen_dir("DYNML-NEW-00001")
        == routed_roots["SPECIMENS_DIR"] / "DYNML-NEW-00001"
    )


# ============================================================================
# Step 5: sequence numbering unions both roots
# ============================================================================

def test_step_5_sequence_scan_unions_roots(routed_roots, ontology_manager):
    """Restricted bundles advance the per-material counter — a controlled
    material's sequence is purely local but still monotonic."""
    (routed_roots["RESTRICTED_SPECIMENS_DIR"] / "DYNML-FCX-0003").mkdir()
    (routed_roots["SPECIMENS_DIR"] / "DYNML-FCX-0001").mkdir()

    engine = GenerationEngine(ontology_manager)
    assert engine._get_next_specimen_sequence("FCX") == 4


# ============================================================================
# Step 6: instance index unions both roots
# ============================================================================

def test_step_6_instance_index_unions_roots(
    routed_roots, ontology_manager, ss316_0040_specimen_ttl,
):
    """A directory tuple indexes specimens from both roots into one builder."""
    _stage_specimen(
        routed_roots["SPECIMENS_DIR"], ss316_0040_specimen_ttl, "DYNML-OPN-0001",
    )
    _stage_specimen(
        routed_roots["RESTRICTED_SPECIMENS_DIR"], ss316_0040_specimen_ttl, "DYNML-FCX-0001",
    )

    builder = ontology_manager.get_instance_index(
        (routed_roots["SPECIMENS_DIR"], routed_roots["RESTRICTED_SPECIMENS_DIR"]),
        SPECIMEN_CLASS,
        "*_specimen.ttl",
    )
    uris = {row["uri"] for row in builder.find_all_instances(SPECIMEN_CLASS)}
    assert f"{DYN}DYNML_OPN_0001" in uris
    assert f"{DYN}DYNML_FCX_0001" in uris


# ============================================================================
# Step 7: consensus target-file routing
# ============================================================================

MATERIAL_CLASS = f"{DYN}Material"
PULSE_SHAPER_CLASS = f"{DYN}PulseShaper"


def test_step_7_consensus_routes_controlled_to_restricted(stub_om, routed_roots):
    """Controlled material consensus lands in the restricted user file."""
    runner = ConsensusRunner(stub_om)
    assert (
        runner._resolve_target_file(CONTROLLED_URI, MATERIAL_CLASS)
        == routed_roots["RESTRICTED_INDIVIDUALS_DIR"] / "material_individuals.ttl"
    )


def test_step_7_consensus_controlled_skips_stray_open_copy(stub_om, routed_roots):
    """A controlled material found in the open user tree still gets its
    consensus (restricted test URIs) in the restricted file."""
    (routed_roots["USER_INDIVIDUALS_DIR"] / "material_individuals.ttl").write_text(
        MATERIALS_TTL, encoding="utf-8",
    )
    runner = ConsensusRunner(stub_om)
    assert (
        runner._resolve_target_file(CONTROLLED_URI, MATERIAL_CLASS)
        == routed_roots["RESTRICTED_INDIVIDUALS_DIR"] / "material_individuals.ttl"
    )


def test_step_7_consensus_routes_shaper_of_controlled_material(stub_om, routed_roots):
    """A pulse shaper made of a controlled material routes restricted, as
    the catalog files it (one object hop, ``catalog.individual_output_path``)."""
    from rdflib import RDF, URIRef

    shaper = URIRef(f"{DYN}PulseShaper_FCX_3mm_381um")
    stub_om.graph.add((shaper, RDF.type, URIRef(PULSE_SHAPER_CLASS)))
    stub_om.graph.add((shaper, URIRef(f"{DYN}hasMaterial"), URIRef(CONTROLLED_URI)))
    runner = ConsensusRunner(stub_om)
    assert (
        runner._resolve_target_file(str(shaper), PULSE_SHAPER_CLASS)
        == routed_roots["RESTRICTED_INDIVIDUALS_DIR"] / "pulse_shaper_individuals.ttl"
    )


def test_step_7_consensus_routes_user_material_to_user_file(stub_om, routed_roots):
    """A material declared in the open user file routes there — never into
    the packaged (GitHub-mirrored) class_individuals tree."""
    user_file = routed_roots["USER_INDIVIDUALS_DIR"] / "material_individuals.ttl"
    user_file.write_text(OPEN_MATERIAL_TTL, encoding="utf-8")

    runner = ConsensusRunner(stub_om)
    assert runner._resolve_target_file(OPEN_URI, MATERIAL_CLASS) == user_file


def test_step_7_consensus_unstored_material_routes_to_user_file(stub_om, routed_roots):
    """An open material in no user file (a packaged fixture) gets the
    class's open user file — not the in-package ``class_individuals/``,
    whose contents are mirrored publicly (the 992f01ac regression)."""
    runner = ConsensusRunner(stub_om)
    target = runner._resolve_target_file(OPEN_URI, MATERIAL_CLASS)
    assert target == routed_roots["USER_INDIVIDUALS_DIR"] / "material_individuals.ttl"
    assert _cfg.config.ONTOLOGY_DIR not in target.parents


def test_step_7_consensus_unknown_individual_has_no_target(stub_om, routed_roots):
    """An individual neither stored nor loaded has nowhere to go: ``None``
    (``run`` logs and returns False), never a fallback into the package."""
    runner = ConsensusRunner(stub_om)
    assert runner._resolve_target_file(f"{DYN}C350_Maraging", MATERIAL_CLASS) is None


# ============================================================================
# Step 8: boundary validator verdicts
# ============================================================================

def _run_validator(data_dir: Path, restricted_dir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable, str(VALIDATOR),
            "--data-dir", str(data_dir),
            "--restricted-dir", str(restricted_dir),
        ],
        capture_output=True, text=True, cwd=str(PROJECT_ROOT),
    )


def test_step_8_validator_clean_tree_exits_zero(routed_roots):
    """Controlled material declared only in the restricted tree → clean."""
    (routed_roots["RESTRICTED_INDIVIDUALS_DIR"] / "material_individuals.ttl").write_text(
        MATERIALS_TTL, encoding="utf-8",
    )
    result = _run_validator(
        routed_roots["USER_DATA_DIR"], routed_roots["RESTRICTED_DATA_DIR"],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Boundary clean" in result.stdout


def test_step_8_validator_detects_leaks(routed_roots):
    """A controlled bundle folder and a URI reference in the syncable
    tree are both reported, and the exit code flips to 1."""
    (routed_roots["RESTRICTED_INDIVIDUALS_DIR"] / "material_individuals.ttl").write_text(
        MATERIALS_TTL, encoding="utf-8",
    )
    # Leak 1: specimen bundle folder named with the controlled code.
    leak_folder = routed_roots["SPECIMENS_DIR"] / "DYNML-FCX-00001"
    leak_folder.mkdir()
    # Leak 2: a syncable TTL referencing the controlled material URI.
    (leak_folder / "DYNML-FCX-00001_specimen.ttl").write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "dyn:DYNML_FCX_00001 dyn:hasMaterial dyn:FakeControlledAlloy .\n",
        encoding="utf-8",
    )
    result = _run_validator(
        routed_roots["USER_DATA_DIR"], routed_roots["RESTRICTED_DATA_DIR"],
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "folder-name:" in result.stdout
    assert "uri-reference:" in result.stdout


# ============================================================================
# Step 9: derived artifacts — designs, batches, indirect material links
# ============================================================================

def test_step_9_one_hop_material_reference(stub_om):
    """Batches and phase descriptions linking to the controlled material
    read as controlled; open-only anchors do not."""
    assert references_export_controlled_material(stub_om, f"{DYN}Batch_FCX_001")
    assert references_export_controlled_material(stub_om, f"{DYN}PD_FCX_OPN")
    assert not references_export_controlled_material(stub_om, f"{DYN}Batch_OPN_001")
    assert not references_export_controlled_material(stub_om, f"{DYN}PD_OPN_only")
    assert not references_export_controlled_material(stub_om, None)
    # The material itself also reads as controlled (zero-hop case).
    assert references_export_controlled_material(stub_om, CONTROLLED_URI)


def test_step_9_batches_root_routing(stub_om, routed_roots):
    """A batch on the controlled material routes its bundle folder to the
    restricted batches root; an open batch keeps the syncable root."""
    assert (
        batches_root_for_batch(stub_om, f"{DYN}Batch_FCX_001")
        == routed_roots["RESTRICTED_BATCHES_DIR"]
    )
    assert (
        batches_root_for_batch(stub_om, f"{DYN}Batch_OPN_001")
        == routed_roots["BATCHES_DIR"]
    )
    assert batches_root_for_batch(stub_om, None) == routed_roots["BATCHES_DIR"]


def test_step_9_designs_root_routing(stub_om, routed_roots):
    """Designs route by ANY material anchor: a lattice design's phase
    description with a controlled phase 2, or a monolithic design's
    direct material; open-only anchors keep the syncable root."""
    assert (
        lattice_designs_root_for_materials(stub_om, [f"{DYN}PD_FCX_OPN", None])
        == routed_roots["RESTRICTED_LATTICE_DESIGNS_DIR"]
    )
    assert (
        lattice_designs_root_for_materials(stub_om, [None, CONTROLLED_URI])
        == routed_roots["RESTRICTED_LATTICE_DESIGNS_DIR"]
    )
    assert (
        lattice_designs_root_for_materials(stub_om, [f"{DYN}PD_OPN_only", OPEN_URI])
        == routed_roots["LATTICE_DESIGNS_DIR"]
    )
    assert (
        lattice_designs_root_for_materials(stub_om, [None, None])
        == routed_roots["LATTICE_DESIGNS_DIR"]
    )


def test_step_9_resolve_batch_dir_prefers_existing(routed_roots):
    """Existing batch folders resolve in either root; missing defaults open."""
    (routed_roots["RESTRICTED_BATCHES_DIR"] / "Batch_FCX_001").mkdir(parents=True)
    (routed_roots["BATCHES_DIR"] / "Batch_OPN_001").mkdir(parents=True)

    assert (
        _cfg.config.resolve_batch_dir("Batch_FCX_001")
        == routed_roots["RESTRICTED_BATCHES_DIR"] / "Batch_FCX_001"
    )
    assert (
        _cfg.config.resolve_batch_dir("Batch_OPN_001")
        == routed_roots["BATCHES_DIR"] / "Batch_OPN_001"
    )
    assert (
        _cfg.config.resolve_batch_dir("Batch_NEW_001")
        == routed_roots["BATCHES_DIR"] / "Batch_NEW_001"
    )


def test_step_9_validator_catches_derived_leaks(routed_roots):
    """A design TTL or batch bundle in the syncable tree referencing the
    controlled material is reported as a uri-reference leak."""
    (routed_roots["RESTRICTED_INDIVIDUALS_DIR"] / "material_individuals.ttl").write_text(
        MATERIALS_TTL, encoding="utf-8",
    )
    (routed_roots["LATTICE_DESIGNS_DIR"]).mkdir(parents=True, exist_ok=True)
    (routed_roots["LATTICE_DESIGNS_DIR"] / "LeakyDesign.ttl").write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "dyn:LeakyDesign dyn:hasDesignMaterial dyn:FakeControlledAlloy .\n",
        encoding="utf-8",
    )
    result = _run_validator(
        routed_roots["USER_DATA_DIR"], routed_roots["RESTRICTED_DATA_DIR"],
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "LeakyDesign.ttl" in result.stdout
    assert "uri-reference:" in result.stdout

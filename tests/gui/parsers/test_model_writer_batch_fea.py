"""Finalize-level tests for the batch-scoped FEA mesh-variant writer path.

Covers the per-batch mesh-model migration (P2) on
:class:`dynamat.gui.parsers.model_writer.FEAModelWriter`: the
``finalize_{lattice,monolithic}_batch_fea_model`` family plus the
edit-overwrite contract shared with the manufacturing writer.

Rather than drive the real voxel pipeline, each test builds a
synthetic :class:`GenerationResult` with hand-written artifact stubs in
a temp dir and calls the finalizer directly — so the move/rename,
bundle assembly, SHACL validation, and provenance stamping are
exercised cheaply and deterministically. The real generator → SHACL →
saved-ttl path is covered by hand-run smoke scripts.

Validates:

- A batch FEA variant lands at
  ``{batch_folder}/{batch_id}_ModelGen_{NNN}/`` as a
  :class:`dyn:ModelInstance` back-linked by ``dyn:hasModelBatch``
  (never ``dyn:wasDerivedFromSpecimen``) — the batch-rooted derivation.
- Porosity + per-specimen transform triples round-trip onto the variant.
- Variants accumulate (001, 002, …) without collision.
- Monolithic batch FEA variants finalize the same way.
- A missing ``batch_id`` / ``batch_uri`` is rejected.
- ``force_model_number`` overwrites the named slot in place, preserving
  the original ``dyn:hasCreatedBy`` / ``hasCreatedDate`` and stamping
  ``dyn:hasModifiedBy`` / ``hasModifiedDate`` (the specimen-form edit
  contract), with the edited value reflected.
- The manufacturing finalize honours ``force_model_number`` too.
- ``dyn:hasFileSize`` is the staged file's size: the bundle is built
  against the slot paths before the files move there.
- A save the gate blocks touches nothing on disk, on both the FEA and
  the manufacturing tail: an edit-overwrite that fails validation leaves
  the existing slot byte-identical and the staged artifacts in the temp
  folder (the slot is cleared and filled only after the gate passes).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from dynamat.gui.parsers import FEAModelWriter, ManufacturingModelWriter
from dynamat.gui.parsers.model_writer import GenerationResult
from dynamat.lattice_generation import LatticeConfig, PorosityConfig
from dynamat.lattice_generation.monolithic import (
    MonolithicConfig,
    MonolithicPorosityConfig,
)

DYN = "https://dynamat.utep.edu/ontology#"

# Records written here carry ``dyn:hasCreatedBy``; ``dyn:EntityShape`` requires
# its object to be a ``dyn:User``, and the save gate reaches every
# ``dyn:Entity`` descendant (H8).  ``catalog_test_users`` (tests/conftest.py)
# supplies the operator as a catalog user, as the data tree does in production.
pytestmark = pytest.mark.usefixtures("catalog_test_users")

_START = datetime(2026, 6, 12, 12, 0, 0, tzinfo=timezone.utc)
_END = datetime(2026, 6, 12, 12, 0, 3, tzinfo=timezone.utc)


def _stub_artifacts(temp_dir: Path) -> dict[str, list[Path]]:
    """Write ``model_000`` artifact stubs the finalizer will move + rename."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    npz = temp_dir / "BATCH_model_000.npz"
    npz.write_bytes(b"\x00" * 64)
    kf = temp_dir / "BATCH_model_000.k"
    kf.write_bytes(b"*KEYWORD\n*END\n")
    return {"npz": [npz], "kfile": [kf]}


def _staged_lattice(
    tmp_path: Path,
    *,
    batch_id: str = "BATCH-T",
    batch_uri: str = "dyn:BATCH_T",
    interface_fraction: float = 0.1,
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    stage_name: str = "stage",
) -> GenerationResult:
    """A synthetic lattice batch-FEA GenerationResult with stub artifacts."""
    temp = tmp_path / stage_name
    return GenerationResult(
        family="lattice",
        config=LatticeConfig(
            specimen_size_mm=(6.0, 6.0, 6.0),
            specimen_shape="block",
            voxel_size_mm=0.5,
        ),
        design_uri="dyn:GyrTest_001",
        batch_id=batch_id,
        batch_uri=batch_uri,
        operator_uri="dyn:User_Test",
        temp_dir=temp,
        export_paths=_stub_artifacts(temp),
        export_stats={},
        start_time=_START,
        end_time=_END,
        porosity_config=PorosityConfig(interface_fraction=interface_fraction),
        specimen_transform={"translation_mm": translation},
    )


def _staged_monolithic(tmp_path: Path, *, stage_name: str = "stage") -> GenerationResult:
    temp = tmp_path / stage_name
    return GenerationResult(
        family="monolithic",
        config=MonolithicConfig(
            specimen_size_mm=(6.0, 6.0, 6.0),
            specimen_shape="block",
            voxel_size_mm=0.5,
            material_name="A356",
        ),
        design_uri="dyn:A356_Monolithic",
        batch_id="BATCH-T",
        batch_uri="dyn:BATCH_T",
        operator_uri="dyn:User_Test",
        temp_dir=temp,
        export_paths=_stub_artifacts(temp),
        export_stats={},
        start_time=_START,
        end_time=_END,
        porosity_config=MonolithicPorosityConfig(bulk_fraction=0.05),
        specimen_transform={"translation_mm": (0.0, 0.0, 0.0)},
    )


def _model_subject(ttl: Path) -> tuple[Graph, URIRef]:
    """Parse a bundle TTL and return ``(graph, the dyn:ModelInstance URI)``."""
    g = Graph()
    g.parse(ttl, format="turtle")
    model = next(g.subjects(RDF.type, URIRef(f"{DYN}ModelInstance")))
    return g, model


def _activity_subject(g: Graph) -> URIRef:
    return next(g.subjects(RDF.type, URIRef(f"{DYN}ModelGenerationActivity")))


def _snapshot(folder: Path) -> dict[str, bytes]:
    """``{file name: bytes}`` of every file in *folder*."""
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def _staged_files(gr: GenerationResult) -> list[Path]:
    return [Path(p) for paths in gr.export_paths.values() for p in paths]


class TestBatchFEADerivation:
    """A batch variant is a ModelInstance rooted at the batch, not a specimen."""

    def test_lands_in_batch_modelgen_folder(self, ontology_manager, tmp_path):
        writer = FEAModelWriter(ontology_manager)
        batch_folder = tmp_path / "BATCH-T"
        gr = _staged_lattice(tmp_path)
        artifacts = writer.finalize_lattice_batch_fea_model(
            generation_result=gr, batch_folder=batch_folder,
        )
        ttl = Path(artifacts["ttl"])
        assert ttl.parent.name == "BATCH-T_ModelGen_001"
        assert ttl.parent.parent == batch_folder
        # Artifacts moved + renamed alongside the bundle (the ``model_000``
        # stub is swapped for the ``Model_001`` slug).
        moved = {p.name for p in ttl.parent.iterdir()}
        assert any(n.endswith(".npz") and "Model_001" in n for n in moved)
        assert any(n.endswith(".k") and "Model_001" in n for n in moved)
        assert not any("model_000" in n for n in moved)

    def test_model_back_linked_by_has_model_batch(self, ontology_manager, tmp_path):
        writer = FEAModelWriter(ontology_manager)
        gr = _staged_lattice(tmp_path)
        artifacts = writer.finalize_lattice_batch_fea_model(
            generation_result=gr, batch_folder=tmp_path / "BATCH-T",
        )
        g, model = _model_subject(Path(artifacts["ttl"]))
        # Batch link present...
        assert (model, URIRef(f"{DYN}hasModelBatch"), URIRef(f"{DYN}BATCH_T")) in g
        # ...and the specimen derivation absent — this is batch-rooted.
        assert list(g.objects(model, URIRef(f"{DYN}wasDerivedFromSpecimen"))) == []

    def test_porosity_and_transform_round_trip(self, ontology_manager, tmp_path):
        writer = FEAModelWriter(ontology_manager)
        gr = _staged_lattice(
            tmp_path, interface_fraction=0.4, translation=(0.5, 0.0, 0.0),
        )
        artifacts = writer.finalize_lattice_batch_fea_model(
            generation_result=gr, batch_folder=tmp_path / "BATCH-T",
        )
        g, model = _model_subject(Path(artifacts["ttl"]))
        # Porosity scalar on the instance.
        fracs = list(g.objects(model, URIRef(f"{DYN}hasInterfaceFraction")))
        assert len(fracs) == 1 and float(fracs[0]) == 0.4
        # Transform X emitted as a QV BNode (non-zero axis only).
        tx = list(g.objects(model, URIRef(f"{DYN}hasSpecimenTranslationX")))
        assert len(tx) == 1
        val = next(g.objects(tx[0], URIRef("http://qudt.org/schema/qudt/numericValue")))
        assert float(val) == 0.5
        # Zero axes are skipped — no Y / Z translation triple.
        assert list(g.objects(model, URIRef(f"{DYN}hasSpecimenTranslationZ"))) == []

    def test_monolithic_variant_finalizes(self, ontology_manager, tmp_path):
        writer = FEAModelWriter(ontology_manager)
        gr = _staged_monolithic(tmp_path)
        artifacts = writer.finalize_monolithic_batch_fea_model(
            generation_result=gr, batch_folder=tmp_path / "BATCH-T",
        )
        g, model = _model_subject(Path(artifacts["ttl"]))
        assert (model, URIRef(f"{DYN}hasModelBatch"), URIRef(f"{DYN}BATCH_T")) in g

    def test_file_sizes_come_from_staged_files(self, ontology_manager, tmp_path):
        writer = FEAModelWriter(ontology_manager)
        artifacts = writer.finalize_lattice_batch_fea_model(
            generation_result=_staged_lattice(tmp_path),
            batch_folder=tmp_path / "BATCH-T",
        )
        ttl = Path(artifacts["ttl"])
        g = Graph()
        g.parse(ttl, format="turtle")
        recorded = {
            str(next(g.objects(f, URIRef(f"{DYN}hasFileName")))): int(size)
            for f, size in g.subject_objects(URIRef(f"{DYN}hasFileSize"))
        }
        on_disk = {
            p.name: p.stat().st_size
            for p in ttl.parent.iterdir() if p.suffix != ".ttl"
        }
        assert recorded == on_disk
        assert len(recorded) == 2

    def test_missing_batch_ids_rejected(self, ontology_manager, tmp_path):
        writer = FEAModelWriter(ontology_manager)
        gr = _staged_lattice(tmp_path)
        gr.batch_id = None
        with pytest.raises(ValueError, match="batch_id"):
            writer.finalize_lattice_batch_fea_model(
                generation_result=gr, batch_folder=tmp_path / "BATCH-T",
            )


class TestVariantAccumulation:
    """Independent saves accumulate into _ModelGen_001, _002, …"""

    def test_two_variants_distinct_slots(self, ontology_manager, tmp_path):
        writer = FEAModelWriter(ontology_manager)
        batch_folder = tmp_path / "BATCH-T"
        a = writer.finalize_lattice_batch_fea_model(
            generation_result=_staged_lattice(tmp_path, stage_name="s0"),
            batch_folder=batch_folder,
        )
        b = writer.finalize_lattice_batch_fea_model(
            generation_result=_staged_lattice(tmp_path, stage_name="s1"),
            batch_folder=batch_folder,
        )
        assert Path(a["ttl"]).parent.name == "BATCH-T_ModelGen_001"
        assert Path(b["ttl"]).parent.name == "BATCH-T_ModelGen_002"
        bundles = sorted(p.parent.name for p in batch_folder.rglob("*_ModelGen_*.ttl"))
        assert bundles == ["BATCH-T_ModelGen_001", "BATCH-T_ModelGen_002"]


class TestEditOverwrite:
    """force_model_number overwrites the slot, preserving creation provenance."""

    def test_overwrite_preserves_created_adds_modified(self, ontology_manager, tmp_path):
        writer = FEAModelWriter(ontology_manager)
        batch_folder = tmp_path / "BATCH-T"

        # Original save (slot 001).
        first = writer.finalize_lattice_batch_fea_model(
            generation_result=_staged_lattice(
                tmp_path, interface_fraction=0.1, stage_name="s0",
            ),
            batch_folder=batch_folder,
        )
        g0, _ = _model_subject(Path(first["ttl"]))
        act0 = _activity_subject(g0)
        created_by = next(g0.objects(act0, URIRef(f"{DYN}hasCreatedBy")))
        created_date = next(g0.objects(act0, URIRef(f"{DYN}hasCreatedDate")))

        # Edit + overwrite slot 001 with a different operator + edited value.
        gr2 = _staged_lattice(tmp_path, interface_fraction=0.3, stage_name="s1")
        gr2.modified_by_uri = "dyn:User_Editor"
        gr2.preserved_created = {
            "dyn:hasCreatedBy": str(created_by),
            "dyn:hasCreatedDate": str(created_date),
            "dyn:hasAppVersion": "0.1.0",
        }
        second = writer.finalize_lattice_batch_fea_model(
            generation_result=gr2, batch_folder=batch_folder,
            force_model_number=1,
        )

        # Same slot, single bundle — overwrite, not a new variant.
        assert Path(second["ttl"]).parent.name == "BATCH-T_ModelGen_001"
        assert len(list(batch_folder.rglob("*_ModelGen_*.ttl"))) == 1

        g1, model1 = _model_subject(Path(second["ttl"]))
        act1 = _activity_subject(g1)
        # Creation provenance preserved verbatim.
        assert next(g1.objects(act1, URIRef(f"{DYN}hasCreatedBy"))) == created_by
        assert next(g1.objects(act1, URIRef(f"{DYN}hasCreatedDate"))) == created_date
        # Modification provenance added.
        assert (act1, URIRef(f"{DYN}hasModifiedBy"), URIRef(f"{DYN}User_Editor")) in g1
        assert list(g1.objects(act1, URIRef(f"{DYN}hasModifiedDate")))
        # Edited value reflected.
        frac = next(g1.objects(model1, URIRef(f"{DYN}hasInterfaceFraction")))
        assert float(frac) == 0.3

    def test_blocked_overwrite_keeps_slot_and_staged_run(
        self, ontology_manager, tmp_path,
    ):
        writer = FEAModelWriter(ontology_manager)
        batch_folder = tmp_path / "BATCH-T"
        first = writer.finalize_lattice_batch_fea_model(
            generation_result=_staged_lattice(tmp_path, stage_name="s0"),
            batch_folder=batch_folder,
        )
        slot = Path(first["ttl"]).parent
        before = _snapshot(slot)

        # No operator: no dyn:hasUser / dyn:hasCreatedBy, so the gate blocks.
        blocked = _staged_lattice(tmp_path, stage_name="s1")
        blocked.operator_uri = None
        with pytest.raises(ValueError, match="SHACL validation blocked"):
            writer.finalize_lattice_batch_fea_model(
                generation_result=blocked, batch_folder=batch_folder,
                force_model_number=1,
            )

        assert _snapshot(slot) == before
        assert all(p.exists() for p in _staged_files(blocked))


class TestManufacturingForceModelNumber:
    """The manufacturing finalize gained force_model_number for edits too."""

    def _staged_manufacturing(self, tmp_path, *, stage_name):
        temp = tmp_path / stage_name
        return GenerationResult(
            family="lattice",
            config=LatticeConfig(
                specimen_size_mm=(6.0, 6.0, 6.0),
                specimen_shape="block",
                voxel_size_mm=0.5,
            ),
            design_uri="dyn:GyrTest_001",
            batch_id="BATCH-T",
            batch_uri="dyn:BATCH_T",
            operator_uri="dyn:User_Test",
            temp_dir=temp,
            export_paths=_stub_artifacts(temp),
            export_stats={},
            start_time=_START,
            end_time=_END,
        )

    def test_force_model_number_overwrites_slot(self, ontology_manager, tmp_path):
        writer = ManufacturingModelWriter(ontology_manager)
        batch_folder = tmp_path / "BATCH-T"
        writer.finalize_lattice_model(
            generation_result=self._staged_manufacturing(tmp_path, stage_name="s0"),
            batch_folder=batch_folder,
        )
        overwritten = writer.finalize_lattice_model(
            generation_result=self._staged_manufacturing(tmp_path, stage_name="s1"),
            batch_folder=batch_folder,
            force_model_number=1,
        )
        assert Path(overwritten["ttl"]).parent.name == "BATCH-T_ModelGen_001"
        # Still a single bundle — slot reused, not appended.
        assert len(list(batch_folder.rglob("*_ModelGen_*.ttl"))) == 1

    def test_blocked_overwrite_keeps_slot_and_staged_run(
        self, ontology_manager, tmp_path,
    ):
        writer = ManufacturingModelWriter(ontology_manager)
        batch_folder = tmp_path / "BATCH-T"
        first = writer.finalize_lattice_model(
            generation_result=self._staged_manufacturing(tmp_path, stage_name="s0"),
            batch_folder=batch_folder,
        )
        slot = Path(first["ttl"]).parent
        before = _snapshot(slot)

        # No operator: no dyn:hasUser / dyn:hasCreatedBy, so the gate blocks.
        blocked = self._staged_manufacturing(tmp_path, stage_name="s1")
        blocked.operator_uri = None
        with pytest.raises(ValueError, match="SHACL validation blocked"):
            writer.finalize_lattice_model(
                generation_result=blocked, batch_folder=batch_folder,
                force_model_number=1,
            )

        assert _snapshot(slot) == before
        assert all(p.exists() for p in _staged_files(blocked))

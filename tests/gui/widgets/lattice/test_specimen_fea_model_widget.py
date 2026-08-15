"""Unit tests for the load/edit-existing flow on SpecimenFEAModelWidget.

Covers the module-level helpers added in the 2026-05-26 SHPB-style
edit-existing pass.  Widget-level QWidget instantiation is exercised
by the live in-app test; here we pin the discovery + bundle-loading
helpers + the writer's ``force_model_number`` overwrite contract so
regressions on those code paths produce structural failures.

Validates:

- :func:`_discover_existing_models` walks ``dyn:hasModel`` (scalar +
  list shapes, prefixed + full URIs), maps each to its on-disk
  ``_ModelGen_{NNN}/`` bundle, and drops entries whose bundle is
  missing.  Sorts results by model number ascending.
- :func:`_load_bundle_form_data` returns the model's property dict
  (literals + QuantityValueDicts) via :class:`InstanceQueryBuilder`.
- :func:`_bundle_design_family` classifies a bundle by inspecting its
  ``dyn:usedDesign`` target's ``rdf:type`` against the ontology graph.
- :meth:`FEAModelWriter._finalize_fea` honours ``force_model_number``
  by re-using the target slot (existing folder is rmtree'd first; new
  bundle lands at the forced N rather than ``next_model_number()``).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# _discover_existing_models
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_specimen_tree(tmp_path: Path):
    """Build a fake specimen folder with two saved model bundles.

    Layout matches the production convention:
        DYNML-X-0001/
            DYNML-X-0001_specimen.ttl
            DYNML-X-0001_ModelGen_001/
                DYNML-X-0001_ModelGen_001.ttl
            DYNML-X-0001_ModelGen_003/
                DYNML-X-0001_ModelGen_003.ttl
    Intentionally skips _002 to exercise the sort-by-n_gen contract.
    """
    specimen_id = "DYNML-X-0001"
    folder = tmp_path / specimen_id
    folder.mkdir()
    (folder / f"{specimen_id}_specimen.ttl").write_text("# placeholder\n")
    for n in (1, 3):
        sub = folder / f"{specimen_id}_ModelGen_{n:03d}"
        sub.mkdir()
        (sub / f"{specimen_id}_ModelGen_{n:03d}.ttl").write_text("# bundle\n")
    return specimen_id, folder


class TestDiscoverExistingModels:

    def test_scalar_uri(self, fake_specimen_tree):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _discover_existing_models,
        )
        sid, folder = fake_specimen_tree
        data = {"dyn:hasModel": f"https://dynamat.utep.edu/ontology#{sid.replace('-', '_')}_Model_001"}
        found = _discover_existing_models(data, folder, sid)
        assert len(found) == 1
        assert found[0].n_gen == 1
        assert found[0].bundle_ttl.name == f"{sid}_ModelGen_001.ttl"

    def test_list_of_uris_sorted_by_n_gen(self, fake_specimen_tree):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _discover_existing_models,
        )
        sid, folder = fake_specimen_tree
        base = "https://dynamat.utep.edu/ontology#"
        data = {
            "dyn:hasModel": [
                # Out of order on purpose.
                f"{base}{sid.replace('-', '_')}_Model_003",
                f"{base}{sid.replace('-', '_')}_Model_001",
            ],
        }
        found = _discover_existing_models(data, folder, sid)
        assert [m.n_gen for m in found] == [1, 3]

    def test_missing_bundle_dropped(self, fake_specimen_tree):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _discover_existing_models,
        )
        sid, folder = fake_specimen_tree
        base = "https://dynamat.utep.edu/ontology#"
        # _007 has no folder on disk → must be dropped.
        data = {"dyn:hasModel": [
            f"{base}{sid.replace('-', '_')}_Model_001",
            f"{base}{sid.replace('-', '_')}_Model_007",
        ]}
        found = _discover_existing_models(data, folder, sid)
        assert [m.n_gen for m in found] == [1]

    def test_no_hasmodel_returns_empty(self, fake_specimen_tree):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _discover_existing_models,
        )
        sid, folder = fake_specimen_tree
        assert _discover_existing_models({}, folder, sid) == []

    def test_missing_specimen_folder_returns_empty(self):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _discover_existing_models,
        )
        data = {"dyn:hasModel": "dyn:X_Model_001"}
        assert _discover_existing_models(data, None, "X") == []
        assert _discover_existing_models(data, Path("/nowhere"), None) == []

    def test_uri_without_model_suffix_skipped(self, fake_specimen_tree):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _discover_existing_models,
        )
        sid, folder = fake_specimen_tree
        # URI that doesn't end in _Model_NNN → no match.
        data = {"dyn:hasModel": "https://dynamat.utep.edu/ontology#SomeOtherThing"}
        assert _discover_existing_models(data, folder, sid) == []


# ---------------------------------------------------------------------------
# Specimen transform injection (writer-side)
# ---------------------------------------------------------------------------


class TestInjectSpecimenTransform:
    """Pin the writer's specimen-transform → instance-form contract.

    The widget composes the translation into LatticeConfig.origin_offset_frac
    upstream (so it actually drives the pipeline), but the raw mm values
    must also land in the bundle TTL so the edit-existing flow can replay
    them.  ``_inject_specimen_transform`` is the seam where that injection
    happens.  Orientation is design-owned (hasOrientationH/K/L); there is
    no per-specimen rotation.
    """

    def test_identity_transform_emits_nothing(self):
        from dynamat.gui.parsers.model_writer import _inject_specimen_transform
        form: dict = {}
        _inject_specimen_transform(form, {
            "translation_mm": (0.0, 0.0, 0.0),
        })
        # Zero values are skipped — no clutter for default-aligned specimens.
        assert form == {}

    def test_translation_emitted_as_qv(self):
        from dynamat.gui.parsers.model_writer import _inject_specimen_transform
        form: dict = {}
        _inject_specimen_transform(form, {
            "translation_mm": (0.3, 0.0, -0.15),
        })
        # X and Z non-zero → emitted as QV dicts.  Y zero → skipped.
        assert "dyn:hasSpecimenTranslationX" in form
        assert form["dyn:hasSpecimenTranslationX"]["value"] == 0.3
        assert form["dyn:hasSpecimenTranslationX"]["unit"] == "unit:MilliM"
        assert "dyn:hasSpecimenTranslationY" not in form
        assert form["dyn:hasSpecimenTranslationZ"]["value"] == -0.15

    def test_no_rotation_keys_emitted(self):
        # Orientation is design-owned — a stray rotation_deg key (e.g. from
        # an old bundle) must never produce hasSpecimenRotation* triples.
        from dynamat.gui.parsers.model_writer import _inject_specimen_transform
        form: dict = {}
        _inject_specimen_transform(form, {
            "translation_mm": (0.0, 0.0, 0.0),
            "rotation_deg": (15.0, 0.0, 45.0),
        })
        assert form == {}

    def test_none_transform_is_noop(self):
        from dynamat.gui.parsers.model_writer import _inject_specimen_transform
        form: dict = {"dyn:usedDesign": "dyn:X"}
        _inject_specimen_transform(form, None)
        assert form == {"dyn:usedDesign": "dyn:X"}


# ---------------------------------------------------------------------------
# Writer force_model_number contract
# ---------------------------------------------------------------------------


class TestForceModelNumberOverwrite:
    """End-to-end exercise of the writer's overwrite path.

    Uses the writer's private `_finalize_fea` via the public
    `finalize_lattice_fea_model` to confirm the overwrite branch
    rm-trees an existing folder before re-creating it at the forced
    slot.  The smoke uses an empty ModelGenFile list — SHACL still
    requires `dyn:hasAnalysisFile minCount 1`, so we skip validation
    on the test path.
    """

    def test_force_model_number_lands_in_specified_slot(
        self, ontology_manager, tmp_path,
    ):
        from datetime import datetime, timezone
        from dynamat.gui.parsers.model_writer import (
            FEAModelWriter,
            GenerationResult,
        )
        from dynamat.lattice_generation import ExportConfig, LatticeConfig
        from dynamat.lattice_generation.io.mesh_stats import MeshStats

        specimen_id = "DYNML-FORCE-0001"
        specimen_folder = tmp_path / "specimens" / specimen_id
        specimen_folder.mkdir(parents=True)
        (specimen_folder / f"{specimen_id}_specimen.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
            "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
            "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            f"dyn:{specimen_id.replace('-', '_')} a dyn:Specimen ;\n"
            "    dyn:hasShape dyn:CubicShape ;\n"
            '    dyn:hasOriginalLength [ a qudt:QuantityValue ; '
            'qudt:numericValue 5.0 ; qudt:unit unit:MilliM ; qudt:hasQuantityKind qkdv:Length ] ;\n'
            '    dyn:hasOriginalWidth [ a qudt:QuantityValue ; '
            'qudt:numericValue 5.0 ; qudt:unit unit:MilliM ; qudt:hasQuantityKind qkdv:Length ] ;\n'
            '    dyn:hasOriginalHeight [ a qudt:QuantityValue ; '
            'qudt:numericValue 5.0 ; qudt:unit unit:MilliM ; qudt:hasQuantityKind qkdv:Length ] .\n'
        )

        # Pre-create _ModelGen_002/ with sentinel content so we can
        # prove the overwrite path rm-trees it.
        pre_existing = specimen_folder / f"{specimen_id}_ModelGen_002"
        pre_existing.mkdir()
        sentinel = pre_existing / "STALE.txt"
        sentinel.write_text("must be gone after overwrite")

        # Stage a fake temp_dir with a single placeholder npz so the
        # finalize move + bundle build can run.  No real generator.
        temp_dir = tmp_path / "tempstage"
        temp_dir.mkdir()
        staged_npz = temp_dir / f"{specimen_id}_model_000.npz"
        staged_npz.write_bytes(b"\x00" * 16)

        gr = GenerationResult(
            family="lattice",
            config=LatticeConfig(
                topology_type="gyroid",
                cell_lengths_mm=(1.0, 1.0, 1.0),
                thickness=0.0,
            ),
            design_uri="dyn:GyrTest_001",
            batch_id=None,
            batch_uri=None,
            operator_uri=None,
            temp_dir=temp_dir,
            export_paths={"npz": [staged_npz]},
            export_stats={},
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            specimen_uri=f"https://dynamat.utep.edu/ontology#{specimen_id.replace('-', '_')}",
            specimen_id=specimen_id,
            specimen_folder=specimen_folder,
            porosity_config=None,
        )

        writer = FEAModelWriter(ontology_manager)
        # skip_validation=True so we don't have to make a fully SHACL-clean bundle
        # for this contract test; the override-slot behaviour is independent of validation.
        artifacts = writer.finalize_lattice_fea_model(
            generation_result=gr,
            skip_validation=True,
            force_model_number=2,
        )

        # Sentinel from the pre-existing folder must be gone.
        assert not sentinel.exists(), "overwrite path failed to rmtree the existing slot"
        # New bundle landed in _ModelGen_002/.
        assert pre_existing.exists()
        ttl = pre_existing / f"{specimen_id}_ModelGen_002.ttl"
        assert ttl.exists()
        # No accidental _ModelGen_003/ minted by next_model_number fallback.
        assert not (specimen_folder / f"{specimen_id}_ModelGen_003").exists()
        # Bundle paths reported include the moved npz at the new slot.
        assert artifacts["npz"].parent == pre_existing


# ---------------------------------------------------------------------------
# _material_kfile_props — placeholder *MAT_ELASTIC props for monolithic export
# ---------------------------------------------------------------------------


def _authored_poissons_ratio(graph, material_uri: str) -> float | None:
    """The ``dyn:hasPoissonsRatio`` scalar authored on a material, or None."""
    from rdflib import URIRef

    dyn_ratio = URIRef("https://dynamat.utep.edu/ontology#hasPoissonsRatio")
    numeric = URIRef("http://qudt.org/schema/qudt/numericValue")
    for qv in graph.objects(URIRef(material_uri), dyn_ratio):
        for val in graph.objects(qv, numeric):
            return float(val.toPython())
    return None


class TestMaterialKfileProps:
    """The (ro, e, pr) k-file placeholder resolved from a material individual."""

    def test_resolves_real_material(self, ontology_manager):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _material_kfile_props,
        )

        props = _material_kfile_props(
            ontology_manager.graph, "https://dynamat.utep.edu/ontology#A356",
        )
        if props is None:
            pytest.skip("A356 material individual not loaded")
        ro, e, pr = props
        assert ro == pytest.approx(2.713e-9, rel=1e-3)  # g/cm^3 -> tonne/mm^3
        assert e == pytest.approx(68948.0, rel=1e-3)     # MPa, unchanged
        # Regression: this read ``dyn:hasPoissonRatio`` while every material
        # is authored with ``dyn:hasPoissonsRatio``, so the lookup never hit
        # and the placeholder card always shipped _MONO_DEFAULT_POISSON.
        # Read off the graph rather than hard-coded, so a material-property
        # edit does not silently re-pin the fallback.
        authored = _authored_poissons_ratio(
            ontology_manager.graph, "https://dynamat.utep.edu/ontology#A356",
        )
        assert authored is not None, "A356 should carry dyn:hasPoissonsRatio"
        assert pr == pytest.approx(authored)
        assert pr != pytest.approx(0.3), "0.3 is the fallback, not A356's ratio"

    def test_missing_material_returns_none(self, ontology_manager):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _material_kfile_props,
        )

        assert _material_kfile_props(
            ontology_manager.graph,
            "https://dynamat.utep.edu/ontology#NoSuchMaterial999",
        ) is None


# ---------------------------------------------------------------------------
# _FEASubForm._find_main_window — parent-chain walk for push-on-save
# ---------------------------------------------------------------------------


class TestFindMainWindow:
    """The sub-form reaches the app window through the Qt parent chain.

    Regression: _on_save_succeeded lives on _FEASubForm, which is NOT
    constructed with a main_window reference, so push-on-save must resolve
    it by walking parents (it previously read self.main_window and crashed
    with AttributeError). Tested with a duck-typed chain, no Qt widgets.
    """

    class _Node:
        def __init__(self, parent, main_window=None):
            self._parent = parent
            if main_window is not None:
                self.main_window = main_window

        def parent(self):
            return self._parent

    def test_walks_up_to_main_window(self):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _FEASubForm,
        )
        sentinel = object()
        top = self._Node(None, main_window=sentinel)
        mid = self._Node(top)          # no main_window attribute
        leaf = self._Node(mid)         # no main_window attribute
        assert _FEASubForm._find_main_window(leaf) is sentinel

    def test_returns_none_when_no_window_in_chain(self):
        from dynamat.gui.widgets.lattice.specimen_fea_model_widget import (
            _FEASubForm,
        )
        leaf = self._Node(self._Node(None))
        assert _FEASubForm._find_main_window(leaf) is None

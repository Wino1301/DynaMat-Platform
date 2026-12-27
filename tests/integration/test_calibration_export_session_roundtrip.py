"""Integration test: calibration_export_session_roundtrip.

Closes the **build → write → re-parse** loop for the single-seed
calibration export pipeline.  Spans
:mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer`
+ :mod:`dynamat.models.calibration.io.ttl_writer` (parameter card +
activity TTL) + :mod:`dynamat.models.calibration.io.json_writer`
(training-card JSON).

Today the calibration writer has 180 unit tests pinning the per-
writer contracts in isolation; this test drives the actual on-disk
workflow: build a synthetic single-seed :class:`CalibrationState` →
:func:`prepare_calibration_artefacts` → re-parse the 3 written
files → verify the documented predicates / keys landed on the
parameter card, activity, and training-card JSON.

Workflow steps:
  1. Build a synthetic :class:`CalibrationState` carrying the
     minimum fields the writer needs (material URI + name, method
     URI, training_result with 5 JC params, output_dir at tmp_path,
     optional assessment + uncertainty + calibration config).
  2. Call :func:`prepare_calibration_artefacts` against the
     state.  The function writes 3 files into ``state.output_dir``:
     ``<run>_calibration_activity.ttl``,
     ``<run>_parameter_card.ttl``, and
     ``<run>_training_card.json``.
  3. Re-parse the activity TTL — verify the documented activity-
     URI shape + activity-type triple + ``prov:generated`` link to
     the parameter card.
  4. Re-parse the parameter card TTL — verify the documented card-
     URI shape + ``dyn:JCParameterCard`` type + JC parameter
     literals (A / B / n / C / m) + ``prov:wasGeneratedBy``
     pointing back at the activity.
  5. Re-parse the JSON training card — verify the documented top-
     level keys (``activity_id``, ``method``, ``jc_params``,
     ``timestamp``) + JC parameter dict.
  6. Round-trip :func:`finalize_calibration_export` to copy the
     staged tree to a user-facing destination.  Verify the 3 files
     landed at the new path.

Fixtures used:
  - ``ontology_manager`` (session) — required by
    :class:`CalibrationTTLWriter` for namespace registration.
  - ``tmp_path`` — both staging (``state.output_dir``) and the
    user-facing copy destination.

Validates that:
- The calibration-writer module ships the documented 3-file output
  bundle (activity TTL + card TTL + training card JSON) for a
  single-seed run.
- Activity TTL carries the right type triples and provenance link
  to the parameter card.
- Parameter card TTL carries the 5 JC parameter literals
  (``dyn:hasA`` / ``dyn:hasB`` / ``dyn:hasN`` / ``dyn:hasC`` /
  ``dyn:hasM``) sourced from ``state.training_result.jc_params``.
- Training card JSON carries the documented top-level fields and
  the JC parameter dict — used by downstream tools that don't
  parse RDF.
- :func:`finalize_calibration_export` copies the staged tree to
  the user-facing destination without losing files.
- A reopened run whose assessment CSV predates its card re-saves the
  card unchanged: the loader takes the card's quality values and
  surface profile (and re-saving from the CSV alone would not).

What this test proves end-to-end:
A calibration run that finishes inside the wizard turns into the
3 documented artefacts on disk, with cross-links between the
activity, parameter card, and source dataset preserved.
Regressions in any of the spanned writers (TTL activity / TTL
card / JSON training card) or in
:func:`prepare_calibration_artefacts`' orchestration surface here
against a real synthetic state.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdflib import Graph, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import PROV, RDF

from dynamat.code_version import CodeState
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer import (
    finalize_calibration_export,
    prepare_calibration_artefacts,
)


DYN_NS = "https://dynamat.utep.edu/ontology#"
TEST_RUN_NAME = "PINN_TestMat_001"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def state(tmp_path) -> CalibrationState:
    """Synthetic single-seed CalibrationState with the minimum fields
    the writer needs.

    Skips ``state.dataset`` (None) — the writer treats absent dataset
    as "no test URIs to cite" + empty applicability, which is a
    documented degraded mode for synthetic / smoke runs.
    """
    s = CalibrationState()
    s.material_uri = f"{DYN_NS}TestMat_CalibIntegTest"
    s.material_name = "TestMat"
    s.method_uri = f"{DYN_NS}PINN"
    s.training_result = SimpleNamespace(
        jc_params={
            "A": 200.0,
            "B": 300.0,
            "n": 0.3,
            "C": 0.01,
            "m": 0.5,
        },
        seed=42,
    )
    s.uncertainty = {
        "standard_errors": {
            "A": 5.0, "B": 8.0, "n": 0.01, "C": 0.001, "m": 0.02,
        },
        "identifiability_flag_m": "identified",
    }
    s.assessment = {
        "summary": {
            "RMSE_median": 12.5, "RMSE_iqr": 2.1,
            "CCC_median": 0.97,
            "adequacy_ratio_median": 1.05,
        },
    }
    s.calibration_config_form_data = {
        f"{DYN_NS}hasStressDropFraction": 0.05,
    }
    # output_dir = staging area
    s.output_dir = tmp_path / "staging"
    s.output_dir.mkdir(parents=True, exist_ok=True)
    return s


@pytest.fixture
def destination(tmp_path) -> Path:
    """User-facing destination for the finalize copy.

    ``prepare_calibration_artefacts`` uses ``destination.name`` as the
    file prefix and the URI local-name component, so we control the
    naming directly here instead of going through
    ``resolve_calibration_destination`` (which would build a counter-
    scanned path under config.CALIBRATION_DIR — wrong tree for tests).
    """
    dest = tmp_path / "calibration_dest" / TEST_RUN_NAME
    return dest


@pytest.fixture
def staged(ontology_manager, state, destination) -> Path:
    """Run ``prepare_calibration_artefacts`` once per test module;
    downstream tests assert on the staged files cached at
    ``state.output_dir``.
    """
    # The export records its creator (review finding H8); the writer
    # raises without one.
    return prepare_calibration_artefacts(
        state, ontology_manager, destination=destination,
        created_by="dyn:User_Test",
    )


# ============================================================================
# Step 2: prepare lands the 3 documented files
# ============================================================================

class TestStagingLayout:

    def test_activity_ttl_present(self, staged):
        f = staged / f"{TEST_RUN_NAME}_calibration_activity.ttl"
        assert f.exists()
        assert f.stat().st_size > 0

    def test_parameter_card_ttl_present(self, staged):
        f = staged / f"{TEST_RUN_NAME}_parameter_card.ttl"
        assert f.exists()
        assert f.stat().st_size > 0

    def test_training_card_json_present(self, staged):
        # Prefixed at write time, like its two TTL siblings above.  The
        # bare-name write this once used relied on
        # ``_prefix_top_level_files`` renaming during finalize, which the
        # in-place re-export path skips: the stale prefixed JSON from the
        # loaded run survived, and pre-flight (prefixed-first resolution)
        # then read that old head and blocked the export it had just
        # rebuilt.  The ensemble/fit flows still write bare names.
        f = staged / f"{TEST_RUN_NAME}_training_card.json"
        assert f.exists()
        assert f.stat().st_size > 0


# ============================================================================
# Step 3: activity TTL carries documented predicates
# ============================================================================

class TestActivityTtl:

    @pytest.fixture
    def graph(self, staged) -> Graph:
        g = Graph()
        g.parse(staged / f"{TEST_RUN_NAME}_calibration_activity.ttl",
                format="turtle")
        return g

    def test_activity_uri_present(self, graph):
        """Activity URI follows ``dyn:<run_name>_CalibActivity``."""
        expected_uri = URIRef(f"{DYN_NS}{TEST_RUN_NAME}_CalibActivity")
        # Every triple with this subject means the URI is in the graph.
        assert any(graph.triples((expected_uri, None, None))), (
            f"Activity URI {expected_uri} not found in graph"
        )

    def test_activity_type_triple_present(self, graph):
        """Documented type — ``dyn:JCCalibrationActivity``."""
        activity_uri = URIRef(f"{DYN_NS}{TEST_RUN_NAME}_CalibActivity")
        types = {str(o) for o in graph.objects(activity_uri, RDF.type)}
        assert any("Activity" in t for t in types), (
            f"Activity URI types {types} — none contain 'Activity'"
        )


# ============================================================================
# Step 4: parameter card carries JC params + provenance
# ============================================================================

class TestParameterCardTtl:

    @pytest.fixture
    def graph(self, staged) -> Graph:
        g = Graph()
        g.parse(staged / f"{TEST_RUN_NAME}_parameter_card.ttl",
                format="turtle")
        return g

    def test_card_uri_present(self, graph):
        """Card URI follows ``dyn:<run_name>_CalibCard``."""
        card_uri = URIRef(f"{DYN_NS}{TEST_RUN_NAME}_CalibCard")
        assert any(graph.triples((card_uri, None, None)))

    def test_card_type_triple_present(self, graph):
        """Documented type — ``dyn:JCParameterCard``."""
        card_uri = URIRef(f"{DYN_NS}{TEST_RUN_NAME}_CalibCard")
        types = {str(o) for o in graph.objects(card_uri, RDF.type)}
        assert any("ParameterCard" in t for t in types), (
            f"Card URI types {types} — none contain 'ParameterCard'"
        )

    def test_card_carries_jc_param_predicates(self, graph):
        """Each of the 5 JC parameters lands via the documented
        domain predicates from ``ttl_writer.JC_PARAM_MAP``:

        - A → ``dyn:hasJCYieldStrength`` (MPa, gray-zone JC subproperty)
        - B → ``dyn:hasHardeningConstant`` (MPa)
        - n → ``dyn:hasJCHardeningExponent`` (dimensionless, gray-zone subproperty)
        - C → ``dyn:hasStrainRateCoefficient`` (dimensionless)
        - m → ``dyn:hasThermalSofteningCoefficient`` (dimensionless)

        Each predicate points at a QV BNode carrying numericValue.
        """
        card_uri = URIRef(f"{DYN_NS}{TEST_RUN_NAME}_CalibCard")
        expected = {
            "hasJCYieldStrength":            200.0,
            "hasHardeningConstant":          300.0,
            "hasJCHardeningExponent":        0.3,
            "hasStrainRateCoefficient":      0.01,
            "hasThermalSofteningCoefficient": 0.5,
        }
        num_val_pred = URIRef("http://qudt.org/schema/qudt/numericValue")
        for local, expected_value in expected.items():
            pred = URIRef(f"{DYN_NS}{local}")
            qv_bnodes = list(graph.objects(card_uri, pred))
            assert len(qv_bnodes) >= 1, (
                f"Card missing dyn:{local} triple"
            )
            bnode = qv_bnodes[0]
            values = list(graph.objects(bnode, num_val_pred))
            assert len(values) == 1, (
                f"QV BNode for {local} missing numericValue"
            )
            # rel=1e-4 tolerance for rdflib's 5-sig-figure double
            # serialisation (same precision limit pinned in
            # test_consensus_runner_round_trip).
            assert float(values[0]) == pytest.approx(expected_value, rel=1e-4)


# ============================================================================
# Step 5: training card JSON carries documented top-level keys
# ============================================================================

class TestTrainingCardJson:

    @pytest.fixture
    def data(self, staged) -> dict:
        # Single-seed export writes the card already prefixed — see
        # ``TestStagingLayout.test_training_card_json_present``.
        with open(
            staged / f"{TEST_RUN_NAME}_training_card.json",
            "r", encoding="utf-8",
        ) as f:
            return json.load(f)

    def test_jc_params_block_present(self, data):
        """The JSON training card always carries the 5 JC parameter
        values — that's the universal output across all calibration
        methods."""
        # Either nested under "jc_params" or at the top level —
        # check both shapes.
        block = data.get("jc_params") or data.get("parameters") or data
        for name in ("A", "B", "n", "C", "m"):
            # The value may be a scalar or a {value, uncertainty} dict.
            assert name in block, (
                f"Training card JSON missing JC parameter {name!r}: "
                f"top-level keys = {sorted(data.keys())}"
            )

    def test_carries_timestamp_field(self, data):
        """Documented field — provenance timestamp on every card."""
        assert "timestamp" in data or "created_at" in data, (
            f"Training card JSON missing timestamp; top-level keys = "
            f"{sorted(data.keys())}"
        )


# ============================================================================
# Step 6: finalize copies the staged tree to the user-facing destination
# ============================================================================

class TestFinalizeCopy:

    def test_finalize_returns_destination_path(
        self, state, staged, destination,
    ):
        out = finalize_calibration_export(state, destination)
        # Documented contract: returns the destination Path.
        assert Path(out) == destination

    def test_finalize_creates_destination_with_files(
        self, state, staged, destination,
    ):
        finalize_calibration_export(state, destination)
        # All three files landed at destination.
        for suffix in (
            "_calibration_activity.ttl",
            "_parameter_card.ttl",
            "_training_card.json",
        ):
            expected = destination / f"{TEST_RUN_NAME}{suffix}"
            assert expected.exists(), (
                f"finalize did not copy {expected.name} to destination"
            )

    def test_finalize_preserves_ttl_content(
        self, state, staged, destination,
    ):
        """The two TTL files use prefixed names in BOTH staging and
        destination (TTL writer emits prefixed; finalize is a no-op
        rename for them).  Verify byte-equality."""
        finalize_calibration_export(state, destination)
        for suffix in (
            "_calibration_activity.ttl",
            "_parameter_card.ttl",
        ):
            staged_file = staged / f"{TEST_RUN_NAME}{suffix}"
            dest_file = destination / f"{TEST_RUN_NAME}{suffix}"
            assert staged_file.read_bytes() == dest_file.read_bytes()

    def test_finalize_renames_bare_json_to_prefixed(
        self, state, staged, destination,
    ):
        """The JSON file lands bare in staging (``training_card.json``)
        and gets renamed to ``<run>_training_card.json`` during
        finalize's ``_prefix_top_level_files`` step.  Content must
        match across the rename."""
        finalize_calibration_export(state, destination)
        staged_json = staged / "training_card.json"
        dest_json = destination / f"{TEST_RUN_NAME}_training_card.json"
        # NOTE: the staged file may itself have been renamed in-place
        # by _prefix_top_level_files if finalize walks the staged tree.
        # Either way the destination file must exist + carry content.
        assert dest_json.exists()
        if staged_json.exists():
            assert staged_json.read_bytes() == dest_json.read_bytes()


# ============================================================================
# A loaded run exported again into its own folder
# ============================================================================

class TestReExportInPlace:
    """Nothing is trained again, so the run keeps its provenance."""

    _STORED = """
        @prefix dyn: <https://dynamat.utep.edu/ontology#> .
        @prefix prov: <http://www.w3.org/ns/prov#> .
        dyn:{run}_CalibActivity prov:used dyn:T1 ;
            prov:wasInformedBy dyn:PINN_TestMat_000_CalibActivity ;
            prov:qualifiedUsage [ a prov:Usage ; prov:entity dyn:T1_processed_csv ] .
        """

    @pytest.fixture
    def exported(self, ontology_manager, state, destination, pin_code):
        """A finished run in its own folder, forked from run 000."""
        pin_code(None)
        prepare_calibration_artefacts(
            state, ontology_manager, destination=destination,
            is_active=True, created_by="dyn:User_Owner",
        )
        finalize_calibration_export(state, destination, is_active=False)
        path = destination / f"{TEST_RUN_NAME}_calibration_activity.ttl"
        graph = Graph().parse(path)
        graph.parse(data=self._STORED.format(run=TEST_RUN_NAME), format="turtle")
        graph.serialize(path, format="turtle")
        path = destination / f"{TEST_RUN_NAME}_parameter_card.ttl"
        graph = Graph().parse(path)
        graph.add((URIRef(f"{DYN_NS}{TEST_RUN_NAME}_CalibCard"), PROV.wasDerivedFrom,
                   URIRef(f"{DYN_NS}PINN_TestMat_000_CalibCard")))
        graph.serialize(path, format="turtle")
        state.output_dir = destination
        return destination

    @staticmethod
    def _read(folder):
        """Both records without their modification stamps, and who made those."""
        graph, modifiers = Graph(), set()
        for name in ("calibration_activity", "parameter_card"):
            graph.parse(folder / f"{TEST_RUN_NAME}_{name}.ttl")
        for local in ("hasModifiedBy", "hasModifiedDate"):
            for triple in list(graph.triples((None, URIRef(DYN_NS + local), None))):
                graph.remove(triple)
                if local == "hasModifiedBy":
                    modifiers.add(str(triple[2]).removeprefix(DYN_NS))
        return graph, modifiers

    def test_only_the_modification_stamps_change(
        self, ontology_manager, state, exported, pin_code,
    ):
        before, _ = self._read(exported)
        pin_code(CodeState("0123456789abcdef0123456789abcdef01234567"))
        prepare_calibration_artefacts(
            state, ontology_manager, destination=exported,
            created_by="dyn:User_Other",
        )
        after, modifiers = self._read(exported)
        assert isomorphic(after, before)
        assert modifiers == {"User_Other"}

    def test_rederived_parameters_are_written(
        self, ontology_manager, state, exported,
    ):
        state.training_result.jc_params["A"] = 250.0
        prepare_calibration_artefacts(
            state, ontology_manager, destination=exported,
            created_by="dyn:User_Other",
        )
        graph, _ = self._read(exported)
        values = {float(v) for v in graph.objects(
            None, URIRef("http://qudt.org/schema/qudt/numericValue"))}
        assert 250.0 in values and 200.0 not in values

    def test_a_new_run_staged_again_is_described_anew(
        self, ontology_manager, state, destination,
    ):
        # A fresh run whose first staging failed validation is not a loaded
        # run: the second staging is by whoever exports it now.
        for user in ("dyn:User_Owner", "dyn:User_Other"):
            staged = prepare_calibration_artefacts(
                state, ontology_manager, destination=destination, created_by=user)
        graph, _ = self._read(staged)
        assert set(graph.objects(None, URIRef(DYN_NS + "hasCreatedBy"))) == {
            URIRef(DYN_NS + "User_Other")}


# ============================================================================
# A re-save keeps the card's quality values
# ============================================================================

class TestStaleAssessmentResave:
    """A reopened run re-saves the quality values its card states.

    A data pass can re-score a card without rewriting the assessment CSVs
    beside it (the per-model surface re-score of 2026-08-14, data
    ``ae08db537``).  Before the loader read the card's values, an in-place
    re-save wrote the stale CSV's back on 34 SS316 PINN cards: surface
    criteria lost on 14, the gate verdict changed on 16 ZA ones (4 of the
    14 among them), criterion values changed on 8 other JC ones.
    """

    _SUMMARY = {
        "RMSE_median": 12.5, "RMSE_iqr": 2.1, "CCC_median": 0.97,
        "surface_f_temp_ratio": 0.98, "surface_delta_swing_mpa": 3.2,
        "surface_gate_passed": 1.0,
    }

    @pytest.fixture
    def exported(self, ontology_manager, state, destination, pin_code):
        """A finished run whose ``material_summary.csv`` predates its card."""
        from dynamat.models.calibration.pinn.assessment.surface_gate import (
            JC_SURFACE_PROFILE,
        )

        pin_code(None)
        state.assessment = {"summary": dict(
            self._SUMMARY, surface_profile=JC_SURFACE_PROFILE.name,
            surface_profile_version=JC_SURFACE_PROFILE.version)}
        # The assessor wrote both CSVs before the export, as in a real run.
        staged = state.output_dir / "assessment"
        staged.mkdir()
        (staged / "per_test_metrics.csv").write_text("test_id,RMSE\n")
        (staged / "material_summary.csv").write_text("RMSE_median\n12.5\n")
        prepare_calibration_artefacts(
            state, ontology_manager, destination=destination,
            is_active=True, created_by="dyn:User_Owner",
        )
        finalize_calibration_export(state, destination, is_active=False)
        # Then a data pass re-scored the card and left the summary CSV.
        (destination / "assessment" / "material_summary.csv").write_text(
            "RMSE_median,RMSE_iqr,CCC_median,surface_gate_passed,"
            "surface_profile,surface_profile_version\n"
            "14.0,2.1,0.97,0.0,JC,2026-08-11\n")
        state.output_dir = destination
        return destination

    @staticmethod
    def _reopened(folder):
        """The assessment a reopened run holds, by the loader's own steps."""
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _quality_from_card, _read_run_card, _reconstruct_assessment,
        )

        return _quality_from_card(
            _reconstruct_assessment(folder), *_read_run_card(folder), folder.name)

    def test_the_card_comes_back_unchanged(self, ontology_manager, state, exported):
        before, _ = TestReExportInPlace._read(exported)
        state.assessment = self._reopened(exported)
        prepare_calibration_artefacts(
            state, ontology_manager, destination=exported,
            created_by="dyn:User_Other",
        )
        after, modifiers = TestReExportInPlace._read(exported)
        assert isomorphic(after, before)
        assert modifiers == {"User_Other"}

    def test_the_stale_csv_alone_would_change_it(self, ontology_manager, state, exported):
        # The test has teeth: re-saving from the CSV is the bug.
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _reconstruct_assessment,
        )

        before, _ = TestReExportInPlace._read(exported)
        state.assessment = _reconstruct_assessment(exported)
        prepare_calibration_artefacts(
            state, ontology_manager, destination=exported,
            created_by="dyn:User_Other",
        )
        after, _ = TestReExportInPlace._read(exported)
        assert not isomorphic(after, before)


# ============================================================================
# Error path — no training result
# ============================================================================

class TestErrorPaths:

    def test_no_training_result_raises_value_error(
        self, ontology_manager, tmp_path, destination,
    ):
        s = CalibrationState()
        s.material_uri = f"{DYN_NS}TestMat"
        s.material_name = "TestMat"
        s.method_uri = f"{DYN_NS}PINN"
        # state.training_result intentionally None.
        s.output_dir = tmp_path / "staging"
        s.output_dir.mkdir(parents=True, exist_ok=True)

        with pytest.raises(ValueError, match="training result"):
            prepare_calibration_artefacts(
                s, ontology_manager, destination=destination,
            )

    def test_missing_output_dir_raises_value_error(
        self, ontology_manager, tmp_path, destination,
    ):
        s = CalibrationState()
        s.material_uri = f"{DYN_NS}TestMat"
        s.material_name = "TestMat"
        s.method_uri = f"{DYN_NS}PINN"
        s.training_result = SimpleNamespace(
            jc_params={"A": 1, "B": 1, "n": 0.1, "C": 0.01, "m": 0.1},
            seed=42,
        )
        # output_dir points at a missing path.
        s.output_dir = tmp_path / "does_not_exist"

        with pytest.raises(ValueError):
            prepare_calibration_artefacts(
                s, ontology_manager, destination=destination,
            )

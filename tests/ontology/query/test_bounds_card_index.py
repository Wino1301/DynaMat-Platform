"""Tests for folder-based bounds-card discovery (:mod:`bounds_card_index`).

The fixture card TTL here is the authoring contract for the bounds
derivation writer: what these tests build by hand is exactly what
``*_bounds_card.ttl`` must contain for discovery + loader resolution to
work.  If the writer's emission drifts from this shape, these tests are
the ones that must be updated in the same commit.

Validates that:
- a well-formed card folder is discovered, parsed, and typed to its
  model family;
- versioning semantics hold — ``resolve_active_card`` returns the newest
  card that is neither superseded nor deprecated, and ``None`` when no
  folder card exists (sending the loader down the legacy graph walk);
- a corrupt TTL or a foreign-material card is dropped without blanking
  the rest of the table (run-browser fault-isolation precedent);
- the loader's ``_resolve_folder_card`` maps corridor properties onto
  ``model.param_names`` and rejects a partial card rather than
  half-bounding the optimisation;
- an explicit pin (``_resolve_pinned_card`` / ``_resolve_bounds``'s
  Level 0) honours superseded and deprecated cards — a Fork / Continue
  replays its parent's card — and an unresolvable or cross-family pin
  falls back to automatic resolution instead of failing the load.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.ontology.query.bounds_card_index import (
    BoundsCardSummary,
    list_bounds_cards,
    resolve_active_card,
    runs_referencing_card,
)

DYN = "https://dynamat.utep.edu/ontology#"
SS316 = f"{DYN}SS316"

_PREFIXES = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""

_JC_CORRIDORS = """\
    dyn:hasJCYieldStrength [ a dyn:BoundsQuantityValue ; qudt:lowerBound 4.5e+02 ; qudt:upperBound 8e+02 ] ;
    dyn:hasHardeningConstant [ a dyn:BoundsQuantityValue ; qudt:lowerBound 8e+02 ; qudt:upperBound 2.2e+03 ] ;
    dyn:hasJCHardeningExponent [ a dyn:BoundsQuantityValue ; qudt:lowerBound 2.5e-01 ; qudt:upperBound 1e+00 ] ;
    dyn:hasStrainRateCoefficient [ a dyn:BoundsQuantityValue ; qudt:lowerBound 0e+00 ; qudt:upperBound 1.2e-01 ] ;
    dyn:hasThermalSofteningCoefficient [ a dyn:BoundsQuantityValue ; qudt:lowerBound 9e-01 ; qudt:upperBound 1.2e+00 ] ;
"""


def _write_card(
    bounds_root: Path,
    folder: str,
    local_name: str,
    *,
    superseded_by: str | None = None,
    deprecated: bool = False,
    target: str = "dyn:SS316",
    corridors: str = _JC_CORRIDORS,
    body: str = "",
) -> Path:
    card_dir = bounds_root / folder
    card_dir.mkdir(parents=True)
    extra = ""
    if superseded_by:
        extra += f"    dyn:supersededBy dyn:{superseded_by} ;\n"
    if deprecated:
        extra += '    dyn:isDeprecated "true"^^xsd:boolean ;\n'
    ttl = f"""{_PREFIXES}
dyn:{local_name} a owl:NamedIndividual, dyn:JCParameterBounds ;
{corridors}{extra}{body}    dyn:hasReferenceStrainRate [ a qudt:QuantityValue ;
            qudt:numericValue 2e+03 ] ;
    dyn:hasSurfaceTstarRef 8e-02 ;
    dyn:hasDerivationStrainRateRange [ a dyn:BoundsQuantityValue ;
            qudt:lowerBound 9.647e+02 ;
            qudt:upperBound 4.7435e+03 ] ;
    dyn:hasCorridorProvenanceFlag "m=carried_over" ;
    prov:wasGeneratedBy dyn:{folder}_Derivation ;
    dyn:hasTargetMaterial {target} .
"""
    path = card_dir / f"{local_name}_bounds_card.ttl"
    path.write_text(ttl, encoding="utf-8")
    return path


@pytest.fixture
def tree(tmp_path) -> Path:
    """A calibration root with an SS316 bounds tree."""
    root = tmp_path / "calibration"
    (root / "SS316" / "bounds").mkdir(parents=True)
    return root


def _cards(root, **kw):
    return list_bounds_cards([root], "SS316", SS316, **kw)


class TestDiscovery:

    def test_card_is_discovered_and_parsed(self, tree):
        _write_card(tree / "SS316" / "bounds",
                    "JCBOUNDS_SS316_001", "SS316_JCBounds_001")
        cards = _cards(tree)
        assert len(cards) == 1
        c = cards[0]
        assert c.card_uri == f"{DYN}SS316_JCBounds_001"
        assert c.model_family == "johnson_cook"
        assert c.edot_ref == pytest.approx(2000.0)
        assert c.surface_tstar_ref == pytest.approx(0.08)
        assert c.bounds["hasStrainRateCoefficient"] == (0.0, 0.12)
        assert c.derivation_ranges["strain_rate"] == (
            pytest.approx(964.7), pytest.approx(4743.5))
        assert c.provenance_flags == {"m": "carried_over"}
        assert c.generated_by == f"{DYN}JCBOUNDS_SS316_001_Derivation"
        assert c.is_live

    def test_summary_carries_the_checksum_of_the_values_read(self, tree):
        from rdflib import Graph

        from dynamat.ontology.card_digest import card_value_digest

        path = _write_card(tree / "SS316" / "bounds",
                           "JCBOUNDS_SS316_001", "SS316_JCBounds_001")
        [c] = _cards(tree)
        expected = card_value_digest(Graph().parse(path, format="turtle"), c.card_uri)
        assert len(expected) == 64
        assert c.value_digest == expected

    def test_family_filter(self, tree):
        _write_card(tree / "SS316" / "bounds",
                    "JCBOUNDS_SS316_001", "SS316_JCBounds_001")
        assert _cards(tree, model_family="zerilli_armstrong") == []
        assert len(_cards(tree, model_family="johnson_cook")) == 1

    def test_foreign_material_card_is_skipped(self, tree):
        # Defensive: tree is keyed by slug, but a manual copy could plant
        # a foreign card under the wrong slug.
        _write_card(tree / "SS316" / "bounds",
                    "JCBOUNDS_A356_001", "A356_JCBounds_001",
                    target="dyn:A356")
        assert _cards(tree) == []

    def test_corrupt_ttl_does_not_blank_the_table(self, tree):
        broot = tree / "SS316" / "bounds"
        bad = broot / "JCBOUNDS_SS316_001"
        bad.mkdir(parents=True)
        (bad / "broken_bounds_card.ttl").write_text(
            "this is not turtle @@@", encoding="utf-8")
        _write_card(broot, "JCBOUNDS_SS316_002", "SS316_JCBounds_002")
        cards = _cards(tree)
        assert [c.card_uri for c in cards] == [f"{DYN}SS316_JCBounds_002"]

    def test_missing_root_is_empty_not_error(self, tmp_path):
        assert list_bounds_cards([tmp_path / "nope"], "SS316", SS316) == []


class TestVersioning:

    def test_newest_live_card_wins(self, tree):
        broot = tree / "SS316" / "bounds"
        _write_card(broot, "JCBOUNDS_SS316_001", "SS316_JCBounds_001",
                    superseded_by="SS316_JCBounds_002")
        _write_card(broot, "JCBOUNDS_SS316_002", "SS316_JCBounds_002")
        active = resolve_active_card([tree], "SS316", SS316, "johnson_cook")
        assert active is not None
        assert active.card_uri == f"{DYN}SS316_JCBounds_002"

    def test_superseded_card_still_listed(self, tree):
        # The landing table shows the full chain; only new-run selection
        # filters to live cards.
        broot = tree / "SS316" / "bounds"
        _write_card(broot, "JCBOUNDS_SS316_001", "SS316_JCBounds_001",
                    superseded_by="SS316_JCBounds_002")
        _write_card(broot, "JCBOUNDS_SS316_002", "SS316_JCBounds_002")
        assert len(_cards(tree)) == 2

    def test_deprecated_without_successor_excluded_from_active(self, tree):
        _write_card(tree / "SS316" / "bounds",
                    "JCBOUNDS_SS316_001", "SS316_JCBounds_001",
                    deprecated=True)
        assert resolve_active_card(
            [tree], "SS316", SS316, "johnson_cook") is None

    def test_no_folder_cards_resolves_none(self, tree):
        # None sends the loader down the legacy graph walk — a material
        # that never had a derivation behaves exactly as before.
        assert resolve_active_card(
            [tree], "SS316", SS316, "johnson_cook") is None


def _stub_loader(monkeypatch, root):
    """A CalibrationExperimentLoader with no graph, scanning *root* only."""
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationExperimentLoader,
    )
    from dynamat import config as config_mod

    loader = CalibrationExperimentLoader.__new__(
        CalibrationExperimentLoader)
    loader._folder_cards = {}

    class _NS:
        @staticmethod
        def extract_local_name(uri):
            return str(uri).rsplit("#", 1)[-1]

        @staticmethod
        def resolve_prefixed_uri(uri):
            return uri

    loader.ns = _NS()
    monkeypatch.setattr(
        config_mod.config, "calibration_roots", lambda: (root,),
    )
    return loader


class TestLoaderResolution:
    """``CalibrationExperimentLoader._resolve_folder_card`` mapping."""

    def _loader(self, monkeypatch, root):
        return _stub_loader(monkeypatch, root)

    def test_card_maps_onto_param_names(self, tree, monkeypatch):
        from dynamat.models.constitutive import get_model
        _write_card(tree / "SS316" / "bounds",
                    "JCBOUNDS_SS316_001", "SS316_JCBounds_001")
        loader = self._loader(monkeypatch, tree)
        pb = loader._resolve_folder_card(SS316, get_model("johnson_cook"),
                                         "SS316")
        assert pb is not None
        assert pb.level == 2
        assert pb.source_uri == f"{DYN}SS316_JCBounds_001"
        # The checksum of the values as discovered, what the run records.
        [card] = _cards(tree)
        assert pb.used() == {pb.source_uri: card.value_digest}
        assert pb["A"] == (450.0, 800.0)
        assert pb["C"] == (0.0, 0.12)
        # The discovery cache now serves the card's edot_ref.
        assert loader._extract_reference_strain_rate(
            pb.source_uri) == pytest.approx(2000.0)

    def test_partial_card_rejected(self, tree, monkeypatch):
        # A card missing a corridor must NOT half-bound the optimisation.
        from dynamat.models.constitutive import get_model
        partial = _JC_CORRIDORS.replace(
            "    dyn:hasThermalSofteningCoefficient [ a dyn:BoundsQuantityValue ; qudt:lowerBound "
            "9e-01 ; qudt:upperBound 1.2e+00 ] ;\n", "")
        _write_card(tree / "SS316" / "bounds",
                    "JCBOUNDS_SS316_001", "SS316_JCBounds_001",
                    corridors=partial)
        loader = self._loader(monkeypatch, tree)
        assert loader._resolve_folder_card(
            SS316, get_model("johnson_cook"), "SS316") is None

    def test_no_folder_card_returns_none(self, tree, monkeypatch):
        from dynamat.models.constitutive import get_model
        loader = self._loader(monkeypatch, tree)
        assert loader._resolve_folder_card(
            SS316, get_model("johnson_cook"), "SS316") is None


class TestRunsReferencingCard:
    """``runs_referencing_card`` — the landing table's deletion guard."""

    CARD = f"{DYN}SS316_JCBounds_001"

    @staticmethod
    def _activity(run_dir: Path, run_name: str, card_local: str,
                  pred: str = "usedJCBounds") -> None:
        run_dir.mkdir(parents=True)
        (run_dir / f"{run_name}_calibration_activity.ttl").write_text(
            f"""{_PREFIXES}
dyn:{run_name}_CalibActivity a dyn:JCCalibrationActivity ;
    dyn:{pred} dyn:{card_local} .
""", encoding="utf-8")

    def test_referencing_runs_found_across_shapes(self, tree):
        base = tree / "SS316"
        self._activity(base / "single_seed" / "JCPINN_SS316_003",
                       "JCPINN_SS316_003", "SS316_JCBounds_001")
        self._activity(base / "ensemble" / "JCPINN_SS316_Ensemble_001",
                       "JCPINN_SS316_Ensemble_001", "SS316_JCBounds_001")
        self._activity(base / "single_seed" / "JCPINN_SS316_004",
                       "JCPINN_SS316_004", "SS316_JCBounds_002")
        refs = runs_referencing_card([tree], "SS316", self.CARD)
        assert refs == ["JCPINN_SS316_003", "JCPINN_SS316_Ensemble_001"]

    def test_za_link_also_counts(self, tree):
        self._activity(tree / "SS316" / "single_seed" / "ZAPINN_SS316_001",
                       "ZAPINN_SS316_001", "SS316_JCBounds_001",
                       pred="usedZABounds")
        assert runs_referencing_card(
            [tree], "SS316", self.CARD) == ["ZAPINN_SS316_001"]

    def test_unreferenced_card_is_clear(self, tree):
        self._activity(tree / "SS316" / "single_seed" / "JCPINN_SS316_003",
                       "JCPINN_SS316_003", "SS316_JCBounds_002")
        assert runs_referencing_card([tree], "SS316", self.CARD) == []

    def test_corrupt_activity_is_skipped_not_fatal(self, tree):
        run = tree / "SS316" / "single_seed" / "JCPINN_SS316_003"
        run.mkdir(parents=True)
        (run / "broken_calibration_activity.ttl").write_text(
            "not turtle @@@", encoding="utf-8")
        self._activity(tree / "SS316" / "single_seed" / "JCPINN_SS316_004",
                       "JCPINN_SS316_004", "SS316_JCBounds_001")
        assert runs_referencing_card(
            [tree], "SS316", self.CARD) == ["JCPINN_SS316_004"]

    def test_no_run_tree_is_clear(self, tree):
        assert runs_referencing_card([tree], "SS316", self.CARD) == []


class TestPinnedResolution:
    """``_resolve_pinned_card`` — the explicit Level-0 pin.

    Uses the shared stub-loader factory; the graph fallback
    (``_extract_bounds``) is monkeypatched per test since the stub has
    no SPARQL executor.
    """

    def _loader(self, monkeypatch, root):
        return _stub_loader(monkeypatch, root)

    def _two_cards(self, tree):
        broot = tree / "SS316" / "bounds"
        _write_card(broot, "JCBOUNDS_SS316_001", "SS316_JCBounds_001",
                    superseded_by="SS316_JCBounds_002")
        _write_card(broot, "JCBOUNDS_SS316_002", "SS316_JCBounds_002")

    def test_pin_honours_a_superseded_card(self, tree, monkeypatch):
        # Fork / Continue replay their parent's card; superseding a card
        # changes its *offer* status, not its meaning.
        from dynamat.models.constitutive import get_model
        self._two_cards(tree)
        loader = self._loader(monkeypatch, tree)
        pb = loader._resolve_pinned_card(
            f"{DYN}SS316_JCBounds_001", SS316,
            get_model("johnson_cook"), "SS316",
        )
        assert pb is not None
        assert pb.source_uri == f"{DYN}SS316_JCBounds_001"
        assert pb.level == 2
        # The pin also feeds the edot_ref cache, like automatic
        # folder resolution.
        assert loader._extract_reference_strain_rate(
            pb.source_uri) == pytest.approx(2000.0)

    def test_resolve_bounds_prefers_the_pin_over_newest_live(
            self, tree, monkeypatch):
        from dynamat.models.constitutive import get_model
        self._two_cards(tree)
        loader = self._loader(monkeypatch, tree)
        pb = loader._resolve_bounds(
            SS316, get_model("johnson_cook"), "SS316",
            bounds_uri=f"{DYN}SS316_JCBounds_001",
        )
        assert pb.source_uri == f"{DYN}SS316_JCBounds_001"

    def test_unresolvable_pin_falls_back_to_automatic(
            self, tree, monkeypatch):
        # A deleted / mistyped pin degrades to the auto walk with a
        # warning rather than failing the load.
        from dynamat.models.constitutive import get_model
        self._two_cards(tree)
        loader = self._loader(monkeypatch, tree)
        monkeypatch.setattr(
            loader, "_extract_bounds", lambda uri, model: None,
        )
        pb = loader._resolve_bounds(
            SS316, get_model("johnson_cook"), "SS316",
            bounds_uri=f"{DYN}NoSuchCard",
        )
        assert pb.source_uri == f"{DYN}SS316_JCBounds_002"

    def test_pin_not_on_disk_reaches_the_graph_fallback(
            self, tree, monkeypatch):
        # A legacy hand-authored card resolves through _extract_bounds.
        from dynamat.models.constitutive import get_model
        from dynamat.ontology.query.calibration_experiment_loader import (
            ParameterBounds,
        )
        loader = self._loader(monkeypatch, tree)
        legacy = ParameterBounds(
            bounds={p: (0.0, 1.0) for p in "ABnCm"},
            source_uri=f"{DYN}SS316_JCBounds",
        )
        monkeypatch.setattr(
            loader, "_extract_bounds", lambda uri, model: legacy,
        )
        pb = loader._resolve_pinned_card(
            f"{DYN}SS316_JCBounds", SS316,
            get_model("johnson_cook"), "SS316",
        )
        assert pb is legacy
        assert pb.level == 2

    def test_cross_family_pin_fails_mapping_and_returns_none(
            self, tree, monkeypatch):
        # A JC card pinned while resolving ZA cannot corridor the ZA
        # parameters — the caller falls back to automatic resolution.
        from dynamat.models.constitutive import get_model
        self._two_cards(tree)
        loader = self._loader(monkeypatch, tree)
        monkeypatch.setattr(
            loader, "_extract_bounds", lambda uri, model: None,
        )
        assert loader._resolve_pinned_card(
            f"{DYN}SS316_JCBounds_001", SS316,
            get_model("zerilli_armstrong_fcc"), "SS316",
        ) is None

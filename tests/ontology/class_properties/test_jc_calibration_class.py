"""Shape tests for the ensemble hierarchy in jc_calibration_class.ttl.

``dyn:hasEnsembleSize`` belongs to every ensemble calibration activity
and every ensemble consensus card, whatever model it calibrates (user
decisions 2026-09-23).  Until then it was domained on
``dyn:EnsembleCalibrationActivity``, which is the Johnson-Cook ensemble
only, so ``dyn:ZAEnsembleCalibrationActivity`` had no EnsembleConfig
group, and neither card class the ensemble writer stamps it on
(``dyn:EnsembleParameterCard``, ``dyn:ZAEnsembleParameterCard``) was in
its domain.  The property is now domained on the union of two
model-agnostic bases, ``dyn:EnsembleAggregationActivity`` and its
card-side mirror ``dyn:EnsembleAggregationCard``; each model's ensemble
activity and ensemble card subclass the matching base next to its
model's single-seed class.

Validates that:
- ``dyn:hasEnsembleSize`` has exactly one ``rdfs:domain``, an
  ``owl:unionOf`` of ``dyn:EnsembleAggregationActivity`` and
  ``dyn:EnsembleAggregationCard``.
- ``dyn:EnsembleAggregationActivity`` subclasses
  ``dyn:CalibrationActivity``; ``dyn:EnsembleAggregationCard``
  subclasses ``prov:Collection``, so each ensemble card stays a
  collection through it.
- Both ensemble activities and both ensemble cards subclass their base
  and keep their model parent; no ZA ensemble class ever becomes a JC
  class.
- Every subclass of either base found in the loaded ontology (so a
  future model's ensemble too) gets the EnsembleConfig group with
  ``dyn:hasEnsembleSize``; on activities it follows the Method group.
- Single-seed activities and cards get no EnsembleConfig group.
- The ensemble card group order is pinned (EnsembleConfig takes group
  order 2; the JC card has no Provenance group because
  ``dyn:supersedes`` is write-time provenance with no form annotations).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Namespace
from rdflib.collection import Collection
from rdflib.namespace import OWL, PROV, RDFS

DYN = Namespace("https://dynamat.utep.edu/ontology#")

# (ensemble class, model's single-seed parent, model-agnostic base) for
# every ensemble activity and card the ontology defines today.
_ENSEMBLE_PARENTS = [
    ("EnsembleCalibrationActivity", "JCCalibrationActivity", "EnsembleAggregationActivity"),
    ("ZAEnsembleCalibrationActivity", "ZACalibrationActivity", "EnsembleAggregationActivity"),
    ("EnsembleParameterCard", "JCParameterCard", "EnsembleAggregationCard"),
    ("ZAEnsembleParameterCard", "ZAParameterCard", "EnsembleAggregationCard"),
]

_ONTOLOGY_DIR = Path(__file__).resolve().parents[3] / "src" / "dynamat" / "ontology"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def merged_graph():
    """Parse the JC and ZA calibration TTLs (where the classes are defined)."""
    g = Graph()
    for name in ("jc_calibration_class.ttl", "za_calibration_class.ttl"):
        g.parse(str(_ONTOLOGY_DIR / "class_properties" / name), format="turtle")
    return g


def _ancestors(graph: Graph, cls) -> set:
    """Return every transitive ``rdfs:subClassOf`` ancestor of ``cls``."""
    return set(graph.transitive_objects(cls, RDFS.subClassOf)) - {cls}


def _groups(ontology_manager, local_name: str) -> dict[str, set[str]]:
    """Map each form group of ``dyn:<local_name>`` to its property names."""
    metadata = ontology_manager.get_class_metadata_for_form(str(DYN[local_name]))
    return {
        group: {p.name for p in props}
        for group, props in metadata.form_groups.items()
    }


# ============================================================================
# Ontology structure
# ============================================================================

class TestEnsembleHierarchy:

    def test_ensemble_size_domain_is_both_bases(self, merged_graph):
        domains = list(merged_graph.objects(DYN.hasEnsembleSize, RDFS.domain))
        assert len(domains) == 1, domains
        union = merged_graph.value(domains[0], OWL.unionOf)
        assert union is not None, "domain is not an owl:unionOf class"
        assert set(Collection(merged_graph, union)) == {
            DYN.EnsembleAggregationActivity, DYN.EnsembleAggregationCard,
        }

    def test_activity_base_is_a_calibration_activity(self, merged_graph):
        assert (
            DYN.EnsembleAggregationActivity, RDFS.subClassOf, DYN.CalibrationActivity,
        ) in merged_graph

    def test_card_base_is_a_prov_collection(self, merged_graph):
        assert set(merged_graph.objects(DYN.EnsembleAggregationCard, RDFS.subClassOf)) == {
            PROV.Collection,
        }

    @pytest.mark.parametrize("ensemble, model_parent, base", _ENSEMBLE_PARENTS)
    def test_ensemble_has_both_parents(self, merged_graph, ensemble, model_parent, base):
        parents = set(merged_graph.objects(DYN[ensemble], RDFS.subClassOf))
        assert parents == {DYN[model_parent], DYN[base]}

    @pytest.mark.parametrize("card", ["EnsembleParameterCard", "ZAEnsembleParameterCard"])
    def test_ensemble_card_is_still_a_prov_collection(self, merged_graph, card):
        assert PROV.Collection in _ancestors(merged_graph, DYN[card])

    @pytest.mark.parametrize("za_class, jc_class", [
        ("ZAEnsembleCalibrationActivity", "JCCalibrationActivity"),
        ("ZAEnsembleParameterCard", "JCParameterCard"),
    ])
    def test_za_ensemble_is_never_a_jc_class(self, merged_graph, za_class, jc_class):
        assert DYN[jc_class] not in _ancestors(merged_graph, DYN[za_class])


# ============================================================================
# Form metadata (what the schema builder derives from the hierarchy)
# ============================================================================

def _subclasses(graph: Graph, base) -> set:
    """Return every transitive ``rdfs:subClassOf`` descendant of ``base``."""
    return set(graph.transitive_subjects(RDFS.subClassOf, base)) - {base}


class TestEnsembleConfigGroup:

    @pytest.mark.parametrize("base, known", [
        ("EnsembleAggregationActivity",
         {"EnsembleCalibrationActivity", "ZAEnsembleCalibrationActivity"}),
        ("EnsembleAggregationCard",
         {"EnsembleParameterCard", "ZAEnsembleParameterCard"}),
    ])
    def test_every_ensemble_subclass_gets_ensemble_size(
        self, ontology_manager, base, known,
    ):
        """Read the subclasses from the loaded ontology, not a fixed list.

        A future model's ensemble activity or card that declares
        ``rdfs:subClassOf`` on the matching base is picked up here
        without editing this test or the property.  Where the class has
        a Method group (the activities), EnsembleConfig follows it.
        """
        subclasses = _subclasses(ontology_manager.graph, DYN[base])
        assert {DYN[name] for name in known} <= subclasses

        for cls in subclasses:
            local_name = str(cls).removeprefix(str(DYN))
            metadata = ontology_manager.get_class_metadata_for_form(str(cls))
            groups = {g: {p.name for p in ps} for g, ps in metadata.form_groups.items()}
            assert "hasEnsembleSize" in groups.get("EnsembleConfig", set()), local_name
            ordered = metadata.get_ordered_groups()
            if "Method" in ordered:
                assert ordered.index("Method") < ordered.index("EnsembleConfig"), (
                    local_name, ordered,
                )

    @pytest.mark.parametrize("single_seed", [
        "JCCalibrationActivity", "ZACalibrationActivity",
        "JCParameterCard", "ZAParameterCard",
    ])
    def test_single_seed_class_has_no_ensemble_config(
        self, ontology_manager, single_seed,
    ):
        assert "EnsembleConfig" not in _groups(ontology_manager, single_seed)

    @pytest.mark.parametrize("card, expected", [
        # The JC card has no Provenance form group: dyn:supersedes is
        # write-time provenance, not user input, so it carries no form
        # annotations.  Pinned so a re-added group shows up here.
        ("EnsembleParameterCard",
         ["BoundsIdentification", "Results", "EnsembleConfig",
          "MechanicalProperties"]),
        ("ZAEnsembleParameterCard",
         ["BoundsIdentification", "EnsembleConfig", "MechanicalProperties",
          "ZAKinetics"]),
    ])
    def test_ensemble_card_group_order(self, ontology_manager, card, expected):
        metadata = ontology_manager.get_class_metadata_for_form(str(DYN[card]))
        assert metadata.get_ordered_groups() == expected

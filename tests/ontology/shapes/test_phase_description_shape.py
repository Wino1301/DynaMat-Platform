"""SHACL tests for the PhaseDescriptionShape in geometry_design_shapes.ttl.

PhaseDescriptionShape (renamed from PhasePairShape 2026-05-22) gathers
every cross-property constraint that a two-phase material binding
must satisfy.  Added 2026-05-23: a SPARQL constraint that
``hasPhase1VolumeFraction + hasPhase2VolumeFraction`` sums to 1.0
within ±0.011 (0.011 = 0.01 nominal tolerance + FP epsilon so the
33/66 hand-rounded fixtures pass while genuine bookkeeping errors
like 0.5/0.1 are caught).

Tests use ``pyshacl`` against a minimal in-memory data graph rather
than loading the full ontology — each scenario constructs only the
triples needed to exercise one constraint axis.

Validates that:
- Two phases summing to exactly 1.0 conform.
- 33/66 hand-rounded thirds (sum 0.99) conform — the +0.001 FP
  epsilon absorbs the xsd:double carry from 0.33 + 0.66.
- 50/50 conforms.
- 0.5/0.1 (sum 0.6) violates the sum constraint.
- 0.7/0.5 (sum 1.2) violates from the other side.
- Phase 1 and Phase 2 materials must differ — the pre-existing
  SPARQL constraint still fires when both slots point at the same
  Material.
- Both phase-material slots are required (minCount 1) — pre-existing
  constraint regression guard.
- Volume fractions must be co-populated — both set (composite) or
  neither set (lattice).  Asymmetric population (one set, one
  unset) violates.  Added 2026-05-23 after Test2 surfaced a
  Phase 1 = 1.0 / Phase 2 material w/o fraction authoring slip.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

DYN = Namespace("https://dynamat.utep.edu/ontology#")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def shapes_graph():
    """Load PhaseDescriptionShape from geometry_design_shapes.ttl."""
    path = (
        Path(__file__).resolve().parents[3]
        / "src" / "dynamat" / "ontology" / "shapes" / "geometry_design_shapes.ttl"
    )
    g = Graph()
    g.parse(str(path), format="turtle")
    return g


def _phase_individual(
    name: str,
    *,
    p1_mat: URIRef | None = DYN.SS316,
    p2_mat: URIRef | None = DYN.A356,
    p1_frac: float | None = None,
    p2_frac: float | None = None,
) -> Graph:
    """Build a minimal in-memory PhaseDescription graph for SHACL input."""
    g = Graph()
    subj = DYN[name]
    g.add((subj, RDF.type, DYN.PhaseDescription))
    if p1_mat is not None:
        g.add((subj, DYN.hasPhase1Material, p1_mat))
    if p2_mat is not None:
        g.add((subj, DYN.hasPhase2Material, p2_mat))
    if p1_frac is not None:
        g.add((subj, DYN.hasPhase1VolumeFraction,
               Literal(p1_frac, datatype=XSD.double)))
    if p2_frac is not None:
        g.add((subj, DYN.hasPhase2VolumeFraction,
               Literal(p2_frac, datatype=XSD.double)))
    return g


def _validate(data_graph: Graph, shapes_graph: Graph) -> tuple[bool, Graph]:
    from pyshacl import validate
    conforms, report_graph, _ = validate(
        data_graph=data_graph, shacl_graph=shapes_graph,
        inference=None, advanced=True,
    )
    return conforms, report_graph


# ============================================================================
# Sum-to-1.0 constraint
# ============================================================================

class TestVolumeFractionSum:
    """``|p1 + p2 - 1.0| > 0.011`` ⇒ violation."""

    def test_exactly_one_conforms(self, shapes_graph):
        data = _phase_individual("sum_50_50", p1_frac=0.5, p2_frac=0.5)
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is True

    def test_thirds_within_tolerance_conform(self, shapes_graph):
        # 0.33 + 0.66 = 0.99; diff from 1.0 is ~0.0100000000…009
        # which would trip a strict >= 0.01 check.  The +0.001 FP
        # epsilon in the shape's filter absorbs this.
        data = _phase_individual("sum_33_66", p1_frac=0.33, p2_frac=0.66)
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is True

    def test_inverse_thirds_conform(self, shapes_graph):
        data = _phase_individual("sum_66_33", p1_frac=0.66, p2_frac=0.33)
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is True

    def test_short_sum_violates(self, shapes_graph):
        # The original repro: 0.5 + 0.1 = 0.6, off by 0.4.
        data = _phase_individual("short_sum", p1_frac=0.5, p2_frac=0.1)
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is False

    def test_over_sum_violates(self, shapes_graph):
        # Over-1.0 sums also fail.
        data = _phase_individual("over_sum", p1_frac=0.7, p2_frac=0.5)
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is False

    # Note: single-fraction populated (partial) used to live here as a
    # "conforms — lattice-style" assertion.  Removed 2026-05-23 when
    # the co-population constraint flipped that expectation; see
    # TestVolumeFractionCoPopulation::test_only_phase{1,2}_fraction_violates.


# ============================================================================
# Pre-existing constraints — regression guards
# ============================================================================

class TestPhaseMaterialsDiffer:
    """Both phase slots pointing at the same Material ⇒ violation."""

    def test_distinct_materials_conform(self, shapes_graph):
        data = _phase_individual(
            "distinct_mats",
            p1_mat=DYN.SS316, p2_mat=DYN.A356,
            p1_frac=0.5, p2_frac=0.5,
        )
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is True

    def test_same_material_both_phases_violates(self, shapes_graph):
        data = _phase_individual(
            "same_mat",
            p1_mat=DYN.SS316, p2_mat=DYN.SS316,
            p1_frac=0.5, p2_frac=0.5,
        )
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is False


class TestPhaseMaterialsRequired:
    """Both phase-material slots must be present (minCount 1)."""

    def test_missing_phase1_material_violates(self, shapes_graph):
        data = _phase_individual(
            "no_p1_mat",
            p1_mat=None, p2_mat=DYN.A356,
            p1_frac=0.5, p2_frac=0.5,
        )
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is False

    def test_missing_phase2_material_violates(self, shapes_graph):
        data = _phase_individual(
            "no_p2_mat",
            p1_mat=DYN.SS316, p2_mat=None,
            p1_frac=0.5, p2_frac=0.5,
        )
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is False


# ============================================================================
# Volume-fraction co-population (added 2026-05-23 after Test2 caveat)
# ============================================================================

class TestVolumeFractionCoPopulation:
    """Fractions must be both-set (composite) or neither-set (lattice).

    A PhaseDescription with one fraction set and the other unset is
    semantically broken — either it's a fully-described composite
    (both fractions, summing to 1.0) or a topology-driven lattice
    (no fractions, materials only).  Half-state is the authoring slip
    we want to catch.
    """

    def test_both_fractions_set_conforms(self, shapes_graph):
        # Composite mode — both fractions present, sum to 1.0.
        data = _phase_individual(
            "both_frac", p1_frac=0.5, p2_frac=0.5,
        )
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is True

    def test_neither_fraction_set_conforms(self, shapes_graph):
        # Lattice mode — materials only, fractions emergent elsewhere.
        data = _phase_individual("no_frac")
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is True

    def test_only_phase1_fraction_violates(self, shapes_graph):
        # The Test2 repro: Phase 1 = 1.0, Phase 2 material set but
        # no Phase 2 fraction.  Pre-fix this silently saved.
        data = _phase_individual(
            "asym_p1", p1_frac=1.0,
        )
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is False

    def test_only_phase2_fraction_violates(self, shapes_graph):
        # Mirror of the Test2 case.
        data = _phase_individual(
            "asym_p2", p2_frac=1.0,
        )
        conforms, _ = _validate(data, shapes_graph)
        assert conforms is False

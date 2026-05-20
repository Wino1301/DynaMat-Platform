"""Integration test: cross_individual_referential_integrity.

Walks every ``dyn:`` URI reference in the loaded ontology graph
(``class_properties/`` + ``class_individuals/`` + ``user_data/
individuals/`` + shapes + constraints) and asserts the runtime-
critical references resolve to known subjects.  Spans the full
ontology load + every TTL file in the platform's catalog tree.

Complements :file:`test_kg_bridge_consistency.py`: the KG bridge
checks ``code → ontology`` references (production / test files
referencing ontology terms); this test checks ``ontology → ontology``
references (one TTL file's predicate / object referencing a term
defined in another TTL file).  Catches:

- A material URI removed from ``material_individuals.ttl`` while
  a specimen / bar still references it.
- A bar URI renamed without updating the calibration TTL that
  cites it via ``dyn:hasIncidentBar``.
- A user URI removed from the catalog without scrubbing the
  ``dyn:hasCreatedBy`` references on existing specimens.

The platform's runtime tolerates dangling references via open-
world RDF semantics — the GUI just shows nothing for missing
links — so this test surfaces drift the runtime never complains
about loudly.

Workflow steps:
  1. Load the OntologyManager (full ontology + user_data/individuals).
  2. Build the set of every ``dyn:`` URI that appears as a subject
     in the merged graph — that's the universe of "defined" terms.
  3. For each runtime-critical predicate (hasMaterial, hasIncidentBar,
     hasTransmissionBar, hasStrikerBar, hasCreatedBy, hasSpecimenRole),
     walk every triple and assert the object URI is in the defined-
     subjects set.
  4. Enumerate ALL dyn: orphans (object references not in the
     defined-subjects set) and assert they're a subset of the
     documented baseline.  Runtime-instance URI patterns
     (``DYNML_*``, ``ELASTIC_*``, ``JCPINN_*``) are excluded — those
     legitimately live in ``user_data/specimens/`` which the
     OntologyManager doesn't load by design.
  5. Same regression-guard for dyn: predicates (property URIs
     referenced as triple predicates but not declared with
     ``owl:DatatypeProperty`` / ``owl:ObjectProperty``).

Fixtures used:
  - ``ontology_manager`` (session) — the loaded ontology graph.

Validates that:
- Every ``dyn:hasMaterial`` triple's object resolves to a defined
  Material individual in the graph.
- Every bar-link predicate (``dyn:hasIncidentBar`` /
  ``hasTransmissionBar`` / ``hasStrikerBar``) resolves to a defined
  Bar individual.
- Every ``dyn:hasCreatedBy`` triple resolves to a defined User
  individual.
- Every ``dyn:hasSpecimenRole`` triple resolves to a defined
  SpecimenRole individual.
- The total object-orphan count is within the documented baseline
  (regression guard — new orphans fail loudly; existing ones are
  tolerated authoring debris).
- The total predicate-orphan count is within the documented
  baseline.

What this test proves end-to-end:
The platform's catalog ↔ catalog reference graph is consistent for
the runtime-critical relationships, and accumulated authoring debris
is pinned to a documented baseline so new drift surfaces before it
reaches production.  Catches ontology-rename mistakes that bypass
both the SHACL validator (open-world, doesn't enforce existence)
and the KG bridge consistency test (which only covers code→ontology).
"""

from __future__ import annotations

import re

import pytest
from rdflib import URIRef


DYN_NS = "https://dynamat.utep.edu/ontology#"


# Runtime-critical relationship predicates — these MUST always
# resolve to defined subjects.  A dangling reference in any of these
# means a writer regression or stale catalog reference that the
# runtime would silently mishandle.
CRITICAL_RELATIONSHIPS = (
    "hasMaterial",
    "hasIncidentBar",
    "hasTransmissionBar",
    "hasStrikerBar",
    "hasCreatedBy",
    "hasSpecimenRole",
)


# Runtime-created instance URI patterns the OntologyManager doesn't
# load by design (they live in ``user_data/specimens/``).  Filtered
# out before the orphan check.  Same patterns as the KG bridge
# consistency test for symmetry.
INSTANCE_URI_PATTERNS = (
    re.compile(r"^DYNML_"),       # Specimen / test instances
    re.compile(r"^ELASTIC_"),     # Elastic calibration tests
    re.compile(r"^JCPINN_"),      # JC-PINN calibration runs
    re.compile(r"^Bounds_"),      # JC bounds instances
    re.compile(r"^JCBounds_"),
    re.compile(r"^Ensemble"),     # Ensemble calibration runs
)


# Documented orphan baseline as of 2026-05-20.  These ``dyn:`` URIs
# are referenced somewhere in the loaded TTL tree (as object or
# predicate) but lack a formal subject declaration with an
# ``owl:Class`` / ``owl:DatatypeProperty`` / ``owl:ObjectProperty``
# anchor.  They tolerated today because the platform's runtime uses
# open-world semantics; this baseline pins them so NEW orphans get
# flagged.
#
# Each entry is the local name (everything after the ``#`` in the
# full URI).  Categorised by likely source for the reader:
#   - Classes referenced in SHACL shapes / labels but never declared
#   - Properties used in instance data but missing the owl:*Property
#     declaration
#
# When the platform's ontology pass closes these gaps, drop the
# entry from this baseline; the test will then catch any
# regression that reintroduces a reference.
DOCUMENTED_ORPHAN_OBJECT_LOCAL_NAMES = frozenset({
    # Classes
    "CenteredPulseSeries",
    "CharacterizationGroup",
    "ChecksumAlgorithm",
    "DataQuality",
    "ImagingEquipment",
    "PropertyValue",
    "ProvenanceActivity",
    "TukeyProcessedSeries",
    "ValidationStatus",
    # Properties referenced as objects (sh:path, etc.)
    "hasChecksum",
    "hasConfigurationName",
    "hasConfigurationTemplate",
    "hasConfigurationVersion",
    "hasDataColumn",
    "hasDataPoints",
    "hasDeformationMode",
    "hasFileEncoding",
    "hasFormat",
    "hasIncidentBarLength",
    "hasIncidentStrainGaugeDistance",
    "hasLoadFrame",
    "hasMetalTemperature",
    "hasOptionalColumns",
    "hasProcessingDate",
    "hasPulseShaperDiameter",
    "hasPulseShaperThickness",
    "hasPulseShaping",
    "hasRelativePath",
    "hasRequiredColumns",
    "hasSize",
    "hasSkipRows",
    "hasSpecialNotes",
    "hasStandardColumnNames",
    "hasStrikerLength",
    "hasTestValidity",
    "hasTransmissionBarLength",
    "hasTransmissionStrainGaugeDistance",
    "hasWaveDispersion",
})


DOCUMENTED_ORPHAN_PREDICATE_LOCAL_NAMES = frozenset({
    # Properties used on instance data but missing from the ontology's
    # owl:*Property declarations.  Tolerated by open-world semantics
    # but surface as a documented authoring gap here.  Captured by
    # walking the loaded graph as of 2026-05-20.
    "hasAcceleratingVoltage",
    "hasActivityType",
    "hasAlgorithmType",
    "hasBatchID",
    "hasCameraResolution",
    "hasCreationDate",
    "hasHashLength",
    "hasInstallationDate",
    "hasJC_A",
    "hasJC_B",
    "hasJC_C",
    "hasJC_m",
    "hasJC_n",
    "hasLoadResolution",
    "hasManufacturer",
    "hasMaxLoad",
    "hasMaxMagnification",
    "hasMinValue",
    "hasModelType",
    "hasQualityScore",
    "hasResolution",
    "hasSoftwareType",
    "hasThickness",
    "hasTrapState",
    "hasValidationDate",
    "hasValidationStatus",
})


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def defined_subjects(ontology_manager) -> set[str]:
    """The set of every ``dyn:`` URI that appears as a subject in
    the loaded merged graph — the universe of "defined" terms."""
    g = ontology_manager.graph
    return {
        str(s) for s in g.subjects()
        if isinstance(s, URIRef) and str(s).startswith(DYN_NS)
    }


def _is_runtime_instance(local_name: str) -> bool:
    """Whether the local name matches a runtime-instance URI pattern.

    Those instances legitimately live outside the loaded graph (in
    ``user_data/specimens/``) and aren't expected to resolve here.
    """
    return any(pat.match(local_name) for pat in INSTANCE_URI_PATTERNS)


# ============================================================================
# Step 1-2: sanity — graph loaded with thousands of dyn: subjects
# ============================================================================

class TestGraphSanity:

    def test_dyn_subjects_loaded(self, defined_subjects):
        """The ontology graph must carry hundreds of ``dyn:``
        subjects.  Catches an empty-graph regression (loader silently
        failed) that would make every downstream assertion vacuously
        pass."""
        assert len(defined_subjects) >= 100, (
            f"Only {len(defined_subjects)} dyn: subjects loaded — "
            "ontology loader may have silently failed"
        )


# ============================================================================
# Step 3: critical-relationship integrity (positive assertion)
# ============================================================================

class TestCriticalRelationshipIntegrity:
    """Every triple with a runtime-critical predicate must point
    at a defined subject.  These are the relationships the GUI +
    writers + queries actively traverse — dangling references would
    cause silent misbehaviour."""

    @pytest.mark.parametrize("predicate_local", CRITICAL_RELATIONSHIPS)
    def test_predicate_objects_all_resolve(
        self, ontology_manager, defined_subjects, predicate_local,
    ):
        g = ontology_manager.graph
        predicate = URIRef(f"{DYN_NS}{predicate_local}")
        dangling: list[tuple[str, str]] = []
        for s, _, o in g.triples((None, predicate, None)):
            if not isinstance(o, URIRef):
                continue
            o_str = str(o)
            if not o_str.startswith(DYN_NS):
                continue
            if _is_runtime_instance(o_str.split("#")[-1]):
                continue
            if o_str not in defined_subjects:
                dangling.append(
                    (str(s).split("#")[-1], o_str.split("#")[-1])
                )
        assert dangling == [], (
            f"{len(dangling)} dangling dyn:{predicate_local} reference(s):\n"
            + "\n".join(
                f"  {subj} → {obj}" for subj, obj in dangling[:5]
            )
        )


# ============================================================================
# Step 4: object-orphan baseline regression guard
# ============================================================================

class TestObjectOrphanBaseline:
    """Total object-orphan set must be a subset of the documented
    baseline.  New orphans fail loudly so authoring drift gets
    caught before merge; existing baseline entries are tolerated
    authoring debris."""

    def test_no_new_object_orphans(self, ontology_manager, defined_subjects):
        g = ontology_manager.graph
        actual_orphans: set[str] = set()
        for _, _, o in g:
            if not isinstance(o, URIRef):
                continue
            o_str = str(o)
            if not o_str.startswith(DYN_NS):
                continue
            local = o_str.split("#")[-1]
            if _is_runtime_instance(local):
                continue
            if o_str in defined_subjects:
                continue
            actual_orphans.add(local)

        new_orphans = actual_orphans - DOCUMENTED_ORPHAN_OBJECT_LOCAL_NAMES
        if new_orphans:
            raise AssertionError(
                f"{len(new_orphans)} new object orphan(s) introduced; add "
                "to DOCUMENTED_ORPHAN_OBJECT_LOCAL_NAMES if intentional, "
                "or fix the dangling reference:\n"
                + "\n".join(f"  dyn:{local}" for local in sorted(new_orphans))
            )

    def test_baseline_orphans_actually_dangling(
        self, ontology_manager, defined_subjects,
    ):
        """The baseline must not drift in the OTHER direction either —
        if a baseline orphan starts resolving (someone closed the gap),
        flag it so we can remove it from the baseline."""
        g = ontology_manager.graph
        actual_orphans: set[str] = set()
        for _, _, o in g:
            if not isinstance(o, URIRef):
                continue
            o_str = str(o)
            if not o_str.startswith(DYN_NS):
                continue
            local = o_str.split("#")[-1]
            if _is_runtime_instance(local):
                continue
            if o_str in defined_subjects:
                continue
            actual_orphans.add(local)

        stale_baseline = DOCUMENTED_ORPHAN_OBJECT_LOCAL_NAMES - actual_orphans
        if stale_baseline:
            raise AssertionError(
                f"{len(stale_baseline)} baseline orphan(s) now resolve; "
                "remove from DOCUMENTED_ORPHAN_OBJECT_LOCAL_NAMES:\n"
                + "\n".join(f"  dyn:{local}" for local in sorted(stale_baseline))
            )


# ============================================================================
# Step 5: predicate-orphan baseline regression guard
# ============================================================================

class TestPredicateOrphanBaseline:
    """Properties used as triple predicates but not declared with an
    ``owl:DatatypeProperty`` / ``owl:ObjectProperty`` anchor.  Pin a
    baseline so new authoring drift surfaces."""

    def test_no_new_predicate_orphans(
        self, ontology_manager, defined_subjects,
    ):
        g = ontology_manager.graph
        actual_orphans: set[str] = set()
        for _, p, _ in g:
            if not isinstance(p, URIRef):
                continue
            p_str = str(p)
            if not p_str.startswith(DYN_NS):
                continue
            if p_str in defined_subjects:
                continue
            actual_orphans.add(p_str.split("#")[-1])

        new_orphans = actual_orphans - DOCUMENTED_ORPHAN_PREDICATE_LOCAL_NAMES
        if new_orphans:
            raise AssertionError(
                f"{len(new_orphans)} new predicate orphan(s); add to "
                "DOCUMENTED_ORPHAN_PREDICATE_LOCAL_NAMES if intentional, "
                "or declare the property in class_properties/:\n"
                + "\n".join(f"  dyn:{local}" for local in sorted(new_orphans))
            )

    def test_baseline_predicates_actually_dangling(
        self, ontology_manager, defined_subjects,
    ):
        g = ontology_manager.graph
        actual_orphans: set[str] = set()
        for _, p, _ in g:
            if not isinstance(p, URIRef):
                continue
            p_str = str(p)
            if not p_str.startswith(DYN_NS):
                continue
            if p_str in defined_subjects:
                continue
            actual_orphans.add(p_str.split("#")[-1])

        stale_baseline = (
            DOCUMENTED_ORPHAN_PREDICATE_LOCAL_NAMES - actual_orphans
        )
        if stale_baseline:
            raise AssertionError(
                f"{len(stale_baseline)} baseline predicate orphan(s) now "
                "resolve; remove from DOCUMENTED_ORPHAN_PREDICATE_LOCAL_NAMES:\n"
                + "\n".join(f"  dyn:{local}" for local in sorted(stale_baseline))
            )

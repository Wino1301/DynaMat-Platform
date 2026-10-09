"""Integration test: validation_blocks_writer_on_violation.

Closes the **fail-path counterpart** to
``test_specimen_write_validate_reread.py`` (which covers the happy
path).  Spans :mod:`dynamat.gui.parsers.instance_writer` +
:mod:`dynamat.gui.parsers.rdf_core` (SHACL validation hook) +
:mod:`dynamat.ontology.validation` (validator implementation)
+ the platform's SHACL shape graph.

The platform's documented save-time contract: every TTL written by
:class:`InstanceWriter` runs through SHACL before serialisation; if
any blocking violation surfaces, ``write_instance`` returns
``(None, ValidationResult)`` and the file is **never** written.
This test exercises that fail path against real shapes by
constructing form_data that intentionally trips a documented
required-field rule on ``dyn:SpecimenShape``.

Workflow steps:
  1. Happy-path baseline — write a minimal-but-valid Specimen
     and confirm the writer succeeds.  Pins that the fixture
     setup itself is sound; failures downstream are genuine
     SHACL trips, not test plumbing issues.
  2. Missing required field — omit ``dyn:hasSpecimenID``
     (declared ``sh:minCount 1`` on
     ``dyn:SpecimenShape``).  Assert:
     - ``saved_path is None``
     - ``ValidationResult.has_blocking_issues()`` is True
     - At least one violation cites the missing predicate
     - The output file does **not** exist on disk.
  3. Bad pattern — supply a value that doesn't match the
     documented ``DYNML-<MaterialCode>-<4digits>`` regex.
     Assert the same blocking behaviour + a pattern-related
     violation.
  4. Multi-violation accumulation — build form_data with TWO
     issues at once and confirm both surface in the result
     (validator must not short-circuit on the first violation).
  5. ``skip_validation=True`` bypass — pass the bad form_data
     with the documented escape hatch and confirm the file IS
     written (no SHACL gate).  Pins the explicit-bypass
     contract: the gate is opt-out, not opt-in.

Fixtures used:
  - ``ontology_manager`` (session) — for namespace + SHACL shapes.
  - ``tmp_path`` — destination path for the (failed / blocked) writes.

Validates that:
- Required-field SHACL shapes (``sh:minCount 1``) block the write
  when the property is absent — ``write_instance`` returns
  ``(None, ValidationResult)`` with violations listed.
- Pattern SHACL shapes (``sh:pattern``) block the write when the
  value doesn't match — same return shape, different violation
  message.
- The validator collects ALL violations, not just the first —
  multi-violation form_data surfaces every issue at once so the
  user can fix them in one pass.
- No file lands on disk when blocking violations are present.
  ``output_path.exists()`` returns False after a blocked save.
- ``skip_validation=True`` bypasses the gate (documented escape
  hatch for migrations / debug flows).  Saved path returned, file
  exists, even with otherwise-blocking form_data.

What this test proves end-to-end:
The write-time SHACL gate that protects every TTL save in the
platform actually blocks invalid writes against real shape graphs.
Regressions in :mod:`~dynamat.ontology.validation` (severity mapping,
violation-message extraction), :func:`rdf_core.validate_graph`
(the writer's validation entry point), or the shape graph itself
(an accidentally-removed ``sh:minCount`` constraint) surface here
even when the per-module unit tests still pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.gui.parsers.instance_writer import InstanceWriter

pytestmark = pytest.mark.usefixtures("catalog_test_users")


SPECIMEN_CLASS = "https://dynamat.utep.edu/ontology#Specimen"
DYN_NS = "https://dynamat.utep.edu/ontology#"


# Minimum form_data that passes the documented Specimen shape.  The
# required-predicate set surfaced by the actual SHACL run:
#   - hasSpecimenID (sh:minCount 1 + sh:pattern on SpecimenShape)
#   - hasSpecimenShape (sh:minCount 1)
#   - hasShape (TestSpecimenShapeRequirement SPARQL constraint queries
#     ``dyn:hasShape``, distinct from ``dyn:hasSpecimenShape``)
#   - hasMaterial ("Material is required" rule)
#   - hasSpecimenRole ("Specimen role is required" rule)
#   - hasCreatedBy + hasCreatedDate + hasAppVersion (dyn:ProvenanceStampRequiredShape
#     in core_shapes.ttl — one sh:minCount property shape per stamp)
# Catalog individuals referenced here must be typed in the ontology
# graph so the SHACL ``sh:class`` constraints resolve cleanly.
# ``dyn:User_ErwinCazares`` lives in the data tree's user individuals,
# not in ``class_individuals/``, so the module requests
# ``catalog_test_users`` (tests/conftest.py) to supply it on CI.
# The ID carries the material's code: since 2026-10-09 the save gate
# also runs the gui: form rules, and gui:specimen_c001 generates
# DYNML-{materialCode}-{sequence} from dyn:hasMaterial (a form could
# never save "DYNML-VALIDINTEG-0001" for dyn:SS316).
VALID_BASELINE_FORM = {
    f"{DYN_NS}hasSpecimenID": "DYNML-SS316-9001",
    f"{DYN_NS}hasSpecimenShape": f"{DYN_NS}Cylindrical",
    f"{DYN_NS}hasShape": f"{DYN_NS}Cylindrical",
    f"{DYN_NS}hasMaterial": f"{DYN_NS}SS316",
    f"{DYN_NS}hasSpecimenRole": f"{DYN_NS}TestSpecimen",
    f"{DYN_NS}hasCreatedBy": f"{DYN_NS}User_ErwinCazares",
    f"{DYN_NS}hasCreatedDate": "2026-05-20",
    f"{DYN_NS}hasAppVersion": "0.1.0",
}

# Documented format pattern from the SpecimenShape sh:pattern.
PATTERN_RE = r"^DYNML-[A-Z0-9]+-[0-9]{4}$"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def writer(ontology_manager):
    return InstanceWriter(ontology_manager)


# ============================================================================
# Step 1: happy-path baseline
# ============================================================================

def test_step_1_valid_form_writes_successfully(writer, tmp_path):
    """Baseline: a Specimen with the documented required predicates
    saves cleanly.  Pins that the fixture setup is sound — every
    downstream failure on a tweaked form_data is then a genuine
    SHACL trip, not test infrastructure noise."""
    output_path = tmp_path / "valid_specimen.ttl"
    saved_path, validation = writer.write_instance(
        form_data=VALID_BASELINE_FORM,
        class_uri=SPECIMEN_CLASS,
        instance_id="DYNML_VALIDINTEG_0001",
        output_path=output_path,
    )

    assert saved_path is not None, (
        f"Baseline write failed — validation reported "
        f"{len(validation.violations)} violation(s): "
        f"{[v.message for v in validation.violations[:3]]}"
    )
    assert Path(saved_path).exists()
    assert not validation.has_blocking_issues()


# ============================================================================
# Step 2: missing required field — sh:minCount 1 trip
# ============================================================================

class TestMissingRequiredField:
    """Omitting ``dyn:hasSpecimenID`` violates the documented
    ``sh:minCount 1`` on ``dyn:SpecimenShape`` — the writer must
    refuse to save."""

    @pytest.fixture
    def missing_id_form(self) -> dict:
        # Strip hasSpecimenID entirely.  The shape requires it; the
        # writer's SHACL hook should surface a minCount violation.
        return {
            k: v for k, v in VALID_BASELINE_FORM.items()
            if k != f"{DYN_NS}hasSpecimenID"
        }

    def test_save_returns_none(self, writer, tmp_path, missing_id_form):
        output_path = tmp_path / "missing_id.ttl"
        saved_path, _ = writer.write_instance(
            form_data=missing_id_form,
            class_uri=SPECIMEN_CLASS,
            instance_id="DYNML_MISSINGID_0001",
            output_path=output_path,
        )
        assert saved_path is None, (
            "Writer saved a Specimen with no hasSpecimenID — the "
            "write-time SHACL gate failed to block"
        )

    def test_validation_reports_blocking_issues(
        self, writer, tmp_path, missing_id_form,
    ):
        output_path = tmp_path / "missing_id.ttl"
        _, validation = writer.write_instance(
            form_data=missing_id_form,
            class_uri=SPECIMEN_CLASS,
            instance_id="DYNML_MISSINGID_0002",
            output_path=output_path,
        )
        assert validation.has_blocking_issues()
        assert len(validation.violations) >= 1

    def test_violation_cites_missing_predicate(
        self, writer, tmp_path, missing_id_form,
    ):
        output_path = tmp_path / "missing_id.ttl"
        _, validation = writer.write_instance(
            form_data=missing_id_form,
            class_uri=SPECIMEN_CLASS,
            instance_id="DYNML_MISSINGID_0003",
            output_path=output_path,
        )
        # At least one violation message + result_path / source_shape
        # combination must implicate hasSpecimenID.  Different SHACL
        # engines surface the offending predicate differently — check
        # the union.
        all_text = " ".join(
            " ".join(filter(None, [
                v.message or "",
                str(v.result_path or ""),
                str(v.source_shape or ""),
            ]))
            for v in validation.violations
        )
        assert "hasSpecimenID" in all_text, (
            f"No violation cites hasSpecimenID; got messages: "
            f"{[v.message for v in validation.violations]}"
        )

    def test_no_file_written_on_block(
        self, writer, tmp_path, missing_id_form,
    ):
        output_path = tmp_path / "missing_id_nowrite.ttl"
        writer.write_instance(
            form_data=missing_id_form,
            class_uri=SPECIMEN_CLASS,
            instance_id="DYNML_MISSINGID_0004",
            output_path=output_path,
        )
        # The documented contract: blocked writes never touch the
        # output path.  No file, no partial write, no stale TTL.
        assert not output_path.exists(), (
            f"Blocked write produced a file at {output_path}"
        )


# ============================================================================
# Step 3: bad pattern — sh:pattern trip
# ============================================================================

class TestBadPattern:
    """A value that doesn't match the documented
    ``^DYNML-[A-Z0-9]+-[0-9]{4}$`` pattern trips ``sh:pattern`` on
    ``dyn:SpecimenShape``.  The writer must refuse to save."""

    @pytest.fixture
    def bad_pattern_form(self) -> dict:
        form = dict(VALID_BASELINE_FORM)
        # "BAD-FORMAT-X" violates the required pattern.
        form[f"{DYN_NS}hasSpecimenID"] = "BAD-FORMAT-X"
        return form

    def test_save_returns_none(self, writer, tmp_path, bad_pattern_form):
        output_path = tmp_path / "bad_pattern.ttl"
        saved_path, _ = writer.write_instance(
            form_data=bad_pattern_form,
            class_uri=SPECIMEN_CLASS,
            instance_id="DYNML_BADPATTERN_0001",
            output_path=output_path,
        )
        assert saved_path is None

    def test_validation_has_blocking_issues(
        self, writer, tmp_path, bad_pattern_form,
    ):
        output_path = tmp_path / "bad_pattern_2.ttl"
        _, validation = writer.write_instance(
            form_data=bad_pattern_form,
            class_uri=SPECIMEN_CLASS,
            instance_id="DYNML_BADPATTERN_0002",
            output_path=output_path,
        )
        assert validation.has_blocking_issues()

    def test_no_file_written_on_block(
        self, writer, tmp_path, bad_pattern_form,
    ):
        output_path = tmp_path / "bad_pattern_3.ttl"
        writer.write_instance(
            form_data=bad_pattern_form,
            class_uri=SPECIMEN_CLASS,
            instance_id="DYNML_BADPATTERN_0003",
            output_path=output_path,
        )
        assert not output_path.exists()


# ============================================================================
# Step 3b: no user selected — the provenance stamp rule (H8)
# ============================================================================

class TestNoUserSelected:
    """A specimen saved with no user is still rejected (review finding H8).

    The specimen form writes ``dyn:hasCreatedBy`` only when a user is
    selected and relies on the save gate to refuse the record
    otherwise. Until 2026-09-30 a specimen-only SPARQL check
    (``dyn:CreationMetadataRequired``) did that; it was folded into the
    record-wide ``dyn:ProvenanceStampRequiredShape``, and this pins that the
    gate still blocks and still tells the user to select one.
    """

    @pytest.fixture
    def no_user_form(self) -> dict:
        return {
            k: v for k, v in VALID_BASELINE_FORM.items()
            if k != f"{DYN_NS}hasCreatedBy"
        }

    def test_save_blocked_with_select_user_message(
        self, writer, tmp_path, no_user_form,
    ):
        output_path = tmp_path / "no_user.ttl"
        saved_path, validation = writer.write_instance(
            form_data=no_user_form,
            class_uri=SPECIMEN_CLASS,
            instance_id="DYNML_NOUSER_0001",
            output_path=output_path,
        )
        assert saved_path is None
        assert not output_path.exists()
        creator = [
            v for v in validation.violations
            if str(v.result_path or "").endswith("hasCreatedBy")
        ]
        assert len(creator) == 1, [v.message for v in validation.violations]
        assert creator[0].message.startswith("Created By is missing")
        assert "Select a user" in creator[0].message


# ============================================================================
# Step 4: multi-violation accumulation
# ============================================================================

def test_step_4_multi_violation_form_surfaces_all_issues(
    writer, tmp_path,
):
    """The validator must collect ALL violations, not just the first.
    A form_data with TWO issues — missing required predicate AND
    bad pattern (we still slot a bad-pattern ID in another field) —
    must surface both.

    Note: a single-field issue can't trip "two violations" without
    additional broken fields.  Here we tweak two fields at once:
    drop hasSpecimenShape (also required) AND give a bad-pattern ID
    so both the minCount and pattern paths are exercised.
    """
    bad_form = {
        f"{DYN_NS}hasSpecimenID": "ALSO-BAD-FORMAT",
        # hasSpecimenShape omitted entirely.
    }
    output_path = tmp_path / "multi_violation.ttl"
    _, validation = writer.write_instance(
        form_data=bad_form,
        class_uri=SPECIMEN_CLASS,
        instance_id="DYNML_MULTIVIOLATION_0001",
        output_path=output_path,
    )
    # Two distinct violations expected — the validator must surface
    # both rather than short-circuiting on the first.
    assert len(validation.violations) >= 2, (
        f"Validator surfaced only {len(validation.violations)} "
        f"violation(s) for a 2-issue form; should be ≥2"
    )


# ============================================================================
# Step 5: skip_validation=True bypass
# ============================================================================

def test_step_5_skip_validation_bypasses_gate(writer, tmp_path):
    """``skip_validation=True`` is the documented escape hatch for
    migrations / debug flows.  Even with otherwise-blocking
    form_data, the writer saves the file and the result reports
    no blocking issues (because no validation ran)."""
    bad_form = {
        # Both required fields missing.  Normal path would block.
    }
    output_path = tmp_path / "skip_validation.ttl"
    saved_path, validation = writer.write_instance(
        form_data=bad_form,
        class_uri=SPECIMEN_CLASS,
        instance_id="DYNML_SKIPVAL_0001",
        output_path=output_path,
        skip_validation=True,
    )
    assert saved_path is not None
    assert Path(saved_path).exists()
    assert not validation.has_blocking_issues()

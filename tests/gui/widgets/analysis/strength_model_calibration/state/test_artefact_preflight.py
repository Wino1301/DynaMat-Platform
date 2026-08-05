"""Tests for ...strength_model_calibration.state._artefact_preflight.

Two pre-export guards.

:func:`missing_tabulated_export` reads wizard state only: a pinned
``dyn:hasForwardCheckpoint`` with an empty ``state.forward_predictions``
means the activity card will name a checkpoint whose tabulated curves
were silently dropped (run ZAPINN_SS316_001, 2026-08-03 — the user
switched the checkpoint combo after computing, which clears the cache
by design, then exported).  A run that never computed a sweep carries
no pin and must not be flagged.

:func:`verify_staged_artefacts` is the pre-SHACL guard: the staged
``<run>_calibration_activity.ttl`` must describe the staged
``checkpoint_final.pt``.  SHACL checks the graph is well formed and has
no way to see that the architecture block disagrees with the ``.pt``
beside it — run 014 shipped exactly that drift, and every downstream
reader (Fork, Continue, the reproducibility record) trusted the card.

Folders here are built per-test: a hand-written minimal TTL plus a real
``torch.save`` dict, so the round trip through rdflib and torch is
exercised rather than stubbed.

Validates that:
- An agreeing card / checkpoint pair reports no discrepancies, on both
  the pure-separable (``"none"`` == ``None``) and coupled
  (``"16,16"`` == ``(16, 16)``) paths.
- A differing ``dyn:hasCouplingDims`` / ``dyn:hasBranchDims`` is
  reported, naming both sides.
- A **missing** ``dyn:hasCouplingDims`` while the checkpoint carries
  the key is reported — the 014 bug class, which a value comparison
  alone would miss.
- ``dyn:hasActivation`` is compared leniently across the
  ``dyn:Activation_Tanh`` / ``"tanh"`` representation gap.
- Every failure mode degrades to a discrepancy string and never raises:
  missing directory, missing card, missing checkpoint, unparseable TTL,
  and a ``.pt`` that isn't a torch archive.
- A pinned ``dyn:hasForwardCheckpoint`` with empty predictions returns
  the tag; a pin with predictions, and no pin at all, return ``None``.

The staged-artefact classes need a real ``torch.save`` round trip and
carry a skip marker; the wizard-state predicate is pure and runs
regardless.
"""

from __future__ import annotations

import pytest

try:  # torch is only needed by the staged-artefact half of this module
    import torch
except ImportError:  # pragma: no cover - exercised only without torch
    torch = None

_needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")

pytest.importorskip("rdflib")

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (  # noqa: E402
    DYN_NS,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state import (  # noqa: E402
    _artefact_preflight as preflight,
)

RUN_NAME = "PINN_SS316_018"

_CHECKPOINT_KEY = f"{DYN_NS}hasForwardCheckpoint"

_TTL_TEMPLATE = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:{run}_CalibActivity a dyn:JCCalibrationActivity ;
    dyn:hasHyperparameterConfig [ a dyn:PINNHyperparameterConfig ;
{lines} ] .
"""


def _write_card(directory, *, coupling="none", branch="16,16",
                activation="dyn:Activation_Tanh", extra=()):
    """Write a minimal activity card with the architecture block."""
    lines = []
    if activation is not None:
        lines.append(f"        dyn:hasActivation {activation}")
    if branch is not None:
        lines.append(f'        dyn:hasBranchDims "{branch}"^^xsd:string')
    if coupling is not None:
        lines.append(f'        dyn:hasCouplingDims "{coupling}"^^xsd:string')
    lines.extend(f"        {line}" for line in extra)
    path = directory / f"{RUN_NAME}_calibration_activity.ttl"
    path.write_text(
        _TTL_TEMPLATE.format(run=RUN_NAME, lines=" ;\n".join(lines)),
        encoding="utf-8",
    )
    return path


def _write_checkpoint(directory, **payload):
    """Write a checkpoint dict carrying the architecture keys."""
    base = {
        "epoch": 19999,
        "branch_dims": (16, 16),
        "coupling_dims": None,
        "activation": "tanh",
        "output_activation": "softplus",
        "edot_ref": 2000.0,
    }
    base.update(payload)
    path = directory / "checkpoint_final.pt"
    torch.save(base, path)
    return path


# ============================================================================
# Agreeing pairs
# ============================================================================

class TestMatch:

    pytestmark = _needs_torch

    def test_pure_separable_card_matches_a_none_checkpoint(self, tmp_path):
        _write_card(tmp_path, coupling="none")
        _write_checkpoint(tmp_path, coupling_dims=None)
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

    def test_coupled_card_matches_a_tuple_checkpoint(self, tmp_path):
        _write_card(tmp_path, coupling="16,16")
        _write_checkpoint(tmp_path, coupling_dims=(16, 16))
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

    def test_list_valued_checkpoint_dims_normalise_to_the_card(self, tmp_path):
        # torch.save round-trips tuples, but older checkpoints stored
        # lists; both must read as the same architecture.
        _write_card(tmp_path, branch="32,32", coupling="none")
        _write_checkpoint(tmp_path, branch_dims=[32, 32], coupling_dims=None)
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

    def test_prefixed_checkpoint_name_resolves(self, tmp_path):
        _write_card(tmp_path)
        path = _write_checkpoint(tmp_path)
        path.rename(tmp_path / f"{RUN_NAME}_checkpoint_final.pt")
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []


# ============================================================================
# Disagreeing pairs
# ============================================================================

class TestMismatch:

    pytestmark = _needs_torch

    def test_coupling_dims_value_mismatch_is_reported(self, tmp_path):
        _write_card(tmp_path, coupling="16,16")
        _write_checkpoint(tmp_path, coupling_dims=None)
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert len(issues) == 1
        assert "hasCouplingDims mismatch" in issues[0]
        assert "16,16" in issues[0] and "none" in issues[0]

    def test_branch_dims_value_mismatch_is_reported(self, tmp_path):
        _write_card(tmp_path, branch="16,16")
        _write_checkpoint(tmp_path, branch_dims=(32, 32))
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert any("hasBranchDims mismatch" in i for i in issues)

    def test_activation_mismatch_survives_the_uri_representation_gap(
        self, tmp_path,
    ):
        _write_card(tmp_path, activation="dyn:Activation_SiLU")
        _write_checkpoint(tmp_path, activation="tanh")
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert any("hasActivation mismatch" in i for i in issues)

    def test_matching_activation_across_representations_is_silent(self, tmp_path):
        _write_card(tmp_path, activation="dyn:Activation_Tanh")
        _write_checkpoint(tmp_path, activation="tanh")
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []


# ============================================================================
# The run-014 bug class: the predicate is simply absent
# ============================================================================

class TestMissingProperty:

    pytestmark = _needs_torch

    def test_absent_coupling_dims_with_a_checkpoint_key_is_a_discrepancy(
        self, tmp_path,
    ):
        _write_card(tmp_path, coupling=None)
        _write_checkpoint(tmp_path, coupling_dims=None)
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert len(issues) == 1
        assert "missing dyn:hasCouplingDims" in issues[0]

    def test_absent_branch_dims_with_a_checkpoint_key_is_a_discrepancy(
        self, tmp_path,
    ):
        _write_card(tmp_path, branch=None)
        _write_checkpoint(tmp_path)
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert any("missing dyn:hasBranchDims" in i for i in issues)

    def test_card_value_without_a_checkpoint_key_is_a_discrepancy(self, tmp_path):
        _write_card(tmp_path, coupling="16,16")
        payload = {
            "epoch": 1, "branch_dims": (16, 16), "activation": "tanh",
        }
        torch.save(payload, tmp_path / "checkpoint_final.pt")
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert any("no coupling_dims key" in i for i in issues)


# ============================================================================
# Degradation — never raises
# ============================================================================

class TestDegradation:

    pytestmark = _needs_torch

    def test_missing_directory(self, tmp_path):
        issues = preflight.verify_staged_artefacts(tmp_path / "nope", RUN_NAME)
        assert len(issues) == 1
        assert "does not exist" in issues[0]

    def test_missing_activity_card(self, tmp_path):
        _write_checkpoint(tmp_path)
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert len(issues) == 1
        assert "calibration_activity.ttl" in issues[0]

    def test_missing_checkpoint(self, tmp_path):
        _write_card(tmp_path)
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert len(issues) == 1
        assert "checkpoint_final.pt" in issues[0]

    def test_unparseable_ttl(self, tmp_path):
        (tmp_path / f"{RUN_NAME}_calibration_activity.ttl").write_text(
            "this is not turtle {{{", encoding="utf-8",
        )
        _write_checkpoint(tmp_path)
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert len(issues) == 1
        assert "Could not parse" in issues[0]

    def test_unreadable_checkpoint(self, tmp_path):
        _write_card(tmp_path)
        (tmp_path / "checkpoint_final.pt").write_bytes(b"not a torch archive")
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert len(issues) == 1
        assert "Could not read" in issues[0]

    def test_checkpoint_that_is_not_a_dict(self, tmp_path):
        _write_card(tmp_path)
        torch.save([1, 2, 3], tmp_path / "checkpoint_final.pt")
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert len(issues) == 1
        assert "not a checkpoint dict" in issues[0]


# ============================================================================
# Wizard-state guard: pinned checkpoint vs. cached predictions
# ============================================================================

class TestMissingTabulatedExport:
    """Pure predicate — no staged files, no torch."""

    def test_pin_without_predictions_returns_the_tag(self):
        assert preflight.missing_tabulated_export(
            {_CHECKPOINT_KEY: "phase3_start"}, {},
        ) == "phase3_start"

    def test_pin_with_none_predictions_returns_the_tag(self):
        # _on_checkpoint_changed sets the attribute back to None, not {}.
        assert preflight.missing_tabulated_export(
            {_CHECKPOINT_KEY: "phase3_start"}, None,
        ) == "phase3_start"

    def test_pin_with_predictions_is_silent(self):
        assert preflight.missing_tabulated_export(
            {_CHECKPOINT_KEY: "phase3_start"}, {1000: object()},
        ) is None

    def test_no_pin_and_no_predictions_is_silent(self):
        # A run that never opened the Forward Predictions page: the card
        # makes no claim, so a metadata-only export is not a conflict.
        assert preflight.missing_tabulated_export(
            {f"{DYN_NS}hasForwardEvalPoints": 200}, {},
        ) is None

    def test_no_pin_with_predictions_is_silent(self):
        assert preflight.missing_tabulated_export(
            {}, {1000: object()},
        ) is None

    def test_absent_form_data_is_silent(self):
        assert preflight.missing_tabulated_export(None, None) is None

    def test_empty_pin_value_is_not_a_pin(self):
        # The TTL writer skips empty values, so nothing would reach the
        # card to contradict the missing curves.
        assert preflight.missing_tabulated_export(
            {_CHECKPOINT_KEY: ""}, {},
        ) is None

    def test_non_string_tag_is_stringified(self):
        assert preflight.missing_tabulated_export(
            {_CHECKPOINT_KEY: 3}, {},
        ) == "3"


# ============================================================================
# Export-snapshot head verification
# ============================================================================

@_needs_torch
class TestSnapshotParams:
    """Card head values must describe the export-snapshot checkpoint.

    The run-058/059 failure mode: a ``best_clean`` surrogate shipped
    beside a card whose head was the final epoch's (C 0.0202 on the
    card, 0.0252 in the exported network).  ``dyn:hasExportSnapshot``
    names the stage the card claims to describe;
    :func:`verify_staged_artefacts` compares the staged JSON card's
    ``jc_params`` against that stage checkpoint's payload.
    """

    _FINAL_PARAMS = {"A": 599.5, "B": 1491.4, "n": 0.737, "C": 0.0202, "m": 1.0}
    _CLEAN_PARAMS = {"A": 584.1, "B": 1443.6, "n": 0.693, "C": 0.0252, "m": 1.0}

    def _write_json(self, directory, params):
        import json
        path = directory / f"{RUN_NAME}_training_card.json"
        path.write_text(json.dumps({"jc_params": params}), encoding="utf-8")
        return path

    def _write_stage_checkpoint(self, directory, stage, params):
        path = directory / f"checkpoint_{stage}.pt"
        torch.save({"epoch": 1, "jc_params": params}, path)
        return path

    def test_default_stage_agreeing_json_is_silent(self, tmp_path):
        # No hasExportSnapshot triple → stage defaults to "final".
        _write_card(tmp_path)
        _write_checkpoint(tmp_path, jc_params=self._FINAL_PARAMS)
        self._write_json(tmp_path, self._FINAL_PARAMS)
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

    def test_pinned_stage_agreeing_json_is_silent(self, tmp_path):
        _write_card(tmp_path, extra=(
            'dyn:hasExportSnapshot "best_clean"^^xsd:string',
        ))
        _write_checkpoint(tmp_path)
        self._write_stage_checkpoint(tmp_path, "best_clean", self._CLEAN_PARAMS)
        self._write_json(tmp_path, self._CLEAN_PARAMS)
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

    def test_head_drift_against_pinned_stage_is_reported(self, tmp_path):
        # The 058 split: card carries the final head while the export
        # claims best_clean.
        _write_card(tmp_path, extra=(
            'dyn:hasExportSnapshot "best_clean"^^xsd:string',
        ))
        _write_checkpoint(tmp_path)
        self._write_stage_checkpoint(tmp_path, "best_clean", self._CLEAN_PARAMS)
        self._write_json(tmp_path, self._FINAL_PARAMS)
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert any("best_clean" in i and "'C'" in i for i in issues)

    def test_pinned_stage_without_its_checkpoint_is_reported(self, tmp_path):
        _write_card(tmp_path, extra=(
            'dyn:hasExportSnapshot "best_clean"^^xsd:string',
        ))
        _write_checkpoint(tmp_path)
        self._write_json(tmp_path, self._CLEAN_PARAMS)
        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert any("checkpoint_best_clean.pt" in i for i in issues)

    def test_missing_json_card_is_silent(self, tmp_path):
        # SimplifiedFit trees / pre-JSON runs make no head claim here.
        _write_card(tmp_path)
        _write_checkpoint(tmp_path, jc_params=self._FINAL_PARAMS)
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

    def test_checkpoint_without_jc_params_is_silent(self, tmp_path):
        # Pre-payload checkpoints: nothing to compare against.
        _write_card(tmp_path)
        _write_checkpoint(tmp_path)
        self._write_json(tmp_path, self._FINAL_PARAMS)
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

    def test_float32_noise_is_within_tolerance(self, tmp_path):
        import numpy as np
        noisy = {
            k: float(np.float32(v)) for k, v in self._FINAL_PARAMS.items()
        }
        _write_card(tmp_path)
        _write_checkpoint(tmp_path, jc_params=self._FINAL_PARAMS)
        self._write_json(tmp_path, noisy)
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

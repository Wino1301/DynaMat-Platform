"""Tests for ...strength_model_calibration.state._artefact_preflight.

Three pre-export guards.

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

:func:`verify_staged_artefacts` also dispatches an **ensemble** branch
when the root carries no checkpoint but seed folders do.  Before it
existed the root-checkpoint rule reported *"No checkpoint_final.pt"*
against every ensemble ever attempted and blocked the export before
SHACL — which is why both ``ensemble/`` trees on disk were empty.
``TestEnsemble`` pins that branch: a consistent ensemble passes, each
seed is checked as a complete single-seed run with its issues
attributed by folder name, the ensemble card's ``consensus_params``
must be the median of the seed heads, seeds that fell back to
``final`` are checked against their own declared stage rather than
flagged, and a folder without a checkpoint never masquerades as a
seed.

:func:`mixed_snapshot_seeds` is the third guard — confirm-only, pure
wizard state: an ensemble whose seeds do not all describe the
requested stage (``best_clean`` is a latch, so this is normal) must be
reported rather than shipped silently.

The staged-artefact classes need a real ``torch.save`` round trip and
carry a skip marker; the wizard-state predicates are pure and run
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


# ============================================================================
# Ensemble layout
# ============================================================================

class TestEnsemble:
    """The ensemble branch — the reason every ensemble export was blocked.

    An ensemble's staged root holds only the ensemble cards and
    ``ensemble_summary/``; every ``.pt`` lives in a per-seed folder.
    The root-checkpoint rule therefore reported "No checkpoint_final.pt"
    against every ensemble ever attempted, aborting before SHACL — which
    is why both ``ensemble/`` trees on disk were empty.
    """

    pytestmark = _needs_torch

    _HEADS = (
        {"A": 580.0, "B": 1400.0, "n": 0.64, "C": 0.035, "m": 1.0},
        {"A": 600.0, "B": 1500.0, "n": 0.70, "C": 0.036, "m": 1.0},
        {"A": 590.0, "B": 1450.0, "n": 0.67, "C": 0.0355, "m": 1.0},
    )

    def _seed(self, root, name, head, *, stage="final"):
        """Build one complete single-seed run folder inside ``root``."""
        import json

        seed_dir = root / name
        seed_dir.mkdir(parents=True, exist_ok=True)
        # Cards carry the seed folder's own name as prefix — exactly
        # what _finalize_ensemble_export lays down.
        lines = [
            "        dyn:hasActivation dyn:Activation_Tanh",
            '        dyn:hasBranchDims "16,16"^^xsd:string',
            '        dyn:hasCouplingDims "none"^^xsd:string',
            '        dyn:hasExportSnapshot "' + stage + '"^^xsd:string',
        ]
        (seed_dir / (name + "_calibration_activity.ttl")).write_text(
            _TTL_TEMPLATE.format(run=name, lines=" ;\n".join(lines)),
            encoding="utf-8",
        )
        payload = {
            "epoch": 18150,
            "branch_dims": (16, 16),
            "coupling_dims": None,
            "activation": "tanh",
            "edot_ref": 2000.0,
            "jc_params": head,
        }
        torch.save(payload, seed_dir / (name + "_checkpoint_final.pt"))
        if stage != "final":
            torch.save(
                payload, seed_dir / (name + "_checkpoint_" + stage + ".pt"),
            )
        (seed_dir / (name + "_training_card.json")).write_text(
            json.dumps({"jc_params": head, "export_snapshot": stage}),
            encoding="utf-8",
        )
        return seed_dir

    def _median_consensus(self, heads):
        import statistics
        return {
            name: statistics.median([h[name] for h in heads])
            for name in heads[0]
        }

    def _ensemble_root(self, tmp_path, heads, *, consensus=None, stage="final"):
        """Build the ensemble root (cards only — seeds live elsewhere)."""
        import json

        ens = tmp_path / RUN_NAME
        ens.mkdir(parents=True, exist_ok=True)
        _write_card(
            ens,
            extra=('dyn:hasExportSnapshot "' + stage + '"^^xsd:string',),
        )
        if consensus is None:
            consensus = self._median_consensus(heads)
        (ens / (RUN_NAME + "_training_card.json")).write_text(
            json.dumps({"consensus_params": consensus}), encoding="utf-8",
        )
        return ens

    def _ensemble(self, tmp_path, *, consensus=None, stage="final"):
        """Ensemble root + three sibling seed folders (finalized layout)."""
        heads = list(self._HEADS)
        seeds = [
            self._seed(
                tmp_path / "single_seed", "PINN_SS316_%03d" % (i + 1), head,
                stage=stage,
            )
            for i, head in enumerate(heads)
        ]
        ens = self._ensemble_root(
            tmp_path, heads, consensus=consensus, stage=stage,
        )
        return ens, seeds

    def test_consistent_ensemble_passes(self, tmp_path):
        """The regression this whole branch exists for: no longer blocked."""
        ens, seeds = self._ensemble(tmp_path)
        assert preflight.verify_staged_artefacts(
            ens, RUN_NAME, seed_dirs=seeds,
        ) == []

    def test_without_seed_dirs_the_old_block_still_fires(self, tmp_path):
        """A finalized ensemble's seeds are elsewhere — they must be passed.

        Nothing under the ensemble folder matches ``seed_NN/``, so
        discovery finds no members and the root-checkpoint message is
        the honest answer.
        """
        ens, _seeds = self._ensemble(tmp_path)
        issues = preflight.verify_staged_artefacts(ens, RUN_NAME)
        assert any("checkpoint_final.pt" in i for i in issues)

    def test_staged_layout_discovers_seed_subfolders(self, tmp_path):
        """A fresh run's ``seed_NN/`` members need no explicit list."""
        heads = list(self._HEADS)
        ens = self._ensemble_root(tmp_path, heads)
        for i, head in enumerate(heads):
            self._seed(ens, "seed_%02d" % (i + 1), head)
        assert preflight.verify_staged_artefacts(ens, RUN_NAME) == []

    def test_drifted_consensus_is_reported(self, tmp_path):
        """Consensus from a different set of heads than the seeds carry.

        This is the ensemble-scale form of the 058/059 split: an
        ensemble card summarising one derivation while its members
        describe another.
        """
        ens, seeds = self._ensemble(
            tmp_path,
            consensus={"A": 999.0, "B": 1450.0, "n": 0.67,
                       "C": 0.0355, "m": 1.0},
        )
        issues = preflight.verify_staged_artefacts(
            ens, RUN_NAME, seed_dirs=seeds,
        )
        assert len(issues) == 1
        assert "consensus 'A'" in issues[0]
        assert "999" in issues[0] and "590" in issues[0]

    # ------------------------------------------------------------------
    # Stage-filtered aggregation subset
    # ------------------------------------------------------------------
    #
    # ``best_clean`` is a latch, so a seed that never produced a
    # rate-monotone probe falls back to ``final`` and the writer drops
    # it from the consensus median/IQR.  A check that medianed all N
    # therefore fired on every correctly-built mixed-stage ensemble —
    # only ``A`` varies across these heads, so the two medians differ
    # in exactly one parameter and the assertions stay crisp.

    _MIXED_HEADS = (
        (580.0, "best_clean"),
        (590.0, "best_clean"),
        (600.0, "best_clean"),
        (400.0, "final"),
        (410.0, "final"),
    )

    def _mixed_head(self, A):
        return {"A": A, "B": 1450.0, "n": 0.67, "C": 0.0355, "m": 1.0}

    def _mixed_ensemble(self, tmp_path, *, consensus, aggregated):
        """Five seeds, three latched — root card records the subset."""
        import json

        seeds = [
            self._seed(
                tmp_path / "single_seed", "PINN_SS316_%03d" % (i + 1),
                self._mixed_head(A), stage=stage,
            )
            for i, (A, stage) in enumerate(self._MIXED_HEADS)
        ]
        ens = tmp_path / RUN_NAME
        ens.mkdir(parents=True, exist_ok=True)
        _write_card(
            ens, extra=('dyn:hasExportSnapshot "best_clean"^^xsd:string',),
        )
        (ens / (RUN_NAME + "_training_card.json")).write_text(
            json.dumps({
                "consensus_params": consensus,
                "requested_snapshot": "best_clean",
                "aggregated_seed_indices": aggregated,
            }),
            encoding="utf-8",
        )
        return ens, seeds

    def test_consensus_over_the_latched_seeds_only_passes(self, tmp_path):
        """The false positive that pushed users into rebuilding at 'final'."""
        ens, seeds = self._mixed_ensemble(
            tmp_path,
            consensus=self._mixed_head(590.0),   # median of 580/590/600
            aggregated=[0, 1, 2],
        )
        assert preflight.verify_staged_artefacts(
            ens, RUN_NAME, seed_dirs=seeds,
        ) == []

    def test_consensus_over_every_seed_is_still_reported(self, tmp_path):
        """The check must keep biting: a card that ignored its own subset."""
        ens, seeds = self._mixed_ensemble(
            tmp_path,
            consensus=self._mixed_head(580.0),   # median of all five
            aggregated=[0, 1, 2],
        )
        issues = preflight.verify_staged_artefacts(
            ens, RUN_NAME, seed_dirs=seeds,
        )
        assert len(issues) == 1
        assert "consensus 'A'" in issues[0]
        assert "3 aggregated seed heads" in issues[0]

    def test_a_card_predating_stage_filtering_medians_every_seed(
        self, tmp_path,
    ):
        """``aggregated_seed_indices: null`` — that writer had no subset rule.

        Its consensus really is the median of all N, so filtering here
        would invent a mismatch on a correct legacy artefact.
        """
        ens, seeds = self._mixed_ensemble(
            tmp_path,
            consensus=self._mixed_head(580.0),   # median of all five
            aggregated=None,
        )
        assert preflight.verify_staged_artefacts(
            ens, RUN_NAME, seed_dirs=seeds,
        ) == []

    def test_seed_issues_are_prefixed_with_the_seed_name(self, tmp_path):
        """A per-seed discrepancy is attributed, not anonymised."""
        ens, seeds = self._ensemble(tmp_path)
        broken = seeds[1]
        card = broken / (broken.name + "_calibration_activity.ttl")
        card.write_text(
            card.read_text(encoding="utf-8").replace('"none"', '"8,8"'),
            encoding="utf-8",
        )
        issues = preflight.verify_staged_artefacts(
            ens, RUN_NAME, seed_dirs=seeds,
        )
        assert any(
            i.startswith("[" + broken.name + "]") and "hasCouplingDims" in i
            for i in issues
        )

    def test_seed_head_drift_against_its_own_snapshot_is_caught(self, tmp_path):
        """Each seed still gets the full single-seed head-vs-stage guard."""
        import json

        ens, seeds = self._ensemble(tmp_path)
        drifted = seeds[0]
        (drifted / (drifted.name + "_training_card.json")).write_text(
            json.dumps({"jc_params": dict(self._HEADS[0], A=123.0)}),
            encoding="utf-8",
        )
        issues = preflight.verify_staged_artefacts(
            ens, RUN_NAME, seed_dirs=seeds,
        )
        assert any(
            i.startswith("[" + drifted.name + "]")
            and "Head parameter 'A'" in i
            for i in issues
        )

    def test_mixed_stage_seeds_are_each_checked_against_their_own(
        self, tmp_path,
    ):
        """A seed that fell back to ``final`` is not a discrepancy.

        Its own card says ``final`` and its own checkpoint agrees; the
        stage spread is surfaced to the user by
        :func:`mixed_snapshot_seeds`, not blocked here.
        """
        heads = list(self._HEADS)
        stages = ("best_clean", "final", "best_clean")
        seeds = [
            self._seed(
                tmp_path / "single_seed", "PINN_SS316_%03d" % (i + 1), head,
                stage=stages[i],
            )
            for i, head in enumerate(heads)
        ]
        ens = self._ensemble_root(tmp_path, heads, stage="best_clean")
        assert preflight.verify_staged_artefacts(
            ens, RUN_NAME, seed_dirs=seeds,
        ) == []

    def test_unrelated_subfolder_does_not_fake_an_ensemble(self, tmp_path):
        """Only folders that actually hold a checkpoint count as seeds."""
        run = tmp_path / RUN_NAME
        run.mkdir()
        _write_card(run)
        (run / "seed_01").mkdir()          # empty — no checkpoint
        issues = preflight.verify_staged_artefacts(run, RUN_NAME)
        assert any("checkpoint_final.pt" in i for i in issues)


# ============================================================================
# Mixed snapshot stages (wizard-state predicate)
# ============================================================================

class TestMixedSnapshotSeeds:
    """``best_clean`` is a latch, so an ensemble can span two stages."""

    def _result(self, requested, stages):
        from types import SimpleNamespace
        return SimpleNamespace(
            snapshot_stage=requested,
            seed_results=[
                SimpleNamespace(
                    label="seed_%02d" % (i + 1),
                    snapshot_stage=stage,
                    output_dir="/tmp/seed_%02d" % (i + 1),
                )
                for i, stage in enumerate(stages)
            ],
        )

    def test_uniform_stages_return_none(self):
        result = self._result("best_clean", ["best_clean"] * 3)
        assert preflight.mixed_snapshot_seeds(result) is None

    def test_fallback_seeds_are_named(self):
        result = self._result(
            "best_clean", ["best_clean", "final", "best_clean"],
        )
        requested, labels = preflight.mixed_snapshot_seeds(result)
        assert requested == "best_clean"
        assert labels == ["seed_02"]

    def test_single_seed_result_returns_none(self):
        from types import SimpleNamespace
        assert preflight.mixed_snapshot_seeds(SimpleNamespace()) is None

    def test_result_without_a_requested_stage_returns_none(self):
        """Runs reconstructed by an older loader carry no stage claim."""
        from types import SimpleNamespace
        result = SimpleNamespace(
            seed_results=[SimpleNamespace(label="seed_01")],
        )
        assert preflight.mixed_snapshot_seeds(result) is None

    def test_none_result_returns_none(self):
        assert preflight.mixed_snapshot_seeds(None) is None


# ============================================================================
# SimplifiedFit method gate
# ============================================================================

_FIT_TTL_TEMPLATE = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:{run}_CalibActivity a dyn:JCCalibrationActivity ;
    dyn:hasMethod dyn:SimplifiedFit ;
    dyn:hasHyperparameterConfig [ a dyn:SimplifiedFitHyperparameterConfig ;
        dyn:hasOptimizerMethod dyn:OptimizerMethod_TRF ;
        dyn:hasMaxFunctionEvaluations 1200 ] .
"""


def _write_fit_card(directory):
    """Write a SimplifiedFit activity card — no architecture block.

    Mirrors the shape ``models.calibration.fit.io.writer`` emits: a
    :class:`dyn:SimplifiedFitHyperparameterConfig` BNode carrying scipy
    optimiser knobs, and no ``.pt`` anywhere in the tree.
    """
    path = directory / f"{RUN_NAME}_calibration_activity.ttl"
    path.write_text(
        _FIT_TTL_TEMPLATE.format(run=RUN_NAME), encoding="utf-8",
    )
    return path


class TestSimplifiedFitGate:
    """``dyn:hasMethod dyn:SimplifiedFit`` runs carry no checkpoint.

    Every check in the module compares a card against a ``.pt``; the
    scipy fit trains no network, so a fit tree legitimately has none.
    Before the method gate, a fit fell through to the missing-checkpoint
    return and blocked the export unconditionally — the same failure the
    ensemble branch was added to fix, one method over.
    """

    def test_fit_without_a_checkpoint_passes(self, tmp_path):
        """The regression test for the blocked fit export.

        ``JCFIT_SS316_001`` on disk reported exactly this discrepancy
        against the shipped pre-flight, and no fit was exportable
        between that guard landing and this gate.
        """
        _write_fit_card(tmp_path)
        assert not list(tmp_path.glob("*.pt"))

        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

    def test_absent_method_is_still_treated_as_pinn(self, tmp_path):
        """Cards predating the method-aware writers must stay checked.

        Absence is read as the checkpoint-bearing shape, so an older
        PINN card missing ``dyn:hasMethod`` does not silently acquire
        a free pass.
        """
        _write_card(tmp_path)  # the PINN template — carries no hasMethod

        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)

        assert len(issues) == 1
        assert "checkpoint_final.pt" in issues[0]

    @_needs_torch
    def test_the_gate_is_method_specific_not_blanket(self, tmp_path):
        """The same drifted card is caught as PINN, skipped as a fit.

        Pins that the gate keys on the method rather than merely
        widening what counts as acceptable: a PINN card whose
        architecture disagrees with the checkpoint beside it must still
        block.
        """
        _write_checkpoint(tmp_path, branch_dims=(16, 16))
        card = _write_card(tmp_path, branch="7,7,7")

        as_pinn = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)
        assert len(as_pinn) == 1
        assert "hasBranchDims" in as_pinn[0]

        # Relabel that same card as a fit; everything else is untouched.
        original = card.read_text(encoding="utf-8")
        relabelled = original.replace(
            "a dyn:JCCalibrationActivity ;",
            "a dyn:JCCalibrationActivity ;\n    dyn:hasMethod dyn:SimplifiedFit ;",
        )
        assert relabelled != original, "template changed — fix the probe"
        card.write_text(relabelled, encoding="utf-8")
        assert preflight.verify_staged_artefacts(tmp_path, RUN_NAME) == []

    def test_unparseable_fit_card_still_reports(self, tmp_path):
        """The gate runs after the parse, so syntax errors survive it.

        A card that cannot be read is a discrepancy for every method —
        the gate must not swallow it by short-circuiting first.
        """
        path = tmp_path / f"{RUN_NAME}_calibration_activity.ttl"
        path.write_text("dyn:Broken a [ ;;; .", encoding="utf-8")

        issues = preflight.verify_staged_artefacts(tmp_path, RUN_NAME)

        assert len(issues) == 1
        assert "Could not parse" in issues[0]

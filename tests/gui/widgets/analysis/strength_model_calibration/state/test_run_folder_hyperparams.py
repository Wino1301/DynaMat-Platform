"""Tests for the hyperparameter round-trip in ``_run_folder_loader``.

Covers both method branches: ``_reconstruct_pinn_training_config``
(``dyn:PINNHyperparameterConfig`` -> :class:`TrainingConfig`) and
``_reconstruct_jc_fit_config``
(``dyn:SimplifiedFitHyperparameterConfig`` -> :class:`JCFitConfig`).
Both have shipped the same defect — a property-name map keyed on a
spelling the ontology does not use, which drops the value silently and
leaves the dataclass default in place.

``_reconstruct_pinn_training_config`` rebuilds a :class:`TrainingConfig`
from a run folder's ``dyn:PINNHyperparameterConfig`` BNode, mapping each
property local-name to a dataclass field via ``_PINN_PROPERTY_TO_FIELD``.

The constitutive-optimizer / lambda-direct / random-init knobs were
renamed from the JC-specific vocabulary (``hasJC*`` / ``jc_*``) to the
model-agnostic ``hasConstitutive*`` / ``constitutive_*``.  The loader
DUAL-READS: both the new names and the original ``hasJC*`` names resolve
onto the *new* dataclass fields, so run folders written before the data
migration still reload.

Validates that:
- New ``hasConstitutive*`` predicates load onto the renamed fields.
- Legacy ``hasJC*`` predicates (pre-migration folders) load onto the
  same renamed fields (dual-read).
- ``hasConstitutiveGradientClip`` / ``hasJCGradientClip`` both load onto
  ``constitutive_grad_clip`` — regression for the prior map keying the
  non-existent ``hasJCGradClip`` (which silently dropped the value).
"""

from __future__ import annotations

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    DYN_NS,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
    _reconstruct_pinn_training_config,
)


def _reconstruct(props: dict[str, object]):
    """Build a TrainingConfig from {property_local_name: value}."""
    form_data = {f"{DYN_NS}{k}": v for k, v in props.items()}
    return _reconstruct_pinn_training_config(form_data, json_data={})


class TestNewConstitutiveNames:

    def test_learning_rate_and_final(self):
        cfg = _reconstruct({
            "hasConstitutiveLearningRate": 0.05,
            "hasConstitutiveLearningRateFinal": 5e-5,
        })
        assert cfg.constitutive_lr == 0.05
        assert cfg.constitutive_lr_final == 5e-5

    def test_momentum_and_grad_clip(self):
        cfg = _reconstruct({
            "hasConstitutiveMomentum": 0.9,
            "hasConstitutiveGradientClip": 7.0,
        })
        assert cfg.constitutive_momentum == 0.9
        assert cfg.constitutive_grad_clip == 7.0

    def test_lambda_direct_and_random_init(self):
        cfg = _reconstruct({
            "hasLambdaConstitutiveDirect": 0.5,
            "hasRandomConstitutiveInit": True,
        })
        assert cfg.lambda_constitutive_direct == 0.5
        assert cfg.random_constitutive_init is True


class TestLegacyJCNamesDualRead:

    def test_legacy_learning_rate(self):
        cfg = _reconstruct({"hasJCLearningRate": 0.05})
        assert cfg.constitutive_lr == 0.05

    def test_legacy_lambda_direct(self):
        cfg = _reconstruct({"hasLambdaJCDirect": 0.5})
        assert cfg.lambda_constitutive_direct == 0.5

    def test_legacy_random_init(self):
        cfg = _reconstruct({"hasRandomJCInit": True})
        assert cfg.random_constitutive_init is True

    def test_legacy_momentum(self):
        cfg = _reconstruct({"hasJCMomentum": 0.9})
        assert cfg.constitutive_momentum == 0.9


class TestGradientClipRegression:
    """The prior map keyed ``hasJCGradClip``, which never matched the
    ``hasJCGradientClip`` that was actually written — so the clip value
    was silently lost on reload.  Both the new and the correct legacy
    name must now resolve."""

    @pytest.mark.parametrize("prop", ["hasConstitutiveGradientClip", "hasJCGradientClip"])
    def test_grad_clip_loads(self, prop):
        cfg = _reconstruct({prop: 3.0})
        assert cfg.constitutive_grad_clip == 3.0

    def test_buggy_old_name_no_longer_used(self):
        # The misspelled property never appears in real folders; it must
        # NOT resolve (guards against re-introducing the alias).
        cfg = _reconstruct({"hasJCGradClip": 3.0})
        assert cfg.constitutive_grad_clip == 10.0  # untouched default


class TestCouplingDimsNoneSentinel:
    """The literal ``"none"`` (written by the TTL writer for
    ``coupling_dims=None``, pure-separable) must restore as ``None``;
    an empty string must keep the dataclass default rather than
    coercing to ``()``, which ``TrainingConfig`` forbids."""

    def test_none_sentinel_restores_none(self):
        cfg = _reconstruct({"hasCouplingDims": "none"})
        assert cfg.coupling_dims is None

    def test_none_sentinel_case_insensitive(self):
        cfg = _reconstruct({"hasCouplingDims": " None "})
        assert cfg.coupling_dims is None

    def test_tuple_still_parses(self):
        cfg = _reconstruct({"hasCouplingDims": "8,8"})
        assert cfg.coupling_dims == (8, 8)

    def test_empty_string_keeps_default(self):
        cfg = _reconstruct({"hasCouplingDims": ""})
        assert cfg.coupling_dims == (16, 16)

    def test_branch_dims_has_no_none_sentinel(self):
        # "none" is only meaningful for coupling; a branch_dims of
        # "none" is unparseable and must fall back to the default.
        cfg = _reconstruct({"hasBranchDims": "none"})
        assert cfg.branch_dims == (16, 16)


class TestTBoxSpellingDualRead:
    """The activity cards write the T-Box property names
    (``hasLambdaPhysics``, ``hasLambdaPhysicsOff``,
    ``hasLearningRateInitial``, ``hasCollocationEarlyFraction``,
    ``hasPhysicsLossRelTol``) but the map originally keyed shorter
    spellings that never matched — so reconstruction silently fell
    back to the dataclass defaults.  Both spellings must now resolve
    (same failure class as ``hasJCGradClip``)."""

    @pytest.mark.parametrize("prop,field,value", [
        ("hasLambdaPhysics", "lambda_phys", 0.45),
        ("hasLambdaPhys", "lambda_phys", 0.45),
        ("hasLambdaPhysicsOff", "lambda_phys_off", 0.6),
        ("hasLambdaPhysOff", "lambda_phys_off", 0.6),
        ("hasLearningRateInitial", "lr_initial", 5e-4),
        ("hasLearningRate", "lr_initial", 5e-4),
        ("hasCollocationEarlyFraction", "collocation_early_frac", 0.15),
        ("hasCollocationEarlyFrac", "collocation_early_frac", 0.15),
        ("hasPhysicsLossRelTol", "phys_loss_rel_tol", 0.02),
        ("hasPhysLossRelTol", "phys_loss_rel_tol", 0.02),
    ])
    def test_both_spellings_resolve(self, prop, field, value):
        cfg = _reconstruct({prop: value})
        assert getattr(cfg, field) == value


class TestCollocationPointCounts:
    """Both point counts restore onto the config they were written from."""

    def test_counts_restore(self):
        cfg = _reconstruct({
            "hasOnTrajectoryNPoints": 475_000, "hasOffTrajectoryNPoints": 25_000,
        })
        assert cfg.on_trajectory_n_points == 475_000
        assert cfg.off_trajectory_n_points == 25_000


class TestRetiredProperties:
    """Retired knobs on old cards are skipped, not errors.

    Runs 016-066 wrote ``dyn:hasLambdaTempFlat`` /
    ``dyn:hasTempFreezeEpochs``; both knobs were removed 2026-08-05.
    Loading such a card must simply ignore the properties (the
    mapping-driven reconstruction drops unknown locals).
    """

    def test_temp_flat_and_freeze_are_ignored(self):
        cfg = _reconstruct({
            "hasLambdaTempFlat": 0.3,
            "hasTempFreezeEpochs": 4000,
        })
        assert not hasattr(cfg, "lambda_temp_flat")
        assert not hasattr(cfg, "temp_freeze_epochs")


class TestElasticCapTraining:
    """``hasElasticCapTraining`` boolean round-trips; absent stays off."""

    def test_restores_true(self):
        cfg = _reconstruct({"hasElasticCapTraining": True})
        assert cfg.elastic_cap_training is True

    def test_absent_keeps_default_off(self):
        assert _reconstruct({}).elastic_cap_training is False


class TestOffTrajectoryPhysicsForm:
    """The dropdown URI restores its torch name; absent is the value form."""

    @pytest.mark.parametrize("local, form", [
        ("OffTrajectoryForm_Scaling", "scaling"),
        ("OffTrajectoryForm_Value", "value"),
    ])
    def test_individual_uri_restores_the_form(self, local, form):
        cfg = _reconstruct({"hasOffTrajectoryPhysicsForm": f"{DYN_NS}{local}"})
        assert cfg.off_trajectory_form == form

    def test_absent_keeps_the_value_form(self):
        assert _reconstruct({}).off_trajectory_form == "value"


class TestFixedParameters:
    """``hasFixedParameters`` string → ``fixed_params`` dict restore."""

    def test_restores_dict(self):
        cfg = _reconstruct({"hasFixedParameters": "A=575.0;m=1.0"})
        assert cfg.fixed_params == {"A": 575.0, "m": 1.0}

    def test_absent_and_empty_keep_default_none(self):
        assert _reconstruct({}).fixed_params is None
        assert _reconstruct({"hasFixedParameters": ""}).fixed_params is None

    def test_malformed_falls_back_to_default(self):
        cfg = _reconstruct({"hasFixedParameters": "A:575"})
        assert cfg.fixed_params is None


class TestMetricsInterval:
    """``hasMetricsInterval`` uses ``0`` as the follow-log_interval sentinel.

    The dataclass spells that as ``None``, so the loader maps ``0`` onto
    ``None`` and passes any positive value straight through.  Absence is
    a *different* case: runs written before the field existed carry no
    predicate, and those fall through to the dataclass default of 20
    rather than to the sentinel.
    """

    def test_positive_value_loads(self):
        cfg = _reconstruct({"hasMetricsInterval": 20})
        assert cfg.metrics_interval == 20

    def test_zero_sentinel_becomes_none(self):
        cfg = _reconstruct({"hasMetricsInterval": 0})
        assert cfg.metrics_interval is None

    def test_absent_predicate_takes_the_dataclass_default(self):
        """Pre-field runs get the default, not the follow-log sentinel."""
        cfg = _reconstruct({"hasLogInterval": 250})
        assert cfg.metrics_interval == 20
        assert cfg.log_interval == 250

    def test_string_literal_coerces(self):
        """RDF literals arrive as strings from some loader paths."""
        cfg = _reconstruct({"hasMetricsInterval": "50"})
        assert cfg.metrics_interval == 50


# ======================================================================
# SimplifiedFit branch
# ======================================================================

from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (  # noqa: E402
    _reconstruct_jc_fit_config,
)


def _reconstruct_fit(props: dict[str, object]):
    """Build a JCFitConfig from {property_local_name: value}."""
    form_data = {f"{DYN_NS}{k}": v for k, v in props.items()}
    return _reconstruct_jc_fit_config(form_data, json_data={})


class TestSimplifiedFitPropertyNames:
    """The five ``dyn:SimplifiedFitHyperparameterConfig`` properties.

    Same failure mode as :class:`TestGradientClipRegression` one method
    over: four of the five map keys were misspelled
    (``hasFtol`` / ``hasXtol`` / ``hasGtol`` / ``hasMaxNFev`` against the
    ontology's ``hasFTol`` / ``hasXTol`` / ``hasGTol`` /
    ``hasMaxFunctionEvaluations``), so each value was dropped on load and
    silently replaced by the ``JCFitConfig`` default.

    The tolerance defaults are all 1e-8 — the same value the wizard
    writes — so three of the four losses were invisible in a re-export
    diff.  These tests deliberately use NON-default values so a
    regression cannot hide behind a coincidence.
    """

    def test_tolerances_load_from_the_ontology_spellings(self):
        cfg = _reconstruct_fit({
            "hasFTol": 1e-10,
            "hasXTol": 2e-10,
            "hasGTol": 3e-10,
        })
        assert cfg.ftol == 1e-10
        assert cfg.xtol == 2e-10
        assert cfg.gtol == 3e-10

    def test_max_function_evaluations_loads(self):
        """``max_nfev`` defaults to None, so this one showed the bug."""
        cfg = _reconstruct_fit({"hasMaxFunctionEvaluations": 1200})
        assert cfg.max_nfev == 1200

    def test_misspelled_legacy_keys_are_not_silently_accepted(self):
        """The old (wrong) spellings must not resolve.

        Pins that the fix corrected the keys rather than adding the
        right ones beside the wrong ones — a dual-read here would mean
        the ontology and the loader disagree about the property name
        with no way to tell which won.
        """
        cfg = _reconstruct_fit({
            "hasFtol": 1e-10, "hasXtol": 2e-10,
            "hasGtol": 3e-10, "hasMaxNFev": 999,
        })
        assert cfg.ftol == 1e-8
        assert cfg.xtol == 1e-8
        assert cfg.gtol == 1e-8
        assert cfg.max_nfev is None


class TestSimplifiedFitOptimizerMethod:
    """``dyn:hasOptimizerMethod`` is an object property, not a literal.

    The TTL carries ``dyn:OptimizerMethod_TRF``; ``JCFitConfig.method``
    wants the scipy token ``"trf"``.  Without the inverse mapping the
    URI reached the config verbatim, and the next export wrote it into
    the training-card JSON *and* failed the writer's
    ``dyn:hasTorchName`` lookup — dropping ``dyn:hasOptimizerMethod``
    from the re-exported activity altogether.
    """

    def test_uri_maps_back_to_the_scipy_token(self):
        cfg = _reconstruct_fit({
            "hasOptimizerMethod": f"{DYN_NS}OptimizerMethod_TRF",
        })
        assert cfg.method == "trf"

    def test_dogbox_maps_too(self):
        cfg = _reconstruct_fit({
            "hasOptimizerMethod": f"{DYN_NS}OptimizerMethod_Dogbox",
        })
        assert cfg.method == "dogbox"

    def test_a_bare_token_passes_through(self):
        """Legacy payloads predating the datatype->object switch."""
        cfg = _reconstruct_fit({"hasOptimizerMethod": "trf"})
        assert cfg.method == "trf"


class TestSimplifiedFitDefaults:

    def test_empty_form_data_yields_defaults(self):
        cfg = _reconstruct_fit({})
        assert cfg.method == "trf"
        assert cfg.max_nfev is None

    def test_unknown_property_is_ignored(self):
        cfg = _reconstruct_fit({"hasNotAThing": 5})
        assert cfg.ftol == 1e-8


class TestSimplifiedFitFixedParameters:
    """``dyn:hasFixedParameters`` reaches JCFitConfig on the fit branch.

    The property's domain was widened from
    ``dyn:PINNHyperparameterConfig`` to the shared
    ``dyn:HyperparameterConfig`` superclass so both calibration methods
    carry it, letting a fit pin the parameter a PINN run fixed and be
    compared like for like.  Serialised form and parser are shared with
    the PINN branch, so a pin is spelled identically on either method.
    """

    def test_pin_parses_into_a_dict(self):
        cfg = _reconstruct_fit({"hasFixedParameters": "C=0.0355;m=1.1"})
        assert cfg.fixed_params == {"C": 0.0355, "m": 1.1}

    def test_single_pin(self):
        cfg = _reconstruct_fit({"hasFixedParameters": "C=0.0355"})
        assert cfg.fixed_params == {"C": 0.0355}

    def test_comma_separator_and_whitespace_tolerated(self):
        """Hand-typed GUI input, same leniency as the PINN branch."""
        cfg = _reconstruct_fit({"hasFixedParameters": "A = 575 , m = 1.0"})
        assert cfg.fixed_params == {"A": 575.0, "m": 1.0}

    def test_empty_and_none_sentinels_mean_nothing_fixed(self):
        for raw in ("", "none", "None"):
            cfg = _reconstruct_fit({"hasFixedParameters": raw})
            assert cfg.fixed_params is None, raw

    def test_absent_predicate_leaves_the_default(self):
        cfg = _reconstruct_fit({"hasFTol": 1e-10})
        assert cfg.fixed_params is None

    def test_the_two_methods_agree_on_the_same_string(self):
        """A pin means the same thing on either branch.

        This is the whole point of sharing the property: if the two
        parsers disagreed, 'the fit pinned what the PINN pinned' would
        stop being true without anything failing loudly.
        """
        raw = "C=0.0355;m=1.1"
        fit_cfg = _reconstruct_fit({"hasFixedParameters": raw})
        pinn_cfg = _reconstruct({"hasFixedParameters": raw})
        assert fit_cfg.fixed_params == pinn_cfg.fixed_params


class TestSimplifiedFitEnsembleMode:
    """The uncertainty-estimator settings round-trip onto JCFitConfig.

    These do NOT make the run an ensemble in the PINN sense - there are
    no seed folders and no prov:hadMember.  They select how a single
    fit estimates its standard errors, which is why they live on the
    SimplifiedFit hyperparameter config rather than on an ensemble
    activity.
    """

    def test_mode_uri_maps_back_to_the_backend_token(self):
        cfg = _reconstruct_fit({
            "hasEnsembleMode": f"{DYN_NS}EnsembleMode_Bootstrap",
        })
        assert cfg.ensemble_mode == "bootstrap"

    def test_multistart_uri(self):
        cfg = _reconstruct_fit({
            "hasEnsembleMode": f"{DYN_NS}EnsembleMode_Multistart",
        })
        assert cfg.ensemble_mode == "multistart"

    def test_none_uri(self):
        cfg = _reconstruct_fit({
            "hasEnsembleMode": f"{DYN_NS}EnsembleMode_None",
        })
        assert cfg.ensemble_mode == "none"

    def test_count_and_seed_coerce_to_int(self):
        cfg = _reconstruct_fit({
            "hasResampleCount": "200", "hasResampleSeed": "7",
        })
        assert cfg.n_members == 200
        assert cfg.seed == 7

    def test_absent_predicates_leave_a_plain_fit(self):
        cfg = _reconstruct_fit({})
        assert cfg.ensemble_mode == "none"
        assert cfg.n_members == 200
        assert cfg.seed == 0

    def test_full_round_trip(self):
        cfg = _reconstruct_fit({
            "hasEnsembleMode": f"{DYN_NS}EnsembleMode_Bootstrap",
            "hasResampleCount": 500,
            "hasResampleSeed": 42,
            "hasFTol": 1e-10,
        })
        assert cfg.ensemble_mode == "bootstrap"
        assert cfg.n_members == 500
        assert cfg.seed == 42
        assert cfg.ftol == 1e-10


class TestInputDomain:
    """``dyn:hasStrainBox*`` / ``hasRateBox*`` / ``hasHomologousTemperatureBox*``.

    All six are *overrides*: ``None`` on the dataclass means "derive this
    edge from the loaded dataset".  Cards written before 2026-08-06 carry
    none of them, and must reconstruct as ``None`` rather than as a number —
    a fabricated edge would pin a reloaded run to a domain its original
    training never used.

    The reference strain rate is deliberately not among them: it lives on
    the bounds card, and the run records which card it used via
    ``dyn:usedJCBounds``.
    """

    ALL = {
        "hasStrainBoxMinimum": ("eps_box_min", 0.002),
        "hasStrainBoxMaximum": ("eps_box_max", 0.41),
        "hasRateBoxMinimum": ("rate_box_min", 200.0),
        "hasRateBoxMaximum": ("rate_box_max", 6000.0),
        "hasHomologousTemperatureBoxMinimum": ("tstar_box_min", 0.0),
        "hasHomologousTemperatureBoxMaximum": ("tstar_box_max", 0.30),
    }

    def test_all_six_restore(self):
        cfg = _reconstruct({k: v for k, (_, v) in self.ALL.items()})
        for field, value in self.ALL.values():
            assert getattr(cfg, field) == pytest.approx(value)

    def test_absent_predicates_stay_none(self):
        cfg = _reconstruct({})
        for field, _ in self.ALL.values():
            assert getattr(cfg, field) is None

    def test_partial_override_leaves_the_others_derived(self):
        # The Run-B shape: widen the rate floor, derive everything else.
        cfg = _reconstruct({"hasRateBoxMinimum": 200.0})
        assert cfg.rate_box_min == 200.0
        assert cfg.rate_box_max is None
        assert cfg.eps_box_min is None
        assert cfg.tstar_box_max is None

    def test_string_values_coerce(self):
        cfg = _reconstruct({
            "hasRateBoxMinimum": "200.5",
            "hasHomologousTemperatureBoxMaximum": "0.3",
        })
        assert cfg.rate_box_min == pytest.approx(200.5)
        assert cfg.tstar_box_max == pytest.approx(0.3)

    def test_a_zero_tstar_floor_survives(self):
        # 0.0 is a legitimate authored edge on an adiabatic campaign, and
        # must not be swallowed by a falsy-means-blank shortcut.
        cfg = _reconstruct({"hasHomologousTemperatureBoxMinimum": 0.0})
        assert cfg.tstar_box_min == 0.0

    def test_reference_strain_rate_is_not_a_config_field(self):
        # It belongs to the bounds card; the run links the card instead.
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        assert not hasattr(TrainingConfig(), "edot_ref")


class TestRootSeedAndEnsembleShape:
    """``dyn:hasRootSeed`` + the ensemble shape, alongside ``dyn:hasSeed``.

    Three facts, three predicates.  ``hasRootSeed`` is the entropy the
    operator authored; ``hasSeed`` is the seed this particular run trained
    on (they differ for an ensemble member); ``hasEnsembleEnabled`` /
    ``hasEnsembleMemberCount`` are the run's shape, which lived on wizard
    widgets until 2026-08-06 and so never round-tripped at all.

    Runs written before the fields existed carry none of them and must
    reconstruct at the dataclass defaults — inventing a root would claim a
    reproducibility guarantee those runs never had.
    """

    def test_root_and_run_seed_restore_independently(self):
        cfg = _reconstruct({"hasRootSeed": 42, "hasSeed": 1722418523})
        assert cfg.root_seed == 42
        assert cfg.seed == 1722418523

    def test_absent_predicates_fall_back_to_defaults(self):
        cfg = _reconstruct({"hasSeed": 42})
        assert cfg.root_seed == 42
        assert cfg.seed == 42
        assert cfg.ensemble_enabled is False

    def test_ensemble_shape_restores(self):
        cfg = _reconstruct({
            "hasEnsembleEnabled": True, "hasEnsembleMemberCount": 7,
        })
        assert cfg.ensemble_enabled is True
        assert cfg.ensemble_size == 7

    def test_single_seed_shape_restores(self):
        cfg = _reconstruct({"hasEnsembleEnabled": False})
        assert cfg.ensemble_enabled is False

    def test_reloaded_root_reproduces_the_original_slate(self):
        """The point of the whole feature: a reloaded run regenerates its
        members from the one recorded integer."""
        from dynamat.models.calibration.pinn.core.config import spawn_seeds
        cfg = _reconstruct({
            "hasRootSeed": 42, "hasEnsembleEnabled": True,
            "hasEnsembleMemberCount": 5,
        })
        assert spawn_seeds(cfg.root_seed, cfg.ensemble_size) == spawn_seeds(42, 5)


class TestPhase1StopAndSelectionRules:
    """The stop switch and the recorded checkpoint-selection rules."""

    def test_stop_restores(self):
        assert _reconstruct({"hasStopAtPhase1Swap": True}).stop_at_phase1_swap is True

    def test_absent_stop_is_off_even_with_the_discard_on(self):
        """The discard is not read as the stop: it has been on for
        campaigns of every material, and the limit is Al7075-T6's."""
        cfg = _reconstruct({"hasDiscardFailingMembers": True})
        assert cfg.discard_failing_members is True
        assert cfg.stop_at_phase1_swap is False

    def test_recorded_limit_restores(self):
        cfg = _reconstruct({"hasPhase1ThermalRatioLimit": 3.0})
        assert cfg.phase1_thermal_ratio_limit == 3.0

    @pytest.mark.parametrize("props", [{}, {"hasMaxEpochs": 100}])
    def test_absent_limit_reads_not_checked(self, props):
        """A run recorded before the check must not re-export claiming it."""
        assert _reconstruct(props).phase1_thermal_ratio_limit is None

    @pytest.mark.parametrize("prop, field, value", [
        ("hasCleanProbeStrainCount", "clean_probe_strains", 5),
        ("hasCleanProbeRateCount", "clean_probe_rates", 9),
        ("hasCleanProbeStrainFloor", "clean_probe_strain_floor", 0.03),
        ("hasCleanMonotoneTolerance", "clean_mono_tol_mpa", 0.01),
        ("hasCleanMinimumRateSpread", "clean_min_spread", 0.05),
        ("hasCleanSpreadStrain", "clean_spread_strain", 0.15),
    ])
    def test_clean_rules_restore(self, prop, field, value):
        assert getattr(_reconstruct({prop: value}), field) == value

    def test_absent_clean_rules_take_the_unchanged_defaults(self):
        cfg = _reconstruct({"hasMaxEpochs": 100})
        assert (cfg.clean_probe_strains, cfg.clean_probe_rates) == (6, 8)
        assert cfg.clean_min_spread == 0.02

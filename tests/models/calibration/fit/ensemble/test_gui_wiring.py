"""Tests for the GUI-facing surface of the fit ensemble.

The wizard's SimplifiedFit form maps to a single :class:`JCFitConfig`
(that dataclass is what ``dyn:SimplifiedFitHyperparameterConfig``
shadows 1:1), so the ensemble mode / count / seed arrive attached to the
optimiser config and have to be lifted into a
:class:`FitEnsembleConfig`.

Also pins the training-card JSON block, whose job is to keep the
replicate distribution on disk so an interval can be re-derived without
re-running minutes of scipy fits.
"""

from __future__ import annotations

import pytest

from dynamat.models.calibration.fit.core.fit import JCFitConfig
from dynamat.models.calibration.fit.ensemble import (
    MODE_BOOTSTRAP,
    MODE_MULTISTART,
    FitEnsembleConfig,
)
from dynamat.models.calibration.fit.io.writer import _build_ensemble_block


class TestJCFitConfigEnsembleFields:
    """The three fields the ontology form collects."""

    def test_defaults_are_a_plain_fit(self):
        cfg = JCFitConfig()
        assert cfg.ensemble_mode == "none"
        assert cfg.n_members == 200
        assert cfg.seed == 0

    def test_fields_are_settable(self):
        cfg = JCFitConfig(ensemble_mode="bootstrap", n_members=50, seed=7)
        assert (cfg.ensemble_mode, cfg.n_members, cfg.seed) == (
            "bootstrap", 50, 7,
        )


class TestFromFitConfig:

    def test_lifts_the_ensemble_fields(self):
        cfg = FitEnsembleConfig.from_fit_config(
            JCFitConfig(ensemble_mode="bootstrap", n_members=50, seed=7),
        )
        assert cfg.mode == MODE_BOOTSTRAP
        assert cfg.n_members == 50
        assert cfg.seed == 7

    def test_carries_the_optimiser_half_through(self):
        """Per-member fits must use the settings the user chose."""
        fit_cfg = JCFitConfig(
            ensemble_mode="bootstrap", ftol=1e-10,
            fixed_params={"C": 0.0355},
        )
        cfg = FitEnsembleConfig.from_fit_config(fit_cfg)

        assert cfg.fit_config is fit_cfg
        assert cfg.fit_config.ftol == 1e-10
        assert cfg.fit_config.fixed_params == {"C": 0.0355}

    def test_multistart_mode(self):
        cfg = FitEnsembleConfig.from_fit_config(
            JCFitConfig(ensemble_mode="multistart", n_members=25),
        )
        assert cfg.mode == MODE_MULTISTART

    def test_none_raises_rather_than_defaulting(self):
        """Silently defaulting would spend minutes nobody asked for."""
        with pytest.raises(ValueError, match="no ensemble was requested"):
            FitEnsembleConfig.from_fit_config(JCFitConfig())

    def test_unknown_mode_still_validates(self):
        with pytest.raises(ValueError, match="not a known ensemble mode"):
            FitEnsembleConfig.from_fit_config(
                JCFitConfig(ensemble_mode="jackknife"),
            )


class _FakeBootstrap:
    n_members = 3
    n_failed = 1
    standard_errors = {"A": 2.0}
    ci_lower = {"A": 1.0}
    ci_upper = {"A": 3.0}
    bias = {"A": 0.1}
    degenerate = ["m"]
    member_params = [{"A": 1.0}, {"A": 2.0}, {"A": 3.0}]


class _FakeMultistart:
    n_members = 2
    n_failed = 0
    best_cost = 1.5
    param_range = {"A": 0.5}
    unique_fraction = 1.0
    distinct_optima = 1
    member_params = [{"A": 1.0}, {"A": 1.5}]
    member_costs = [1.5, 2.0]


class _FakeResult:
    def __init__(self, mode, bootstrap=None, multistart=None, source="jacobian"):
        self.mode = mode
        self.seed = 7
        self.n_requested = 3
        self.bootstrap = bootstrap
        self.multistart = multistart
        self.uncertainty_source = source

    def n_converged(self):
        if self.bootstrap is not None:
            return self.bootstrap.n_members
        return self.multistart.n_members


class TestEnsembleJsonBlock:

    def test_bootstrap_block_carries_interval_and_members(self):
        block = _build_ensemble_block(
            _FakeResult("bootstrap", bootstrap=_FakeBootstrap(),
                        source="bootstrap"),
        )
        assert block["mode"] == "bootstrap"
        assert block["uncertainty_source"] == "bootstrap"
        assert block["seed"] == 7
        assert block["n_converged"] == 3
        assert block["n_failed"] == 1
        assert block["ci_lower"] == {"A": 1.0}
        assert block["ci_upper"] == {"A": 3.0}
        assert block["ci_level"] == 0.95
        assert block["bias"] == {"A": 0.1}
        assert block["degenerate"] == ["m"]
        assert len(block["member_params"]) == 3

    def test_multistart_block_has_no_standard_errors(self):
        """Its spread is not a sampling distribution.

        A consumer that found standard_errors here would reasonably
        publish them as an error bar, which would be wrong.
        """
        block = _build_ensemble_block(
            _FakeResult("multistart", multistart=_FakeMultistart()),
        )
        assert "standard_errors" not in block
        assert "ci_lower" not in block
        assert block["distinct_optima"] == 1
        assert block["unique_fraction"] == 1.0
        assert block["param_range"] == {"A": 0.5}
        assert block["member_costs"] == [1.5, 2.0]

    def test_block_is_json_serialisable(self):
        import json
        for res in (
            _FakeResult("bootstrap", bootstrap=_FakeBootstrap(),
                        source="bootstrap"),
            _FakeResult("multistart", multistart=_FakeMultistart()),
        ):
            json.dumps(_build_ensemble_block(res))

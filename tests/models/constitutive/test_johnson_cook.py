"""Tests for dynamat.models.constitutive — single-source JC equation + registry.

The ``constitutive`` package holds the Johnson-Cook flow-stress
equation once, with two backends (numpy + torch) that both consume a
name-keyed ``theta`` mapping, plus a key → :class:`ConstitutiveModel`
registry.  The two delegating consumers (``calibration.fit.core.jc_model`` and
``calibration.pinn.core.parameter_layer``) are covered by their own test modules; here
we pin the contract of the shared layer itself.

Validates that:
- ``JC_PARAM_NAMES`` is the canonical ``("A", "B", "n", "C", "m")``.
- ``jc_stress_np`` reduces to ``A + B·eps^n`` at the reference state
  (``edot = edot_ref``, ``Tstar = 0``).
- ``jc_stress_np`` and ``jc_stress_torch`` agree to tight tolerance on
  a grid spanning strain / rate / temperature (the parity invariant
  that keeps PINN and Fit parameter values transferable).
- ``jc_stress_torch`` carries gradients back to a ``requires_grad``
  theta value.
- The registry resolves ``"johnson_cook"`` to ``JOHNSON_COOK``, lists
  it in ``available_models``, raises ``KeyError`` on an unknown key,
  and raises ``ValueError`` on duplicate registration.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.models.constitutive import (
    JC_PARAM_NAMES,
    JOHNSON_COOK,
    ZERILLI_ARMSTRONG_BCC,
    ZERILLI_ARMSTRONG_FCC,
    ConstitutiveModel,
    ModelContext,
    ParameterBounds,
    available_models,
    get_model,
    jc_stress_np,
    jc_stress_torch,
    models_for_family,
    register_model,
)

_THETA = {"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0}


# ============================================================================
# Parameter names
# ============================================================================

class TestParamNames:

    def test_is_canonical_ordering(self):
        assert JC_PARAM_NAMES == ("A", "B", "n", "C", "m")

    def test_model_param_names_match(self):
        assert JOHNSON_COOK.param_names == JC_PARAM_NAMES


# ============================================================================
# Numpy backend — reference state
# ============================================================================

class TestNumpyReferenceState:

    def test_reduces_to_hardening_law(self):
        # edot = edot_ref -> rate factor 1; Tstar = 0 -> thermal 1.
        eps = np.array([0.05, 0.1, 0.2])
        edot = np.ones_like(eps)
        Tstar = np.zeros_like(eps)
        out = jc_stress_np(_THETA, eps, edot, Tstar, ModelContext(edot_ref=1.0))
        expected = _THETA["A"] + _THETA["B"] * eps ** _THETA["n"]
        np.testing.assert_allclose(out, expected, rtol=1e-9)


# ============================================================================
# np <-> torch parity
# ============================================================================

class TestParity:

    def test_backends_agree_on_grid(self):
        torch = pytest.importorskip("torch")

        eps_ax = np.array([0.0, 1e-3, 0.05, 0.2, 0.5])
        edot_ax = np.array([1e-6, 1.0, 100.0, 5000.0])
        ts_ax = np.array([0.0, 0.25, 0.6, 1.0])
        grid = [
            (e, ed, t)
            for e in eps_ax for ed in edot_ax for t in ts_ax
        ]
        eps = np.array([g[0] for g in grid])
        edot = np.array([g[1] for g in grid])
        Tstar = np.array([g[2] for g in grid])

        ctx = ModelContext(edot_ref=2000.0)
        np_out = jc_stress_np(_THETA, eps, edot, Tstar, ctx)

        theta_t = {k: torch.tensor(float(v)) for k, v in _THETA.items()}
        torch_out = jc_stress_torch(
            theta_t,
            torch.tensor(eps),
            torch.tensor(edot),
            torch.tensor(Tstar),
            ctx,
        ).numpy()

        np.testing.assert_allclose(torch_out, np_out, rtol=1e-6, atol=1e-6)

    def test_torch_backend_is_differentiable(self):
        torch = pytest.importorskip("torch")

        theta_t = {
            k: torch.tensor(float(v), requires_grad=True)
            for k, v in _THETA.items()
        }
        eps = torch.tensor([0.1])
        edot = torch.tensor([1000.0])
        Tstar = torch.tensor([0.2])
        out = jc_stress_torch(theta_t, eps, edot, Tstar, ModelContext(edot_ref=1.0))
        out.sum().backward()
        # Stress depends on every parameter -> all grads populated.
        for name, t in theta_t.items():
            assert t.grad is not None, name


# ============================================================================
# Registry
# ============================================================================

class TestRegistry:

    def test_resolves_johnson_cook(self):
        assert get_model("johnson_cook") is JOHNSON_COOK

    def test_johnson_cook_listed(self):
        assert "johnson_cook" in available_models()

    def test_unknown_key_raises_keyerror(self):
        with pytest.raises(KeyError):
            get_model("no_such_model")

    def test_duplicate_registration_raises(self):
        dup = ConstitutiveModel(
            key="johnson_cook",
            family="johnson_cook",
            param_names=JC_PARAM_NAMES,
            display_name="dup",
            bounds_props=JOHNSON_COOK.bounds_props,
            bounds_class="dyn:JCParameterBounds",
            param_map=JOHNSON_COOK.param_map,
            card_class="dyn:JCParameterCard",
            activity_class="dyn:JCCalibrationActivity",
            bounds_link_prop="dyn:usedJCBounds",
            ensemble_activity_class="dyn:EnsembleCalibrationActivity",
            ensemble_card_class="dyn:EnsembleParameterCard",
            stress_np=jc_stress_np,
            stress_torch=jc_stress_torch,
        )
        with pytest.raises(ValueError):
            register_model(dup)


# ============================================================================
# Johnson-Cook bounds metadata (loader-side ontology bindings)
# ============================================================================

class TestJohnsonCookBoundsMetadata:

    def test_bounds_class(self):
        assert JOHNSON_COOK.bounds_class == "dyn:JCParameterBounds"

    def test_bounds_props_cover_every_param(self):
        assert tuple(JOHNSON_COOK.bounds_props) == JC_PARAM_NAMES

    def test_gray_zone_predicates_are_jc_specific(self):
        # A and n use the JC gray-zone children; B/C/m stay bare.
        assert JOHNSON_COOK.bounds_props["A"] == "dyn:hasJCYieldStrength"
        assert JOHNSON_COOK.bounds_props["n"] == "dyn:hasJCHardeningExponent"

    def test_no_selector(self):
        assert JOHNSON_COOK.selector is None

    def test_deck_and_activity_vocab(self):
        # JC has a native LS-DYNA tabulated card (MAT_224) and the JC-family
        # activity/ensemble classes.
        assert JOHNSON_COOK.tabulated_card == "MAT_224"
        assert JOHNSON_COOK.activity_class == "dyn:JCCalibrationActivity"
        assert JOHNSON_COOK.ensemble_activity_class == "dyn:EnsembleCalibrationActivity"
        assert JOHNSON_COOK.ensemble_card_class == "dyn:EnsembleParameterCard"
        assert JOHNSON_COOK.bounds_link_prop == "dyn:usedJCBounds"

    def test_analytic_stress_column(self):
        # Matches dyn:JCPredictedStress hasDefaultColumnName.
        assert JOHNSON_COOK.stress_column == "sigma_jc"


# ============================================================================
# Zerilli-Armstrong descriptors (bounds metadata only until P4 stress)
# ============================================================================

class TestZerilliArmstrongDescriptors:

    def test_fcc_param_names(self):
        assert ZERILLI_ARMSTRONG_FCC.param_names == (
            "C1", "C2", "C3", "C4", "C5", "m",
        )

    def test_bcc_param_names_add_c6_and_n(self):
        assert ZERILLI_ARMSTRONG_BCC.param_names == (
            "C1", "C2", "C3", "C4", "C5", "C6", "n",
        )

    def test_both_share_family_and_selector(self):
        for m in (ZERILLI_ARMSTRONG_FCC, ZERILLI_ARMSTRONG_BCC):
            assert m.family == "zerilli_armstrong"
            assert m.selector == "crystal_structure"
            assert m.bounds_class == "dyn:ZAParameterBounds"

    def test_bounds_props_cover_every_param(self):
        for m in (ZERILLI_ARMSTRONG_FCC, ZERILLI_ARMSTRONG_BCC):
            assert tuple(m.bounds_props) == m.param_names

    def test_c1_and_exponent_reuse_gray_zone_children(self):
        assert ZERILLI_ARMSTRONG_FCC.bounds_props["C1"] == "dyn:hasZAYieldStrength"
        assert ZERILLI_ARMSTRONG_FCC.bounds_props["m"] == "dyn:hasZAHardeningExponent"
        assert ZERILLI_ARMSTRONG_BCC.bounds_props["n"] == "dyn:hasZAHardeningExponent"

    def test_stress_backends_present(self):
        # P4a landed the MAT_065 flow-stress equation on both variants.
        for m in (ZERILLI_ARMSTRONG_FCC, ZERILLI_ARMSTRONG_BCC):
            assert callable(m.stress_np)
            assert callable(m.stress_torch)

    def test_registered_under_variant_keys(self):
        assert get_model("zerilli_armstrong_fcc") is ZERILLI_ARMSTRONG_FCC
        assert get_model("zerilli_armstrong_bcc") is ZERILLI_ARMSTRONG_BCC

    def test_models_for_family_returns_both_variants(self):
        keys = {m.key for m in models_for_family("zerilli_armstrong")}
        assert keys == {"zerilli_armstrong_fcc", "zerilli_armstrong_bcc"}

    def test_models_for_family_johnson_cook_single(self):
        variants = models_for_family("johnson_cook")
        assert [m.key for m in variants] == ["johnson_cook"]

    def test_models_for_family_unknown_empty(self):
        assert models_for_family("no_such_family") == ()


# ============================================================================
# ParameterBounds — dict-backed container + named-access bridge
# ============================================================================

class TestParameterBounds:

    def test_item_access(self):
        pb = ParameterBounds(bounds={"A": (1.0, 2.0), "B": (3.0, 4.0)})
        assert pb["A"] == (1.0, 2.0)
        assert pb["B"] == (3.0, 4.0)

    def test_defaults(self):
        pb = ParameterBounds(bounds={"A": (0.0, 1.0)})
        assert pb.source_uri == ""
        assert pb.level == 1
        assert pb.value_digest == ""

    @pytest.mark.parametrize("source, digest, used", [
        ("u", "d", {"u": "d"}),
        ("u", "", {}),      # read before cards had checksums
        ("", "d", {}),      # no card named: nothing to link
    ])
    def test_used_is_what_a_run_records(self, source, digest, used):
        pb = ParameterBounds(bounds={"A": (0.0, 1.0)}, source_uri=source, value_digest=digest)
        assert pb.used() == used

    def test_contains_and_iter_and_names(self):
        pb = ParameterBounds(bounds={"A": (0.0, 1.0), "n": (0.1, 0.9)})
        assert "A" in pb and "missing" not in pb
        assert list(pb) == ["A", "n"]
        assert pb.names() == ("A", "n")

    def test_param_read_is_item_access_only(self):
        # The P6e bridge is gone: parameters are read by item access; the
        # real fields stay attribute-accessible.
        pb = ParameterBounds(bounds={"A": (10.0, 20.0)}, source_uri="u", level=2)
        assert pb["A"] == (10.0, 20.0)
        assert pb.source_uri == "u"
        assert pb.level == 2
        # Attribute access to a parameter no longer resolves.
        with pytest.raises(AttributeError):
            _ = pb.A

    def test_missing_param_raises_keyerror(self):
        pb = ParameterBounds(bounds={"A": (0.0, 1.0)})
        with pytest.raises(KeyError):
            _ = pb["does_not_exist"]

"""Tests for dynamat.models.constitutive.base.

Covers :func:`context_from_dataset`, the single source for the scalar
:class:`ModelContext` every caller that evaluates a stress backend
against a ``CalibrationDataset`` needs.

It exists because the two fields Zerilli-Armstrong requires
(``T_room`` / ``T_melt``) are exactly the two a Johnson-Cook-era call
site forgets: JC reads only ``edot_ref`` and tolerates the omission, ZA
raises.  Six call sites hand-rolled the same three-field construction
and one of them (the PINN ensemble's consensus assessment) had already
drifted to ``edot_ref``-only.

Validates that:
- All three fields are read off the dataset, with ``melting_point``
  mapping to ``T_melt``.
- Absent / falsy fields fall back to the documented defaults
  (``edot_ref`` 1.0, ``T_room`` 293.0 K, ``T_melt`` ``None``).
- ``None`` input yields the all-defaults context.
- ``mu_coeffs`` stays the temperature-independent ``(1, 0, 0)``.
- The result is a frozen :class:`ModelContext` (safe to share).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dynamat.models.constitutive import ModelContext, context_from_dataset


class TestContextFromDataset:

    def test_reads_all_three_fields_off_the_dataset(self):
        ds = SimpleNamespace(edot_ref=1000.0, T_room=300.0, melting_point=1700.0)
        ctx = context_from_dataset(ds)
        assert ctx.edot_ref == pytest.approx(1000.0)
        assert ctx.T_room == pytest.approx(300.0)
        assert ctx.T_melt == pytest.approx(1700.0)

    def test_melting_point_maps_to_t_melt(self):
        # The dataset field is `melting_point`; the context field is
        # `T_melt`.  The rename is the whole reason a hand-rolled copy
        # gets it wrong.
        ctx = context_from_dataset(SimpleNamespace(melting_point=1811.0))
        assert ctx.T_melt == pytest.approx(1811.0)

    def test_absent_fields_use_documented_defaults(self):
        ctx = context_from_dataset(SimpleNamespace(tests=[]))
        assert ctx.edot_ref == pytest.approx(1.0)
        assert ctx.T_room == pytest.approx(293.0)
        assert ctx.T_melt is None

    def test_none_dataset_yields_all_defaults(self):
        assert context_from_dataset(None) == ModelContext()

    def test_falsy_edot_ref_falls_back_rather_than_dividing_by_zero(self):
        # edot_ref divides the rate term; 0 would produce inf/NaN stress,
        # so a falsy value takes the 1.0 quasi-static default.
        ctx = context_from_dataset(SimpleNamespace(edot_ref=0.0, T_room=0.0))
        assert ctx.edot_ref == pytest.approx(1.0)
        assert ctx.T_room == pytest.approx(293.0)

    def test_mu_coeffs_stay_temperature_independent(self):
        ctx = context_from_dataset(SimpleNamespace(edot_ref=500.0))
        assert ctx.mu_coeffs == (1.0, 0.0, 0.0)

    def test_returns_a_frozen_model_context(self):
        ctx = context_from_dataset(SimpleNamespace(edot_ref=1.0))
        assert isinstance(ctx, ModelContext)
        with pytest.raises(Exception):
            ctx.edot_ref = 2.0

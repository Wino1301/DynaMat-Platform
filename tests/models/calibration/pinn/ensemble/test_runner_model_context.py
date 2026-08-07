"""Tests for ``EnsembleRunner._model_context``.

The scalar :class:`ModelContext` this builds is the only thing standing
between a Zerilli-Armstrong ensemble and a post-training crash: it is
threaded into ``rederive_seed_snapshot`` (per seed) and
``aggregate_seed_results`` (consensus), and the ZA backends raise on a
context whose ``T_melt`` is ``None``.

The regression this pins: the helper used to probe the *dataset* for a
``model_context()`` factory.  That method lives on ``CalibrationState``,
not on ``CalibrationDataset``, so the probe always missed and returned
``None``.  Johnson-Cook tolerates a ``None`` ctx, so nothing broke until
the first ZA ensemble — where all seven seeds trained to completion and
then failed re-derivation, one after another, with
``ctx.T_melt=None``.

Validates that:
- ``edot_ref`` / ``T_room`` / ``T_melt`` are read off the dataset's own
  fields, which is what makes a ZA re-derivation possible.
- A dataset carrying an (irrelevant) ``model_context`` attribute does
  not divert the build — the dataset fields still win.
- Missing fields fall back to the ``ModelContext`` defaults rather than
  raising, so a minimal JC dataset still yields a usable context.
"""

from __future__ import annotations

import types

from dynamat.models.calibration.pinn.ensemble.runner import EnsembleRunner


def _runner(tmp_path, dataset):
    """An ``EnsembleRunner`` bound to ``dataset``, bypassing ``__init__``.

    ``_model_context`` reads only ``self.dataset``; constructing a real
    runner would demand an ``EnsembleConfig`` and a ``TrainingConfig``
    that have no bearing on the context.
    """
    runner = object.__new__(EnsembleRunner)
    runner.dataset = dataset
    return runner


def test_model_context_reads_dataset_fields(tmp_path):
    dataset = types.SimpleNamespace(
        edot_ref=1700.0, T_room=298.0, melting_point=1673.0,
    )
    ctx = _runner(tmp_path, dataset)._model_context()

    assert ctx.edot_ref == 1700.0
    assert ctx.T_room == 298.0
    assert ctx.T_melt == 1673.0


def test_model_context_ignores_a_model_context_attribute(tmp_path):
    """A ``model_context`` attribute must not shadow the dataset fields.

    The old implementation preferred such a factory; anything that
    grows one later (a state object passed by mistake, a test double)
    must not be able to reintroduce a ``T_melt=None`` context.
    """
    dataset = types.SimpleNamespace(
        edot_ref=1700.0,
        T_room=298.0,
        melting_point=1673.0,
        model_context=lambda: None,
    )
    ctx = _runner(tmp_path, dataset)._model_context()

    assert ctx is not None
    assert ctx.T_melt == 1673.0


def test_model_context_falls_back_to_defaults(tmp_path):
    """A dataset without the ZA fields still yields a JC-usable context."""
    ctx = _runner(tmp_path, types.SimpleNamespace())._model_context()

    assert ctx.edot_ref == 1.0
    assert ctx.T_room == 293.0
    assert ctx.T_melt is None

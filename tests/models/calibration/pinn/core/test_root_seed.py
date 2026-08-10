"""Tests for the root seed and the ensemble shape on ``TrainingConfig``.

The operator authors exactly one seed, ``root_seed`` (``dyn:hasRootSeed``,
Architecture group).  What it means depends on the run:

- single-seed — the trainer's seed, mirrored onto ``seed``;
- ensemble — the entropy the member seeds are *spawned* from, so one
  integer reproduces the whole ensemble.

Before 2026-08-06 the members came from :func:`secrets.randbelow`, which
is unreproducible from any input: a published ensemble's seeds were
recorded on each member's card but could never be regenerated.  And the
form never rendered ``dyn:hasSeed`` at all (it is read-only and
domain-free), so ``_get("hasSeed", 42)`` always returned 42 and every
single-seed run was silently pinned to that seed.

``ensemble_enabled`` / ``ensemble_size`` live on the config for the same
round-trip reason: they were wizard-page widgets, so the ensemble shape
never reached the TTL and the run-folder loader re-derived the member
count by counting seed directories.

Validates that:
- ``spawn_seeds`` is deterministic in ``(root, n)``, moves with the root,
  is prefix-stable in ``n``, and yields distinct in-range seeds;
- ``sequential_seeds`` (the 2026-08-10 seed-campaign rule: form seed,
  then +1 per member) yields the exact arithmetic run, and rejects
  out-of-range starts, non-positive counts, and SEED_MAX overflow;
- seeds and the ensemble shape are validated at construction;
- ``EnsembleConfig`` derives its slate from the config's root, still
  honours an explicit slate, and rejects a slate that disagrees with
  ``n_seeds`` or repeats itself.
"""

from __future__ import annotations

import pytest

from dynamat.models.calibration.pinn.core.config import (  # noqa: E402
    MIN_CAMPAIGN_SIZE,
    MIN_ENSEMBLE_MEMBERS,
    SEED_MAX,
    TrainingConfig,
    sequential_seeds,
    spawn_seeds,
)


class TestSpawnSeeds:
    """One integer reproduces an ensemble."""

    def test_deterministic_in_root_and_count(self):
        assert spawn_seeds(42, 5) == spawn_seeds(42, 5)

    def test_different_roots_give_different_slates(self):
        assert spawn_seeds(42, 5) != spawn_seeds(43, 5)

    def test_prefix_stable_in_n(self):
        """Growing an ensemble keeps the members it already had.

        SeedSequence draws a stream, so the first k of n are the same as
        the first k of k — re-running a 3-seed ensemble as 5 seeds adds
        members rather than replacing them.
        """
        assert spawn_seeds(42, 3) == spawn_seeds(42, 5)[:3]

    @pytest.mark.parametrize("n", [1, 3, 5, 20])
    def test_seeds_are_distinct_and_in_range(self, n):
        seeds = spawn_seeds(42, n)
        assert len(seeds) == n
        assert len(set(seeds)) == n
        assert all(0 <= s <= SEED_MAX for s in seeds)

    def test_zero_root_is_valid(self):
        assert len(spawn_seeds(0, 3)) == 3

    @pytest.mark.parametrize("bad", [-1, SEED_MAX + 1])
    def test_out_of_range_root_rejected(self, bad):
        with pytest.raises(ValueError, match="root_seed must be in"):
            spawn_seeds(bad, 3)

    @pytest.mark.parametrize("n", [0, -1])
    def test_non_positive_count_rejected(self, n):
        with pytest.raises(ValueError, match="n must be positive"):
            spawn_seeds(42, n)


class TestSequentialSeeds:
    """Two numbers reproduce a seed campaign: seed, seed+1, ..."""

    def test_exact_arithmetic_run(self):
        assert sequential_seeds(42, 5) == [42, 43, 44, 45, 46]

    def test_single_member_is_allowed(self):
        """The helper has no campaign floor — that's the form's job."""
        assert sequential_seeds(7, 1) == [7]

    def test_last_seed_may_touch_seed_max(self):
        assert sequential_seeds(SEED_MAX - 2, 3)[-1] == SEED_MAX

    @pytest.mark.parametrize("bad", [-1, SEED_MAX + 1])
    def test_out_of_range_start_rejected(self, bad):
        with pytest.raises(ValueError, match="start_seed must be in"):
            sequential_seeds(bad, 3)

    @pytest.mark.parametrize("n", [0, -1])
    def test_non_positive_count_rejected(self, n):
        with pytest.raises(ValueError, match="n must be positive"):
            sequential_seeds(42, n)

    def test_overflow_past_seed_max_rejected(self):
        with pytest.raises(ValueError, match="overflow SEED_MAX"):
            sequential_seeds(SEED_MAX - 1, 3)

    def test_campaign_floor_sits_below_the_ensemble_floor(self):
        """A campaign may top up an existing passer pool; the 3-member
        rule bites at merge time, not at campaign time."""
        assert 1 < MIN_CAMPAIGN_SIZE < MIN_ENSEMBLE_MEMBERS


class TestTrainingConfigSeeds:
    """``root_seed`` and ``seed`` are separate facts, both validated."""

    def test_defaults(self):
        cfg = TrainingConfig()
        assert cfg.root_seed == 42
        assert cfg.seed == 42

    def test_they_can_differ(self):
        # An ensemble member records the shared root plus its own seed.
        cfg = TrainingConfig(root_seed=42, seed=1722418523)
        assert (cfg.root_seed, cfg.seed) == (42, 1722418523)

    @pytest.mark.parametrize("field", ["root_seed", "seed"])
    @pytest.mark.parametrize("bad", [-1, SEED_MAX + 1, 1.5, "42", None])
    def test_invalid_seed_rejected(self, field, bad):
        with pytest.raises(ValueError, match="must be an int in"):
            TrainingConfig(**{field: bad})

    @pytest.mark.parametrize("field", ["root_seed", "seed"])
    def test_bool_is_not_an_int_here(self, field):
        # bool subclasses int; True would silently become seed 1.
        with pytest.raises(ValueError, match="must be an int in"):
            TrainingConfig(**{field: True})


class TestTrainingConfigEnsembleShape:
    """The ensemble shape rides on the config so it round-trips."""

    def test_defaults_single_seed(self):
        cfg = TrainingConfig()
        assert cfg.ensemble_enabled is False
        assert cfg.ensemble_size == 5

    def test_enabled_with_valid_size(self):
        cfg = TrainingConfig(ensemble_enabled=True, ensemble_size=7)
        assert (cfg.ensemble_enabled, cfg.ensemble_size) == (True, 7)

    @pytest.mark.parametrize("size", [0, 1])
    def test_too_few_members_rejected_when_enabled(self, size):
        """Floor is the CAMPAIGN's (2) since 2026-08-10 — a campaign of
        two legitimately tops up an existing passer pool."""
        with pytest.raises(ValueError, match="ensemble_size must be >="):
            TrainingConfig(ensemble_enabled=True, ensemble_size=size)

    def test_campaign_of_two_is_valid(self):
        cfg = TrainingConfig(ensemble_enabled=True, ensemble_size=2)
        assert cfg.ensemble_size == 2

    @pytest.mark.parametrize("size", [0, 1, 2])
    def test_size_unchecked_when_disabled(self, size):
        # Toggling campaign mode off must not become a validation error
        # over a field the run will never read.
        assert TrainingConfig(ensemble_size=size).ensemble_size == size

    def test_floor_matches_the_shacl_shape(self):
        assert MIN_ENSEMBLE_MEMBERS == 3
        assert MIN_CAMPAIGN_SIZE == 2


class TestEnsembleConfigDerivesFromRoot:
    """``EnsembleConfig`` spawns its slate from the config's root seed."""

    def _cfg(self, **kw):
        from dynamat.models.calibration.pinn.ensemble.runner import (
            EnsembleConfig,
        )
        return EnsembleConfig(**kw)

    def test_slate_comes_from_the_root(self):
        cfg = self._cfg(n_seeds=4, training_config=TrainingConfig(root_seed=42))
        assert cfg.seeds == spawn_seeds(42, 4)

    def test_same_root_reproduces_the_ensemble(self):
        a = self._cfg(n_seeds=5, training_config=TrainingConfig(root_seed=7))
        b = self._cfg(n_seeds=5, training_config=TrainingConfig(root_seed=7))
        assert a.seeds == b.seeds

    def test_changing_the_root_changes_the_members(self):
        a = self._cfg(n_seeds=5, training_config=TrainingConfig(root_seed=7))
        b = self._cfg(n_seeds=5, training_config=TrainingConfig(root_seed=8))
        assert a.seeds != b.seeds

    def test_no_training_config_still_yields_a_slate(self):
        cfg = self._cfg(n_seeds=3)
        assert len(cfg.seeds) == 3
        assert len(set(cfg.seeds)) == 3

    def test_explicit_slate_still_wins(self):
        cfg = self._cfg(n_seeds=3, seeds=[11, 22, 33],
                        training_config=TrainingConfig(root_seed=42))
        assert cfg.seeds == [11, 22, 33]

    def test_labels_pair_with_the_slate(self):
        cfg = self._cfg(n_seeds=4, training_config=TrainingConfig(root_seed=42))
        assert len(cfg.labels) == len(cfg.seeds)

    def test_count_mismatch_rejected(self):
        """Silent until 2026-08-06: ``labels`` came from ``n_seeds`` while
        the run loop walked ``seeds``, so a mismatch left the member count
        on disk disagreeing with the one recorded on the activity."""
        with pytest.raises(ValueError, match="explicit seeds but"):
            self._cfg(n_seeds=5, seeds=[1, 2, 3])

    def test_repeats_rejected(self):
        with pytest.raises(ValueError, match="repeats"):
            self._cfg(n_seeds=3, seeds=[7, 7, 9])

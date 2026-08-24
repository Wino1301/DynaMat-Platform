"""Tests for dynamat.models.constitutive.registry.

Covers the key -> :class:`ConstitutiveModel` lookup table that lets
calibration code resolve a model by string instead of importing a
specific equation module.  The registry is module-global and populated
at import time, so these tests assert *invariants* over its contents
rather than freezing the whole table: a fourth model registered later
must not break them.

Validates that:
- The three shipped models (Johnson-Cook, ZA FCC, ZA BCC) are registered
  at import and resolve to the descriptors their modules define.
- ``available_models`` is sorted, which ``get_model``'s error message and
  ``models_for_family``'s ordering both rely on.
- Re-registering a key raises rather than silently replacing — keys are
  unique and re-registration is a programming error, not an update.
- A missing key raises ``KeyError`` whose message names what *is*
  registered, so a typo is self-diagnosing.
- ``models_for_family`` groups variants correctly: a single-variant
  family returns one entry whose key equals the family, a selector-driven
  family returns one entry per variant ordered by key, and an unknown
  family returns empty rather than raising.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from dynamat.models.constitutive import (
    JOHNSON_COOK,
    ZERILLI_ARMSTRONG_BCC,
    ZERILLI_ARMSTRONG_FCC,
    available_models,
    get_model,
    models_for_family,
    register_model,
)
from dynamat.models.constitutive import registry as registry_mod


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def isolated_registry(monkeypatch):
    """A copy of the live registry, so registrations cannot leak."""
    snapshot = dict(registry_mod._REGISTRY)
    monkeypatch.setattr(registry_mod, "_REGISTRY", snapshot)
    return snapshot


# ============================================================================
# Registration at import
# ============================================================================

class TestShippedRegistrations:
    """The three models registered at module import."""

    def test_all_three_shipped_models_are_registered(self):
        keys = available_models()
        assert "johnson_cook" in keys
        assert "zerilli_armstrong_fcc" in keys
        assert "zerilli_armstrong_bcc" in keys

    def test_keys_resolve_to_the_descriptors_their_modules_define(self):
        assert get_model("johnson_cook") is JOHNSON_COOK
        assert get_model("zerilli_armstrong_fcc") is ZERILLI_ARMSTRONG_FCC
        assert get_model("zerilli_armstrong_bcc") is ZERILLI_ARMSTRONG_BCC

    def test_available_models_is_sorted(self):
        keys = available_models()
        assert list(keys) == sorted(keys)

    def test_registered_key_matches_the_descriptor_key(self):
        for key in available_models():
            assert get_model(key).key == key


# ============================================================================
# register_model
# ============================================================================

class TestRegisterModel:
    """Registration and its uniqueness guarantee."""

    def test_registers_a_new_key(self, isolated_registry):
        novel = replace(JOHNSON_COOK, key="test_only_model")
        register_model(novel)
        assert get_model("test_only_model") is novel
        assert "test_only_model" in available_models()

    def test_duplicate_key_raises_value_error(self, isolated_registry):
        with pytest.raises(ValueError):
            register_model(JOHNSON_COOK)

    def test_duplicate_key_error_names_the_key(self, isolated_registry):
        with pytest.raises(ValueError, match="johnson_cook"):
            register_model(JOHNSON_COOK)

    def test_failed_registration_leaves_the_incumbent_in_place(
        self, isolated_registry
    ):
        impostor = replace(JOHNSON_COOK, display_name="Impostor")
        with pytest.raises(ValueError):
            register_model(impostor)
        assert get_model("johnson_cook") is JOHNSON_COOK


# ============================================================================
# get_model
# ============================================================================

class TestGetModel:
    """Lookup and its self-diagnosing failure."""

    def test_unknown_key_raises_key_error(self):
        with pytest.raises(KeyError):
            get_model("no_such_model")

    def test_unknown_key_error_lists_the_registered_keys(self):
        with pytest.raises(KeyError) as excinfo:
            get_model("no_such_model")
        message = str(excinfo.value)
        for key in available_models():
            assert key in message

    def test_unknown_key_error_does_not_chain_the_raw_lookup(self):
        with pytest.raises(KeyError) as excinfo:
            get_model("no_such_model")
        assert excinfo.value.__cause__ is None


# ============================================================================
# models_for_family
# ============================================================================

class TestModelsForFamily:
    """Family grouping, ordering, and the unknown-family case."""

    def test_single_variant_family_returns_one_entry_keyed_by_family(self):
        models = models_for_family("johnson_cook")
        assert len(models) == 1
        assert models[0].key == "johnson_cook"

    def test_selector_driven_family_returns_every_variant(self):
        models = models_for_family("zerilli_armstrong")
        assert len(models) == 2
        assert {m.key for m in models} == {
            "zerilli_armstrong_bcc",
            "zerilli_armstrong_fcc",
        }

    def test_variants_are_ordered_by_key(self):
        models = models_for_family("zerilli_armstrong")
        assert [m.key for m in models] == sorted(m.key for m in models)

    def test_every_returned_model_belongs_to_the_requested_family(self):
        for family in ("johnson_cook", "zerilli_armstrong"):
            for model in models_for_family(family):
                assert model.family == family

    def test_unknown_family_returns_empty_rather_than_raising(self):
        assert models_for_family("no_such_family") == ()

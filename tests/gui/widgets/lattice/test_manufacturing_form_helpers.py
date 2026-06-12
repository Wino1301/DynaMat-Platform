"""Unit tests for the pure helpers on the Batch Model Designer sub-form.

The per-batch mesh-model migration (P3) added an FEA mesh-variant mode
to ``_ManufacturingSubForm`` (model-kind toggle) plus an edit-overwrite
flow. Full QWidget instantiation is exercised by the live in-app test;
here we pin the *pure* helpers — form-data → config transforms, the
scalar caster, and the edit-slot parser — which carry the behaviour the
FEA-variant Run/Save depends on.

These methods read only their arguments (via the module-level
``_scalar_value`` / ``_qv_value`` helpers), so they're driven on a
bare instance built with ``object.__new__`` to skip the Qt machinery.

Validates:

- ``_scalar_value`` casts present fields, returns ``None`` for blank /
  missing / un-castable values.
- ``_build_specimen_transform`` packs the three translation axes into
  the ``translation_mm`` triple, defaulting to identity.
- ``_build_lattice_porosity`` / ``_build_monolithic_porosity`` map
  ontology predicates onto the porosity-config dataclass fields.
- ``_compose_transform_offset`` folds the per-specimen translation (mm)
  into a cell-fractional ``origin_offset_frac``; no-op without a
  translation or cell lengths.
- ``_parse_model_number`` extracts ``NNN`` from a ``_ModelGen_{NNN}``
  bundle path (edit-overwrite slot resolution).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.gui.widgets.lattice.manufacturing_form_widget import (
    _ManufacturingSubForm,
    _scalar_value,
)

DYN = "https://dynamat.utep.edu/ontology#"


class _UnboundCaller:
    """Calls ``_ManufacturingSubForm`` methods with ``self=None``.

    The transform / porosity builders use ``self`` only as a namespace
    (they read their arguments via the module-level ``_scalar_value`` /
    ``_qv_value`` helpers), so binding to ``None`` exercises them without
    constructing the QWidget — PyQt forbids an uninitialised instance.
    """

    def __getattr__(self, name):
        method = getattr(_ManufacturingSubForm, name)
        return lambda *args, **kwargs: method(None, *args, **kwargs)


@pytest.fixture
def sub():
    """A stand-in that invokes the sub-form's pure methods with no Qt init."""
    return _UnboundCaller()


def _qv(value: float) -> dict:
    return {"value": value, "unit": "unit:MilliM", "pattern": "quantity_value"}


# ---------------------------------------------------------------------------
# _scalar_value (module-level)
# ---------------------------------------------------------------------------

class TestScalarValue:

    def test_casts_present_float(self):
        assert _scalar_value({f"{DYN}hasX": "0.25"}, "hasX", float) == 0.25

    def test_casts_present_int(self):
        assert _scalar_value({f"{DYN}hasSeed": "7"}, "hasSeed", int) == 7

    def test_missing_is_none(self):
        assert _scalar_value({}, "hasX", float) is None

    def test_blank_is_none(self):
        assert _scalar_value({f"{DYN}hasX": ""}, "hasX", float) is None

    def test_uncastable_is_none(self):
        assert _scalar_value({f"{DYN}hasX": "abc"}, "hasX", float) is None


# ---------------------------------------------------------------------------
# _build_specimen_transform
# ---------------------------------------------------------------------------

class TestBuildSpecimenTransform:

    def test_identity_when_empty(self, sub):
        out = sub._build_specimen_transform({})
        assert out == {"translation_mm": (0.0, 0.0, 0.0)}

    def test_reads_three_axes(self, sub):
        form = {
            f"{DYN}hasSpecimenTranslationX": _qv(0.5),
            f"{DYN}hasSpecimenTranslationY": _qv(-0.25),
            f"{DYN}hasSpecimenTranslationZ": _qv(1.0),
        }
        out = sub._build_specimen_transform(form)
        assert out == {"translation_mm": (0.5, -0.25, 1.0)}


# ---------------------------------------------------------------------------
# Porosity builders
# ---------------------------------------------------------------------------

class TestBuildLatticePorosity:

    def test_maps_predicates_to_fields(self, sub):
        form = {
            f"{DYN}hasInterfaceFraction": "0.4",
            f"{DYN}hasInterfaceWidthFraction": "0.1",
            f"{DYN}hasBulkFractionPhase1": "0.05",
            f"{DYN}hasInterfaceSeed": "13",
            f"{DYN}hasBulkSeedPhase1": "21",
        }
        por = sub._build_lattice_porosity(form)
        assert por.interface_fraction == 0.4
        assert por.interface_width_pct == 0.1
        assert por.bulk_fraction_phase1 == 0.05
        assert por.interface_seed == 13
        assert por.bulk_seed_phase1 == 21

    def test_empty_form_uses_defaults(self, sub):
        por = sub._build_lattice_porosity({})
        assert por.interface_fraction == 0.0
        assert por.interface_seed is None


class TestBuildMonolithicPorosity:

    def test_bulk_fraction_mapped(self, sub):
        form = {
            f"{DYN}hasBulkFractionPhase1": "0.08",
            f"{DYN}hasBulkClusterSigma": "1.5",
            f"{DYN}hasBulkSeedPhase1": "99",
        }
        por = sub._build_monolithic_porosity(form)
        assert por.bulk_fraction == 0.08
        assert por.bulk_cluster_size == 1.5
        assert por.bulk_seed == 99


# ---------------------------------------------------------------------------
# _compose_transform_offset
# ---------------------------------------------------------------------------

class TestComposeTransformOffset:

    def test_folds_translation_into_offset(self, sub):
        # cell length 1.0 mm; 0.5 mm translation → 0.5 fractional offset.
        config_kwargs = {"cell_lengths_mm": (1.0, 1.0, 1.0)}
        form = {f"{DYN}hasSpecimenTranslationX": _qv(0.5)}
        sub._compose_transform_offset(config_kwargs, form)
        ox, oy, oz = config_kwargs["origin_offset_frac"]
        assert ox == pytest.approx(0.5)
        assert oy == 0.0 and oz == 0.0

    def test_wraps_modulo_one(self, sub):
        # 1.5 mm / 1.0 mm cell → 1.5 → wraps to 0.5.
        config_kwargs = {"cell_lengths_mm": (1.0, 1.0, 1.0)}
        form = {f"{DYN}hasSpecimenTranslationX": _qv(1.5)}
        sub._compose_transform_offset(config_kwargs, form)
        assert config_kwargs["origin_offset_frac"][0] == pytest.approx(0.5)

    def test_sums_with_existing_design_offset(self, sub):
        config_kwargs = {
            "cell_lengths_mm": (2.0, 2.0, 2.0),
            "origin_offset_frac": (0.25, 0.0, 0.0),
        }
        # 1.0 mm / 2.0 mm = 0.5 fractional, + 0.25 design = 0.75.
        form = {f"{DYN}hasSpecimenTranslationX": _qv(1.0)}
        sub._compose_transform_offset(config_kwargs, form)
        assert config_kwargs["origin_offset_frac"][0] == pytest.approx(0.75)

    def test_noop_without_translation(self, sub):
        config_kwargs = {"cell_lengths_mm": (1.0, 1.0, 1.0)}
        sub._compose_transform_offset(config_kwargs, {})
        assert "origin_offset_frac" not in config_kwargs

    def test_noop_without_cell_lengths(self, sub):
        config_kwargs = {}
        form = {f"{DYN}hasSpecimenTranslationX": _qv(0.5)}
        sub._compose_transform_offset(config_kwargs, form)
        assert "origin_offset_frac" not in config_kwargs


# ---------------------------------------------------------------------------
# _parse_model_number (static)
# ---------------------------------------------------------------------------

class TestParseModelNumber:

    def test_extracts_slot_number(self):
        p = Path("/data/batches/BATCH-T/BATCH-T_ModelGen_007/BATCH-T_ModelGen_007.ttl")
        assert _ManufacturingSubForm._parse_model_number(p) == 7

    def test_non_modelgen_folder_is_none(self):
        p = Path("/data/batches/BATCH-T/some_other_folder/x.ttl")
        assert _ManufacturingSubForm._parse_model_number(p) is None

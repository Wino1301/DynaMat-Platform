"""Tests for dynamat.gui.widgets.analysis.shpb.pages.equipment_page.

``EquipmentPage`` configures the SHPB equipment + test-condition
form, drives the dependency manager for inline constraints, and
auto-computes pulse characteristics from the chosen equipment.

Almost the entire surface is UI-coupled (form_builder generates
the form from the ontology, dependency_manager wires constraints,
SpecimenLoader queries equipment properties).  This file covers
the pure-logic islands that don't depend on ``_setup_ui`` having
built the form.

Validates that:
- Class contracts: REQUIRES is (``dyn:performedOn`` +
  ``dyn:hasDataSeries``); PROVIDES is the 13 documented URIs
  (3 bars + 2 gauges + momentum trap + pulse shaper + striker
  velocity / launch pressure + 4 pulse characteristics).
- Construction: title 'Configure Equipment', subtitle non-empty;
  ``specimen_loader`` / ``form_widget`` / ``form_builder`` /
  ``dependency_manager`` all start as ``None``.
- ``_get_form_test_date``:
  - Returns today's date when ``form_widget`` is None (defensive
    default).
  - Returns today's date when ``form_widget`` lacks ``form_fields``.
  - Returns today's date when ``hasTestDate`` is absent from
    ``form_fields``.
  - Returns the YYYYMMDD-formatted date from a stub QDateEdit
    when present.
- ``_generate_elastic_test_id``:
  - Uses today's date as default when ``test_date`` is None /
    empty.
  - Format is ``ELASTIC_SHPB_<YYYYMMDD>_<NNNN>`` (4-digit zero-
    padded sequence).
  - Returns ``_0001`` when ``ELASTIC_DIR`` does not exist.
  - Returns ``_0001`` when ``ELASTIC_DIR`` exists but contains
    no matching tests for the date.
  - Returns ``max(existing seq) + 1`` when matching tests exist.
  - Ignores subdirectories with non-matching prefixes (other
    dates) and entries with non-integer suffixes (defensive).
- ``_extract_equipment_properties`` early-return branches:
  - Returns False (with logger.error) when ``specimen_loader``
    is None.
  - Returns False when ``equipment_form_data`` is None / empty.
  - Returns False when any required bar URI is missing.
"""

from __future__ import annotations

from datetime import date as date_cls
from types import SimpleNamespace

import pytest

from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS
from dynamat.gui.widgets.analysis.shpb.pages.equipment_page import (
    EquipmentPage,
)


@pytest.fixture
def fresh_state():
    return SimpleNamespace(
        is_elastic=False,
        _loaded_from_previous=False,
        specimen_id=None,
        specimen_uri=None,
        test_id=None,
        equipment_form_data={},
        equipment_properties=None,
        gauge_mapping={},
        sampling_interval=None,
        pulse_characteristics=None,
    )


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = EquipmentPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Class contracts
# ============================================================================

class TestClassContracts:

    def test_requires(self):
        assert set(EquipmentPage.REQUIRES) == {
            "dyn:performedOn",
            "dyn:hasDataSeries",
        }

    def test_provides_count(self):
        # Documented: 13 outputs.
        assert len(EquipmentPage.PROVIDES) == 13

    def test_provides_bars(self):
        for uri in (
            "dyn:hasIncidentBar",
            "dyn:hasTransmissionBar",
            "dyn:hasStrikerBar",
        ):
            assert uri in EquipmentPage.PROVIDES

    def test_provides_gauges(self):
        for uri in (
            "dyn:hasIncidentStrainGauge",
            "dyn:hasTransmissionStrainGauge",
        ):
            assert uri in EquipmentPage.PROVIDES

    def test_provides_optional_equipment(self):
        for uri in ("dyn:hasMomentumTrap", "dyn:hasPulseShaper"):
            assert uri in EquipmentPage.PROVIDES

    def test_provides_test_conditions(self):
        for uri in (
            "dyn:hasStrikerVelocity",
            "dyn:hasStrikerLaunchPressure",
        ):
            assert uri in EquipmentPage.PROVIDES

    def test_provides_pulse_characteristics(self):
        # 4 documented pulse-characteristic outputs.
        for uri in (
            "dyn:hasPulseDuration",
            "dyn:hasPulseLength",
            "dyn:hasPulseStrainAmplitude",
            "dyn:hasPulseStressAmplitude",
        ):
            assert uri in EquipmentPage.PROVIDES


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Configure Equipment"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_specimen_loader_starts_none(self, page):
        assert page.specimen_loader is None

    def test_form_widget_starts_none(self, page):
        assert page.form_widget is None

    def test_form_builder_starts_none(self, page):
        # Unlike most pages, EquipmentPage builds the form_builder
        # inside _setup_ui (not __init__).
        assert page.form_builder is None

    def test_dependency_manager_starts_none(self, page):
        assert page.dependency_manager is None


# ============================================================================
# _get_form_test_date
# ============================================================================

class TestGetFormTestDate:
    """Defensive default contract: returns today's date when form not built."""

    def test_returns_today_when_form_widget_none(self, page):
        assert page.form_widget is None
        result = page._get_form_test_date()
        # Today in YYYYMMDD.
        assert result == date_cls.today().strftime("%Y%m%d")

    def test_returns_today_when_form_fields_missing(self, page):
        page.form_widget = SimpleNamespace()  # no form_fields attribute
        result = page._get_form_test_date()
        assert result == date_cls.today().strftime("%Y%m%d")

    def test_returns_today_when_date_field_missing(self, page):
        page.form_widget = SimpleNamespace(form_fields={})
        result = page._get_form_test_date()
        assert result == date_cls.today().strftime("%Y%m%d")

    def test_returns_widget_date_when_present(self, page):
        # Stub a QDateEdit-like widget with a .date() method returning
        # an object that responds to .toString("yyyyMMdd").
        class _QDateStub:
            def toString(self, fmt):
                # Verify the requested format string matches the source.
                assert fmt == "yyyyMMdd"
                return "20260519"

        class _DateWidgetStub:
            def date(self):
                return _QDateStub()

        page.form_widget = SimpleNamespace(form_fields={
            f"{DYN_NS}hasTestDate": SimpleNamespace(
                widget=_DateWidgetStub(),
            ),
        })
        assert page._get_form_test_date() == "20260519"


# ============================================================================
# _generate_elastic_test_id
# ============================================================================

class TestGenerateElasticTestId:

    def _patch_elastic_dir(self, monkeypatch, target_dir):
        from dynamat.config import config as cfg
        monkeypatch.setattr(cfg, "ELASTIC_DIR", target_dir)

    def test_format_with_explicit_date(self, page, monkeypatch, tmp_path):
        # Direct ELASTIC_DIR to tmp_path so we control which entries exist.
        self._patch_elastic_dir(monkeypatch, tmp_path / "nonexistent")
        result = page._generate_elastic_test_id(test_date="20260519")
        # Format: ELASTIC_SHPB_<date>_<NNNN> with 4-digit zero pad.
        assert result == "ELASTIC_SHPB_20260519_0001"

    def test_default_date_is_today(self, page, monkeypatch, tmp_path):
        self._patch_elastic_dir(monkeypatch, tmp_path / "nonexistent")
        result = page._generate_elastic_test_id()
        today = date_cls.today().strftime("%Y%m%d")
        assert result == f"ELASTIC_SHPB_{today}_0001"

    def test_empty_date_is_treated_as_default(self, page, monkeypatch, tmp_path):
        self._patch_elastic_dir(monkeypatch, tmp_path / "nonexistent")
        # Empty string is falsy -> defaults to today (same code path).
        result = page._generate_elastic_test_id(test_date="")
        today = date_cls.today().strftime("%Y%m%d")
        assert result == f"ELASTIC_SHPB_{today}_0001"

    def test_returns_0001_when_dir_does_not_exist(
        self, page, monkeypatch, tmp_path,
    ):
        self._patch_elastic_dir(monkeypatch, tmp_path / "does-not-exist")
        assert page._generate_elastic_test_id(
            test_date="20260519",
        ) == "ELASTIC_SHPB_20260519_0001"

    def test_returns_0001_when_dir_empty(self, page, monkeypatch, tmp_path):
        target = tmp_path / "elastic"
        target.mkdir()
        self._patch_elastic_dir(monkeypatch, target)
        assert page._generate_elastic_test_id(
            test_date="20260519",
        ) == "ELASTIC_SHPB_20260519_0001"

    def test_increments_past_existing_sequence(
        self, page, monkeypatch, tmp_path,
    ):
        target = tmp_path / "elastic"
        target.mkdir()
        # Pre-seed with three existing dirs.
        for seq in (1, 2, 5):
            (target / f"ELASTIC_SHPB_20260519_{seq:04d}").mkdir()
        self._patch_elastic_dir(monkeypatch, target)
        # Next sequence is max(1, 2, 5) + 1 = 6.
        assert page._generate_elastic_test_id(
            test_date="20260519",
        ) == "ELASTIC_SHPB_20260519_0006"

    def test_ignores_other_dates(self, page, monkeypatch, tmp_path):
        target = tmp_path / "elastic"
        target.mkdir()
        # Different date: must not affect the increment.
        (target / "ELASTIC_SHPB_20260101_0099").mkdir()
        self._patch_elastic_dir(monkeypatch, target)
        assert page._generate_elastic_test_id(
            test_date="20260519",
        ) == "ELASTIC_SHPB_20260519_0001"

    def test_ignores_files(self, page, monkeypatch, tmp_path):
        target = tmp_path / "elastic"
        target.mkdir()
        # iterdir() returns files too — but the `d.is_dir()` filter drops them.
        (target / "ELASTIC_SHPB_20260519_0042").write_text("not a dir")
        (target / "ELASTIC_SHPB_20260519_0001").mkdir()
        self._patch_elastic_dir(monkeypatch, target)
        # Only the 0001 dir counts -> next is 0002.
        result = page._generate_elastic_test_id(test_date="20260519")
        assert result == "ELASTIC_SHPB_20260519_0002"

    def test_ignores_non_integer_suffixes(self, page, monkeypatch, tmp_path):
        target = tmp_path / "elastic"
        target.mkdir()
        # ValueError path in the int() conversion is swallowed silently.
        (target / "ELASTIC_SHPB_20260519_abcd").mkdir()
        (target / "ELASTIC_SHPB_20260519_0003").mkdir()
        self._patch_elastic_dir(monkeypatch, target)
        # Only the 0003 entry contributes -> next is 0004.
        assert page._generate_elastic_test_id(
            test_date="20260519",
        ) == "ELASTIC_SHPB_20260519_0004"


# ============================================================================
# _extract_equipment_properties — early-return branches
# ============================================================================

class TestExtractEquipmentPropertiesEarlyReturns:

    def test_returns_false_when_specimen_loader_none(self, page, fresh_state):
        # specimen_loader starts None.
        assert page.specimen_loader is None
        fresh_state.equipment_form_data = {
            f"{DYN_NS}hasIncidentBar": "dyn:Bar_Inc",
            f"{DYN_NS}hasTransmissionBar": "dyn:Bar_Trans",
            f"{DYN_NS}hasStrikerBar": "dyn:Bar_Strk",
        }
        assert page._extract_equipment_properties() is False

    def test_returns_false_when_form_data_empty(self, page, fresh_state):
        page.specimen_loader = SimpleNamespace()  # truthy stub
        fresh_state.equipment_form_data = {}
        assert page._extract_equipment_properties() is False

    def test_returns_false_when_form_data_none(self, page, fresh_state):
        page.specimen_loader = SimpleNamespace()
        fresh_state.equipment_form_data = None
        assert page._extract_equipment_properties() is False

    def test_returns_false_when_required_bar_missing(self, page, fresh_state):
        # Only 2 of 3 required bars set.
        page.specimen_loader = SimpleNamespace()
        fresh_state.equipment_form_data = {
            f"{DYN_NS}hasIncidentBar": "dyn:Bar_Inc",
            f"{DYN_NS}hasTransmissionBar": "dyn:Bar_Trans",
            # hasStrikerBar missing
        }
        assert page._extract_equipment_properties() is False

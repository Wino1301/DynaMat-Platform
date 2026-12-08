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
  ``dyn:hasDataSeries``); PROVIDES is the 22 documented URIs, one
  per field the built form renders (3 identification + 3 bars + 7
  test conditions + 6 pulse characteristics + 3 high-temperature
  conditions).  The strain gauges are not among them: the form
  excludes their group and ``RawDataPage`` provides them.
- Built-form agreement, read from the real form rather than a
  hand-kept list: every field in every rendered group is in PROVIDES
  except ``dyn:performedOn``, the one documented exception (an input
  shown read-only, so it is in REQUIRES); every PROVIDES entry is a
  rendered field; the rendered groups are exactly the
  ``dyn:SHPBCompression`` groups minus ``exclude_groups``, and
  ``exclude_groups`` is the module's ``_EXCLUDED_FORM_GROUPS``.
- Population-rule reachability: every ``gui:Constraint`` for
  ``dyn:SHPBCompression`` carrying ``gui:populateFields`` or
  ``gui:targetWidget`` (read via ``ConstraintManager``) is triggered
  by a property in a rendered group, never an excluded or ungrouped
  one.
- Construction: title 'Configure Equipment', subtitle non-empty;
  ``specimen_loader`` / ``form_widget`` / ``form_builder`` /
  ``dependency_manager`` all start as ``None``.
- ``_get_form_test_date``:
  - Returns today's date when ``form_widget`` is None (defensive
    default).
  - Returns today's date when ``build_form`` raised during setup.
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
- Elastic test ID on the built form (audit D4, 2026-10-16):
  - A loaded elastic test keeps its ID when the page restores its
    stored test date (the date handler used to allocate the next free
    ``ELASTIC_SHPB_<date>_<NNNN>``, so the export wrote a second record
    of the shot), and when the operator edits its date; the export page
    then sees an edit (``_is_new_test`` False).
  - A new elastic test gets the next free ID on its date, a new one
    when the operator changes the date, and keeps it when the page is
    re-entered (the restore is not a change; the handler is connected
    once).
- Test type (audit D8, 2026-10-16): a new specimen test's form gives
  ``dyn:hasTestType dyn:SpecimenTest`` (it gave none, so the gate warned
  "Test type should be specified"), an elastic test ``dyn:ElasticTest``,
  both read-only and both ``record_setup.shpb_test_type``, the rule the
  headless service applies.
- An elastic test entered after a specimen test on the same page carries no
  ``dyn:performedOn`` (the specimen stayed in the form, and the elastic
  record would have been written as performed on it).
- ``_extract_equipment_properties`` early-return branches:
  - Returns False (with logger.error) when ``specimen_loader``
    is None.
  - Returns False when ``equipment_form_data`` is None / empty.
  - Returns False when any required bar URI is missing.
- ``_store_pulse_characteristics`` drops the detection's stored
  ``dyn:hasPulsePoints`` only when the derived ``pulse_points`` changed
  (a new striker), never on the first computation after a load.
- Computed-pulse provenance (finding H9), on the real ontology manager
  with an unbuilt form (``form_widget`` None):
  - ``_store_pulse_characteristics`` stamps each of the 5 pulse QV
    dicts with ``source == "Computed"`` and ``activity`` =
    ``dyn:_val_equipment``, both with and without input uncertainties
    (the uncertainty > 0 gate must not gate the stamp), and still
    writes ``uncertainty`` only when one was computed.
  - ``_build_page_graph`` turns the stamps into ``dc:source
    "Computed"^^xsd:string`` + ``prov:wasGeneratedBy dyn:_val_equipment``
    on each of the 5 pulse blank nodes.  The rename to the test URI is
    pinned in ``test_export_page.py``.
"""

from __future__ import annotations

from datetime import date as date_cls
from types import SimpleNamespace

import pytest
from rdflib import Literal, Namespace, URIRef
from rdflib.namespace import XSD

from dynamat.gui.parsers import rdf_core
from dynamat.gui.widgets.analysis.shpb.constants import COMPUTED_SOURCE, DYN_NS
from dynamat.ontology.rules.constraint_manager import ConstraintManager
from dynamat.gui.widgets.analysis.shpb.pages.equipment_page import (
    _EQUIPMENT_INSTANCE_ID,
    _EXCLUDED_FORM_GROUPS,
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
        loaded_test_ttl=None,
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
        # Documented: 27 outputs, one per rendered field except
        # dyn:performedOn (see TestBuiltFormAgreement).  22 until
        # 2026-11-20, then + lubrication condition, shaper final diameter /
        # thickness, laser gate distance, stopper distance.
        assert len(EquipmentPage.PROVIDES) == 27

    def test_provides_has_no_duplicates(self):
        assert len(set(EquipmentPage.PROVIDES)) == len(EquipmentPage.PROVIDES)

    def test_provides_identification(self):
        for uri in ("dyn:hasTestID", "dyn:hasTestDate", "dyn:hasTestType"):
            assert uri in EquipmentPage.PROVIDES

    def test_provides_bars(self):
        for uri in (
            "dyn:hasIncidentBar",
            "dyn:hasTransmissionBar",
            "dyn:hasStrikerBar",
        ):
            assert uri in EquipmentPage.PROVIDES

    def test_gauges_are_provided_by_raw_data_page_not_here(self):
        """The form excludes StrainGaugeConfiguration; the raw data page
        sets both gauges from the gauge mapping and declares them."""
        from dynamat.gui.widgets.analysis.shpb.pages.raw_data_page import (
            RawDataPage,
        )
        for uri in (
            "dyn:hasIncidentStrainGauge",
            "dyn:hasTransmissionStrainGauge",
        ):
            assert uri not in EquipmentPage.PROVIDES
            assert uri in RawDataPage.PROVIDES

    def test_provides_optional_equipment(self):
        for uri in (
            "dyn:hasMomentumTrap",
            "dyn:hasMomentumTrapTailoredDistance",
            "dyn:hasPulseShaper",
        ):
            assert uri in EquipmentPage.PROVIDES

    def test_provides_test_conditions(self):
        for uri in (
            "dyn:hasStrikerVelocity",
            "dyn:hasStrikerLaunchPressure",
            "dyn:hasBarrelOffset",
            "dyn:hasLubrication",          # deprecated; on the form until migrated
            "dyn:hasLubricationCondition",
            "dyn:hasPulseShaperFinalDiameter",
            "dyn:hasPulseShaperFinalThickness",
            "dyn:hasLaserGateDistance",
            "dyn:hasStopperDistance",
        ):
            assert uri in EquipmentPage.PROVIDES

    def test_provides_pulse_characteristics(self):
        # 6 rendered pulse-characteristic outputs.
        for uri in (
            "dyn:hasPulseDuration",
            "dyn:hasPulseLength",
            "dyn:hasPulseStrainAmplitude",
            "dyn:hasPulseStressAmplitude",
            "dyn:hasPulseSpeed",
            "dyn:hasMeasuredWaveSpeed",
        ):
            assert uri in EquipmentPage.PROVIDES

    def test_provides_high_temperature_conditions(self):
        for uri in (
            "dyn:hasTestTemperature",
            "dyn:hasHeatingRate",
            "dyn:hasTemperatureStabilizationTime",
        ):
            assert uri in EquipmentPage.PROVIDES


# ============================================================================
# Built form agrees with the declared contract
# ============================================================================

# Rendered fields that are deliberately NOT in PROVIDES, with the reason.
# Anything else rendered but undeclared is a page output the KG bridge
# cannot see, and fails TestBuiltFormAgreement.
_RENDERED_NOT_PROVIDED = {
    # Filled read-only from the specimen page's selection: an input the
    # page echoes into its form, declared in REQUIRES (and a page may
    # not both require and provide a slot; see test_pages_contract).
    "dyn:performedOn",
}


@pytest.fixture
def built_form(page, monkeypatch):
    """The page's real ontology form, plus the ``exclude_groups`` it passed.

    Wraps ``CustomizableFormBuilder.build_form`` only to record the
    keyword the page hands it, so the group test reads the page's own
    exclusion set instead of restating it.
    """
    from dynamat.gui.builders import CustomizableFormBuilder

    calls: list[dict] = []
    original = CustomizableFormBuilder.build_form

    def _recording(self, *args, **kwargs):
        calls.append(kwargs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CustomizableFormBuilder, "build_form", _recording)
    page._setup_ui()
    assert page.form_widget is not None
    assert len(calls) == 1
    return SimpleNamespace(
        form=page.form_widget,
        exclude_groups=set(calls[0].get("exclude_groups") or ()),
    )


def _rendered(form_widget) -> dict[str, set[str]]:
    """Map each rendered group to its fields as prefixed ``dyn:`` URIs."""
    groups: dict[str, set[str]] = {}
    for uri, field in form_widget.form_fields.items():
        groups.setdefault(field.group_name, set()).add(
            "dyn:" + uri.removeprefix(DYN_NS)
        )
    return groups


class TestBuiltFormAgreement:
    """PROVIDES matches the fields the built form renders, both ways.

    The page saves the whole form into ``state.equipment_form_data``, so
    every rendered field is a page output.  Read from the built form, not
    a hand-kept list: a property added to a rendered group in the
    ontology fails here until the page declares it, and a declared
    property that leaves the form fails the converse.
    """

    def test_every_rendered_field_is_declared(self, built_form):
        rendered = set().union(*_rendered(built_form.form).values())
        undeclared = rendered - set(EquipmentPage.PROVIDES)
        assert undeclared == _RENDERED_NOT_PROVIDED, sorted(undeclared)

    def test_documented_exceptions_are_requires(self):
        assert _RENDERED_NOT_PROVIDED <= set(EquipmentPage.REQUIRES)

    def test_every_declared_output_is_rendered(self, built_form):
        rendered = set().union(*_rendered(built_form.form).values())
        assert set(EquipmentPage.PROVIDES) - rendered == set()

    def test_rendered_groups_are_class_groups_minus_excluded(
        self, built_form, ontology_manager,
    ):
        """Every excluded group exists on the class (no stale names), and
        the form renders every other group."""
        metadata = ontology_manager.get_class_metadata_for_form(
            f"{DYN_NS}SHPBCompression"
        )
        class_groups = set(metadata.form_groups)
        excluded = built_form.exclude_groups
        assert excluded == _EXCLUDED_FORM_GROUPS
        assert excluded == {"StrainGaugeConfiguration", "UserSelection"}
        assert excluded <= class_groups, excluded - class_groups
        assert set(_rendered(built_form.form)) == class_groups - excluded


# ============================================================================
# Population rules trigger on fields this form renders
# ============================================================================

class TestPopulationRuleTriggersRendered:
    """Every SHPB population rule is triggered by a field on this form.

    Population rules (``gui:populateFields`` / ``gui:targetWidget``) for
    ``dyn:SHPBCompression`` are wired by the DependencyManager this page
    owns, so each trigger property must sit in a form group the page
    renders.  A trigger in an excluded group (or with no group at all)
    makes the rule dead: the manager builds its display panel, finds no
    trigger field, logs a warning and discards it.  That is how
    ``gui:shpb_c005`` / ``gui:shpb_c006`` (strain-gauge panels) outlived
    the move of gauge selection to the raw data page.  Rules are read
    through :class:`ConstraintManager`, so every constraint file that
    targets the class is covered, not just ``gui_shpb_rules.ttl``.
    """

    def test_triggers_are_in_rendered_groups(self, ontology_manager):
        class_uri = f"{DYN_NS}SHPBCompression"
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        group_of = {prop.uri: prop.form_group for prop in metadata.properties}

        population_rules = [
            c for c in ConstraintManager().get_constraints_for_class(class_uri)
            if c.target_widget or c.populate_fields
        ]
        assert population_rules, "expected at least the bar-material rule"

        dead = {
            (c.uri, trigger, group_of.get(trigger))
            for c in population_rules
            for trigger in c.triggers
            if group_of.get(trigger) in _EXCLUDED_FORM_GROUPS | {None}
        }
        assert dead == set(), sorted(dead)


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
        """The fixture page starts unbuilt (``form_widget is None``)."""
        assert page.form_widget is None
        result = page._get_form_test_date()
        # Today in YYYYMMDD.
        assert result == date_cls.today().strftime("%Y%m%d")

    def test_returns_today_when_form_build_failed(self, page, monkeypatch):
        """The one case the guard still covers once a page has set up:
        ``build_form`` raised, so ``_setup_ui`` left ``form_widget`` at
        ``None``.

        A built form always carries ``form_fields`` (both builders
        validate the form-widget contract), so the old "form without
        ``form_fields``" stub is no longer a reachable state.
        """
        from dynamat.gui.builders import CustomizableFormBuilder

        def _raise(*args, **kwargs):
            raise RuntimeError("synthetic build failure")

        monkeypatch.setattr(CustomizableFormBuilder, "build_form", _raise)
        page._setup_ui()

        assert page.form_builder is not None  # setup ran past the builder
        assert page.form_widget is None
        assert page._get_form_test_date() == date_cls.today().strftime("%Y%m%d")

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
# Elastic test ID: a loaded test keeps it (audit D4)
# ============================================================================

_ELASTIC_ID = "ELASTIC_SHPB_20260410_0002"


class TestElasticTestIdOnReload:
    """Re-opening an elastic test must not re-ID it.

    The page connects the test-date handler, then restores the stored
    equipment form data; restoring the stored date fired the handler,
    which allocated the next free ``ELASTIC_SHPB_<date>_<NNNN>`` (0003
    here), so the export wrote a new record with fresh creation stamps
    and the elastic consensus counted the shot twice.  Only a new test
    is (re-)IDed, from its date.
    """

    @pytest.fixture
    def elastic_page(self, page, fresh_state, monkeypatch, tmp_path):
        from dynamat.config import config as cfg

        root = tmp_path / "elastic"
        for seq in (1, 2):
            (root / f"ELASTIC_SHPB_20260410_{seq:04d}").mkdir(parents=True)
        monkeypatch.setattr(cfg, "ELASTIC_DIR", root)
        fresh_state.is_elastic = True
        fresh_state._loaded_from_previous = True
        page._setup_ui()
        assert page.form_widget is not None
        return page

    @staticmethod
    def _load(state, root):
        """The state ``TestTTLLoader.load`` leaves for the stored test."""
        ttl = root / _ELASTIC_ID / f"{_ELASTIC_ID}.ttl"
        ttl.write_text("", encoding="utf-8")
        state.test_id = _ELASTIC_ID
        state.loaded_test_ttl = ttl
        state.equipment_form_data = {f"{DYN_NS}hasTestDate": date_cls(2026, 4, 10)}

    @staticmethod
    def _shown_id(page):
        return page.form_widget.form_fields[f"{DYN_NS}hasTestID"].widget.text()

    @staticmethod
    def _date_widget(page):
        return page.form_widget.form_fields[f"{DYN_NS}hasTestDate"].widget

    def test_loaded_test_keeps_its_id(self, elastic_page, fresh_state, tmp_path):
        self._load(fresh_state, tmp_path / "elastic")
        elastic_page.initializePage()
        assert self._date_widget(elastic_page).date().toString("yyyyMMdd") == "20260410"
        assert fresh_state.test_id == _ELASTIC_ID
        assert self._shown_id(elastic_page) == _ELASTIC_ID

    def test_loaded_test_keeps_its_id_when_date_edited(
        self, elastic_page, fresh_state, tmp_path,
    ):
        from PyQt6.QtCore import QDate

        self._load(fresh_state, tmp_path / "elastic")
        elastic_page.initializePage()
        self._date_widget(elastic_page).setDate(QDate(2026, 4, 11))
        assert fresh_state.test_id == _ELASTIC_ID

    def test_export_of_loaded_test_is_an_edit(self, elastic_page, fresh_state, tmp_path, ontology_manager):
        from dynamat.gui.widgets.analysis.shpb.pages.export_page import ExportPage

        self._load(fresh_state, tmp_path / "elastic")
        elastic_page.initializePage()
        export = ExportPage(state=fresh_state, ontology_manager=ontology_manager)
        assert export._is_new_test() is False

    def test_new_test_takes_next_id_of_edited_date(self, elastic_page, fresh_state):
        from PyQt6.QtCore import QDate

        elastic_page.initializePage()
        today = date_cls.today().strftime("%Y%m%d")
        assert fresh_state.test_id == f"ELASTIC_SHPB_{today}_0001"

        self._date_widget(elastic_page).setDate(QDate(2026, 4, 10))
        assert fresh_state.test_id == "ELASTIC_SHPB_20260410_0003"
        assert self._shown_id(elastic_page) == "ELASTIC_SHPB_20260410_0003"

    def test_new_test_keeps_its_id_on_reentry(self, elastic_page, fresh_state, monkeypatch):
        from PyQt6.QtCore import QDate

        elastic_page.initializePage()
        self._date_widget(elastic_page).setDate(QDate(2026, 4, 10))
        elastic_page._save_to_state()
        # Back and Next again: one connection, and the restore is no change.
        calls: list[str] = []
        original = elastic_page._generate_elastic_test_id
        monkeypatch.setattr(
            elastic_page, "_generate_elastic_test_id",
            lambda d=None: calls.append(d) or original(d),
        )
        elastic_page.initializePage()
        assert fresh_state.test_id == "ELASTIC_SHPB_20260410_0003"
        assert calls == []


# ============================================================================
# Test type: the pathway's, as headless (audit D8)
# ============================================================================

class TestTestTypeFollowsThePathway:
    """The equipment form records the test type the headless service writes."""

    def test_shared_rule(self):
        from dynamat.mechanical.shpb.io.record_setup import shpb_test_type

        assert shpb_test_type(False) == f"{DYN_NS}SpecimenTest"
        assert shpb_test_type(True) == f"{DYN_NS}ElasticTest"

    @pytest.mark.parametrize("is_elastic, expected", [
        (False, "SpecimenTest"), (True, "ElasticTest"),
    ], ids=["specimen", "elastic"])
    def test_new_test_form_carries_the_type(
        self, page, fresh_state, monkeypatch, tmp_path, is_elastic, expected,
    ):
        from dynamat.config import config as cfg

        monkeypatch.setattr(cfg, "ELASTIC_DIR", tmp_path / "elastic")
        fresh_state.is_elastic = is_elastic
        fresh_state._loaded_from_previous = is_elastic
        fresh_state.specimen_id = None if is_elastic else "DYNML-TST-0001"
        fresh_state.specimen_uri = None if is_elastic else f"{DYN_NS}DYNML_TST_0001"
        page._setup_ui()
        page.initializePage()
        widget = page.form_widget.form_fields[f"{DYN_NS}hasTestType"].widget
        assert widget.currentData() == f"{DYN_NS}{expected}"
        assert not widget.isEnabled()
        data = page.form_builder.get_form_data(page.form_widget, ignore_visibility=True)
        assert data[f"{DYN_NS}hasTestType"] == f"{DYN_NS}{expected}"

    def test_elastic_after_a_specimen_drops_the_specimen(
        self, page, fresh_state, monkeypatch, tmp_path,
    ):
        from dynamat.config import config as cfg

        def performed_on():
            data = page.form_builder.get_form_data(page.form_widget, ignore_visibility=True)
            return data.get(f"{DYN_NS}performedOn")

        monkeypatch.setattr(cfg, "ELASTIC_DIR", tmp_path / "elastic")
        fresh_state.specimen_id = "DYNML-TST-0001"
        fresh_state.specimen_uri = f"{DYN_NS}DYNML_TST_0001"
        page.initializePage()
        assert performed_on() == f"{DYN_NS}DYNML_TST_0001"

        fresh_state.is_elastic = fresh_state._loaded_from_previous = True
        fresh_state.specimen_id = fresh_state.specimen_uri = None
        page.initializePage()
        assert not performed_on()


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


# ============================================================================
# Computed pulse values carry dc:source + prov:wasGeneratedBy (finding H9)
# ============================================================================

_PULSE_PROPS = (
    "hasPulseDuration",
    "hasPulseLength",
    "hasPulseSpeed",
    "hasPulseStrainAmplitude",
    "hasPulseStressAmplitude",
)
_DCT = Namespace("http://purl.org/dc/terms/")
_PROV = Namespace("http://www.w3.org/ns/prov#")
_PLACEHOLDER = f"{DYN_NS}_val_equipment"


def _qv(value: float, prop: str, ontology_manager) -> dict:
    """A pulse QV dict as the form hands it over: value + the property's unit."""
    unit = rdf_core.get_default_unit_for_property(
        f"{DYN_NS}{prop}", ontology_manager.graph,
    )
    return {"value": value, "unit": unit, "pattern": "quantity_value",
            "uncertainty": None}


@pytest.fixture
def pulse_page(page, fresh_state, ontology_manager):
    """EquipmentPage with the inputs ``_store_pulse_characteristics`` reads.

    Display units follow each property's ``dyn:hasUnit`` (mm, m/s,
    g/cm^3); the form is never built, so ``form_widget`` stays None and
    only the state dicts are touched.
    """
    fresh_state.sampling_interval = 0.1  # us
    fresh_state.equipment_properties = {
        "striker_bar": {"length": 304.8},
        "incident_bar": {"wave_speed": 4953.3, "density": 7.85},
    }
    fresh_state.equipment_form_data = {
        f"{DYN_NS}hasStrikerVelocity": _qv(15.0, "hasStrikerVelocity", ontology_manager),
        **{f"{DYN_NS}{p}": _qv(1.0, p, ontology_manager) for p in _PULSE_PROPS},
    }
    return page


class TestComputedPulseProvenance:

    def test_placeholder_constant_is_the_renamed_instance(self):
        # The export page's rename map keys on dyn:_val_equipment.
        assert _EQUIPMENT_INSTANCE_ID == "_val_equipment"

    def test_stamped_without_uncertainty(self, pulse_page, fresh_state):
        """No input uncertainty -> no computed uncertainty, stamp regardless."""
        pulse_page._store_pulse_characteristics()
        assert fresh_state.pulse_characteristics is not None  # computation ran
        for prop in _PULSE_PROPS:
            qv = fresh_state.equipment_form_data[f"{DYN_NS}{prop}"]
            assert qv["source"] == COMPUTED_SOURCE == "Computed", prop
            assert qv["activity"] == _PLACEHOLDER, prop
            assert qv["uncertainty"] is None, prop

    def test_stamped_with_uncertainty(self, pulse_page, fresh_state):
        fresh_state.equipment_properties["striker_bar"]["length_unc"] = 0.1
        fresh_state.equipment_properties["incident_bar"]["wave_speed_unc"] = 10.0
        pulse_page._store_pulse_characteristics()
        for prop in _PULSE_PROPS:
            qv = fresh_state.equipment_form_data[f"{DYN_NS}{prop}"]
            assert qv["source"] == COMPUTED_SOURCE, prop
            assert qv["activity"] == _PLACEHOLDER, prop
            assert qv["uncertainty"] > 0, prop

    def test_input_fields_are_not_stamped(self, pulse_page, fresh_state):
        """Only the five computed outputs are stamped; the typed striker
        velocity is operator input."""
        pulse_page._store_pulse_characteristics()
        velocity = fresh_state.equipment_form_data[f"{DYN_NS}hasStrikerVelocity"]
        assert "source" not in velocity
        assert "activity" not in velocity

    def test_stamped_even_when_uncertainty_inputs_missing(self, pulse_page, fresh_state):
        """The form rules computed the values before this runs, so the
        stamp does not depend on the uncertainty computation: with no
        sampling interval the computation returns early, the QVs are
        still stamped and no uncertainty is written."""
        fresh_state.sampling_interval = None
        pulse_page._store_pulse_characteristics()
        assert fresh_state.pulse_characteristics is None
        for prop in _PULSE_PROPS:
            qv = fresh_state.equipment_form_data[f"{DYN_NS}{prop}"]
            assert qv["source"] == COMPUTED_SOURCE, prop
            assert qv["activity"] == _PLACEHOLDER, prop
            assert qv["uncertainty"] is None, prop

    def test_only_present_pulse_dicts_are_stamped(self, pulse_page, fresh_state):
        """A pulse property absent from the form dict is not invented."""
        del fresh_state.equipment_form_data[f"{DYN_NS}hasPulseSpeed"]
        pulse_page._store_pulse_characteristics()
        assert f"{DYN_NS}hasPulseSpeed" not in fresh_state.equipment_form_data
        qv = fresh_state.equipment_form_data[f"{DYN_NS}hasPulseDuration"]
        assert qv["source"] == COMPUTED_SOURCE

    def test_page_graph_carries_stamps(self, pulse_page, fresh_state):
        pulse_page._store_pulse_characteristics()
        graph = pulse_page._build_page_graph()
        assert graph is not None

        subject = URIRef(_PLACEHOLDER)
        for prop in _PULSE_PROPS:
            nodes = list(graph.objects(subject, URIRef(f"{DYN_NS}{prop}")))
            assert len(nodes) == 1, prop
            qv = nodes[0]
            assert list(graph.objects(qv, _PROV.wasGeneratedBy)) == [subject], prop
            assert list(graph.objects(qv, _DCT.source)) == [
                Literal("Computed", datatype=XSD.string)
            ], prop

        # The typed input carries neither predicate.
        velocity = next(graph.objects(subject, URIRef(f"{DYN_NS}hasStrikerVelocity")))
        assert (velocity, _PROV.wasGeneratedBy, None) not in graph
        assert (velocity, _DCT.source, None) not in graph


class TestStrikerChangeReleasesStoredPulsePoints:
    """A changed striker is a newer choice than the detection's stored pulse points.

    ``_store_pulse_characteristics`` drops ``dyn:hasPulsePoints`` from every
    pulse's detection form data when the derived ``pulse_points`` changed,
    so the detection page fills the new 2L/C
    (``pipeline.derived_pulse_points``).  The first computation after a
    load drops nothing: a loaded record keeps its stored pulse points.
    """

    _PP = f"{DYN_NS}hasPulsePoints"

    def _detection(self, fresh_state):
        fresh_state.detection_form_data = {
            pulse: {self._PP: 14200, f"{DYN_NS}hasKTrials": "6000,4000,2000"}
            for pulse in ("incident", "transmitted", "reflected")}

    def test_first_computation_keeps_stored_points(self, pulse_page, fresh_state):
        self._detection(fresh_state)
        pulse_page._store_pulse_characteristics()
        assert fresh_state.pulse_characteristics["pulse_points"]
        assert all(d[self._PP] == 14200 for d in fresh_state.detection_form_data.values())

    def test_unchanged_striker_keeps_stored_points(self, pulse_page, fresh_state):
        self._detection(fresh_state)
        pulse_page._store_pulse_characteristics()
        pulse_page._store_pulse_characteristics()
        assert all(d[self._PP] == 14200 for d in fresh_state.detection_form_data.values())

    def test_changed_striker_drops_stored_points(self, pulse_page, fresh_state):
        self._detection(fresh_state)
        pulse_page._store_pulse_characteristics()
        fresh_state.equipment_properties["striker_bar"]["length"] = 457.2
        pulse_page._store_pulse_characteristics()
        for data in fresh_state.detection_form_data.values():
            assert self._PP not in data
            assert data[f"{DYN_NS}hasKTrials"] == "6000,4000,2000"   # other choices stay

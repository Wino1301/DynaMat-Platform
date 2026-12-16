"""
Wizard page 3 — configure test identity, bars, and test conditions.

Role
----
Generates a :class:`dyn:SHPBCompression`-targeted form via the
ontology form builder (:class:`CustomizableFormBuilder`) covering
the test identification (ID, date, type, specimen) and every
equipment property the analysis pipeline needs: incident /
transmitted / striker bars, momentum trap, pulse shaper, striker
velocity / launch pressure, barrel offset, lubrication, the pulse
characteristics, and the optional high-temperature test conditions
(test temperature, heating rate, stabilization time). Strain gauges
and DAQ configurations are not on this form; the raw data page sets
them from the gauge mapping. Populates downstream
fields automatically — bar selections trigger material-property
follow-links (wave speed, elastic modulus, density), and the
``PulseCharacteristics`` calculator predicts pulse duration / length
/ amplitude from striker geometry + bar properties.

Wires :class:`DependencyManager` against the form so SHPB-specific
constraints (e.g. "if pulse shaping enabled, require pulse shaper
selection") fire as the user fills fields. Form structure comes
from ``gui:hasFormGroup`` annotations on ``dyn:SHPBCompression``;
widget types from each property's ``rdfs:range``.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — target class for the form
- ``dyn:hasTestID`` / ``dyn:hasTestDate`` / ``dyn:hasTestType`` —
  test identification; the type is ``dyn:SpecimenTest`` or
  ``dyn:ElasticTest`` (``record_setup.shpb_test_type``, the headless
  service's rule), shown read-only; the ID is generated here from the specimen
  (or, for a new elastic test, the next sequence on its date) and
  shown read-only; a loaded elastic test keeps its stored ID
- ``dyn:performedOn`` — specimen ref, rendered read-only from the
  specimen page's selection; an input (``REQUIRES``), not an output
- ``dyn:hasIncidentBar`` / ``dyn:hasTransmissionBar`` /
  ``dyn:hasStrikerBar`` — primary equipment refs
- ``dyn:hasMomentumTrap`` / ``dyn:hasMomentumTrapTailoredDistance`` /
  ``dyn:hasPulseShaper`` — optional sub-equipment
- ``dyn:hasStrikerVelocity`` / ``dyn:hasStrikerLaunchPressure`` /
  ``dyn:hasBarrelOffset`` / ``dyn:hasLubricationCondition`` /
  ``dyn:hasPulseShaperFinalDiameter`` / ``dyn:hasPulseShaperFinalThickness`` /
  ``dyn:hasLaserGateDistance`` / ``dyn:hasStopperDistance`` — test
  conditions (``dyn:hasLubrication``, the deprecated boolean, stays on
  the form until the stored records are migrated)
- ``dyn:hasPulseDuration`` / ``dyn:hasPulseLength`` /
  ``dyn:hasPulseStrainAmplitude`` / ``dyn:hasPulseStressAmplitude`` /
  ``dyn:hasPulseSpeed`` — computed by :class:`PulseCharacteristics`
  from equipment
- ``dc:source`` / ``prov:wasGeneratedBy`` — stamped on each of those
  five pulse QuantityValue nodes: ``"Computed"`` and the test
  (``dyn:_val_equipment`` here, renamed to the test URI at export)
- ``dyn:hasMeasuredWaveSpeed`` — rendered in the PulseCharacteristics
  group; the export recomputes it for an elastic test on a
  ``dyn:isEchoUnusable`` bar and drops it on any other test
- ``dyn:hasTestTemperature`` / ``dyn:hasHeatingRate`` /
  ``dyn:hasTemperatureStabilizationTime`` — optional
  high-temperature test conditions, inherited from
  ``dyn:MechanicalTest``
- ``gui:hasFormGroup`` — drives form section grouping. Rendered, in
  ``gui:hasGroupOrder`` order: Identification / BarConfiguration /
  TestConditions / PulseCharacteristics / HighTemperatureTesting.
  Excluded: StrainGaugeConfiguration (``dyn:hasIncidentStrainGauge``
  / ``dyn:hasTransmissionStrainGauge``, set on the raw data page) and
  UserSelection (``dyn:hasUser``, injected from the main-window user).
  The ValidityAssessment group this page used to exclude no longer
  exists: it was deleted with the binary validity fields on
  2026-03-03 (``a68c0a6a``), replaced by the DQV Science Trust Card
  (``dyn:hasScienceTrustCard``) that the results page computes.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_characteristics` —
  predicts pulse duration / length / amplitude from equipment
- :mod:`dynamat.mechanical.shpb.io.specimen_loader` — reads the
  catalog bar / gauge / material properties ``resolve_equipment`` needs
- :mod:`dynamat.gui.dependencies.dependency_manager` — drives
  field-level constraints
- :mod:`dynamat.gui.builders.customizable_form_builder` — supplies
  the per-class form builder
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from PyQt6.QtWidgets import QVBoxLayout, QLabel, QWidget, QComboBox, QLineEdit
from rdflib import Graph

from .base_page import BaseSHPBPage
from .....parsers import rdf_core
from ......mechanical.shpb.io.specimen_loader import SpecimenLoader
from ......mechanical.shpb.io.equipment_resolver import resolve_equipment
from ......mechanical.shpb.io.record_writer import equipment_graph
from ......mechanical.shpb.io.record_setup import (
    TEST_PLACEHOLDER,
    apply_pulse_uncertainties,
    compute_pulse_characteristics,
    next_elastic_test_id,
    shpb_test_type,
    specimen_test_id,
    stamp_computed_pulse_values,
)
from ......config import config
from .....builders.customizable_form_builder import CustomizableFormBuilder
from ..constants import DYN_NS

if TYPE_CHECKING:
    # Type-only: importing ``dependencies`` at module scope closes a cycle.
    # ``dependencies.widget_values`` imports the base widgets, which pulls
    # this whole widgets tree, which lands back here before
    # ``dependencies/__init__`` has bound DependencyManager.  The eager
    # facade in ``dynamat.gui`` used to mask it by loading widgets first;
    # with that facade now lazy, the runtime import is deferred to
    # :meth:`_load_form` instead.
    from .....dependencies import DependencyManager

logger = logging.getLogger(__name__)

# Form groups owned by other pages (gauges: raw data page; user: main window).
_EXCLUDED_FORM_GROUPS: frozenset[str] = frozenset(
    {"StrainGaugeConfiguration", "UserSelection"}
)

# Placeholder instance ID of the page graph; the export renames it to the
# test URI (subject and object position alike).  Defined with the writer.
_EQUIPMENT_INSTANCE_ID = TEST_PLACEHOLDER


class EquipmentPage(BaseSHPBPage):
    # KG-bridge slot declarations. Reads the specimen + raw data; writes
    # every field the form renders (saved together into
    # ``state.equipment_form_data``), grouped below as the form groups
    # them.  One rendered field is not here: ``dyn:performedOn`` is an
    # input shown read-only, so it sits in REQUIRES.  The strain gauges
    # belong to the raw data page, whose group this form excludes.
    REQUIRES: tuple[str, ...] = (
        "dyn:performedOn",
        "dyn:hasDataSeries",
    )
    PROVIDES: tuple[str, ...] = (
        # Identification
        "dyn:hasTestID",
        "dyn:hasTestDate",
        "dyn:hasTestType",
        # BarConfiguration
        "dyn:hasIncidentBar",
        "dyn:hasTransmissionBar",
        "dyn:hasStrikerBar",
        # TestConditions
        "dyn:hasMomentumTrap",
        "dyn:hasMomentumTrapTailoredDistance",
        "dyn:hasPulseShaper",
        "dyn:hasStrikerVelocity",
        "dyn:hasStrikerLaunchPressure",
        "dyn:hasBarrelOffset",
        "dyn:hasLubrication",
        "dyn:hasLubricationCondition",
        "dyn:hasPulseShaperFinalDiameter",
        "dyn:hasPulseShaperFinalThickness",
        "dyn:hasLaserGateDistance",
        "dyn:hasStopperDistance",
        # PulseCharacteristics
        "dyn:hasPulseDuration",
        "dyn:hasPulseLength",
        "dyn:hasPulseStrainAmplitude",
        "dyn:hasPulseStressAmplitude",
        "dyn:hasPulseSpeed",
        "dyn:hasMeasuredWaveSpeed",
        # HighTemperatureTesting
        "dyn:hasTestTemperature",
        "dyn:hasHeatingRate",
        "dyn:hasTemperatureStabilizationTime",
    )

    """Equipment configuration page for SHPB analysis (ontology-driven).

    Features:
    - Auto-generated form from SHPBCompression ontology class
    - Automatic widget type inference (combos for equipment, unit widgets for measurements)
    - Constraint-based visibility (momentum trap distance only for TailoredGap)

    The form structure is entirely driven by GUI annotations in:
    - dynamat/ontology/class_properties/shpb_compression_class.ttl
    - dynamat/ontology/constraints/gui_shpb_rules.ttl
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Configure Equipment")
        self.setSubTitle("Select the SHPB equipment and test conditions.")

        self.specimen_loader: Optional[SpecimenLoader] = None
        self.form_widget: Optional[QWidget] = None
        self.form_builder: Optional[CustomizableFormBuilder] = None
        self.dependency_manager: Optional[DependencyManager] = None
        # The elastic date handler is connected once, and ignores the
        # programmatic date writes of _restore_selections.
        self._date_signal_connected = False
        self._restoring = False

    def _setup_ui(self) -> None:
        """Setup page UI using customizable form builder."""
        layout = self._create_base_layout()

        # Initialize customizable form builder
        self.form_builder = CustomizableFormBuilder(self.ontology_manager)

        # Build form from ontology for SHPBCompression class
        # Note: CustomizableFormBuilder already creates its own scroll area
        try:
            self.form_widget = self.form_builder.build_form(
                "https://dynamat.utep.edu/ontology#SHPBCompression",
                parent=self,
                exclude_groups=set(_EXCLUDED_FORM_GROUPS),
            )

            if self.form_widget:
                layout.addWidget(self.form_widget)
                self.logger.info("Equipment form created from ontology")

                # Setup dependency manager for constraints
                # (unit conversion is now handled inside
                # ontology_manager.domain_queries — no qudt_manager kwarg needed)
                # Deferred import: see the TYPE_CHECKING note at the top.
                from .....dependencies import DependencyManager

                self.dependency_manager = DependencyManager(self.ontology_manager)
                self.dependency_manager.setup_dependencies(
                    self.form_widget,
                    "https://dynamat.utep.edu/ontology#SHPBCompression"
                )
                self.logger.info("Dependencies configured with PropertyDisplayWidgets")

            else:
                self.logger.error("Form builder returned None")
                error_label = QLabel("Error: Could not create form from ontology")
                error_label.setStyleSheet("color: red;")
                layout.addWidget(error_label)

        except Exception as e:
            self.logger.error(f"Failed to build form from ontology: {e}", exc_info=True)
            error_label = QLabel(f"Error creating form: {str(e)}")
            error_label.setStyleSheet("color: red;")
            layout.addWidget(error_label)

        self._add_status_area()


    def initializePage(self) -> None:
        """Initialize page when it becomes current."""
        super().initializePage()

        # Initialize specimen loader for equipment property queries
        if self.specimen_loader is None:
            self._initialize_specimen_loader()

        # Populate identification fields from specimen selection (cross-page data)
        self._populate_from_specimen_selection()

        # Restore previous selections if any.  Restoring the stored test
        # date must not re-ID an elastic test (_on_elastic_date_changed).
        self._restoring = True
        try:
            self._restore_selections()
        finally:
            self._restoring = False

    def validatePage(self) -> bool:
        """Validate before allowing Next."""
        if not self.form_widget:
            self.show_warning("Form Error", "Form not initialized")
            return False

        # Validate using form builder
        errors = self.form_builder.validate_form(self.form_widget)

        if errors:
            error_msg = "Please fix the following errors:\n\n"
            for field_uri, field_errors in errors.items():
                # Extract readable field name
                field_name = field_uri.split('#')[-1].replace('has', '').replace('_', ' ')
                error_msg += f"• {field_name}: {', '.join(field_errors)}\n"

            self.show_warning("Validation Errors", error_msg)
            return False

        # Save to state
        self._save_to_state()

        # Extract equipment properties (needed for pulse uncertainty computation)
        if not self._extract_equipment_properties():
            self.show_warning(
                "Property Error",
                "Could not extract equipment properties. Please verify selections."
            )
            return False

        # Compute pulse characteristics and inject uncertainties into form
        # data BEFORE building the page graph so the contribution includes them.
        self._store_pulse_characteristics()

        # Record the page's RDF contribution; SHACL validation runs at
        # write-time on the merged final graph (export page).
        page_graph = self._build_page_graph()
        if page_graph is not None:
            self._record_page_graph(page_graph, page_key="equipment")

        return True

    def _build_page_graph(self) -> Optional[Graph]:
        """Build partial RDF graph scoped to equipment-page fields only.

        :func:`~dynamat.mechanical.shpb.io.record_writer.equipment_graph`:
        the test node (placeholder ``dyn:_val_equipment``) from
        ``state.equipment_form_data``, without the properties other pages
        own (alignment, trust card, detection, segmentation, data series
        and files, strain gauges); ``dyn:hasUser`` from the main-window
        user when one is selected.  This page writes no file: the graph
        is its contribution to the export merge (and the TTL preview),
        and the export refuses without a user and re-stamps
        ``dyn:hasUser`` with the user selected then.

        Returns:
            RDF graph with SHPBCompression instance, or None on error.
        """
        if not self.state.equipment_form_data:
            return None
        try:
            return equipment_graph(
                self.state, writer=self._instance_writer,
                ontology_manager=self.ontology_manager, user=self.get_current_user() or None,
            )
        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    def _initialize_specimen_loader(self) -> None:
        """Initialize the specimen loader for the catalog equipment queries.

        Bars, their materials and gauges are catalog individuals the
        ontology graph already holds; the specimen tree is not parsed into
        it (as the headless service, ``services.shpb_tests``).  The
        specimen comes from its own record: the specimen page's instance
        index, and the export gate's type source
        (``record_writer._gate_type_source``).
        """
        try:
            self.specimen_loader = SpecimenLoader(self.ontology_manager)
            self.logger.info("Specimen loader initialized")

        except Exception as e:
            self.logger.error(f"Failed to initialize specimen loader: {e}")

    def _populate_from_specimen_selection(self) -> None:
        """Populate identification fields from specimen selection (cross-page data)."""
        if not self.form_widget:
            return

        form_fields = self.form_widget.form_fields

        # 1. Generate and set Test ID
        test_id_uri = f"{DYN_NS}hasTestID"
        if test_id_uri in form_fields:
            test_id_field = form_fields[test_id_uri]
            widget = test_id_field.widget

            if self.state.is_elastic:
                if self.state._loaded_from_previous and self.state.test_id:
                    # Keep the ID of a loaded elastic test (an edit, written
                    # back to its own record) or the one this new test was
                    # given on an earlier visit of the page.
                    test_id = self.state.test_id
                else:
                    # Get date from form (hasTestDate widget)
                    test_date = self._get_form_test_date()
                    test_id = self._generate_elastic_test_id(test_date)

                # Connect date change signal to recompute test ID
                self._connect_date_change_signal()
            else:
                # Get specimen info from state (set on previous page)
                specimen_id = getattr(self.state, 'specimen_id', None)
                specimen_uri = getattr(self.state, 'specimen_uri', None)

                if not specimen_id and not specimen_uri:
                    self.logger.debug("No specimen selected, skipping identification population")
                    return

                # Generate test ID from specimen ID
                if specimen_id:
                    test_id = specimen_test_id(specimen_id)
                else:
                    local_name = specimen_uri.split('#')[-1] if '#' in specimen_uri else specimen_uri.split('/')[-1]
                    test_id = f"{local_name}_SHPBTest"

            if isinstance(widget, QLineEdit):
                widget.setText(test_id)
                widget.setReadOnly(True)
                self.logger.info(f"Set Test ID: {test_id} (read-only)")
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(test_id)
                widget.setEnabled(False)
                self.logger.info(f"Set Test ID: {test_id} (disabled)")

            self.state.test_id = test_id

        # 2. Set the test type: the pathway decides it, as headless
        # (record_setup.shpb_test_type: SpecimenTest or ElasticTest).
        test_type_uri = f"{DYN_NS}hasTestType"
        if test_type_uri in form_fields:
            widget = form_fields[test_type_uri].widget
            type_uri = shpb_test_type(self.state.is_elastic)
            if isinstance(widget, QComboBox):
                index = widget.findData(type_uri)
                if index >= 0:
                    widget.setCurrentIndex(index)
                else:
                    label = ("Elastic Calibration Test" if self.state.is_elastic
                             else "Material Specimen Test")
                    widget.addItem(label, type_uri)
                    widget.setCurrentIndex(widget.count() - 1)
                widget.setEnabled(False)
                self.logger.info(f"Set Test Type: {type_uri.split('#')[-1]} (read-only)")

        # 3. Set Test Specimen reference.  An elastic test has none: one left
        # by a specimen test on an earlier visit of the page is cleared, or
        # the elastic record would be written as performed on that specimen.
        if self.state.is_elastic:
            field = form_fields.get(f"{DYN_NS}performedOn")
            if field is not None and isinstance(field.widget, QComboBox):
                field.widget.setCurrentIndex(field.widget.findData(""))
        else:
            specimen_id = getattr(self.state, 'specimen_id', None)
            specimen_uri = getattr(self.state, 'specimen_uri', None)
            test_specimen_uri = f"{DYN_NS}performedOn"
            if test_specimen_uri in form_fields and specimen_uri:
                test_specimen_field = form_fields[test_specimen_uri]
                widget = test_specimen_field.widget

                if isinstance(widget, QComboBox):
                    index = widget.findData(specimen_uri)
                    if index >= 0:
                        widget.setCurrentIndex(index)
                    else:
                        display_name = specimen_id or specimen_uri.split('#')[-1]
                        widget.addItem(display_name, specimen_uri)
                        widget.setCurrentIndex(widget.count() - 1)

                    widget.setEnabled(False)
                    self.logger.info(f"Set Test Specimen: {specimen_uri} (read-only)")

    def _get_form_test_date(self) -> str:
        """Read the test date from the hasTestDate form widget.

        Returns:
            Date string in YYYYMMDD format.
        """
        from datetime import date as date_cls

        if not self.form_widget:
            return date_cls.today().strftime('%Y%m%d')

        date_uri = f"{DYN_NS}hasTestDate"
        form_fields = self.form_widget.form_fields
        if date_uri in form_fields:
            widget = form_fields[date_uri].widget
            # QDateEdit or QDateTimeEdit
            if hasattr(widget, 'date'):
                qdate = widget.date()
                return qdate.toString("yyyyMMdd")

        return date_cls.today().strftime('%Y%m%d')

    def _connect_date_change_signal(self) -> None:
        """Connect the test date widget's change signal to recompute elastic test ID."""
        if not self.form_widget:
            return

        if self._date_signal_connected:
            return
        date_uri = f"{DYN_NS}hasTestDate"
        form_fields = self.form_widget.form_fields
        if date_uri in form_fields:
            widget = form_fields[date_uri].widget
            if hasattr(widget, 'dateChanged'):
                widget.dateChanged.connect(self._on_elastic_date_changed)
                self._date_signal_connected = True

    def _on_elastic_date_changed(self) -> None:
        """Recompute the elastic test ID when the user changes the date of a new test.

        Only a new elastic test is re-IDed: the ID encodes the date and
        its sequence (``ELASTIC_SHPB_<YYYYMMDD>_<NNNN>``), so the next free
        one on the new date is allocated.  A loaded test
        (``state.loaded_test_ttl`` set) keeps its ID whatever its date:
        re-IDing it would write a second record of the same shot, with
        fresh creation stamps, and the elastic consensus would count the
        shot twice.  Nor does the page's own restore of the stored date
        (``_restoring``) count as a change.
        """
        if not self.state.is_elastic or self._restoring:
            return
        if self.state.loaded_test_ttl is not None:
            return

        test_date = self._get_form_test_date()
        test_id = self._generate_elastic_test_id(test_date)

        # Update the test ID widget
        test_id_uri = f"{DYN_NS}hasTestID"
        form_fields = self.form_widget.form_fields
        if test_id_uri in form_fields:
            widget = form_fields[test_id_uri].widget
            if isinstance(widget, QLineEdit):
                widget.setText(test_id)
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(test_id)

        self.state.test_id = test_id
        self.logger.info(f"Elastic test ID updated: {test_id}")

    def _generate_elastic_test_id(self, test_date: str = None) -> str:
        """Generate auto-incremented elastic test ID.

        Format: ELASTIC_SHPB_{YYYYMMDD}_{XXXX};
        :func:`~dynamat.mechanical.shpb.io.record_setup.next_elastic_test_id`
        over ``config.ELASTIC_DIR``.

        Args:
            test_date: Date string in YYYYMMDD format.
                       Defaults to today if not provided.
        """
        return next_elastic_test_id(test_date or None, config.ELASTIC_DIR)

    def _restore_selections(self) -> None:
        """Restore previous selections from state equipment form data."""
        if not self.form_widget or not self.form_builder:
            return

        if self.state.equipment_form_data:
            self.form_builder.set_form_data(self.form_widget, self.state.equipment_form_data)

    def _save_to_state(self) -> None:
        """Save current form data to state as a single dict."""
        if not self.form_widget or not self.form_builder:
            return

        self.state.equipment_form_data = self.form_builder.get_form_data(self.form_widget)

    def _extract_equipment_properties(self) -> bool:
        """Extract full equipment properties from the ontology.

        Thin wrapper over :func:`resolve_equipment` (in
        ``mechanical.shpb.io``), which owns the bar / gauge / material
        resolution so this page and headless callers cannot drift apart.

        Returns:
            True if successful, False otherwise
        """
        try:
            equipment = resolve_equipment(
                equipment_form_data=self.state.equipment_form_data,
                gauge_mapping=self.state.gauge_mapping,
                specimen_loader=self.specimen_loader,
                dyn_ns=DYN_NS,
            )
        except Exception as e:
            self.logger.error(f"Failed to extract equipment properties: {e}")
            return False

        if equipment is None:
            return False

        self.state.equipment_properties = equipment
        self.logger.info("Equipment properties extracted successfully")
        return True


    def _store_pulse_characteristics(self) -> None:
        """Store pulse characteristics in state for cross-page use (detection page).

        :func:`~dynamat.mechanical.shpb.io.record_setup.compute_pulse_characteristics`
        computes the five pulse values and their uncertainties (and
        ``pulse_points``) from the equipment, the striker velocity and
        the sampling interval; the uncertainties go into the five pulse
        QV dicts of ``state.equipment_form_data``
        (:func:`~dynamat.mechanical.shpb.io.record_setup.apply_pulse_uncertainties`,
        the form rules cannot propagate them through nested equipment
        inputs) and into the widgets, so the user sees them.

        The detection page reads state.pulse_characteristics to auto-fill
        ``dyn:hasPulsePoints`` in its PulseDetectionParams forms, where
        ``state.detection_form_data`` chose none
        (:func:`~dynamat.mechanical.shpb.pipeline.derived_pulse_points`).
        When the derived ``pulse_points`` differ from the ones this page
        stored before (the operator changed the striker, or the sampling
        interval), the stored ``dyn:hasPulsePoints`` is dropped from every
        pulse's detection form data, and the operator's pulse points from
        ``state.operator_settings``: the new striker is the newer choice.
        The first computation after a load or a new analysis drops
        nothing, so a loaded record keeps its stored pulse points.

        Each of the 5 pulse QV dicts is first stamped by
        :meth:`_stamp_computed_pulse_values`; the stamp does not depend
        on the uncertainty computation succeeding, because the form rules
        have already computed the values by the time this runs.
        """
        form_data = self.state.equipment_form_data
        if not form_data:
            return
        self._stamp_computed_pulse_values(form_data)
        # The page runs after the raw-data page, so a missing sampling
        # interval means no raw data: store nothing, as before the headless
        # setup stage made the interval optional in compute_pulse_characteristics.
        if not self.state.equipment_properties or not self.state.sampling_interval:
            return
        try:
            chars = compute_pulse_characteristics(
                self.state.equipment_properties, form_data,
                self.state.sampling_interval, self.ontology_manager,
            )
        except Exception as e:
            self.logger.error(f"Failed to compute pulse characteristics: {e}")
            return
        if chars is None:
            return
        previous = (self.state.pulse_characteristics or {}).get('pulse_points')
        if previous is not None and chars.get('pulse_points') != previous:
            for detection in self.state.detection_form_data.values():
                detection.pop(f"{DYN_NS}hasPulsePoints", None)
            self.state.operator_settings = {
                key: value for key, value in (getattr(self.state, "operator_settings", None) or {}).items()
                if not key.endswith(f"|{DYN_NS}hasPulsePoints")
            }
        self.state.pulse_characteristics = chars
        applied = apply_pulse_uncertainties(form_data, chars)
        form_fields = self.form_widget.form_fields if self.form_widget else {}
        for uri, unc in applied.items():
            field = form_fields.get(uri)
            if field and hasattr(field.widget, 'setShowUncertainty'):
                field.widget.setShowUncertainty(True)
                field.widget.uncertainty_spinbox.setValue(float(unc))
        self.logger.info(
            f"Pulse characteristics stored: {len(chars)} values, "
            f"points={chars.get('pulse_points', 'N/A')}"
        )

    def _stamp_computed_pulse_values(self, form_data: dict) -> None:
        """Stamp the 5 pulse QV dicts as computed by this test.

        :func:`~dynamat.mechanical.shpb.io.record_setup.stamp_computed_pulse_values`
        with the page's ``dyn:_val_equipment`` placeholder as the activity,
        which the export's ``rename_instance_ids`` rewrites to the test
        URI, so the written blank nodes carry ``dc:source "Computed"`` +
        ``prov:wasGeneratedBy`` the test.

        Parameters
        ----------
        form_data : dict
            ``state.equipment_form_data``; mutated in place.
        """
        stamp_computed_pulse_values(form_data, str(rdf_core.create_instance_uri(
            _EQUIPMENT_INSTANCE_ID, self._instance_writer.ns_manager,
        )))

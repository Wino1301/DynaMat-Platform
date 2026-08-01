"""
Wizard page 3 — configure bars, gauges, DAQ, and pulse shaper.

Role
----
Generates a :class:`dyn:SHPBCompression`-targeted form via the
ontology form builder (:class:`CustomizableFormBuilder`) covering
every equipment property the analysis pipeline needs: incident /
transmitted / striker bars, strain gauges, momentum trap, pulse
shaper, striker velocity / launch pressure. Populates downstream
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
- ``dyn:hasIncidentBar`` / ``dyn:hasTransmissionBar`` /
  ``dyn:hasStrikerBar`` — primary equipment refs
- ``dyn:hasIncidentStrainGauge`` / ``dyn:hasTransmissionStrainGauge``
  — gauge refs
- ``dyn:hasMomentumTrap`` / ``dyn:hasPulseShaper`` —
  optional sub-equipment
- ``dyn:hasStrikerVelocity`` / ``dyn:hasStrikerLaunchPressure`` —
  measurement properties
- ``dyn:hasPulseDuration`` / ``dyn:hasPulseLength`` /
  ``dyn:hasPulseStrainAmplitude`` / ``dyn:hasPulseStressAmplitude``
  — computed by :class:`PulseCharacteristics` from equipment
- ``gui:hasFormGroup`` — drives form section grouping
  (Identification / BarConfiguration / StrainGaugeConfiguration /
  TestConditions)

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_characteristics` —
  predicts pulse duration / length / amplitude from equipment
- :mod:`dynamat.mechanical.shpb.io.specimen_loader` — reads
  specimen / material properties for the constraint dependencies
- :mod:`dynamat.gui.dependencies.dependency_manager` — drives
  field-level constraints
- :mod:`dynamat.gui.builders.customizable_form_builder` — supplies
  the per-class form builder
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from PyQt6.QtWidgets import QVBoxLayout, QLabel, QWidget, QComboBox, QLineEdit
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF

from .base_page import BaseSHPBPage
from .....parsers import rdf_core
from ......ontology.query import extract_numeric_value, extract_uncertainty_value
from ......ontology.qudt import QUDTConverter  # direct unit conversions (e.g. unit:MicroSEC)
from ......mechanical.shpb.core.pulse_characteristics import PulseCharacteristics
from ......mechanical.shpb.io.specimen_loader import SpecimenLoader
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


class EquipmentPage(BaseSHPBPage):
    # KG-bridge slot declarations. Reads the specimen + raw data; writes
    # every equipment ref plus the auto-computed pulse characteristics.
    REQUIRES: tuple[str, ...] = (
        "dyn:performedOn",
        "dyn:hasDataSeries",
    )
    PROVIDES: tuple[str, ...] = (
        "dyn:hasIncidentBar",
        "dyn:hasTransmissionBar",
        "dyn:hasStrikerBar",
        "dyn:hasIncidentStrainGauge",
        "dyn:hasTransmissionStrainGauge",
        "dyn:hasMomentumTrap",
        "dyn:hasPulseShaper",
        "dyn:hasStrikerVelocity",
        "dyn:hasStrikerLaunchPressure",
        "dyn:hasPulseDuration",
        "dyn:hasPulseLength",
        "dyn:hasPulseStrainAmplitude",
        "dyn:hasPulseStressAmplitude",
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
                exclude_groups={"StrainGaugeConfiguration", "UserSelection", "ValidityAssessment"},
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

        # Restore previous selections if any
        self._restore_selections()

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

        Only includes properties from the equipment page form groups:
        Identification, BarConfiguration, and TestConditions.
        Downstream properties (alignment, equilibrium, detection params,
        segmentation, data series, strain gauges, pulse characteristics)
        are excluded so their shapes don't fire here.

        Returns:
            RDF graph with SHPBCompression instance, or None on error.
        """
        if not self.state.equipment_form_data:
            return None

        try:
            DYN = Namespace(DYN_NS)

            # Downstream properties not on this page
            exclude = {
                # Alignment
                "hasAlignmentParams",
                # Science Trust Card (DQV metrics)
                "hasScienceTrustCard",
                # Detection
                "hasPulseDetectionParams",
                # Segmentation
                "hasSegmentationParams",
                # Data series
                "hasDataSeries", "hasAnalysisFile",
                # Strain gauges (set on raw data page)
                "hasIncidentStrainGauge", "hasTransmissionStrainGauge",
                # User is injected separately below
                "hasUser",
            }

            # Build extra triples: inject user from main window context
            extra_triples = []
            current_user = self.get_current_user()
            if current_user:
                instance_uri = rdf_core.create_instance_uri(
                    "_val_equipment", self._instance_writer.ns_manager,
                )
                extra_triples.append(
                    (instance_uri, DYN.hasUser, URIRef(current_user))
                )

            return self._build_graph_from_form_data(
                self.state.equipment_form_data,
                f"{DYN_NS}SHPBCompression",
                "_val_equipment",
                exclude_properties=exclude,
                extra_triples=extra_triples,
                skip_range_types={"performedOn", "hasUser"},
            )

        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    def _initialize_specimen_loader(self) -> None:
        """Initialize the specimen loader for property queries."""
        try:
            self.specimen_loader = SpecimenLoader(self.ontology_manager)

            # Load specimen files if available — no-arg form walks both
            # specimen roots (syncable + restricted).
            self.specimen_loader.load_specimen_files()

            self.logger.info("Specimen loader initialized")

        except Exception as e:
            self.logger.error(f"Failed to initialize specimen loader: {e}")

    def _populate_from_specimen_selection(self) -> None:
        """Populate identification fields from specimen selection (cross-page data)."""
        if not self.form_widget or not hasattr(self.form_widget, 'form_fields'):
            return

        form_fields = self.form_widget.form_fields

        # 1. Generate and set Test ID
        test_id_uri = f"{DYN_NS}hasTestID"
        if test_id_uri in form_fields:
            test_id_field = form_fields[test_id_uri]
            widget = test_id_field.widget

            if self.state.is_elastic:
                if self.state._loaded_from_previous and self.state.test_id:
                    # Preserve test ID loaded from a previous elastic test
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
                    test_id = f"{specimen_id.replace('-', '_')}_SHPBTest"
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

        # 2. Set Test Type for elastic tests
        test_type_uri = f"{DYN_NS}hasTestType"
        if self.state.is_elastic and test_type_uri in form_fields:
            test_type_field = form_fields[test_type_uri]
            widget = test_type_field.widget
            elastic_uri = f"{DYN_NS}ElasticTest"
            if isinstance(widget, QComboBox):
                index = widget.findData(elastic_uri)
                if index >= 0:
                    widget.setCurrentIndex(index)
                else:
                    widget.addItem("Elastic Calibration Test", elastic_uri)
                    widget.setCurrentIndex(widget.count() - 1)
                widget.setEnabled(False)
                self.logger.info("Set Test Type: ElasticTest (read-only)")

        # 3. Set Test Specimen reference (skip for elastic)
        if not self.state.is_elastic:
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

        if not self.form_widget or not hasattr(self.form_widget, 'form_fields'):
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
        if not self.form_widget or not hasattr(self.form_widget, 'form_fields'):
            return

        date_uri = f"{DYN_NS}hasTestDate"
        form_fields = self.form_widget.form_fields
        if date_uri in form_fields:
            widget = form_fields[date_uri].widget
            if hasattr(widget, 'dateChanged'):
                widget.dateChanged.connect(self._on_elastic_date_changed)

    def _on_elastic_date_changed(self) -> None:
        """Recompute elastic test ID when the user changes the test date."""
        if not self.state.is_elastic:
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

        Format: ELASTIC_SHPB_{YYYYMMDD}_{XXXX}
        Scans ELASTIC_DIR for existing tests on the same date.

        Args:
            test_date: Date string in YYYYMMDD format.
                       Defaults to today if not provided.
        """
        from datetime import date as date_cls
        from dynamat.config import config

        if not test_date:
            test_date = date_cls.today().strftime('%Y%m%d')

        prefix = f"ELASTIC_SHPB_{test_date}_"

        # Find existing elastic tests for this date
        seq = 1
        if config.ELASTIC_DIR.exists():
            existing = [
                d.name for d in config.ELASTIC_DIR.iterdir()
                if d.is_dir() and d.name.startswith(prefix)
            ]
            if existing:
                for name in existing:
                    try:
                        num = int(name[len(prefix):])
                        seq = max(seq, num + 1)
                    except ValueError:
                        pass

        return f"{prefix}{seq:04d}"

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
        """Extract full equipment properties from ontology.

        Reads URIs from equipment_form_data and queries ontology for
        bar/gauge physical properties needed for calculations.

        Returns:
            True if successful, False otherwise
        """
        if not self.specimen_loader:
            self.logger.error("Specimen loader not available")
            return False

        data = self.state.equipment_form_data
        if not data:
            self.logger.error("No equipment form data available")
            return False

        try:
            equipment = {}

            # Extract bar properties using URIs from form data
            bar_uri_map = {
                'striker_bar': data.get(f"{DYN_NS}hasStrikerBar"),
                'incident_bar': data.get(f"{DYN_NS}hasIncidentBar"),
                'transmission_bar': data.get(f"{DYN_NS}hasTransmissionBar"),
            }

            # Verify required bars are selected
            required_bars = ['incident_bar', 'transmission_bar', 'striker_bar']
            missing = [b for b in required_bars if not bar_uri_map.get(b)]
            if missing:
                names = ', '.join(b.replace('_', ' ').title() for b in missing)
                self.logger.error(f"Missing required bars: {names}")
                return False

            for bar_type, uri in bar_uri_map.items():
                if uri:
                    bar_props = self.specimen_loader.get_multiple_properties(
                        uri,
                        ['hasOriginalLength', 'hasOriginalDiameter', 'hasOriginalCrossSection', 'hasMaterial']
                    )

                    equipment[bar_type] = {
                        'uri': uri,
                        'length': bar_props.get('hasOriginalLength'),
                        'diameter': bar_props.get('hasOriginalDiameter'),
                        'cross_section': bar_props.get('hasOriginalCrossSection'),
                        'material_uri': bar_props.get('hasMaterial'),
                    }

                    # Extract bar dimensional uncertainties from QV BNodes
                    cross_section_unc = self.specimen_loader.get_property_uncertainty(
                        uri, 'hasOriginalCrossSection'
                    )
                    if cross_section_unc is not None:
                        equipment[bar_type]['cross_section_unc'] = cross_section_unc

                    length_unc = self.specimen_loader.get_property_uncertainty(
                        uri, 'hasOriginalLength'
                    )
                    if length_unc is not None:
                        equipment[bar_type]['length_unc'] = length_unc

                    # Get material properties
                    material_uri = bar_props.get('hasMaterial')
                    if material_uri:
                        mat_props = self.specimen_loader.get_multiple_properties(
                            material_uri,
                            ['hasWaveSpeed', 'hasElasticModulus', 'hasDensity',
                             'hasSpecificHeat']
                        )
                        equipment[bar_type]['wave_speed'] = mat_props.get('hasWaveSpeed')
                        equipment[bar_type]['elastic_modulus'] = mat_props.get('hasElasticModulus')
                        equipment[bar_type]['density'] = mat_props.get('hasDensity')
                        equipment[bar_type]['specific_heat'] = mat_props.get('hasSpecificHeat')

                        # Extract material property uncertainties from QV BNodes
                        for prop, key in [
                            ('hasElasticModulus', 'elastic_modulus_unc'),
                            ('hasWaveSpeed', 'wave_speed_unc'),
                            ('hasDensity', 'density_unc'),
                        ]:
                            unc = self.specimen_loader.get_property_uncertainty(
                                material_uri, prop
                            )
                            if unc is not None:
                                equipment[bar_type][key] = unc

            # Extract gauge properties (selected on raw data page)
            gauge_uri_map = {
                'incident_gauge': self.state.gauge_mapping.get('incident'),
                'transmission_gauge': self.state.gauge_mapping.get('transmitted'),
            }

            for gauge_type, uri in gauge_uri_map.items():
                if uri:
                    gauge_props = self.specimen_loader.get_multiple_properties(
                        uri,
                        ['hasGaugeFactor', 'hasGaugeResistance',
                         'hasCalibrationVoltage', 'hasCalibrationResistance',
                         'hasDistanceFromSpecimen']
                    )

                    # Extract standard uncertainties from QuantityValue BNodes
                    uncertainties = {}
                    for prop_name, unc_key in [
                        ('hasGaugeFactor', 'gauge_factor_unc'),
                        ('hasGaugeResistance', 'gauge_resistance_unc'),
                        ('hasCalibrationVoltage', 'cal_voltage_unc'),
                        ('hasCalibrationResistance', 'cal_resistance_unc'),
                    ]:
                        unc = self.specimen_loader.get_property_uncertainty(uri, prop_name)
                        if unc is not None:
                            uncertainties[unc_key] = unc

                    equipment[gauge_type] = {
                        'uri': uri,
                        'gauge_factor': gauge_props.get('hasGaugeFactor'),
                        'gauge_resistance': gauge_props.get('hasGaugeResistance'),
                        'calibration_voltage': gauge_props.get('hasCalibrationVoltage'),
                        'calibration_resistance': gauge_props.get('hasCalibrationResistance'),
                        'distance_from_specimen': gauge_props.get('hasDistanceFromSpecimen'),
                        'uncertainties': uncertainties,
                    }

            self.state.equipment_properties = equipment
            self.logger.info("Equipment properties extracted successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to extract equipment properties: {e}")
            return False

    def _store_pulse_characteristics(self) -> None:
        """Store pulse characteristics in state for cross-page use (detection page).

        Uses PulseCharacteristics to compute all 5 pulse values plus their
        standard uncertainties from equipment properties.  All values are
        converted to SI via PropertyUnitResolver (same pattern as results_page),
        passed to the calculator, then converted back to ontology display units
        for storage.

        The detection page reads state.pulse_characteristics to auto-fill
        hasPulsePoints in its PulseDetectionParams forms.
        """
        equipment = self.state.equipment_properties
        form_data = self.state.equipment_form_data
        sampling_interval = self.state.sampling_interval

        if not equipment or not form_data:
            return

        striker = equipment.get('striker_bar', {})
        inc_bar = equipment.get('incident_bar', {})

        striker_length = extract_numeric_value(striker.get('length'))
        bar_wave_speed = extract_numeric_value(inc_bar.get('wave_speed'))
        bar_density = extract_numeric_value(inc_bar.get('density'))

        # Striker velocity from form QV widget
        velocity_qv = form_data.get(f"{DYN_NS}hasStrikerVelocity")
        striker_velocity = extract_numeric_value(velocity_qv)

        if not all((striker_length, bar_wave_speed, bar_density,
                     striker_velocity, sampling_interval)):
            self.logger.warning("Missing inputs for pulse characteristics")
            return

        try:
            # ---- SI conversion via DomainQueries façade (logs one-shot
            # warnings for properties missing dyn:hasUnit) ----
            dq = self.ontology_manager.domain_queries
            to_si = dq.convert_property_to_si
            from_si = dq.convert_property_from_si

            # Direct unit conversion (e.g. unit:MicroSEC) still goes
            # through QUDTConverter — these calls already know the unit.
            converter = QUDTConverter(self.ontology_manager.qudt_manager)

            def _unc_si(val, prop):
                """Convert absolute uncertainty to SI."""
                return to_si(float(val), prop) if val else 0.0

            # Input values → SI
            L_si = to_si(float(striker_length), 'dyn:hasOriginalLength')
            C_si = to_si(float(bar_wave_speed), 'dyn:hasWaveSpeed')
            rho_si = to_si(float(bar_density), 'dyn:hasDensity')
            V_si = to_si(float(striker_velocity), 'dyn:hasStrikerVelocity')
            dt_si = converter.to_si(float(sampling_interval), 'unit:MicroSEC')

            # Input uncertainties → SI
            L_unc_si = _unc_si(striker.get('length_unc'), 'dyn:hasOriginalLength')
            C_unc_si = _unc_si(inc_bar.get('wave_speed_unc'), 'dyn:hasWaveSpeed')
            rho_unc_si = _unc_si(inc_bar.get('density_unc'), 'dyn:hasDensity')
            V_unc_si = _unc_si(
                extract_uncertainty_value(velocity_qv), 'dyn:hasStrikerVelocity'
            )

            # ---- Compute ----
            calc = PulseCharacteristics(
                striker_length=L_si,
                bar_wave_speed=C_si,
                bar_density=rho_si,
                striker_length_unc=L_unc_si,
                bar_wave_speed_unc=C_unc_si,
                bar_density_unc=rho_unc_si,
            )
            result = calc.calculate(
                striker_velocity=V_si,
                sampling_interval=dt_si,
                striker_velocity_unc=V_unc_si,
            )

            # ---- Convert results back to ontology display units ----
            chars = {
                'pulse_duration': from_si(result.pulse_duration, 'dyn:hasPulseDuration'),
                'pulse_length': from_si(result.pulse_length, 'dyn:hasPulseLength'),
                'pulse_speed': from_si(result.pulse_speed, 'dyn:hasPulseSpeed'),
                'pulse_strain_amplitude': result.pulse_strain_amplitude,
                'pulse_stress_amplitude': from_si(
                    result.pulse_stress_amplitude, 'dyn:hasPulseStressAmplitude'
                ),
                'pulse_points': result.pulse_points,
            }

            # Store uncertainties (same display units as values)
            if result.pulse_duration_unc is not None:
                chars['pulse_duration_unc'] = from_si(
                    result.pulse_duration_unc, 'dyn:hasPulseDuration'
                )
            if result.pulse_length_unc is not None:
                chars['pulse_length_unc'] = from_si(
                    result.pulse_length_unc, 'dyn:hasPulseLength'
                )
            if result.pulse_speed_unc is not None:
                chars['pulse_speed_unc'] = from_si(
                    result.pulse_speed_unc, 'dyn:hasPulseSpeed'
                )
            if result.pulse_strain_amplitude_unc is not None:
                chars['pulse_strain_amplitude_unc'] = result.pulse_strain_amplitude_unc
            if result.pulse_stress_amplitude_unc is not None:
                chars['pulse_stress_amplitude_unc'] = from_si(
                    result.pulse_stress_amplitude_unc, 'dyn:hasPulseStressAmplitude'
                )

            self.state.pulse_characteristics = chars

            # ---- Write uncertainties back into form data + widgets ----
            # The dependency system cannot propagate equipment-individual
            # uncertainties (nested inputs are skipped).  Inject computed
            # uncertainties into the QV dicts so the TTL writer includes
            # qudt:standardUncertainty on all 5 pulse characteristic nodes,
            # and update the form widgets so the user sees them.
            unc_map = {
                f"{DYN_NS}hasPulseDuration": chars.get('pulse_duration_unc'),
                f"{DYN_NS}hasPulseLength": chars.get('pulse_length_unc'),
                f"{DYN_NS}hasPulseSpeed": chars.get('pulse_speed_unc'),
                f"{DYN_NS}hasPulseStrainAmplitude": chars.get('pulse_strain_amplitude_unc'),
                f"{DYN_NS}hasPulseStressAmplitude": chars.get('pulse_stress_amplitude_unc'),
            }
            form_fields = getattr(self.form_widget, 'form_fields', {})
            for uri, unc in unc_map.items():
                qv = form_data.get(uri)
                if isinstance(qv, dict) and unc is not None and unc > 0:
                    qv['uncertainty'] = unc

                    # Update the widget spinbox so the uncertainty is visible
                    field = form_fields.get(uri)
                    if field and hasattr(field.widget, 'setShowUncertainty'):
                        field.widget.setShowUncertainty(True)
                        field.widget.uncertainty_spinbox.setValue(float(unc))

            self.logger.info(
                f"Pulse characteristics stored: {len(chars)} values, "
                f"points={chars.get('pulse_points', 'N/A')}"
            )

        except Exception as e:
            self.logger.error(f"Failed to compute pulse characteristics: {e}")


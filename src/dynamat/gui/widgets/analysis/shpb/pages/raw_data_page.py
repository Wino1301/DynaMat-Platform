"""
Wizard page 2 — load the raw CSV and map columns to ``dyn:DataSeries``.

Role
----
Wraps :class:`RawDataLoaderWidget` to ingest the oscilloscope CSV
output and map each column to the ``dyn:`` series the SHPB pipeline
expects (``time``, ``incident``, ``transmitted``). Per-row unit
selectors come from the QUDT manager. Builds the per-channel DAQ
configuration (``dyn:DAQChannelConfig``) and gauge mapping in the
same step. Outputs land directly on :attr:`state.raw_df` plus the
``state.column_mapping`` / ``state.unit_mapping`` /
``state.daq_config`` / ``state.gauge_mapping`` slots; downstream
pages consume them via the state accessors.

Ontology Terms
--------------
- ``dyn:DataSeries`` (subclasses ``dyn:RawSignal``) — written for
  every mapped column
- ``dyn:hasRawSeries`` / ``dyn:hasDefaultColumnName`` — drive the
  required-series list and auto-mapping
- ``dyn:hasSamplingInterval`` — derived from the time column +
  selected unit; each RawSignal's QuantityValue node carries
  ``dc:source "Computed"`` and ``prov:wasGeneratedBy`` the test
  (``dyn:_val_equipment`` here, renamed to the test URI at export)
- ``dyn:DAQChannelConfig`` / ``dyn:hasADCFullScale`` /
  ``dyn:hasADCBits`` / ``dyn:hasTriggerThreshold`` — DAQ config
  per channel; each field opens on its ``gui:hasDefaultValue``
  (:func:`~dynamat.ontology.query.form_defaults.class_defaults`)
- ``qudt:QuantityValue`` — every measurement (sampling interval,
  DAQ values) serialises as a QV BNode

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.raw_data_loader` — supplies the
  :class:`RawDataLoaderWidget` consumed here
- :mod:`dynamat.gui.parsers.rdf_core` — supplies graph helpers used
  by the validation pipeline
- :mod:`dynamat.gui.widgets.base.property_display` — surfaces the
  computed sampling interval / total samples
"""

import logging
import os
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np

from PyQt6.QtWidgets import (
    QGroupBox, QGridLayout, QLabel, QComboBox, QScrollArea, QWidget,
    QVBoxLayout, QHBoxLayout, QSpinBox, QFormLayout,
)
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF

from .base_page import BaseSHPBPage
from ......config import config
from .....parsers import rdf_core
from ....base.raw_data_loader import RawDataLoaderConfig, RawDataLoaderWidget
from ....base.property_display import PropertyDisplayWidget, PropertyDisplayConfig
from ....base.quantity_value_widget import QuantityValueWidget
from ..constants import COMPUTED_SOURCE, DYN_NS
from dynamat.ontology.query.form_defaults import class_defaults

logger = logging.getLogger(__name__)

# Full URI constant used by the ontology
_SHPB_CLASS_URI = f"{DYN_NS}SHPBCompression"
_DAQ_CLASS_URI = f"{DYN_NS}DAQChannelConfig"

# Rows fed to the loader's preview table; the table itself shows 15 at a
# time and scrolls through the rest.
_PREVIEW_ROWS = 50


class RawDataPage(BaseSHPBPage):
    # KG-bridge slot declarations. Reads the specimen URI; writes the raw
    # DataSeries set, DAQ configs, gauge mapping, and sampling interval.
    REQUIRES: tuple[str, ...] = (
        "dyn:performedOn",
    )
    PROVIDES: tuple[str, ...] = (
        "dyn:hasDataSeries",
        "dyn:hasIncidentDAQConfig",
        "dyn:hasTransmissionDAQConfig",
        "dyn:hasIncidentStrainGauge",
        "dyn:hasTransmissionStrainGauge",
        "dyn:hasSamplingInterval",
    )

    """Raw data loading page for SHPB analysis.

    Delegates all file loading, column mapping, and preview to
    RawDataLoaderWidget configured for dyn:SHPBCompression.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Load Raw Data")
        self.setSubTitle("Select a CSV file and map the data columns.")

    def _setup_ui(self) -> None:
        """Setup scrollable page: Data File → Strain Gauge → Column Mapping → Preview."""
        layout = self._create_base_layout()

        # Wrap everything in a scroll area for comfortable viewing
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)

        # --- Raw Data Loader (provides Data File, Column Mapping, Preview) ---
        cfg = RawDataLoaderConfig(
            test_class_uri=_SHPB_CLASS_URI, preview_rows=_PREVIEW_ROWS
        )
        self._loader = RawDataLoaderWidget(
            cfg, self.ontology_manager, self.qudt_manager, content
        )

        # Connect signals
        self._loader.data_loaded.connect(self._on_data_loaded)
        self._loader.data_cleared.connect(self._on_data_cleared)
        self._loader.error_occurred.connect(
            lambda msg: self.set_status(msg, is_error=True)
        )

        # --- Strain Gauge group (inject between Data File and Column Mapping) ---
        gauge_group = self._create_group_box("Strain Gauge Configuration")
        gauge_vbox = QVBoxLayout(gauge_group)

        # -- Incident gauge row + property display + DAQ fields --
        inc_row = QHBoxLayout()
        inc_row.addWidget(QLabel("Incident Bar Gauge:"))
        self._incident_gauge_combo = QComboBox()
        inc_row.addWidget(self._incident_gauge_combo, 1)
        gauge_vbox.addLayout(inc_row)

        self._inc_prop_display = PropertyDisplayWidget(
            config=PropertyDisplayConfig.from_ontology(
                class_uri=f"{DYN_NS}StrainGauge",
                ontology_manager=self.ontology_manager,
                title="Gauge Properties",
            ),
            ontology_manager=self.ontology_manager,
            parent=gauge_group,
        )
        self._inc_prop_display.setVisible(False)
        gauge_vbox.addWidget(self._inc_prop_display)

        self._inc_daq_group = self._create_daq_group("incident")
        self._inc_daq_group.setVisible(False)
        gauge_vbox.addWidget(self._inc_daq_group)

        # -- Transmission gauge row + property display + DAQ fields --
        tra_row = QHBoxLayout()
        tra_row.addWidget(QLabel("Transmission Bar Gauge:"))
        self._transmission_gauge_combo = QComboBox()
        tra_row.addWidget(self._transmission_gauge_combo, 1)
        gauge_vbox.addLayout(tra_row)

        self._tra_prop_display = PropertyDisplayWidget(
            config=PropertyDisplayConfig.from_ontology(
                class_uri=f"{DYN_NS}StrainGauge",
                ontology_manager=self.ontology_manager,
                title="Gauge Properties",
            ),
            ontology_manager=self.ontology_manager,
            parent=gauge_group,
        )
        self._tra_prop_display.setVisible(False)
        gauge_vbox.addWidget(self._tra_prop_display)

        self._tra_daq_group = self._create_daq_group("transmitted")
        self._tra_daq_group.setVisible(False)
        gauge_vbox.addWidget(self._tra_daq_group)

        self._populate_gauge_combos()

        # Connect gauge combo changes to show/hide property + DAQ widgets
        self._incident_gauge_combo.currentIndexChanged.connect(
            lambda: self._on_gauge_changed('incident')
        )
        self._transmission_gauge_combo.currentIndexChanged.connect(
            lambda: self._on_gauge_changed('transmitted')
        )

        # Insert gauge group into the loader's internal layout at index 1
        # (between Data File [0] and Column Mapping [1→2])
        loader_layout = self._loader.layout()
        if loader_layout is not None:
            loader_layout.insertWidget(1, gauge_group)

        content_layout.addWidget(self._loader)

        scroll.setWidget(content)
        layout.addWidget(scroll)
        self._add_status_area()

    def initializePage(self) -> None:
        """Initialize page when it becomes current."""
        super().initializePage()

        # Set default directory to specimen's raw folder (resolved
        # across both specimen roots — restricted specimens included)
        if self.state.specimen_id:
            raw_dir = config.resolve_specimen_dir(self.state.specimen_id) / "raw"
            if raw_dir.exists():
                self._loader.set_default_directory(raw_dir)
            else:
                self._loader.set_default_directory(config.SPECIMENS_DIR)
        else:
            self._loader.set_default_directory(config.SPECIMENS_DIR)

        # Restore gauge selections from state (triggers _on_gauge_changed via signal)
        self._restore_gauge_selection()
        self._restore_daq_config()

        # Ensure property displays match current selections
        self._on_gauge_changed('incident')
        self._on_gauge_changed('transmitted')

        # If data was previously loaded, reload it; otherwise clear widgets
        if self.state.csv_file_path:
            self._loader.load_file(self.state.csv_file_path)
        else:
            self._loader.clear()

    def validatePage(self) -> bool:
        """Validate before allowing Next."""
        if self._loader.get_dataframe() is None:
            self.show_warning("Data Required", "Please load a data file.")
            return False

        if not self._loader.is_mapping_complete():
            self.show_warning("Mapping Required", "Please map all required columns.")
            return False

        # Ensure state is up to date
        self._save_to_state()

        # Record the page's RDF contribution; SHACL validation runs at
        # write-time on the merged final graph (export page).
        page_graph = self._build_page_graph()
        if page_graph is not None:
            self._record_page_graph(page_graph, page_key="raw_data")

        return True

    # ------------------------------------------------------------------
    # Strain gauge helpers
    # ------------------------------------------------------------------

    def _populate_gauge_combos(self) -> None:
        """Populate strain gauge combo boxes from ontology individuals."""
        try:
            query = """
            PREFIX dyn: <https://dynamat.utep.edu/ontology#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            SELECT ?uri ?label WHERE {
                ?uri a dyn:StrainGauge .
                OPTIONAL { ?uri rdfs:label ?label }
            } ORDER BY ?label
            """
            results = self.ontology_manager.sparql_executor.execute_query(query)

            for combo in (self._incident_gauge_combo, self._transmission_gauge_combo):
                combo.clear()
                combo.addItem("-- Select gauge --", "")
                for row in results:
                    uri = str(row['uri'])
                    label = str(row.get('label', uri.split('#')[-1]))
                    combo.addItem(label, uri)

        except Exception as e:
            self.logger.warning(f"Could not load strain gauges: {e}")

    def _restore_gauge_selection(self) -> None:
        """Restore gauge combo selections from state, or reset to placeholder."""
        inc_uri = self.state.gauge_mapping.get('incident', '')
        tra_uri = self.state.gauge_mapping.get('transmitted', '')

        for combo, uri in [
            (self._incident_gauge_combo, inc_uri),
            (self._transmission_gauge_combo, tra_uri),
        ]:
            if uri:
                idx = combo.findData(uri)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            else:
                combo.setCurrentIndex(0)

    def _save_gauge_selection(self) -> None:
        """Save gauge combo selections to state."""
        self.state.gauge_mapping = {
            'incident': self._incident_gauge_combo.currentData() or None,
            'transmitted': self._transmission_gauge_combo.currentData() or None,
        }

    # ------------------------------------------------------------------
    # DAQ configuration helpers
    # ------------------------------------------------------------------

    def _create_daq_group(self, signal_key: str) -> QGroupBox:
        """Create a DAQ Configuration group box with 3 editable fields.

        Uses QuantityValueWidget for the two qudt:QuantityValue properties
        (ADC Full-Scale, Trigger Threshold) and QSpinBox for the integer
        property (ADC Bits).  Each field opens on its ontology default
        (``gui:hasDefaultValue`` on ``dyn:DAQChannelConfig``'s properties:
        10 V, 16 bit, -300 mV), the same values the headless SHPB
        service fills in when a caller leaves the DAQ out.

        Args:
            signal_key: 'incident' or 'transmitted'

        Returns:
            QGroupBox with ADC Full-Scale, ADC Bits, and Trigger Threshold fields.
        """
        group = QGroupBox("DAQ Configuration")
        form = QFormLayout(group)
        defaults = class_defaults(self.ontology_manager, _DAQ_CLASS_URI)

        # Resolve voltage units from QUDT manager
        voltage_units = []
        if self.qudt_manager:
            try:
                voltage_units = self.qudt_manager.get_units_for_quantity_kind(
                    "http://qudt.org/vocab/quantitykind/Voltage"
                )
            except Exception as e:
                self.logger.warning(f"Could not load voltage units: {e}")

        # ADC Full-Scale Range (QuantityValue, Voltage, default V)
        adc_fullscale = QuantityValueWidget(
            default_unit="http://qudt.org/vocab/unit/V",
            available_units=voltage_units,
            property_uri=f"{DYN_NS}hasADCFullScale",
            quantity_kind="http://qudt.org/vocab/quantitykind/Voltage",
        )
        adc_fullscale.setRange(0.1, 100.0)
        adc_fullscale.setDecimals(1)
        # A measurement default is a number in the property's dyn:hasUnit,
        # which is the unit the widget opens on.
        fs_default = defaults.get(f"{DYN_NS}hasADCFullScale")
        if fs_default is not None:
            adc_fullscale.setValue(float(fs_default["value"]))
        form.addRow("ADC Full-Scale Range:", adc_fullscale)

        # ADC Bits (xsd:integer — plain QSpinBox)
        adc_bits = QSpinBox()
        adc_bits.setRange(8, 32)
        bits_default = defaults.get(f"{DYN_NS}hasADCBits")
        if bits_default is not None:
            adc_bits.setValue(int(bits_default))
        adc_bits.setSuffix(" bits")
        form.addRow("ADC Resolution:", adc_bits)

        # Trigger Threshold (QuantityValue, Voltage, default mV)
        trigger = QuantityValueWidget(
            default_unit="http://qudt.org/vocab/unit/MilliV",
            available_units=voltage_units,
            property_uri=f"{DYN_NS}hasTriggerThreshold",
            quantity_kind="http://qudt.org/vocab/quantitykind/Voltage",
        )
        trigger.setRange(-50000.0, 50000.0)
        trigger.setDecimals(1)
        trig_default = defaults.get(f"{DYN_NS}hasTriggerThreshold")
        if trig_default is not None:
            trigger.setValue(float(trig_default["value"]))
        form.addRow("Trigger Threshold:", trigger)

        # Store references for later access
        if signal_key == 'incident':
            self._inc_adc_fullscale = adc_fullscale
            self._inc_adc_bits = adc_bits
            self._inc_trigger = trigger
        else:
            self._tra_adc_fullscale = adc_fullscale
            self._tra_adc_bits = adc_bits
            self._tra_trigger = trigger

        return group

    def _on_gauge_changed(self, signal_key: str) -> None:
        """Handle gauge combo selection change — show/hide property + DAQ widgets."""
        if signal_key == 'incident':
            combo = self._incident_gauge_combo
            prop_display = self._inc_prop_display
            daq_group = self._inc_daq_group
        else:
            combo = self._transmission_gauge_combo
            prop_display = self._tra_prop_display
            daq_group = self._tra_daq_group

        uri = combo.currentData()
        has_selection = bool(uri)

        prop_display.setVisible(has_selection)
        daq_group.setVisible(has_selection)

        if has_selection:
            prop_display.setIndividual(uri)
        else:
            prop_display.clear()

    def _save_daq_config(self) -> None:
        """Save DAQ configuration fields to state.

        QuantityValueWidget.getData() returns a dict with pattern
        'quantity_value', value, unit, etc.  QSpinBox stores a plain int.
        """
        self.state.daq_config = {
            'incident': {
                'adc_full_scale': self._inc_adc_fullscale.getData(),
                'adc_bits': self._inc_adc_bits.value(),
                'trigger_threshold': self._inc_trigger.getData(),
            },
            'transmitted': {
                'adc_full_scale': self._tra_adc_fullscale.getData(),
                'adc_bits': self._tra_adc_bits.value(),
                'trigger_threshold': self._tra_trigger.getData(),
            },
        }

    def _restore_daq_config(self) -> None:
        """Restore DAQ configuration fields from state."""
        daq = self.state.daq_config or {}

        for key, (fs_w, bits_w, trig_w) in [
            ('incident', (self._inc_adc_fullscale, self._inc_adc_bits, self._inc_trigger)),
            ('transmitted', (self._tra_adc_fullscale, self._tra_adc_bits, self._tra_trigger)),
        ]:
            cfg = daq.get(key, {})

            fs_data = cfg.get('adc_full_scale')
            if isinstance(fs_data, dict):
                fs_w.setData(fs_data)
            elif fs_data is not None:
                fs_w.setValue(float(fs_data))

            bits_val = cfg.get('adc_bits')
            if bits_val is not None:
                bits_w.setValue(int(bits_val))

            trig_data = cfg.get('trigger_threshold')
            if isinstance(trig_data, dict):
                trig_w.setData(trig_data)
            elif trig_data is not None:
                trig_w.setValue(float(trig_data))

    # ------------------------------------------------------------------
    # Validation graph
    # ------------------------------------------------------------------

    def _build_page_graph(self) -> Optional[Graph]:
        """Build partial RDF graph for SHACL validation of raw data.

        Creates:
        - An AnalysisFile node with file metadata (via InstanceWriter)
        - A RawSignal + DataSeries node per mapped column with
          hasSamplingInterval and measuredBy; the sampling-interval QV
          is stamped ``dc:source "Computed"`` and
          ``prov:wasGeneratedBy dyn:_val_equipment`` (finding H9)
        - SeriesType individual type declarations
        - Strain gauge links on the equipment node

        Returns:
            RDF graph, or None on error.
        """
        try:
            DYN = Namespace(DYN_NS)
            writer = self._instance_writer
            g = Graph()
            rdf_core.setup_namespaces(g, writer.ns_manager)

            test_id = (
                self.state.test_id
                or (f"{self.state.specimen_id}_SHPBTest" if self.state.specimen_id else "_val")
            )

            # AnalysisFile node
            file_path = (
                str(self.state.csv_file_path)
                if self.state.csv_file_path
                else "raw_data.csv"
            )
            file_form_data = {
                f"{DYN_NS}hasFilePath": file_path,
                f"{DYN_NS}hasFileFormat": "csv",
            }
            if self.state.total_samples is not None:
                file_form_data[f"{DYN_NS}hasDataPointCount"] = self.state.total_samples
            if self.state.raw_df is not None:
                file_form_data[f"{DYN_NS}hasColumnCount"] = len(self.state.raw_df.columns)

            raw_file_ref = writer.create_single_instance(
                g, file_form_data, f"{DYN_NS}AnalysisFile", f"{test_id}_raw_csv"
            )

            # Sampling interval (μs) already stored on state
            sampling_interval_us = self.state.sampling_interval

            # The test's placeholder node, shared with the equipment page;
            # ExportPage._rename_instance_ids rewrites it to the test URI
            # in subject and object position alike.
            equipment_node = DYN["_val_equipment"]

            # Gauge URI mapping
            inc_gauge = self.state.gauge_mapping.get("incident")
            tra_gauge = self.state.gauge_mapping.get("transmitted")
            gauge_for_signal: Dict[str, list] = {
                "time": [u for u in (inc_gauge, tra_gauge) if u],
                "incident": [inc_gauge] if inc_gauge else [],
                "transmitted": [tra_gauge] if tra_gauge else [],
            }

            # Load ontology-driven series metadata
            from dynamat.mechanical.shpb.io.series_config import get_series_metadata
            series_metadata = get_series_metadata(self.ontology_manager)

            for key, col_name in self.state.column_mapping.items():
                meta = series_metadata.get(key, {})

                series_form_data: Dict = {
                    f"{DYN_NS}hasColumnName": col_name,
                    f"{DYN_NS}hasDataFile": str(raw_file_ref),
                }

                # Add column index from raw_df column position
                if self.state.raw_df is not None and col_name in self.state.raw_df.columns:
                    col_idx = list(self.state.raw_df.columns).index(col_name)
                    series_form_data[f"{DYN_NS}hasColumnIndex"] = col_idx

                # Ontology-driven metadata
                if meta.get('series_type'):
                    series_form_data[f"{DYN_NS}hasSeriesType"] = meta['series_type']
                if meta.get('unit'):
                    series_form_data[f"{DYN_NS}hasSeriesUnit"] = meta['unit']
                if meta.get('quantity_kind'):
                    series_form_data[f"{DYN_NS}hasQuantityKind"] = meta['quantity_kind']
                if meta.get('legend_name'):
                    series_form_data[f"{DYN_NS}hasLegendName"] = meta['legend_name']

                if self.state.total_samples is not None:
                    series_form_data[f"{DYN_NS}hasDataPointCount"] = self.state.total_samples

                if sampling_interval_us is not None and sampling_interval_us > 0:
                    # Measured from the time column, never typed: stamped
                    # dc:source "Computed" + prov:wasGeneratedBy the test.
                    series_form_data[f"{DYN_NS}hasSamplingInterval"] = {
                        'value': float(sampling_interval_us),
                        'unit': 'http://qudt.org/vocab/unit/MicroSEC',
                        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Time',
                        'source': COMPUTED_SOURCE,
                        'activity': str(equipment_node),
                    }
                else:
                    self.logger.warning(
                        "No sampling interval available — "
                        "SHACL validation will flag missing hasSamplingInterval"
                    )

                # measuredBy → strain gauge(s) as list
                gauges = gauge_for_signal.get(key, [])
                if gauges:
                    series_form_data[f"{DYN_NS}measuredBy"] = gauges if len(gauges) > 1 else gauges[0]

                series_ref = writer.create_single_instance(
                    g, series_form_data, f"{DYN_NS}RawSignal", f"{test_id}_{key}"
                )
                # Also declare as DataSeries
                g.add((series_ref, RDF.type, DYN.DataSeries))

                # Store URI in state for cross-page linking
                self.state.raw_series_uris[key] = str(series_ref)

                # Declare SeriesType individual
                series_type_uri = meta.get('series_type')
                if series_type_uri:
                    st_ref = URIRef(series_type_uri)
                    g.add((st_ref, RDF.type, DYN.SeriesType))

                # Declare gauge types
                for gauge_uri in gauges:
                    gauge_ref = URIRef(gauge_uri)
                    g.add((gauge_ref, RDF.type, DYN.StrainGauge))
                    g.add((gauge_ref, RDF.type, DYN.MeasurementEquipment))

            # Strain gauge → SHPBCompression link triples
            # Same subject URI as equipment page, without rdf:type
            if inc_gauge:
                gauge_ref = URIRef(inc_gauge)
                g.add((equipment_node, DYN.hasIncidentStrainGauge, gauge_ref))
                g.add((gauge_ref, RDF.type, DYN.StrainGauge))
            if tra_gauge:
                gauge_ref = URIRef(tra_gauge)
                g.add((equipment_node, DYN.hasTransmissionStrainGauge, gauge_ref))
                g.add((gauge_ref, RDF.type, DYN.StrainGauge))

            # DAQChannelConfig instances (per-channel, per-test)
            daq = self.state.daq_config or {}
            for channel, link_prop, suffix in [
                ('incident', DYN.hasIncidentDAQConfig, '_val_incident_daq'),
                ('transmitted', DYN.hasTransmissionDAQConfig, '_val_transmitted_daq'),
            ]:
                cfg = daq.get(channel, {})
                if not cfg:
                    continue
                daq_form: Dict = {}
                fs = cfg.get('adc_full_scale')
                if fs is not None:
                    daq_form[f"{DYN_NS}hasADCFullScale"] = fs
                bits = cfg.get('adc_bits')
                if bits is not None:
                    daq_form[f"{DYN_NS}hasADCBits"] = bits
                trig = cfg.get('trigger_threshold')
                if trig is not None:
                    daq_form[f"{DYN_NS}hasTriggerThreshold"] = trig

                if daq_form:
                    daq_ref = writer.create_single_instance(
                        g, daq_form, f"{DYN_NS}DAQChannelConfig", suffix
                    )
                    g.add((equipment_node, link_prop, daq_ref))

            return g

        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    def _compute_sampling_interval_us(
        self, df, column_mapping: Dict[str, str]
    ) -> Optional[float]:
        """Compute sampling interval in microseconds from the normalized
        time column.

        Assumes ``_normalize_units`` has already converted the time column
        into its ontology default unit (MilliSEC).  Converts to μs for
        consistent state storage.

        Uses the **whole** column through
        :func:`~dynamat.mechanical.shpb.io.sampling.measure_sampling_interval`,
        not ``median(diff(...))`` over the first 1000 samples.  A re-analysed
        test reads its raw CSV back from disk, where ``%.6f`` formatting has
        quantised the time column: the median then returns whichever side of
        the resulting dither holds one extra sample, so a true 0.0125 μs
        spacing was persisted as 0.012 or 0.013 μs — a ±4% error in every
        time-integrated result, and the value this page writes to
        ``dyn:hasSamplingInterval`` is the one the alignment page later
        builds its time axis from.  See that module and
        ``tools/migrations/backfill_sampling_interval.py``.

        Returns:
            Sampling interval in μs, or None if the time column is missing.
        """
        time_col = column_mapping.get("time")
        if not time_col or df is None or time_col not in df.columns:
            return None
        try:
            from dynamat.mechanical.shpb.io.sampling import (
                measure_sampling_interval, round_significant,
            )
            dt_ms = measure_sampling_interval(df[time_col].values)
            if dt_ms is None:
                return None
            # Re-round after the unit change so the stored literal is the
            # clean 0.0125, not 0.012500000000000002.
            return round_significant(dt_ms * 1e3)  # ms → μs
        except Exception as exc:
            self.logger.warning(f"Could not compute sampling interval: {exc}")
            return None

    # ------------------------------------------------------------------
    # Signal handlers
    # ------------------------------------------------------------------

    def _normalize_units(self, df, column_mapping, unit_mapping):
        """Normalize DataFrame columns to series metadata default units.

        Converts each mapped column from the user-selected unit to the
        ontology-defined default unit for that series type, using QUDTConverter.

        Args:
            df: DataFrame (modified in place).
            column_mapping: {series_key: column_name}.
            unit_mapping: {series_key: {'unit': uri, 'symbol': text}}.
                Updated in place to reflect normalized units.
        """
        if not self.qudt_manager or not unit_mapping:
            return

        try:
            from dynamat.ontology.qudt import QUDTConverter
            converter = QUDTConverter(self.qudt_manager)
        except ImportError:
            return

        # Get default units from the loader's series mappings
        default_units = {}
        for sm in self._loader._series_mappings:
            if sm.default_unit:
                default_units[sm.key] = sm.default_unit

        for series_key, col_name in column_mapping.items():
            user_unit = unit_mapping.get(series_key, {}).get('unit', '')
            target_unit = default_units.get(series_key, '')

            if (user_unit and target_unit
                    and user_unit != target_unit
                    and col_name in df.columns):
                try:
                    df[col_name] = converter.convert_array(
                        df[col_name].values, user_unit, target_unit
                    )
                    unit_mapping[series_key] = {
                        'unit': target_unit,
                        'symbol': unit_mapping[series_key].get('symbol', ''),
                    }
                    logger.info(
                        f"Normalized {series_key} ({col_name}): "
                        f"{user_unit} -> {target_unit}"
                    )
                except Exception as e:
                    logger.warning(
                        f"Unit normalization failed for {series_key}: {e}"
                    )

    def _on_data_loaded(self, data: dict) -> None:
        """Bridge RawDataLoaderWidget data_loaded signal to analysis state.

        Normalizes each mapped column to its series metadata default unit.
        """
        df = data['dataframe'].copy()
        column_mapping = data['column_mapping']
        unit_mapping = data.get('unit_mapping', {})

        self._normalize_units(df, column_mapping, unit_mapping)

        self.state.raw_df = df
        self.state.csv_file_path = data['file_path']
        self.state.column_mapping = column_mapping
        self.state.unit_mapping = unit_mapping
        self.state.sampling_interval = self._compute_sampling_interval_us(
            df, column_mapping
        )
        self.state.total_samples = data['total_samples']

        # Compute file metadata for RDF export
        file_path = data['file_path']
        df = data['dataframe']
        self.state.raw_file_metadata = {
            f"{DYN_NS}hasFilePath": str(file_path),
            f"{DYN_NS}hasFileFormat": Path(file_path).suffix.lstrip('.'),
            f"{DYN_NS}hasFileSize": os.path.getsize(file_path),
            f"{DYN_NS}hasDataPointCount": len(df),
            f"{DYN_NS}hasColumnCount": len(df.columns),
        }

        self.set_status(
            f"Loaded {data['total_samples']} rows, "
            f"{len(data['dataframe'].columns)} columns"
        )

    def _on_data_cleared(self) -> None:
        """Handle data cleared from widget."""
        self.state.raw_df = None
        self.state.csv_file_path = None
        self.state.column_mapping = {}
        self.state.unit_mapping = {}
        self.state.sampling_interval = None
        self.state.total_samples = None

    def _save_to_state(self) -> None:
        """Ensure all widget data is synced to state before navigation."""
        data = self._loader.get_data()
        if data:
            df = data['dataframe'].copy()
            column_mapping = data['column_mapping']
            unit_mapping = data.get('unit_mapping', {})

            self._normalize_units(df, column_mapping, unit_mapping)

            self.state.raw_df = df
            self.state.csv_file_path = data['file_path']
            self.state.column_mapping = column_mapping
            self.state.unit_mapping = unit_mapping
            self.state.sampling_interval = self._compute_sampling_interval_us(
                df, column_mapping
            )
            self.state.total_samples = data['total_samples']
        self._save_gauge_selection()
        self._save_daq_config()

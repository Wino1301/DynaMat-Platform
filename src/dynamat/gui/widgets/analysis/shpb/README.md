# SHPB Analysis Wizard

Multi-page :class:`QWizard` for Split Hopkinson Pressure Bar test analysis — material tests + bar-on-bar elastic calibration.

## Role in the Platform

The platform's primary surface for processing SHPB experimental data: walks the user from specimen selection through raw-CSV ingestion, equipment configuration, pulse detection / segmentation / alignment, stress-strain calculation, science-trust-card metrics, and SHACL-validated TTL export. Both pathways (material specimen tests and elastic calibration with no specimen) flow through the same eight pages; the elastic case skips reflected-pulse processing.

Located at `widgets/analysis/shpb/` since Phase 5a (was previously `widgets/shpb/`). Subsequent Phase 5 sub-phases continue the refactor:

- **5b** — page-by-page docstring pass (each page module gets NumPy-style class docs)
- **5c** — `REQUIRES`/`PROVIDES` slot dependencies on each page; pathway-aware wizard composer
- **5d** — `SHPBAnalysisState` inherits from `AnalysisStateBase` (Phase 0 unified state)
- **5e** — split `results_page.py` (1434 LOC) into helpers + `analysis/shared/components/`
- **5f** — *partially done.* The validation rip-out and `InputContract` wire-up landed in 5e.5. `FitnessAssessmentPanel` extracted to `analysis/shared/components/` so calibration can reuse it (the export page has since moved to the verdict-header + `render_trust_card` pair, leaving the panel without a production consumer). The remainder (splitting `_export_test`'s 360-LOC orchestration into merge / rename / write-CSV / write-parquet / write-TTL phases) deferred — current code is correct, not debt.
- **5g** — *done.* `SpecimenSelectionPageBase` lives in `analysis/shared/pages/`; the SHPB `SpecimenSelectionPage` is now a thin subclass that adds elastic-test injection, the calibration button, and previous-test loading via the documented hooks.
- **5h** — *done.* `MetricGateWidget` lives under `analysis/shared/gates/` (its sibling label gate left with the quality labels, 2026-12-28). Package root re-exports it for backward compatibility.

## Ontology Terms Used

Classes:
- `dyn:SHPBCompression` — target test class for the export TTL (both pathways)
- `dyn:Specimen` — selected on stage 1 for material tests
- `dyn:PulseDetectionParams` — three instances per material test (incident / transmitted / reflected); two for elastic
- `dyn:SegmentationParams` / `dyn:AlignmentParams` — single instance each
- `dyn:DAQChannelConfig` — per-channel DAQ configuration sub-instance
- `dyn:ScienceTrustCard` — DQV trust card written by the results page
- `dyn:GaugeCalibrationCertificate` — generated automatically for elastic tests
- `dyn:ElasticTest` — `dyn:hasTestType` value distinguishing elastic from material tests

Properties:
- `dyn:hasIncidentBar` / `dyn:hasTransmissionBar` / `dyn:hasStrikerBar` — equipment refs
- `dyn:hasIncidentDetectionParams` / `dyn:hasTransmittedDetectionParams` / `dyn:hasReflectedDetectionParams` — three named link properties, conditional on pathway
- `dyn:hasSamplingInterval` / `dyn:hasPulsePoints` — measurement properties
- `qudt:QuantityValue` — every measurement is a BNode with `numericValue` / `unit` / `quantityKind` / optional `standardUncertainty`

## Public API

- `SHPBAnalysisWizard` — top-level :class:`QWizard` container
- `SHPBAnalysisState` — federated per-stage state dataclass

Re-exported through `dynamat.gui.widgets` (top level) for convenience.

Page classes (`shpb.pages`):

- `BaseSHPBPage` — pulse-aware extension of `BaseWizardPage`
- `SpecimenSelectionPage` — pathway pivot; pick specimen or "no specimen" for elastic
- `RawDataPage` — load oscilloscope CSV + map columns
- `EquipmentPage` — test identification, bars, test conditions (momentum trap, pulse shaper, striker), pulse characteristics, high-temperature conditions; strain gauges and DAQ configs come from `RawDataPage`
- `PulseDetectionPage` — auto-detect incident / transmitted / reflected pulse windows
- `SegmentationPage` — extract and centre segmented pulses
- `AlignmentPage` — multi-criterion pulse alignment
- `ResultsPage` — stress-strain calculation + science-trust-card metrics
- `ExportPage` — review split (identification / science trust card / consensus exclusions / output on the left, TTL preview on the right), then SHACL-validate and write TTL

State class (`shpb.state`):

- `SHPBAnalysisState` — wizard-shared state, federated per stage
- `TestTTLLoader` — re-load existing TTL into a fresh state (for re-analysis)

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.ontology.qudt import QUDTManager
from dynamat.gui.widgets.analysis.shpb import SHPBAnalysisWizard

om = OntologyManager()
qudt = QUDTManager(); qudt.load()

wizard = SHPBAnalysisWizard(om, qudt, main_window=main_window)
wizard.analysis_completed.connect(lambda path: print(f"Saved {path}"))
wizard.exec()
```

Output:

- Material tests: `{Config.SPECIMENS_DIR}/{SpecimenID}/{TestID}.ttl` plus `raw/` and `processed/` subdirectories
- Elastic calibration: `{Config.ELASTIC_DIR}/{TestID}/{TestID}.ttl` with the same processed-data layout

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widgets
  - `dynamat.mechanical.shpb.core` — pulse detection / alignment / stress-strain pipeline
  - `dynamat.mechanical.shpb.io` — CSV import + specimen loader
  - `dynamat.ontology` — `OntologyManager` + `QUDTManager` + `domain_queries`
  - `dynamat.gui.builders` — `OntologyFormBuilder` for per-page form generation
  - `dynamat.gui.parsers` — `rdf_core` + `InstanceWriter` for TTL writing
  - `dynamat.gui.widgets.base` — `BaseWizardPage`, `RawDataLoaderWidget`, `EntitySelectorWidget`, `PropertyDisplayWidget`, `QuantityValueWidget`
  - `dynamat.gui.widgets.plotting` — `create_plot_widget`
  - `dynamat.gui.widgets.validation_results_dialog` — surfaces SHACL outcomes
- **Downstream**:
  - `main.py` — wires the wizard into the main window
  - Notebook code paths that embed the wizard for testing

## Notes / Gotchas

- **Pathway is inferred from the specimen selection.** Real specimen → material test (3 pulses, 1-wave + 3-wave analysis); "no specimen" → elastic calibration (2 pulses, 1-wave only, generates `dyn:GaugeCalibrationCertificate`).
- **Cumulative SHACL validation today is per-page.** Each page builds a partial RDF graph, merges all stored graphs from prior pages (`state.page_graphs`), validates the merge, and stops navigation on violations. Phase 5f migrates this to a single write-time `InputContract` check at export.
- **Re-analysis path is separate from new-analysis.** `TestTTLLoader` parses an existing TTL into the state and sets `_loaded_from_previous`; pages branch on this flag to skip auto-population steps.
- **A headless twin (2026-10-13; elastic tests 2026-10-14).** The same analysis runs without Qt: `dynamat shpb setup | analyze` (`dynamat.services.shpb_tests`) runs the wizard's stages from `dynamat.mechanical.shpb.pipeline` and writes through the export page's own writer (`mechanical.shpb.io.record_writer.write_test_bundle`), with the acceptance checks of `mechanical.shpb.checks` in place of the visual checks; specimen tests and elastic bar-on-bar tests (`setup --elastic`, `analyze ELASTIC_SHPB_...`). `tests/services/test_shpb_gui_equivalence.py` pins that the export and the writer write the same record, for a specimen test and an elastic one.
- **The results page evaluates the trust card through `pipeline.evaluate_metrics`** (2026-10-14), both branches.  The elastic branch it replaced passed the ms time axis where `evaluate_elastic` expects seconds (`DSI` / `DSI_trs` 1000x low, `dyn:hasPulseRiseTime` 1000x high on every elastic test); see `mechanical/shpb/metrics/README.md`.  The page still runs its own copy of the calculation (`_calculate_results`, the same steps as `pipeline.calculate`).
- **Logging:** enable debug visibility with `logging.getLogger("dynamat.gui.widgets.analysis.shpb").setLevel(logging.DEBUG)`. Each page also logs into the main window's terminal via `wizard.log_message`.
- **Phase 5a is move-only.** This commit relocated the package and updated cross-boundary relative imports (one extra parent dot per import that crosses the `shpb/` boundary). Behaviour, page logic, and state shape are unchanged — those changes land in Phases 5b–5h.

## See Also

- `src/dynamat/gui/widgets/analysis/shared/README.md` — Phase 0 foundation primitives the SHPB wizard will eventually compose against
- `src/dynamat/gui/widgets/analysis/shpb/pages/README.md` — per-page deep-dive (refreshed in Phase 5b)
- `src/dynamat/mechanical/shpb/core/README.md` — signal-processing pipeline
- `src/dynamat/ontology/shapes/shpb_compression_shapes.ttl` — SHACL shapes the export validates against
- `memory/project_widgets_refactor_plan.md` — refactor plan; Phase 5 sub-phases listed in detail

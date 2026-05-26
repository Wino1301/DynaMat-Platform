# Analysis Shared

Foundation primitives every analysis wizard composes against — dynamic state, page base with slot dependencies, and a SHACL-driven write-time gate.

## Role in the Platform

This package is the substrate for SHPB experimental, SHPB elastic, and strength-model calibration wizards. It encodes the three-tier validation cadence agreed in the widgets refactor plan: pages do widget-level checks, the wizard composer enforces slot dependencies via `WizardPage.REQUIRES`/`PROVIDES`, and `InputContract` runs full SHACL validation at save time. None of these primitives are SHPB-specific; calibration, future plate-impact, and quasi-static tensile pathways all reuse them by composing different page sequences and pointing at different SHACL pathway shapes.

Authored in Phase 0 of the widgets refactor. Phase 5 migrates the SHPB wizard onto these primitives; Phase 6 does the same for `strength_model_calibration/` after its physical relocation.

## Ontology Terms Used

Classes:
- `dyn:SHPBCompression` — example pathway target class consumed by `InputContract`

Properties:
- `dyn:performedOn` — example slot URI distinguishing experimental vs elastic pathway
- `dyn:hasIncidentBar` — example slot URI a wizard page declares as required
- `dyn:hasIncidentDetectionParams` — example slot URI a page provides
- `dyn:hasTestType` — slot URI for pathway selection (`dyn:ElasticTest` vs other)

Patterns:
- `qudt:QuantityValue` — measurement values stored in `_slots` are dicts conforming to this BNode shape (see `dynamat.gui.parsers.rdf_core`)
- `sh:NodeShape` with `sh:severity` (`sh:Violation` / `sh:Warning` / `sh:Info`) — drives wizard save-gate behaviour through `ValidationReport.errors` / `warnings` / `infos`

## Public API

Classes:
- `AnalysisStateBase` — URI-keyed dynamic state with `get` / `set` / `has` / `clear` / `missing` / `slot_uris` accessors
- `WizardPage` — analysis-page base with `REQUIRES` / `PROVIDES` class attributes, optional `state` ctor arg, `can_enter(state) -> (bool, list[str])`
- `InputContract` — SHACL gate; built via `from_ontology_manager(om)` or directly with an `ontology_graph`; `validate_graph(graph) -> ValidationReport`
- `ValidationReport` — structured pyshacl outcome with `errors` / `warnings` / `infos` slices
- `ValidationViolation` — one normalised SHACL result row

Types:
- `SlotValue` — typed alias documenting the union of value shapes a slot can hold (URI string, primitive, `QuantityValueDict`, list, `None`)
- `QuantityValueDict` — `TypedDict` for ``qudt:QuantityValue``-shaped dicts produced by `QuantityValueWidget`

## Usage

```python
from dynamat.gui.widgets.analysis.shared import (
    AnalysisStateBase,
    WizardPage,
    InputContract,
)

# 1. Build state for an SHPB run
state = AnalysisStateBase(pathway_shape="dyn:SHPBCompressionShape")
state.set("dyn:performedOn", "dyn:DYNML_A356_0001")
state.set("dyn:hasIncidentBar", "dyn:IncidentBar_SC350_8ft_0375in")
state.set(
    "dyn:hasOriginalLength",
    {  # QuantityValueDict from QuantityValueWidget
        "numericValue": 6.34,
        "unit": "unit:MilliM",
        "quantityKind": "qkdv:Length",
        "standardUncertainty": 0.01,
    },
)

# 2. Define a page that reads dyn:performedOn and provides dyn:hasIncidentBar
class IncidentBarPage(WizardPage):
    REQUIRES = ("dyn:performedOn",)
    PROVIDES = ("dyn:hasIncidentBar",)

# 3. Composer asks: can the user enter this page yet?
ok, missing = IncidentBarPage(state=state).can_enter(state)
# (True, [])

# 4. At save time, validate the assembled graph against the ontology
from dynamat.ontology.manager import OntologyManager
contract = InputContract.from_ontology_manager(OntologyManager())
report = contract.validate_graph(state_serialised_to_graph)
if not report.conforms:
    for v in report.errors:
        print(f"{v.severity}: {v.focus_node} / {v.path}: {v.message}")
```

## Dependencies

- **Upstream** (what this module imports from):
  - `rdflib` — graph type and SHACL namespace
  - `pyshacl` — actual SHACL engine (lazy-imported inside `validate_graph`)
  - `PyQt6.QtWidgets.QWizardPage` — page base class
- **Downstream** (what imports this module, or will once Phases 5–6 land):
  - `dynamat.gui.widgets.analysis.shpb` — SHPB wizard pages (Phase 5)
  - `dynamat.gui.widgets.analysis.strength_model_calibration` — calibration wizard (Phase 6)

## Notes / Gotchas

- **Slot values are plain Python objects, not RDFLib `URIRef` / `Literal`.**
  Pages write what their widget produces (URI strings, primitives,
  `QuantityValueDict` for measurements). The Phase 5 state-to-graph
  serialiser dispatches on actual value type to build the right RDF.
  See `SlotValue` for the documented union.
- **`REQUIRES` / `PROVIDES` use prefixed URI form** (`"dyn:hasX"`).
  The KG bridge extractor depends on the prefix — bare local names are
  invisible to it. Never use full IRIs in these declarations.
- **`InputContract` takes one graph, not two.** At write time the
  consumer always has an `OntologyManager`; its `.graph` already
  contains shapes + class definitions + class individuals. Pyshacl
  filters by `sh:NodeShape` so the catalog data riding along is
  harmless.
- **`InputContract` is a thin façade.** All real work happens inside
  pyshacl; the façade exists only to give wizards a single integration
  point and structured return type. Don't add domain logic here.
- **Phase 0 deliberately stops at infrastructure.** The state-to-graph
  serialiser (needed before `validate_graph` becomes useful end-to-end)
  lands in Phase 5 alongside the SHPB migration.

## Subpackages

- `pages/` — pathway-agnostic wizard pages (e.g. `SpecimenSelectionPageBase`); see `pages/README.md`
- `components/` — shared rendering panels (`SignalSpec`, `multi_signal_specs`, `TrustCardPanel`); see `components/README.md`
- `gates/` — quality-gate editors (`MetricGateWidget`, `AssessmentGateWidget`); see `gates/README.md`

## See Also

- `improvements/` — original design discussion captured in
  `memory/project_widgets_refactor_plan.md`
- `src/dynamat/ontology/shapes/shpb_compression_shapes.ttl` — pathway
  shape consumed when validating SHPB runs
- `docs/DOCUMENTATION_STANDARDS.md` — docstring + README conventions

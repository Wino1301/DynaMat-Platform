# Analysis Shared

Foundation primitives every analysis wizard composes against — dynamic URI-keyed state and a SHACL-driven write-time gate.

## Role in the Platform

This package is the substrate for SHPB experimental, SHPB elastic, and strength-model calibration wizards. It encodes the three-tier validation cadence agreed in the widgets refactor plan: pages do widget-level checks, the wizard enforces slot dependencies declared as `BaseWizardPage.REQUIRES`/`PROVIDES` on every forward transition, and `InputContract` runs full SHACL validation at save time. None of these primitives are SHPB-specific; calibration, future plate-impact, and quasi-static tensile pathways all reuse them by composing different page sequences and pointing at different SHACL pathway shapes.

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
- `InputContract` — SHACL gate; built via `from_ontology_manager(om)` or directly with an `ontology_graph`; `validate_graph(graph) -> ValidationReport`
- `ValidationReport` — structured pyshacl outcome with `errors` / `warnings` / `infos` slices
- `ValidationViolation` — one normalised SHACL result row

Functions:
- `get_cached_contract(om)` — session-cached `InputContract` per ontology reload
- `augment_with_external_types(data_graph, ontology_graph)` — type-only stubs for catalog URIs a data graph references

The five validation names above are **re-exports**: their home is `dynamat.ontology.input_contract`, the ontology layer's cross-file SHACL engine (it moved there so the `dynamat --validate` data-tree pass could use it without importing the GUI). Import from either path; they are the same objects.

Types:
- `SlotValue` — typed alias documenting the union of value shapes a slot can hold (URI string, primitive, `QuantityValueDict`, list, `None`)
- `QuantityValueDict` — re-export of `dynamat.ontology.types.QuantityValueDict`, the one measurement dict shape (point value or bounds corridor) that the measurement widgets' `getData()` produce and every graph reader returns

## Usage

```python
from dynamat.gui.widgets.analysis.shared import (
    AnalysisStateBase,
    InputContract,
)
from dynamat.gui.widgets.base.base_wizard_page import BaseWizardPage

# 1. Build state for an SHPB run
state = AnalysisStateBase(pathway_shape="dyn:SHPBCompressionShape")
state.set("dyn:performedOn", "dyn:DYNML_A356_0001")
state.set("dyn:hasIncidentBar", "dyn:IncidentBar_SC350_8ft_0375in")
state.set(
    "dyn:hasOriginalLength",
    {  # QuantityValueDict, as QuantityValueWidget.getData() returns it
        "pattern": "quantity_value",
        "value": 6.34,
        "unit": "http://qudt.org/vocab/unit/MilliM",
        "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
        "uncertainty": 0.01,
    },
)

# 2. Define a page that reads dyn:performedOn and provides dyn:hasIncidentBar
class IncidentBarPage(BaseWizardPage):
    REQUIRES = ("dyn:performedOn",)
    PROVIDES = ("dyn:hasIncidentBar",)

# 3. The wizard asks, before every forward transition: can this page be entered?
ok, missing = IncidentBarPage(state, ontology_manager).can_enter(state)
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
  - `dynamat.ontology.input_contract` — `InputContract` and its report types (re-exported)
  - `dynamat.ontology.types` — `QuantityValueDict` (re-exported)
- **Downstream** (what imports this module, or will once Phases 5–6 land):
  - `dynamat.gui.widgets.analysis.shpb` — SHPB wizard pages (Phase 5)
  - `dynamat.gui.widgets.analysis.strength_model_calibration` — calibration wizard (Phase 6)

## Notes / Gotchas

- **One `QuantityValueDict`.** This package used to declare its own `QuantityValueDict` with camelCase keys (`numericValue`, `quantityKind`, `standardUncertainty`) and prefixed-URI units.  No widget, reader or persistence path ever produced that shape (the state is not serialised to JSON; the widgets return snake_case keys with full unit URIs), so it was replaced on 2026-09-25 by a re-export of `dynamat.ontology.types.QuantityValueDict`.  Import either path; they are the same object.
- **Slot values are plain Python objects, not RDFLib `URIRef` / `Literal`.**
  Pages write what their widget produces (URI strings, primitives,
  `QuantityValueDict` for measurements). The Phase 5 state-to-graph
  serialiser dispatches on actual value type to build the right RDF.
  See `SlotValue` for the documented union.
- **The slot contract is enforced, and lives on `BaseWizardPage`.** `REQUIRES` gates entry: `SHPBAnalysisWizard.validateCurrentPage` runs the current page's `validatePage`, then the next page's `can_enter(state)`, and a missing slot keeps the user on the current page with the absent properties named in its status line. `PROVIDES` is declarative (several provided properties are optional). A state whose data is not in `_slots` overrides `has` / `missing` so the check reads the real data: `SHPBAnalysisState` resolves slots through its per-stage form dicts and exempts `dyn:performedOn` on the elastic pathway. An earlier, separate `WizardPage` class carried this contract but was never inherited by a real page; it was removed.
- **`REQUIRES` / `PROVIDES` use prefixed URI form** (`"dyn:hasX"`).
  The KG bridge extractor depends on the prefix — bare local names are
  invisible to it. Never use full IRIs in these declarations.
- **`InputContract` lives in the ontology layer.** Its notes (one graph not two, thin façade, why `ont_graph` is not passed to pyshacl) are in `src/dynamat/ontology/README.md` and the module docstring; the two points below are the wizard-side view.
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

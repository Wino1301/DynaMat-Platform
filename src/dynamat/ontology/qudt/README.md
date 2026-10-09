# Ontology QUDT

Curated QUDT unit dictionary, its loader, and the three-layer unit-conversion stack.

## Role in the Platform

Ontology-driven unit handling for the whole platform.  Sits below every widget, calculator, and writer that needs to turn a user-entered value into SI or a stored value into a display unit.  Two responsibilities:

1. **Vocabulary** — the project controls the engineering units its calculations run against.  `qudt_units.ttl` in this folder is a curated subset of QUDT 2.1 (95 units in 38 quantity kinds, snapshot 2026-09-24; three of the units are project-defined because QUDT lacks them) and ships with the package.  `QUDTManager.load()` parses it, overlays the optional lab extension file (`Config.QUDT_UNITS_EXTENSION`), and exposes two URI-keyed indexes (`units_by_uri`, `units_by_quantity_kind`).  There is no download, no cache, and no freshness check: the unit set changes only when one of those two files is edited.
2. **Conversion** — three progressively higher-level layers on top of the manager:
   - **Layer 1 `QUDTConverter`** — scalar and numpy-array conversion, SI auto-resolution (per unit via `resolve_si_unit_for`, per quantity kind via `find_si_unit_for_quantity_kind`), ratio-scale conversion-factor helper.
   - **Layer 2 `PropertyUnitResolver`** — reads `dyn:hasUnit` / `qudt:hasQuantityKind` from the RDF graph for a property URI and runs Layer-1 conversions against those defaults.  URI resolution goes through `NamespaceManager` for consistency with the rest of the platform.
   - **Layer 3 `QVHelper`** — consumes the `QuantityValueDict` shape emitted by widgets (`QuantityValueWidget.getData()`) and the instance query builder.

Typical flow: `widget.getData()` → `QVHelper.qv_to_si` → calculator (SI inputs) → `QUDTConverter.from_si` → display.

## Ontology Terms Used

Classes:
- `qudt:Unit` — one individual per dictionary unit
- `qudt:QuantityKind` — one individual per quantity kind the dictionary uses (carries provenance only)
- `qudt:QuantityValue` — pattern shape represented by `QuantityValueDict`
- `rdf:Statement` — reified project-defined kind memberships (provenance only)

Properties:
- `qudt:hasQuantityKind` — links a unit to its quantity kind(s); read on property definitions to obtain the kind
- `qudt:symbol` — preferred short-form unit label
- `qudt:conversionMultiplier` — multiplicative factor to the kind's SI unit
- `qudt:conversionOffset` — additive offset for interval scales (temperature)
- `qudt:numericValue`, `qudt:unit` — payload keys on QuantityValue BNodes
- `rdfs:label` — English label
- `dc:source`, `rdfs:comment` — provenance of dictionary entries (see Notes)
- `dyn:hasUnit` — read on property definitions: the property's canonical storage unit (display units are presentation only)

Individuals:
- `dyn:DynaMatDefined` — provenance marker for project-defined dictionary entries

Prefix families:
- `qudt:` — `http://qudt.org/schema/qudt/` (schema classes/properties)
- `unit:` — `http://qudt.org/vocab/unit/` (individual unit URIs; index keys)
- `qkdv:` — `http://qudt.org/vocab/quantitykind/` (quantity-kind URIs)
- `dyn:` — `https://dynamat.utep.edu/ontology#` (the project-defined units QUDT lacks: `dyn:MicroSTRAIN`, `dyn:MegaPA-PER-SEC`, `dyn:KiloJ-PER-M3`)

## Public API

Classes:
- `QUDTManager` — dictionary loader; `load`, `get_units_for_quantity_kind`, `get_unit_by_uri`, `convert_value`, `normalize_unit_uri`, plus the `units_by_uri` / `units_by_quantity_kind` / `is_loaded` attributes
- `QUDTUnit` — dataclass for one unit (URI, symbol, label, quantity kinds, conversion factors)
- `QUDTConverter` — Layer-1 scalar + numpy-array conversion
- `PropertyUnitResolver` — Layer-2 ontology-driven property conversion
- `QVHelper` — Layer-3 `QuantityValueDict` conversion

TypedDicts (payload shapes):
- `QuantityValueDict` — widget / query payload shape (point value or bounds corridor); every key `NotRequired`, `pattern` says which to expect.  Canonical home: `dynamat.ontology.types`; re-exported here for convenience.

All six are re-exported from `dynamat.ontology.qudt`.  `qudt_manager.DICTIONARY_PATH` is the path of the packaged `qudt_units.ttl` (used by the dictionary tests and the maintainer tool).

## Usage

```python
import numpy as np

from dynamat.ontology.manager import OntologyManager
from dynamat.ontology.qudt import (
    PropertyUnitResolver,
    QUDTConverter,
    QuantityValueDict,
    QVHelper,
)

om = OntologyManager()  # loads the ontology and constructs a QUDTManager
qm = om.qudt_manager
length = qm.get_units_for_quantity_kind("http://qudt.org/vocab/quantitykind/Length")
print([u.symbol for u in length])   # the seven curated Length units

# Layer 1 — scalar and array conversions
conv = QUDTConverter(qm)
assert conv.convert(10.0, "unit:MilliM", "unit:M") == 0.01
arr = conv.convert_array(np.array([10.0, 20.0]), "unit:MilliM", "unit:M")

# Layer 2 — ontology-defined property units
resolver = PropertyUnitResolver(om.graph, conv)
# Reads dyn:hasUnit from the graph, then converts 6.5 mm to SI meters
si_length = resolver.property_value_to_si(6.5, "dyn:hasOriginalLength")

# Layer 3 — widget-style QuantityValue dicts
qv: QuantityValueDict = {"value": 6.5, "unit": "unit:MilliM"}
QVHelper(conv).qv_to_si(qv)  # 0.0065
```

### Adding a unit

1. `python tools/check_qudt_dictionary.py --kind Length` lists QUDT's units for a kind, marking the ones already in the dictionary.
2. Copy an entry in `qudt_units.ttl` and take the URI, symbol, label and factor from QUDT, with `dc:source <https://qudt.org/2.1/vocab/unit>`.  Anything not taken verbatim from QUDT (a factor, a kind, a membership) is project-defined: mark it as described in the file header and add it to `_PROJECT_DEFINED` in `tests/ontology/qudt/test_qudt_dictionary.py`.  A unit QUDT does not have at all is minted in the project namespace (`dyn:<QUDT-style local name>`, never under `http://qudt.org/vocab/unit/`) with `dc:source dyn:DynaMatDefined` and an `rdfs:comment "Project-defined unit: <reason>"`.
3. Run `tests/ontology/qudt/` (invariants, provenance) and `python tools/check_qudt_dictionary.py` (drift against QUDT online).

A lab that should not edit the package adds the same shape to `<data tree>/individuals/qudt_units_extension.ttl` instead (example in the `qudt_units.ttl` header).

## Dependencies

- **Upstream** (what this module imports from):
  - `rdflib` — graph parsing, namespaces, SPARQL query
  - `numpy` — array conversion (Layer 1, Layer 2 array helpers)
  - `dynamat.config` — supplies `Config.QUDT_UNITS_EXTENSION`
  - `dynamat.ontology.core` — `NamespaceManager` for prefixed-URI resolution in `PropertyUnitResolver`
  - Standard library (`logging`, `math`, `pathlib`, `dataclasses`, `typing`)
- **Downstream** (what imports this module):
  - `dynamat.ontology.manager` — constructs the `QUDTManager` instance
  - `dynamat.ontology.schema.gui_schema_builder` — looks up units for form widgets; wraps `QUDTUnit` results into `UnitInfo` dataclasses from `dynamat.ontology.schema.metadata`
  - `dynamat.gui.dependencies.dependency_manager` — wires `PropertyUnitResolver` into derived-value calculations and composes display units (`find_unit_with_multiplier`)
  - `dynamat.gui.widgets.plotting.series_metadata_resolver` — looks up symbols and labels for plot axes
  - `dynamat.gui.widgets.shpb.pages.{equipment_page, results_page}` — SI conversion during export
  - `dynamat.gui.parsers.instance_writer` — unit lookup during specimen/test writes
  - `dynamat.mechanical.shpb.metrics.bridge` — ontology-driven SI conversion inside metric calculators
  - `tools/check_qudt_dictionary.py`, `tools/lookup_qudt_unit.py` — maintainer tools

## Notes / Gotchas

- **The dictionary is the unit set.**  A form combo offers exactly the dictionary's units of the property's kind (Length: m, cm, mm, µm, nm, in, ft).  A unit a stored TTL references but the dictionary lacks cannot be converted; `python tools/check_qudt_dictionary.py --scan-data` scans the source tree and the data trees for such references.
- **Invariants, pinned by `tests/ontology/qudt/test_qudt_dictionary.py`.**  Every kind has a ratio-scale unit with multiplier 1.0 and offset 0 (its SI unit); units of one kind share a multiplier only in the documented alias groups (`UNITLESS` / `NUM` / `FRACTION`, `K-PER-SEC` / `DEG_C-PER-SEC`, `CentiM3` / `MilliL`); symbols are unique per kind; every unit states its factor; every `dyn:hasUnit` in the ontology tree names a dictionary unit that is a member of the `qudt:hasQuantityKind` declared on the same property or individual (so the unit combo built from that kind always contains the default); a project-defined unit is a `dyn:` URI and every other unit a QUDT URI.
- **No tie-break code is needed.**  `QUDTConverter.find_unit_with_multiplier` returns the first match and `find_si_unit_for_quantity_kind` the shortest URI on a tie.  With the invariants above, the only ties left are aliases that convert identically (the SI lookup gives `NUM` for `qkdv:DimensionlessRatio` and `K-PER-SEC` for `qkdv:TemperaturePerTime`; a centimetre cube composes to `CentiM3`, which sorts before `MilliL` by symbol).  The old downloaded vocabulary had six Volume units defaulted to 1.0 and resolved cubic metres to `unit:BBL`.
- **Provenance.**  Every unit and every kind carries exactly one `dc:source`: the QUDT vocabulary IRI (verbatim QUDT entry) or `dyn:DynaMatDefined` with an `rdfs:comment "Project-defined unit|factor|kind: <reason>"`.  Kind memberships QUDT does not declare are restated as reified `rdf:Statement`s in the last section of the file.  42 entries are project-defined today (3 units, 5 factors, 4 kinds, 30 memberships), pinned by `test_project_defined_entries_are_enumerated`.  Notable ones: the three units QUDT lacks, microstrain (`dyn:MicroSTRAIN`, "με", factor 1e-6, under `qkdv:Strain` and `qkdv:DimensionlessRatio`), megapascal per second (`dyn:MegaPA-PER-SEC`, "MPa/s", factor 1e6, under `qkdv:PressurePerTime`) and kilojoule per cubic metre (`dyn:KiloJ-PER-M3`, the kilo step of the energy-density units); the byte units are rebased from QUDT's nat-based factors to the byte, `unit:DeciB` gets an identity factor (logarithmic; QUDT has none), and `qkdv:StrainRate`, `qkdv:VolumeRatio`, `qkdv:PressurePerTime`, `qkdv:Information` are project kinds absent from QUDT 2.1.
- **Project-defined units are referenced by their `dyn:` URI.**  In TTL write the URIRef (`dyn:MicroSTRAIN`); in code the full URI or the `dyn:` prefix, which `QUDTManager.normalize_unit_uri` expands (so every converter layer accepts it).  `NamespaceManager.normalize_qudt_uri` (used by the measurement widgets) still expands only `unit:` / `qkdv:`; the widgets receive full URIs from the unit combo, so they never see the prefix.  The drift tool lists these units in its project-defined table and never checks them against QUDT; `--scan-data` scans only `unit:` / QUDT-URL references.
- **Energy density is offered in joules per cubic metre.**  `qkdv:EnergyDensity` holds `J-PER-M3`, `dyn:KiloJ-PER-M3` and `MegaJ-PER-M3`; the pascal family stays with the pressure kinds even though 1 MJ/m³ = 1 MPa.  `dyn:StrainEnergyDensity` defaults to `unit:MegaJ-PER-M3` (it named `unit:MegaPA` until 2026-09-25, which is not an EnergyDensity unit, so its combo had no default).  SHPB test files written before then tag the series `dyn:hasSeriesUnit unit:MegaPA`; the values are numerically MJ/m³ and nothing converts on the stored tag. `tools/migrations/migrate_sed_series_unit.py` retags them (282 series in 141 files on the 2026-09-25 tree; dry run by default, `--apply` to write).
- **Deliberately dropped QUDT memberships.**  `PER-SEC` / `PER-MilliSEC` are not under `qkdv:Frequency` (they would tie with `HZ` / `KiloHZ`) and `PA-PER-SEC` is under the project kind `qkdv:PressurePerTime` rather than `qkdv:ForcePerAreaTime` (it would tie with `W-PER-M3`).  The maintainer tool lists these as information.
- **Lab extension is additive only.**  `Config.QUDT_UNITS_EXTENSION` (`<data tree>/individuals/qudt_units_extension.ttl`, so it follows a `data_dir` relocation and syncs with the data repository) may add units and add kinds to packaged units.  A factor or offset that disagrees with a packaged unit is ignored with a warning; an unreadable file is skipped with a warning; an entry without a factor gets 1.0 and a warning; a missing file is silent.  Because the file sits in the individuals folder, the ontology loader also parses it into the main ontology graph, which is harmless (no shape targets `qudt:Unit`) but means a Turtle syntax error there fails the ontology load.
- **`qudt_units.ttl` is not part of the ontology graph.**  `OntologyLoader` loads only `core/`, `class_properties/`, `shapes/` and `class_individuals/`; the dictionary is read by `QUDTManager` alone.
- **Supplemental / custom quantity kinds** that lack a multiplier-1.0 candidate fall back to "convert to itself" — `QUDTConverter.resolve_si_unit_for` logs a warning and returns the input unit.  The dictionary invariants make this unreachable for packaged kinds; an extension kind can still hit it.
- **`PropertyUnitResolver` constructs a local `NamespaceManager` when one is not injected**, so all 7 existing callers keep working unchanged.  Inject your own when you already have one to avoid duplicate prefix-registration work.
- **`QVHelper` only requires `value` and `unit` keys** on the dict; extra keys (`unit_symbol`, `quantity_kind`, `pattern`, `uncertainty`, provenance) are ignored.  `QuantityValueDict` marks every key `NotRequired` because the same type also describes a bounds corridor (no `value`), so `QVHelper`'s two-key requirement is a runtime contract, not a typed one.
- **Units indexed under multiple quantity kinds.** Pa is under `qkdv:ForcePerArea`, `qkdv:Pressure`, `qkdv:Stress` and `qkdv:ModulusOfElasticity`, so it appears in all four lists.  Dedup is enforced during index build.

## See Also

- `src/dynamat/ontology/README.md`
- `src/dynamat/ontology/core/README.md` — `NamespaceManager` used for prefix resolution
- `src/dynamat/ontology/cache/README.md` — sibling cache module (class/property metadata, not QUDT)
- `tools/README.md` — `check_qudt_dictionary.py`, `lookup_qudt_unit.py`
- QUDT 2.1 vocabulary — <https://qudt.org/2.1/vocab/unit>

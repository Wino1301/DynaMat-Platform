# Ontology QUDT

QUDT vocabulary loader, cache, and three-layer unit-conversion stack.

## Role in the Platform

Ontology-driven unit handling for the whole platform.  Sits below every widget, calculator, and writer that needs to turn a user-entered value into SI or a stored value into a display unit.  Two responsibilities:

1. **Vocabulary** — `QUDTManager` downloads the QUDT 2.1 online unit vocabulary, filters it to the ~30 engineering quantity kinds relevant to materials testing, persists the result as a JSON cache under the per-user cache directory (`Config.QUDT_CACHE_DIR`, resolved via `platformdirs.user_cache_dir`), and exposes two URI-keyed indexes (`units_by_uri`, `units_by_quantity_kind`).  Supplements the online vocabulary with a small manual list for quantity kinds that have no entries in QUDT online (e.g. `qkdv:StrainRate`, `qkdv:VolumeRatio`).
2. **Conversion** — three progressively higher-level layers on top of the manager:
   - **Layer 1 `QUDTConverter`** — scalar and numpy-array conversion, SI auto-resolution (per unit via `resolve_si_unit_for`, per quantity kind via `find_si_unit_for_quantity_kind`), ratio-scale conversion-factor helper.
   - **Layer 2 `PropertyUnitResolver`** — reads `dyn:hasUnit` / `qudt:hasQuantityKind` from the RDF graph for a property URI and runs Layer-1 conversions against those defaults.  URI resolution goes through `NamespaceManager` for consistency with the rest of the platform.
   - **Layer 3 `QVHelper`** — consumes the `QuantityValueDict` shape emitted by widgets (`QuantityValueWidget.getData()`) and the instance query builder.

Typical flow: `widget.getData()` → `QVHelper.qv_to_si` → calculator (SI inputs) → `QUDTConverter.from_si` → display.

## Ontology Terms Used

Classes:
- `qudt:Unit` — RDF class filtered during extraction from QUDT online
- `qudt:QuantityValue` — pattern shape represented by `QuantityValueDict`

Properties:
- `qudt:hasQuantityKind` — links a unit to its quantity kind(s); read on property definitions to obtain the kind
- `qudt:symbol` — preferred short-form unit label
- `qudt:conversionMultiplier` — multiplicative factor to the SI base unit
- `qudt:conversionOffset` — additive offset for interval scales (temperature)
- `qudt:numericValue`, `qudt:unit` — payload keys on QuantityValue BNodes
- `rdfs:label` — English label, preferred when available
- `dyn:hasUnit` — read on property definitions for the GUI default unit

Prefix families:
- `qudt:` — `http://qudt.org/schema/qudt/` (schema classes/properties)
- `unit:` — `http://qudt.org/vocab/unit/` (individual unit URIs; canonical cache keys)
- `qkdv:` — `http://qudt.org/vocab/quantitykind/` (quantity-kind URIs)

## Public API

Classes:
- `QUDTManager` — vocabulary loader with persistent JSON cache
- `QUDTUnit` — dataclass for one QUDT unit (URI, symbol, label, quantity kinds, conversion factors)
- `QUDTConverter` — Layer-1 scalar + numpy-array conversion
- `PropertyUnitResolver` — Layer-2 ontology-driven property conversion
- `QVHelper` — Layer-3 `QuantityValueDict` conversion

TypedDicts (return / payload shapes):
- `CacheInfo` — diagnostic payload returned by `QUDTManager.get_cache_info()` (lives in `qudt_manager.py`)
- `QuantityValueDict` — widget / query payload shape; `value` + `unit` required, rest `NotRequired`.  Canonical home: `dynamat.ontology.types`; re-exported here for convenience.

All seven are re-exported from `dynamat.ontology.qudt`.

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
print(qm.get_cache_info())   # CacheInfo TypedDict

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

## Dependencies

- **Upstream** (what this module imports from):
  - `rdflib` — graph parsing, namespaces, SPARQL query
  - `numpy` — array conversion (Layer 1, Layer 2 array helpers)
  - `dynamat.config` — supplies `Config.QUDT_CACHE_DIR`
  - `dynamat.ontology.core` — `NamespaceManager` for prefixed-URI resolution in `PropertyUnitResolver`
  - Standard library (`json`, `urllib`, `logging`, `pathlib`, `datetime`, `dataclasses`, `typing`)
- **Downstream** (what imports this module):
  - `dynamat.ontology.manager` — constructs the `QUDTManager` instance
  - `dynamat.ontology.schema.gui_schema_builder` — looks up units for form widgets; wraps `QUDTUnit` results into `UnitInfo` dataclasses from `dynamat.ontology.schema.metadata`
  - `dynamat.gui.dependencies.dependency_manager` — wires `PropertyUnitResolver` into derived-value calculations
  - `dynamat.gui.widgets.base.plotting.series_metadata_resolver` — looks up symbols and labels for plot axes
  - `dynamat.gui.widgets.shpb.pages.{equipment_page, results_page}` — SI conversion during export
  - `dynamat.gui.parsers.instance_writer` — unit lookup during specimen/test writes
  - `dynamat.mechanical.shpb.metrics.bridge` — ontology-driven SI conversion inside metric calculators

## Notes / Gotchas

- **Supplemental units overlay on every load.** `QUDTManager.SUPPLEMENTAL_UNITS` covers gaps in QUDT 2.1 online (`qkdv:StrainRate`, `qkdv:VolumeRatio`) and is re-applied after both the cache path and the download path — cache freshness does not affect their availability.
- **SI base unit is auto-resolved from QUDT data**, never hardcoded.  For a given quantity kind, the SI unit is the one with `conversion_multiplier == 1.0` and `conversion_offset == 0.0`.  When multiple candidates tie, the shortest URI wins (heuristic).
- **Supplemental / custom quantity kinds** that lack a multiplier=1.0 candidate fall back to "convert to itself" — `QUDTConverter.resolve_si_unit_for` logs a warning and returns the input unit.
- **Cache freshness is 7 days.**  Stale or missing cache triggers a download on the next `load()`; force a rebuild with `QUDTManager.rebuild_cache()`.  `_is_cache_fresh` is a pure predicate — it does not itself trigger a rebuild.
- **`PropertyUnitResolver` constructs a local `NamespaceManager` when one is not injected**, so all 7 existing callers keep working unchanged.  Inject your own when you already have one to avoid duplicate prefix-registration work.
- **`QVHelper` only requires `value` and `unit` keys** on the dict; extra keys (`unit_symbol`, `quantity_kind`, `pattern`, `uncertainty`) are ignored.  `QuantityValueDict` marks them all `NotRequired`.
- **Units indexed under multiple quantity kinds.** Pa is both `qkdv:Pressure` and `qkdv:Stress`, so it appears in both lists.  Dedup is enforced during index build.
- **Cache files** live at `Config.QUDT_CACHE_DIR / "qudt_units_cache.json"` plus `cache_metadata.json`, under the platformdirs per-user cache directory (`dynamat --info` prints it).  Safe to delete for a fresh download.

## See Also

- `src/dynamat/ontology/README.md`
- `src/dynamat/ontology/core/README.md` — `NamespaceManager` used for prefix resolution
- `src/dynamat/ontology/cache/README.md` — sibling cache module (class/property metadata, not QUDT)
- QUDT 2.1 vocabulary — <https://qudt.org/2.1/vocab/unit>

# Property Display

Read-only display of a chosen subset of properties from an ontology individual.

## Role in the Platform

Renders a fixed list of properties for an ontology individual in a two-column form layout (label / value). Supports two consumption modes: ontology-driven (`setIndividual` queries the ontology with optional follow-links) and legacy (`setData` accepts a precomputed dict, used by the constraint / dependency system). Often paired with `EntitySelectorWidget` so picking a row populates a details display below.

## Ontology Terms Used

Properties:
- `gui:hasDisplayName` — drives label resolution in `from_ontology`
- `gui:hasDisplayOrder` — drives row order in `from_ontology`
- `dyn:hasMaterial` — typical follow-link key (bar → material → wave speed)

Patterns:
- `qudt:QuantityValue` — measurement dicts render as `"value symbol"` (with QUDT unit-symbol resolution)

## Public API

- `PropertyDisplayConfig` — config dataclass; build via `from_ontology()` or manually
- `PropertyDisplayWidget` — two-column read-only display

Re-exported from parent: `from dynamat.gui.widgets.base import PropertyDisplayConfig, PropertyDisplayWidget`

## Usage

Ontology-driven (preferred):

```python
from dynamat.gui.widgets.base.property_display import (
    PropertyDisplayConfig, PropertyDisplayWidget,
)

config = PropertyDisplayConfig(
    title="Bar Material Properties",
    properties=["dyn:hasWaveSpeed", "dyn:hasElasticModulus", "dyn:hasDensity"],
    follow_links={
        "dyn:hasMaterial": [
            "dyn:hasWaveSpeed", "dyn:hasElasticModulus", "dyn:hasDensity",
        ],
    },
)
display = PropertyDisplayWidget(config=config, ontology_manager=om)
layout.addWidget(display)

# When user selects a bar, follow dyn:hasMaterial to its material individual
display.setIndividual("dyn:IncidentBar_SC350_8ft_0375in")
```

Legacy (constraint system):

```python
display = PropertyDisplayWidget(title="Bar Properties")
display.setData({
    "dyn:hasWaveSpeed": {
        "value": 4953.3, "unit": "unit:M-PER-SEC", "label": "Wave Speed",
    },
})
```

`from_ontology` factory:

```python
config = PropertyDisplayConfig.from_ontology(
    class_uri="dyn:StrainGauge",
    ontology_manager=om,
    follow_links={"dyn:hasMaterial": ["dyn:hasElasticModulus"]},
)
# config.title auto-derived as "Strain Gauge Properties"
# config.properties / property_labels populated from gui:hasDisplayName
```

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widgets
  - `dynamat.ontology` — `OntologyManager`, `domain_queries.get_individual_properties_with_labels`, `get_display_properties`
  - `dynamat.ontology.qudt` — `QUDTManager` for unit-symbol resolution
- **Downstream**:
  - `dynamat.gui.dependencies.dependency_manager` — primary consumer of `setData()`
  - `dynamat.gui.widgets.base.entity_selector` — sibling selector often paired with this widget

## Notes / Gotchas

- **`setIndividual` requires both `config` and `ontology_manager`.** The widget logs a warning and returns silently if either is absent (legacy mode keeps working via `setData`).
- **`follow_links` walks one hop only.** A mapping like `{"dyn:hasMaterial": [...]}` follows the link from the displayed individual to its material and reads the listed properties from there. Multi-hop chains require explicit follow-link entries at each level.
- **URI values render as Title-Case local names.** A value like `"https://dynamat.utep.edu/ontology#SS316_A356"` displays as `"SS316 A356"`; `"CylindricalShape"` becomes `"Cylindrical Shape"`. Underscores become spaces; CamelCase splits.
- **Numeric formatting is `:.3f`.** Floats and ints render to three decimal places by default. Override at the application level by post-processing `widget.getData()` if more decimals are needed.
- **Object names for stylesheet targeting.** The group box uses `#propertyDisplayGroupBox`; rows use `#propertyLabel` / `#propertyValue`. Override colours via the application's QSS rather than hardcoding here.
- **Logging:** enable debug visibility with `logging.getLogger("dynamat.gui.widgets.base.property_display").setLevel(logging.DEBUG)`.

## See Also

- `src/dynamat/gui/widgets/base/README.md` — base widgets overview
- `src/dynamat/gui/widgets/base/entity_selector/README.md` — sibling picker widget
- `src/dynamat/ontology/query/domain_queries.py` — `get_individual_properties_with_labels`
- `src/dynamat/ontology/constraints/gui_shpb_rules.ttl` — constraint definitions that drive `setData()` consumers

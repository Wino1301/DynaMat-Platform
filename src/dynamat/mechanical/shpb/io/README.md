# SHPB IO Module

This module provides RDF data extraction and test ingestion functionality for Split Hopkinson Pressure Bar (SHPB) testing. It handles the complete workflow from raw oscilloscope data to semantically annotated RDF/TTL files.

## Architecture Overview

```
+-------------------+     +-------------------+     +-------------------+
|  CSVDataHandler   | --> |  SHPBTestWriter   | --> |   TTL Output      |
| (Data Validation) |     |   (Orchestrator)  |     |  (RDF/Turtle)     |
+-------------------+     +-------------------+     +-------------------+
                                   |
                                   v
         +------------------------------------------------+
         |              Supporting Modules                 |
         +------------------------------------------------+
         | - StateToInstancesConverter (state -> RDF)      |
         | - DataSeriesBuilder (DataFrame -> DataSeries)   |
         | - SpecimenLoader (RDF graph queries)            |
         | - rdf_helpers (type conversion utilities)       |
         | - (see shpb/metrics/ for DQV validity)          |
         +------------------------------------------------+
```

## Module Exports

```python
from dynamat.mechanical.shpb.io import (
    # Core classes
    SpecimenLoader,
    CSVDataHandler,
    SHPBTestWriter,
    StateToInstancesConverter,

    # Helper functions
    ensure_typed_literal,
    apply_type_conversion_to_dict,

    # Series metadata
    SERIES_METADATA,
    DataSeriesBuilder,
)
```

---

## Classes

### CSVDataHandler

Validates and saves pandas DataFrames containing SHPB raw signal data.

**Key Features:**
- Validates required columns (`time`, `incident`, `transmitted`)
- Checks data types, NaN/Inf values, and monotonic time
- Calculates sampling rate from time column
- Saves to CSV with proper encoding

**Example:**

```python
import pandas as pd
from dynamat.mechanical.shpb.io import CSVDataHandler

df = pd.DataFrame({
    'time': [0.0, 1e-6, 2e-6, 3e-6],
    'incident': [0.0, 0.1, 0.3, 0.5],
    'transmitted': [0.0, 0.0, 0.05, 0.15]
})

handler = CSVDataHandler(df)
handler.validate_structure()

print(f"Sampling rate: {handler.detect_sampling_rate():.0f} Hz")
handler.save_to_csv(Path('output/raw_signals.csv'))
```

---

### SHPBTestWriter

Workflow orchestrator for SHPB test data ingestion. Delegates RDF generation to InstanceWriter via StateToInstancesConverter.

**Workflow Steps:**
1. Validate DataFrame
2. Save CSV file(s) (raw, and processed if provided)
3. Build all RDF instances from analysis state
4. Save all instances to single TTL file
5. Link test to specimen

**Example:**

```python
from dynamat.ontology import OntologyManager
from dynamat.mechanical.shpb.io import SHPBTestWriter

ontology_manager = OntologyManager()
writer = SHPBTestWriter(ontology_manager)

# Ingest from GUI analysis state
test_path, validation = writer.ingest_from_state(state, raw_df, processed_results)

if test_path:
    print(f"Test saved to: {test_path}")
else:
    print(f"Validation failed: {validation.get_summary()}")
```

---

### StateToInstancesConverter

Converts form-data-driven SHPBAnalysisState directly to InstanceWriter tuples for RDF export.

**Builds instances in order:**
1. Raw AnalysisFile
2. Raw DataSeries (time, incident, transmitted)
3. Windowed DataSeries (pulse extracts)
4. Detection params (3x: incident, transmitted, reflected)
5. Segmentation params
6. Alignment params
7. ScienceTrustCard (DQV metrics)
8. DAQChannelConfig instances
9. Processed AnalysisFile + DataSeries
10. Main SHPBCompression test instance

---

### SpecimenLoader

High-level interface for loading and querying specimen data from RDF graphs.

**Example:**

```python
from dynamat.ontology import OntologyManager
from dynamat.mechanical.shpb.io import SpecimenLoader

manager = OntologyManager()
loader = SpecimenLoader(manager)

count = loader.load_specimen_files()
specimens = loader.find_specimens(material_name='A356')

# Get detailed specimen data
specimen_data = loader.get_specimen_data(specimens[0]['uri'])

# Query individual equipment properties
bar_length = loader.get_individual_property('dyn:IncidentBar_C350_8ft_0375in', 'hasLength')
gauge_props = loader.get_multiple_properties(
    'dyn:StrainGauge_SHPB_001',
    ['hasGaugeFactor', 'hasGaugeResistance', 'hasDistanceFromSpecimen']
)
```

---

### Contextual Validity (DQV Metrics)

The contextual validity system lives in `dynamat.mechanical.shpb.metrics` and evaluates 29 DQV-compliant metrics across 8 stages.

```python
from dynamat.mechanical.shpb.metrics import evaluate_all

result = evaluate_all(raw_signals=..., time=..., ...)
print(f"Critical failure: {result.critical_failure}")
print(f"Stages completed: {result.evaluation_stages_completed}")
print(f"Fitness: {result.fitness_annotations}")
```

---

### DataSeriesBuilder

Builds DataSeries instances from DataFrames using SERIES_METADATA configuration.

```python
from dynamat.mechanical.shpb.io import DataSeriesBuilder, SERIES_METADATA

# Series metadata is loaded from ontology with hardcoded fallback
stress_meta = SERIES_METADATA['stress_1w']
print(f"Unit: {stress_meta['unit']}")
print(f"Quantity kind: {stress_meta['quantity_kind']}")
```

---

### RDF Helper Functions

Utilities for converting Python types to RDF Literals with explicit XSD datatypes.

```python
from dynamat.mechanical.shpb.io import ensure_typed_literal, apply_type_conversion_to_dict

literal = ensure_typed_literal(25000)    # Literal(25000, datatype=XSD.integer)
literal = ensure_typed_literal(0.35)     # Literal(0.35, datatype=XSD.double)
literal = ensure_typed_literal(True)     # Literal(True, datatype=XSD.boolean)

# Batch conversion
form_dict = {'dyn:hasStartIndex': 7079, 'dyn:hasThreshold': 0.05}
typed_form = apply_type_conversion_to_dict(form_dict)
```

**QuantityValue extraction:**

```python
from dynamat.mechanical.shpb.io.rdf_helpers import extract_numeric_value

# Handles both QuantityValue dicts and raw scalars
height = extract_numeric_value({'value': 6.35, 'unit': 'unit:MilliM'})  # -> 6.35
height = extract_numeric_value(6.35)  # -> 6.35
```

---

## SERIES_METADATA Configuration

The `SERIES_METADATA` constant provides metadata for all DataSeries types, loaded from the ontology with fallback to hardcoded values.

**Available Series Types:**

| Column Name | Series Type | Unit | Quantity Kind |
|-------------|-------------|------|---------------|
| `time` | Time | ms | Time |
| `incident` | IncidentPulse | V | Voltage |
| `transmitted` | TransmittedPulse | V | Voltage |
| `strain_1w` | Strain | - | Dimensionless |
| `stress_1w` | Stress | MPa | Stress |
| `strain_rate_1w` | StrainRate | 1/s | StrainRate |
| `true_strain_1w` | TrueStrain | - | Dimensionless |
| `true_stress_1w` | TrueStress | MPa | Stress |
| (3-wave variants) | ... | ... | ... |

---

## Typical Workflow

```python
from dynamat.ontology import OntologyManager
from dynamat.mechanical.shpb.io import SpecimenLoader, SHPBTestWriter

# 1. Initialize
manager = OntologyManager()
loader = SpecimenLoader(manager)
loader.load_specimen_files()

# 2. Find specimen
specimens = loader.find_specimens(material_name='A356')
specimen_uri = specimens[0]['uri']

# 3. Run analysis via GUI wizard (populates SHPBAnalysisState)
# ... wizard pages execute detection, alignment, stress-strain, metrics ...

# 4. Ingest test from state
writer = SHPBTestWriter(manager)
test_path, validation = writer.ingest_from_state(state, raw_df, processed_results)

print(f"Test saved: {test_path}")
```

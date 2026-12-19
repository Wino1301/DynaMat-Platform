# Hybrid Storage Architecture: TTL + Index + Columnar Data

**Status**: 🧭 Mixed — Phase 2 realised with a different backend; Phases 3–4 remain forward-looking.

**Current reality (2026-04):**
- **Phase 2 is implemented**, but via an **in-memory `rdflib` index** (`src/dynamat/ontology/query/instance_query_builder.py`), not SQLite. Scan + project + lazy-load from TTL files, no new dependency. Performant at the current 113+ specimen scale.
- **Phase 3 is partial**: processed test data lives as **CSV** in each specimen's `processed/` subdirectory today. `CalibrationExperimentLoader` consumes it directly. Parquet/HDF5 remain aspirational for larger scale.
- The SQLite design below is retained as a reference for the migration path when the in-memory index stops scaling, and for users who need disk-backed multi-process access.

This document describes both the current hybrid-index implementation and the future column-store / SQLite architecture for managing specimen and test data at scale while maintaining FAIR data principles.

---

## Overview

The DynaMat Platform will maintain **TTL files as the source of truth** for all specimen and test data, while using a **SQLite index** for fast queries and lookups. This hybrid approach balances FAIR data compliance with query performance.

### Core Principle

**TTL files remain authoritative, portable, and human-readable. The SQLite index is a generated cache that can be rebuilt at any time.**

```
specimens/                                     (config.SPECIMENS_DIR)
├── DYNML-A356-0001/
│   ├── DYNML-A356-0001_specimen.ttl           ← SOURCE OF TRUTH (versioned, portable)
│   ├── DYNML-A356-0001_SHPB_2025-03-18.ttl    ← SOURCE OF TRUTH (one per test activity)
│   ├── raw/
│   │   └── DYNML-A356-0001_2025-03-18_raw.csv
│   └── processed/
│       └── DYNML-A356-0001_2025-03-18_processed.csv
│
├── DYNML-SS316-0001/
│   └── ...
│
└── .index/                                    ← FUTURE disk-backed cache (SQLite)
    └── dynamat.db                             — not used today; an in-memory
                                                  rdflib index is built on demand
                                                  by InstanceQueryBuilder.
```

---

## Why This Architecture?

### Maintains FAIR Data Principles

✅ **Findable**: SQLite enables fast searches, TTL provides semantic metadata
✅ **Accessible**: TTL files readable by any RDF tool
✅ **Interoperable**: Standard RDF format, not locked to proprietary database
✅ **Reusable**: Copy `specimens/` folder = share complete dataset

### Scales Efficiently

| Dataset Size | Pure TTL load (every query) | In-memory rdflib index (today) | SQLite index (future) |
|---|---|---|---|
| 10 specimens | ~100 ms | ~10 ms | ~10 ms |
| 100 specimens | ~1 s | ~100 ms | <10 ms |
| 1 000 specimens | ~10 s | ~1 s | <10 ms |
| 10 000 specimens | ~100 s | ~10 s (memory pressure) | <10 ms |

The in-memory index that `InstanceQueryBuilder` builds on demand covers the current 113+ specimen scale with no perceptible latency. Migration to SQLite becomes attractive around the 1 000-specimen mark, when the full index stops comfortably fitting in memory alongside the main ontology graph.

### Graceful Degradation

- Delete `.index/` directory → application rebuilds it automatically
- Index corruption → rebuild from TTL files (source of truth)
- Share data → copy `specimens/` folder, recipient rebuilds index

---

## SQLite Index Schema

### Design Principles

1. **Store only frequently-queried fields** (IDs, material names, basic geometry, dates)
2. **Don't duplicate complex data** (full graphs remain in TTL)
3. **Include file paths** for loading complete graphs when needed
4. **Track modification times** for automatic index invalidation

### Schema Definition

```sql
-- Specimen index: Fast lookup by material, geometry, etc.
CREATE TABLE specimens (
    id TEXT PRIMARY KEY,                    -- DYNML-A356-0001
    material_name TEXT,                     -- Al6061-T6 (from dyn:hasMaterialName)
    material_uri TEXT,                      -- Full URI for reasoning
    shape TEXT,                             -- Cylindrical, etc. (from dyn:hasShape)

    -- Basic geometry (QuantityValue BNodes in TTL; flattened to scalars here
    -- after QUDT SI conversion)
    original_length_mm REAL,                -- from dyn:hasOriginalLength
    original_diameter_mm REAL,              -- from dyn:hasOriginalDiameter

    -- File management
    ttl_file_path TEXT NOT NULL,            -- Path to specimen.ttl
    last_modified INTEGER NOT NULL,         -- Unix timestamp

    -- Indexing
    manufactured_date TEXT,                 -- ISO, from dyn:hasManufacturedDate
    batch_id TEXT                           -- dyn:hasSpecimenBatchID local name
);

CREATE INDEX idx_specimens_material ON specimens(material_name);
CREATE INDEX idx_specimens_shape ON specimens(shape);
CREATE INDEX idx_specimens_manufactured ON specimens(manufactured_date);
CREATE INDEX idx_specimens_batch ON specimens(batch_id);

-- Test index: Fast lookup by type, date, specimen
CREATE TABLE tests (
    id TEXT PRIMARY KEY,                    -- Unique test ID
    specimen_id TEXT NOT NULL,             -- Foreign key to specimen
    test_type TEXT NOT NULL,               -- SHPBCompression, QuasistaticTension, etc.
    test_date TEXT,                        -- ISO format: 2024-01-15

    -- Key test parameters (for filtering)
    strain_rate REAL,                      -- 1/s
    temperature REAL,                      -- K

    -- File management
    ttl_file_path TEXT NOT NULL,
    last_modified INTEGER NOT NULL,

    -- Results summary (optional)
    is_valid BOOLEAN,                      -- Passed validation
    peak_stress REAL,                      -- MPa (for quick plotting)
    failure_strain REAL,                   -- Decimal

    FOREIGN KEY (specimen_id) REFERENCES specimens(id)
);

CREATE INDEX idx_tests_specimen ON tests(specimen_id);
CREATE INDEX idx_tests_type ON tests(test_type);
CREATE INDEX idx_tests_date ON tests(test_date);
CREATE INDEX idx_tests_valid ON tests(is_valid);

-- Material lookup: Predefined individuals from class_individuals/
CREATE TABLE materials (
    uri TEXT PRIMARY KEY,                  -- https://dynamat.utep.edu/ontology#Al6061_T6
    name TEXT NOT NULL,                    -- Al6061-T6
    category TEXT,                         -- AluminumAlloy, SteelAlloy, etc.
    nominal_density REAL,                  -- kg/m³

    -- From ontology individuals
    ttl_file_path TEXT NOT NULL
);

CREATE INDEX idx_materials_name ON materials(name);
CREATE INDEX idx_materials_category ON materials(category);

-- Index metadata: Track when index was built
CREATE TABLE index_metadata (
    key TEXT PRIMARY KEY,
    value TEXT
);

-- Store last rebuild time
INSERT INTO index_metadata VALUES ('last_rebuild', datetime('now'));
INSERT INTO index_metadata VALUES ('version', '1.0');
```

---

## TTL File Management

### File Organization (Unchanged)

```
specimens/
└── DYNML-{MaterialCode}-{XXXX}/
    ├── DYNML-*_specimen.ttl               # Specimen metadata
    ├── DYNML-*_{TestType}_{Date}.ttl      # Test activities (multiple)
    ├── raw/
    │   ├── DYNML-*_{date}_raw.csv         # Raw signal data
    │   └── ...
    └── processed/
        ├── DYNML-*_{date}_processed.csv   # Calculated stress-strain
        └── ...
```

### TTL Files Remain Authoritative

All GUI edits save to TTL first:

```python
# User edits specimen in GUI
specimen_graph = build_specimen_graph(form_data)

# 1. Save to TTL (source of truth)
ttl_path = f"specimens/{specimen_id}/{specimen_id}_specimen.ttl"
specimen_graph.serialize(ttl_path, format="turtle")

# 2. Mark index as needing update
index_manager.mark_dirty()  # Lazy rebuild on next query

# OR immediate update (optional)
# index_manager.update_specimen_from_ttl(ttl_path)
```

---

## Synchronization Strategy

### Lazy Rebuild Approach (Recommended)

Simple, robust, minimal overhead:

```python
class IndexManager:
    def __init__(self, specimens_dir: Path, index_path: Path):
        self.specimens_dir = specimens_dir
        self.index_db = index_path
        self._ensure_index()

    def _ensure_index(self):
        """Rebuild index if outdated or missing"""
        if not self.index_db.exists():
            self._rebuild_full_index()
        elif self._index_is_stale():
            self._rebuild_full_index()

    def _index_is_stale(self) -> bool:
        """Check if any TTL file is newer than index"""
        conn = sqlite3.connect(self.index_db)
        cursor = conn.execute("SELECT value FROM index_metadata WHERE key = 'last_rebuild'")
        last_rebuild = cursor.fetchone()[0]
        index_time = datetime.fromisoformat(last_rebuild).timestamp()

        # Check all TTL files
        for ttl_file in self.specimens_dir.glob("*/*.ttl"):
            if ttl_file.stat().st_mtime > index_time:
                return True

        return False

    def _rebuild_full_index(self):
        """Parse all TTL files and populate SQLite"""
        print("Rebuilding index from TTL files...")
        conn = sqlite3.connect(self.index_db)

        # Clear existing data
        conn.execute("DELETE FROM specimens")
        conn.execute("DELETE FROM tests")

        # Parse all specimen files
        for specimen_ttl in self.specimens_dir.glob("*/DYNML-*_specimen.ttl"):
            self._index_specimen_file(conn, specimen_ttl)

        # Parse all test files
        for test_ttl in self.specimens_dir.glob("*/DYNML-*_*_*.ttl"):
            if "_specimen.ttl" not in str(test_ttl):
                self._index_test_file(conn, test_ttl)

        # Update metadata
        conn.execute("""
            UPDATE index_metadata
            SET value = datetime('now')
            WHERE key = 'last_rebuild'
        """)

        conn.commit()
        print("Index rebuilt successfully")

    def _index_specimen_file(self, conn, ttl_path: Path):
        """Extract key fields from specimen TTL"""
        g = Graph()
        g.parse(ttl_path, format="turtle")

        # Query for specimen data.  Measurements are QuantityValue BNodes
        # in TTL, so COALESCE(qudt:numericValue, raw) extracts the scalar.
        query = """
            SELECT ?specimen ?id ?material ?materialName ?shape
                   ?length ?diameter ?manufacturedDate ?batchId
            WHERE {
                ?specimen a dyn:Specimen ;
                         dyn:hasSpecimenID ?id ;
                         dyn:hasMaterial ?material .

                OPTIONAL { ?material dyn:hasMaterialName ?materialName }
                OPTIONAL { ?specimen dyn:hasShape ?shape }
                OPTIONAL { ?specimen dyn:hasSpecimenBatchID ?batchId }
                OPTIONAL { ?specimen dyn:hasManufacturedDate ?manufacturedDate }

                OPTIONAL {
                    ?specimen dyn:hasOriginalLength ?lRaw .
                    OPTIONAL { ?lRaw qudt:numericValue ?lQV }
                    BIND(COALESCE(?lQV, ?lRaw) AS ?length)
                }
                OPTIONAL {
                    ?specimen dyn:hasOriginalDiameter ?dRaw .
                    OPTIONAL { ?dRaw qudt:numericValue ?dQV }
                    BIND(COALESCE(?dQV, ?dRaw) AS ?diameter)
                }
            }
        """

        results = g.query(query)
        for row in results:
            conn.execute("""
                INSERT OR REPLACE INTO specimens
                (id, material_name, material_uri, shape,
                 original_length_mm, original_diameter_mm, ttl_file_path,
                 last_modified, manufactured_date, batch_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                str(row.id),
                str(row.materialName) if row.materialName else None,
                str(row.material),
                str(row.shape) if row.shape else None,
                float(row.length) if row.length else None,
                float(row.diameter) if row.diameter else None,
                str(ttl_path),
                int(ttl_path.stat().st_mtime),
                str(row.manufacturedDate) if row.manufacturedDate else None,
                str(row.batchId) if row.batchId else None,
            ))
```

### Query Workflow

```python
class SpecimenQueryManager:
    def __init__(self, index_manager: IndexManager):
        self.index = index_manager

    def find_specimens_by_material(self, material_name: str) -> List[str]:
        """Fast lookup using SQLite index"""
        conn = sqlite3.connect(self.index.index_db)
        cursor = conn.execute(
            "SELECT id FROM specimens WHERE material_name = ?",
            (material_name,)
        )
        return [row[0] for row in cursor.fetchall()]

    def get_specimen_graph(self, specimen_id: str) -> Graph:
        """Load full RDF graph for detailed reasoning"""
        conn = sqlite3.connect(self.index.index_db)
        cursor = conn.execute(
            "SELECT ttl_file_path FROM specimens WHERE id = ?",
            (specimen_id,)
        )
        ttl_path = cursor.fetchone()[0]

        # Load complete graph
        g = Graph()
        g.parse(ttl_path, format="turtle")
        return g

    def query_specimens_advanced(self, **filters):
        """
        Hybrid query: Filter in SQLite, reason in RDF

        Example:
            specimens = query_specimens_advanced(
                material="Al6061-T6",
                min_length=10.0,
                max_diameter=15.0
            )
        """
        # Step 1: Fast filtering with SQLite
        conditions = []
        params = []

        if 'material' in filters:
            conditions.append("material_name = ?")
            params.append(filters['material'])

        if 'min_length' in filters:
            conditions.append("original_length >= ?")
            params.append(filters['min_length'])

        if 'max_diameter' in filters:
            conditions.append("original_diameter <= ?")
            params.append(filters['max_diameter'])

        where_clause = " AND ".join(conditions) if conditions else "1=1"

        conn = sqlite3.connect(self.index.index_db)
        cursor = conn.execute(
            f"SELECT id, ttl_file_path FROM specimens WHERE {where_clause}",
            params
        )

        candidates = cursor.fetchall()

        # Step 2: Load full graphs for complex reasoning (if needed)
        results = []
        for specimen_id, ttl_path in candidates:
            g = Graph()
            g.parse(ttl_path, format="turtle")

            # Apply additional SPARQL reasoning if needed
            # ...

            results.append({
                'id': specimen_id,
                'graph': g
            })

        return results
```

---

## Numerical Data: Parquet/HDF5

For large numerical datasets (stress-strain curves, time series signals), use columnar formats alongside TTL metadata.

### Use Case: Processed Test Results

```
specimens/
└── DYNML-A356-0001/
    ├── DYNML-A356-0001_specimen.ttl
    ├── DYNML-A356-0001_SHPB_2024-01-15.ttl      # Metadata + references data files
    ├── raw/
    │   └── test_2024-01-15_raw.csv             # Original signal data
    └── processed/
        ├── test_2024-01-15_stress_strain.parquet  # Columnar format
        └── test_2024-01-15_stress_strain.h5       # Or HDF5
```

### Example: Parquet for Stress-Strain Data

**TTL file references the Parquet file:**

```turtle
# DYNML-A356-0001_SHPB_2024-01-15.ttl

dyn:TEST_SHPB_001 a dyn:SHPBCompression ;
    dyn:hasTestID "TEST-SHPB-001" ;
    dyn:hasSpecimen dyn:DYNML_A356_0001 ;
    dyn:hasTestDate "2024-01-15"^^xsd:date ;

    # Reference to processed data
    dyn:hasProcessedDataFile [
        a dyn:DataFile ;
        dyn:hasFilePath "processed/test_2024-01-15_stress_strain.parquet" ;
        dyn:hasFileFormat "application/parquet" ;
        dyn:hasDescription "True stress-strain curve with engineering values" ;
        dyn:hasColumnSchema [
            dyn:hasColumn "time_us" ;           # Time (microseconds)
            dyn:hasColumn "true_strain" ;       # Decimal
            dyn:hasColumn "true_stress_MPa" ;   # MPa
            dyn:hasColumn "eng_strain" ;
            dyn:hasColumn "eng_stress_MPa" ;
            dyn:hasColumn "strain_rate_s" ;     # 1/s
        ]
    ] .
```

**Parquet file structure:**

```python
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Create stress-strain data
data = {
    'time_us': [0.0, 10.5, 21.0, 31.5, ...],           # Microseconds
    'true_strain': [0.0, 0.001, 0.002, 0.003, ...],    # Decimal
    'true_stress_MPa': [0.0, 150.2, 298.5, 445.1, ...], # MPa
    'eng_strain': [0.0, 0.001, 0.002, 0.003, ...],
    'eng_stress_MPa': [0.0, 150.0, 297.0, 441.0, ...],
    'strain_rate_s': [2000, 2050, 2100, 2150, ...]     # 1/s
}

df = pd.DataFrame(data)

# Save as Parquet with metadata
table = pa.Table.from_pandas(df)
pq.write_table(
    table,
    'processed/test_2024-01-15_stress_strain.parquet',
    compression='snappy',  # Fast compression
    row_group_size=10000   # Optimize for reading chunks
)
```

**Fast analysis without loading full dataset:**

```python
import pyarrow.parquet as pq

# Read only specific columns (columnar advantage)
table = pq.read_table(
    'processed/test_2024-01-15_stress_strain.parquet',
    columns=['true_strain', 'true_stress_MPa']
)

# Convert to NumPy for plotting
strain = table['true_strain'].to_numpy()
stress = table['true_stress_MPa'].to_numpy()

# Plot without loading time, eng_strain, etc.
plt.plot(strain, stress)
```

**Benefits of Parquet:**
- **Columnar storage**: Read only needed columns (e.g., strain + stress, skip time)
- **Compression**: 5-10x smaller than CSV
- **Fast**: Optimized for analytical queries
- **Interoperable**: Works with Pandas, Polars, DuckDB, Spark, R
- **Schema embedded**: Self-describing with data types

### Example: HDF5 for Multi-Signal SHPB Data

**TTL file references HDF5:**

```turtle
dyn:TEST_SHPB_001
    dyn:hasRawDataFile [
        a dyn:DataFile ;
        dyn:hasFilePath "raw/test_2024-01-15_raw.h5" ;
        dyn:hasFileFormat "application/x-hdf5" ;
        dyn:hasDescription "Raw voltage signals from SHPB strain gauges" ;
        dyn:hasHDF5Structure [
            dyn:hasDataset "/incident_bar/voltage" ;     # Shape: (100000,)
            dyn:hasDataset "/transmitted_bar/voltage" ;  # Shape: (100000,)
            dyn:hasDataset "/time_us" ;                  # Shape: (100000,)
            dyn:hasAttribute "/metadata/sample_rate_MHz" ;
            dyn:hasAttribute "/metadata/gauge_factor" ;
        ]
    ] .
```

**HDF5 file structure:**

```python
import h5py
import numpy as np

# Create HDF5 file with hierarchical structure
with h5py.File('raw/test_2024-01-15_raw.h5', 'w') as f:
    # Time array
    time_us = np.linspace(0, 1000, 100000)  # 1ms test, 10 MHz sampling
    f.create_dataset('time_us', data=time_us, compression='gzip')

    # Incident bar signals
    incident_group = f.create_group('incident_bar')
    incident_group.create_dataset('voltage', data=incident_voltage, compression='gzip')
    incident_group.attrs['gauge_location_mm'] = 500.0
    incident_group.attrs['gauge_factor'] = 2.05

    # Transmitted bar signals
    transmitted_group = f.create_group('transmitted_bar')
    transmitted_group.create_dataset('voltage', data=transmitted_voltage, compression='gzip')
    transmitted_group.attrs['gauge_location_mm'] = 500.0
    transmitted_group.attrs['gauge_factor'] = 2.05

    # Metadata
    metadata = f.create_group('metadata')
    metadata.attrs['sample_rate_MHz'] = 10.0
    metadata.attrs['test_date'] = '2024-01-15'
    metadata.attrs['specimen_id'] = 'DYNML-A356-0001'
```

**Fast partial loading:**

```python
import h5py

# Open file (doesn't load data into memory)
with h5py.File('raw/test_2024-01-15_raw.h5', 'r') as f:
    # Read metadata without loading signals
    sample_rate = f['metadata'].attrs['sample_rate_MHz']

    # Load only incident bar (don't load transmitted)
    incident_voltage = f['incident_bar/voltage'][:]  # Load to memory

    # Or load slice (first 10,000 points)
    incident_slice = f['incident_bar/voltage'][:10000]
```

**Benefits of HDF5:**
- **Hierarchical**: Group related signals (incident bar, transmitted bar)
- **Partial loading**: Read slices without loading entire dataset
- **Metadata**: Store calibration factors, units with data
- **Numerical**: Optimized for NumPy arrays
- **Large files**: Handle GB-sized datasets efficiently

### When to Use Each Format

| Format | Best For | Example Use Case |
|--------|----------|------------------|
| **TTL** | Metadata, relationships, semantic queries | Specimen properties, test configuration |
| **Parquet** | Tabular data, analytical queries | Stress-strain curves, material properties |
| **HDF5** | Multi-dimensional arrays, hierarchical data | Raw SHPB signals, FEA simulation results |
| **CSV** | Simple exports, human inspection | Small datasets, legacy compatibility |

---

## Implementation Phases

### Phase 1: File-Based TTL
✅ **Status**: Implemented, still operational
- All data in TTL files (`user_data/specimens/`)
- `OntologyLoader` parses the platform graph at startup; per-specimen files are parsed on demand by `CalibrationExperimentLoader` and the `InstanceQueryBuilder`.
- Verified performant at 113+ specimens with the in-memory index overlay.

### Phase 2: Metadata Index
🟢 **Status**: Implemented with an **in-memory rdflib index** (not SQLite).
**What shipped**:
- `src/dynamat/ontology/query/instance_query_builder.py` builds a lightweight projection graph on demand via `scan_and_index()`, stamps each entry with `dyn:hasFilePath` + `dyn:hasLastIndexed`, and answers `find_all_instances`, `filter_instances`, `get_instance_file_path`, `load_full_instance_data` against it.
- No new dependency, no disk cache to invalidate, no schema migration friction. The separate `index_graph` is never persisted; every session rebuilds from TTL.

**Why rdflib over SQLite (for now)**:
- Avoids a second query engine (SPARQL stays the only language in the query layer).
- Index lifecycle is trivial — `OntologyManager.reload_ontology()` / `clear_caches()` already invalidate the SPARQL executor's cache; the `InstanceQueryBuilder` is session-scoped so the index dies with the process.
- At current scale, scan-and-index time is negligible (~50 ms for 113 specimens).

**When to migrate to SQLite** (the design above still applies):
- Specimen count enters the low thousands and startup scan time becomes noticeable.
- Multi-process or multi-user access needs a shared, persisted index.
- Disk pressure — holding the in-memory index alongside the main ontology graph becomes uncomfortable.

### Phase 3: Columnar Numerical Storage
🟠 **Status**: Partial — processed data lives as **CSV** today; Parquet / HDF5 remain forward-looking.
**What shipped**:
- Each specimen's `processed/` subdirectory holds one CSV per test (columns: `time_windowed`, `true_strain_3w`, `true_stress_1w`, `true_strain_rate_3w`, `adiabatic_temp_rise_1w`, …).
- `CalibrationExperimentLoader` reads each file once, hashes those bytes and parses them into numpy arrays (`_parse_csv`, stdlib `csv` module).
- TTL files reference the CSVs via `dyn:hasAnalysisFile` / `dyn:hasFilePath`.

**When to migrate to Parquet / HDF5** (the design below still applies):
- Stress-strain aggregation across dozens of tests starts dominating wall time.
- Raw SHPB signals grow large enough that selective-column / slice reads would meaningfully help (HDF5).
- External analysis pipelines that already speak Parquet / HDF5 need to consume this data directly.

### Phase 4: Triple-Store (Enterprise Scale)
📋 **Status**: Future consideration, unchanged.
**Triggers**:
- Dataset exceeds ~10 000 specimens
- Multi-lab deployment with shared infrastructure
- Advanced reasoning (custom rule engines, federated queries)

---

## Patterns That Landed After This Document

The original document was written while the core ontology vocabulary was still settling.  Several substantial patterns have entered the codebase since and intersect with the storage architecture.  Each has its own module README; cross-references are included here for discovery.

### QuantityValue BNodes for Measurements
Every measurement is now a `qudt:QuantityValue` blank node carrying `qudt:numericValue`, `qudt:unit`, `qudt:hasQuantityKind`, and (optionally) `qudt:standardUncertainty`.  This shape is the ontology-level source of truth for numeric data that lives in TTL rather than a columnar file.  When designing the SQLite index schema, the index flattens these BNodes to scalar columns after QUDT SI conversion — see the `original_length_mm` column in the schema above.
- Python type: `dynamat.ontology.types.QuantityValueDict`
- Read path: `dynamat.ontology.query.quantity_helpers.extract_measurement_dict` (every reader, `InstanceQueryBuilder` included, delegates to it)
- Write path: `dynamat.gui.parsers.rdf_core.create_quantity_value`

### DQV Quality Gating (ScienceTrustCard)
Each test instance may carry a `dyn:ScienceTrustCard` with `dqv:hasQualityMeasurement` (numeric metrics) and `dqv:hasQualityAnnotation` (pass/fail tags via `oa:hasBody`).  `CalibrationExperimentLoader._apply_quality_gate` filters tests against operator-based criteria (`>=`, `<=`, `>`, `<`, `==`).
- Implication for the SQLite index: promoting `is_valid` to a concrete DQV-backed column would require flattening whichever metric (e.g. `dyn:Metric_FBC_Plateau`) matters for the specific UI gate.
- Current approach: gating happens on TTL parse (not in the index) because the criteria are caller-specified.

### dc:source Provenance (Literature vs Consensus)
QuantityValue BNodes on catalog individuals (materials, bars, pulse shapers) carry `dc:source "Literature"` or `dc:source "Consensus"`; a consensus value is `prov:wasGeneratedBy` a `dyn:ConsensusActivity` nested in it, which is `prov:wasInformedBy` the contributing tests.  The consensus module (`dynamat.ontology.consensus.ConsensusRunner`) takes the median of the tests' measured values and replaces only the Consensus BNode.
- Implication for the SQLite index: a future catalog-values table would need a `source` column; the read path must not drop the Literature BNode when consensus is published.

### PROV-O Traceability (wasGeneratedBy)
Individual measured values point back to the test activity that produced them via `prov:wasGeneratedBy`.  The shared reader (`quantity_helpers.extract_quantity_value_dict`) captures this as the `activity` key on the returned dict.

### Current Cross-References
| Concern | Module | Doc |
|---|---|---|
| Ontology + graph ownership | `src/dynamat/ontology/core/` | `core/README.md` |
| Class / property metadata cache | `src/dynamat/ontology/cache/` | `cache/README.md` |
| QUDT units + conversion | `src/dynamat/ontology/qudt/` | `qudt/README.md` |
| Domain SPARQL queries | `src/dynamat/ontology/query/domain_queries.py` | (inline) |
| Instance index + lazy load | `src/dynamat/ontology/query/instance_query_builder.py` | (inline) |
| Calibration dataset builder | `src/dynamat/ontology/query/calibration_experiment_loader.py` | (inline) |
| Consensus aggregation | `src/dynamat/ontology/consensus/` | `consensus/README.md` |
| Shared ontology types | `src/dynamat/ontology/types.py` | (inline) |

---

## Key Principles

1. **TTL is source of truth**: Always authoritative, never just a cache
2. **Index is disposable**: Can delete and rebuild at any time
3. **Hybrid queries**: Filter fast (SQLite), reason deep (RDF)
4. **Graceful degradation**: Application works without index (slower)
5. **FAIR compliance**: Data sharing = copy TTL files, recipient rebuilds index

---

## References

**External**:
- **SQLite**: [https://www.sqlite.org/](https://www.sqlite.org/)
- **Apache Parquet**: [https://parquet.apache.org/](https://parquet.apache.org/)
- **HDF5**: [https://www.hdfgroup.org/solutions/hdf5/](https://www.hdfgroup.org/solutions/hdf5/)
- **RDFLib**: [https://rdflib.readthedocs.io/](https://rdflib.readthedocs.io/)

**Internal (current implementation)**:
- `src/dynamat/ontology/query/instance_query_builder.py` — in-memory rdflib index
- `src/dynamat/ontology/query/calibration_experiment_loader.py` — CSV-backed numerical loader + DQV gating
- `src/dynamat/ontology/consensus/consensus_runner.py` — inverse-variance aggregation with `dc:source` provenance
- `src/dynamat/ontology/types.py` — canonical `QuantityValueDict` shape

---

**Document Version**: 1.1
**Last Updated**: 2026-04-20
**Status**: Mixed — Phase 1 implemented; Phase 2 implemented with in-memory rdflib index (SQLite remains future); Phase 3 partial (CSV today; Parquet/HDF5 future); Phase 4 future consideration.

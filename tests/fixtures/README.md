# tests/fixtures — Golden Reference Data

Frozen expected outputs that pipelines run against. Tests execute the live code path with the **inputs** from a fixture and assert the **outputs** match the frozen expected files.

## Layout

```
tests/fixtures/
└── DYNML-SS316-0040/                                # one frozen specimen
    ├── DYNML-SS316-0040_specimen.ttl                # expected specimen metadata
    ├── DYNML_SS316_0040_SHPBTest.ttl                # expected SHPB test metadata
    ├── raw/
    │   └── DYNML_SS316_0040_SHPBTest_raw.csv        # INPUT to the pipeline
    └── processed/
        └── DYNML_SS316_0040_SHPBTest_processed.parquet  # expected processed output
```

The folder layout mirrors `config.SPECIMENS_DIR/<specimen>/` exactly. Resolving paths through the `ss316_0040_*` fixtures in `conftest.py` decouples tests from absolute paths.

## What's a fixture, what's a golden

- **Fixture (input)**: data the test feeds into a live pipeline. The `raw/` CSV is the input — the pipeline reads it.
- **Golden (expected output)**: data the test asserts the pipeline produced. The `processed/` parquet and the two TTL files are the goldens — tests run the pipeline and compare against them.

## The three test patterns

### 1. SHPB signal-processing pipeline → parquet golden

```python
def test_shpb_pipeline_matches_golden(ss316_0040_raw_csv, ss316_0040_processed_parquet):
    actual = run_shpb_pipeline(ss316_0040_raw_csv)                  # live code
    expected = pd.read_parquet(ss316_0040_processed_parquet)        # frozen
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-9)
```

Numerical equality with a tolerance (`rtol`). If the pipeline output drifts, the test fails — that's a regression you want to see.

### 2. TTL writer → TTL golden (semantic compare, not byte-for-byte)

```python
def test_specimen_writer_matches_golden(specimen_form_data, ss316_0040_specimen_ttl):
    actual = InstanceWriter().write(specimen_form_data)             # rdflib.Graph
    assert_ttl_isomorphic(actual, ss316_0040_specimen_ttl)          # helper in conftest
```

Use `assert_ttl_isomorphic` (in `tests/conftest.py`). It ignores BNode IDs and serialization order — only structural equivalence matters. Byte-for-byte diff is useless for TTL because BNode identifiers and triple order are non-deterministic.

### 3. Pipeline → fresh TTLs (round-trip)

Run the full ingest path: raw CSV → processed parquet → form-data dict → writer → TTL → compare against golden TTL via `assert_ttl_isomorphic`.

## Adding a new golden specimen

1. Identify a stable, well-characterized specimen from `config.SPECIMENS_DIR`.
2. Copy `<specimen>_specimen.ttl`, `<specimen>_<test>.ttl`, `raw/*_raw.csv`, and `processed/*_processed.parquet` into `tests/fixtures/<specimen>/`. Skip the processed CSV — parquet is the same data, smaller.
3. Add `<specimen>_*` path fixtures in `tests/conftest.py` following the `ss316_0040_*` pattern.
4. Document any unusual quirks (rate range, material, what makes this specimen the canonical reference) in this README.

Keep the count small. Each golden specimen is ~12 MB and slows the git clone — five canonical specimens covering the rate/material space is plenty.

## Regenerating a golden

When the pipeline output **legitimately** changes (algorithm improvement, bug fix in physics), the golden must be regenerated:

```bash
# Re-run the live processing pipeline on the raw input
python -m dynamat.mechanical.shpb.process \
    --raw tests/fixtures/DYNML-SS316-0040/raw/DYNML_SS316_0040_SHPBTest_raw.csv \
    --out tests/fixtures/DYNML-SS316-0040/processed/DYNML_SS316_0040_SHPBTest_processed.parquet
```

Then commit the new golden with a message explaining *why* the output changed. A golden update without a commit message is a red flag — you may be papering over a regression.

## Ontology fixtures — caveat

Question that comes up: should we freeze the full output of `OntologyManager.get_class_metadata_for_form('dyn:Specimen')` (or any other ontology query) as a JSON golden?

**Short answer: no, not by default.** Reasoning:

- The ontology is the **input** to the system, not its output. Freezing query results means every ontology edit (adding a property, renaming a class, fixing a GUI annotation) breaks every snapshot. That fights the ontology-first philosophy.
- A snapshot test that always needs regenerating provides no regression signal — the user just `cp actual expected` to make it pass.

**Recommended pattern for ontology code: invariant assertions, not snapshots.** Assert what *must hold*, not the full result:

```python
def test_specimen_metadata_contains_required_properties(ontology_manager):
    meta = ontology_manager.get_class_metadata_for_form("dyn:Specimen")
    names = {p.name for p in meta.properties}
    # These properties are part of the Specimen contract — they must exist
    assert {"hasSpecimenID", "hasMaterial", "hasShape"} <= names
```

**When ontology golden snapshots ARE appropriate:**

- **SHACL conformance** on a fixed input graph: parse a tiny known-valid TTL, validate, assert `result.conforms is True` with a stable violation count. The expected output is a small boolean + integer, not a full report.
- **QUDT unit conversions** for a fixed `(value, from, to)` tuple: pure math, frozen forever (`pytest.approx`).
- **TTL round-trips** of a fixed instance: parse → serialize → re-parse → assert isomorphic. Tests that the serializer is stable, not that the ontology is.

If a future refactor needs a "before/after" snapshot of full ontology query output (e.g. validating a large rename didn't drop properties), generate it ad-hoc as a one-off diff tool — don't commit it as a permanent test.

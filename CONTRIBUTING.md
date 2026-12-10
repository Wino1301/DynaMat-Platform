# Contributing to DynaMat Platform

Thanks for considering a contribution. This is research software maintained by a small lab group, so reviews may take a few days. Bug reports with a minimal reproduction are as valuable as code.

## Ways to contribute

- **Report a bug or request a feature**: open a GitHub issue using the templates.
- **Fix or extend the code**: open a pull request against `main`.
- **Extend the ontology**: add classes, properties, individuals or SHACL shapes under `src/dynamat/ontology/`. See "Ontology changes" below.
- **Report a security problem**: do not open a public issue; follow [`SECURITY.md`](SECURITY.md).

## Development setup

Python 3.11 or newer.

```bash
git clone https://github.com/Wino1301/DynaMat-Platform.git
cd DynaMat-Platform
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build; skip if you want CUDA
pip install -e ".[test]"
dynamat --check-ontology
```

`dynamat --check-ontology` loads the ontology and confirms the `dyn:Specimen` form resolves. QUDT units come from the packaged dictionary, so no download is needed.

`dynamat --validate [PATH ...]` runs the SHACL shapes over the data tree (default: the configured data tree plus the restricted tree when present) or over the given folders / `.ttl` files, prints the results per file, and exits 1 on any `sh:Violation` or unparseable file. Run it after a migration or a hand edit of stored TTL.

Optional extras: `parquet` (pyarrow twins of processed CSVs) and `sim` (LS-DYNA deck assembly and post-processing; workstation only).

Notebooks are committed without outputs. If you edit one, install the filter once with `pip install nbstripout && nbstripout --install`.

## Running tests

The suite is large (about 8,000 tests) and mirrors `src/dynamat/` under `tests/`. Run the part you touched rather than everything:

```bash
pytest tests/ontology                 # one package
pytest tests/test_config.py -n0       # one file, no parallel workers (best for debugging)
```

Notes:

- `pytest.ini` defaults to 12 parallel workers and a 120 s per-test timeout, tuned for a workstation. On a laptop use `-n auto`, or `-n0` to debug.
- Qt tests run headless; `tests/conftest.py` selects the offscreen platform, so no display is needed.
- Tests that need the lab's private data tree skip automatically when it is absent (the `require_user_materials` fixture). A fresh clone is expected to show skips, not failures. A test that needs some material or bar, not a particular lab entry, uses the `sample_catalog` fixture instead and runs everywhere.
- The session `ontology_manager` is shared by every test on a pytest-xdist worker. A test that adds triples to its graph (a record parsed in, `load_specimen_files`) removes exactly those on teardown, as `sample_catalog` does, or works on a graph of its own. A record left in it fails a later test only on some workers and only on some machines (the referential-integrity test on CI, 2026-12-10).
- Binary fixtures under `tests/fixtures/` are stored with Git LFS. Run `git lfs pull` if a fixture test reports a pointer file.
- CI runs the full suite plus a wheel install smoke test on every push and pull request. Both must be green before merge.

Two lints also run in CI and are worth running locally:

```bash
python tools/kg/extractors/sparql_binding.py   # if you touched a SPARQL query
python tools/check_readme_imports.py           # if you renamed or moved a public name
```

The first fails when an f-string SPARQL query interpolates a value that is not bound through `dynamat.ontology.query.binding_helpers`. The second imports every `from dynamat... import ...` line found in the Markdown docs and fails when a documented name no longer exists.

The other scripts under `tools/` are indexed in [`tools/README.md`](tools/README.md).

## Code conventions

- **Docstrings**: NumPy style, following [`docs/DOCUMENTATION_STANDARDS.md`](docs/DOCUMENTATION_STANDARDS.md). Each subpackage carries a `README.md` to the same standard.
- **`main` is what users run**: every clone on `main` updates itself at the next GUI launch, so merge only what is ready to use, and never force-push `main` (clones would stop updating).
- **Docs move with code**: a change to behaviour, a public signature or a return shape updates the docstring and the module README in the same pull request.
- **Type hints**: PEP 604 (`X | None`), with `from __future__ import annotations` at the top of each module.
- **Logging, not print**: module code uses `logging.getLogger(__name__)`. No bare `except:` and no silent `except Exception: pass`.
- **Tests pin behaviour**: a behavioural change comes with an assertion that would fail without it. If a test fails, suspect the source first; do not weaken an assertion to get green.
- **No hard-coded form fields or unit constants**: forms are generated from the ontology, and unit conversion goes through the QUDT layer.
- **No emojis** in code, comments or docs.

## Ontology changes

The ontology drives the GUI, so a TTL edit is a behaviour change. The step-by-step procedure is in "Adding New Properties" in [`src/dynamat/ontology/README.md`](src/dynamat/ontology/README.md). In short:

- Measurement properties range over `qudt:QuantityValue` and carry `qudt:hasQuantityKind` and `dyn:hasUnit`. Never store a value with its unit as a string.
- Properties that should appear in a form need `gui:hasDisplayName`, `gui:hasFormGroup`, `gui:hasGroupOrder` and `gui:hasDisplayOrder`.
- Instances do not belong in the core ontology. Reusable individuals go under `class_individuals/`; experimental data belongs in a user data tree, not in this repository.
- Every new TTL file starts with the SPDX header used by the existing files (`CC-BY-4.0`).

## Commits and pull requests

- Keep a pull request to one concern. A refactor and a feature are two pull requests.
- Write commit messages that say what changed and why, with a short subject line (`area: summary`) and a body for anything non-trivial.
- Do not commit data: specimen bundles, raw signals, calibration outputs and rendered figures stay out of this repository.
- Do not commit export-controlled or otherwise restricted material data in any form, including inside notebooks or test fixtures.

## Licensing of contributions

The project is licensed by artefact type: source code under MIT, ontology files (`src/dynamat/ontology/**/*.ttl`) under CC BY 4.0. The split is machine-readable in [`REUSE.toml`](REUSE.toml). By submitting a contribution you agree that it is licensed under the licence that applies to the files it touches, and that you have the right to submit it.

## Citing

If your contribution leads to published work, please cite the platform using [`CITATION.cff`](CITATION.cff).

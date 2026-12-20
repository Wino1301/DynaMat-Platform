# DynaMat Platform

Ontology-driven desktop application for managing dynamic materials testing data — primarily Split-Hopkinson Pressure Bar (SHPB) experiments at the UTEP Dynamic Materials Lab.

## Role

DynaMat Platform is a research tool that treats the **ontology as the application schema**: every form field, validation rule, unit, and label in the GUI is read from RDF/OWL annotations rather than hard-coded in Python. Change the ontology, reload, and the interface follows. The same TTL files that drive the GUI are queryable via SPARQL by any third-party RDF tool, making lab data Findable, Accessible, Interoperable, and Reusable (FAIR) out of the box.

The platform is built around three loosely-coupled pillars that can be used independently:

- **Ontology engine** (`src/dynamat/ontology/`) — RDFLib-based loader, SPARQL query layer, QUDT unit handling, SHACL validation, and a metadata cache feeding the GUI.
- **Form-generating GUI** (`src/dynamat/gui/`) — PyQt6 widgets, builders, and dependency engine that read ontology annotations and synthesise forms at runtime.
- **Analysis modules** (`src/dynamat/mechanical/shpb/`, `src/dynamat/models/`) — SHPB signal-processing pipeline (pulse detection, alignment, stress-strain reconstruction, metric assessment) and constitutive-model calibration (Johnson-Cook and Zerilli-Armstrong via a model registry, calibrated by PINN or classical least-squares fit).

## Ontology Highlights

The ontology lives at `src/dynamat/ontology/` as Turtle files and uses the `dyn:` prefix for project-specific terms. Key classes and patterns:

- `dyn:Specimen`, `dyn:SHPBTest`, `dyn:CalibrationActivity` — top-level entities; each gets its own subfolder under `user_data/specimens/`.
- `dyn:hasOriginalLength`, `dyn:hasYieldStress`, etc. — measurement properties whose values are stored as `qudt:QuantityValue` blank nodes carrying `qudt:numericValue`, `qudt:unit`, `qudt:hasQuantityKind`, and optional `qudt:standardUncertainty`.
- `gui:hasDisplayName`, `gui:hasFormGroup`, `gui:hasDisplayOrder` — annotations that drive form generation.
- `dqv:QualityMeasurement` — adequacy assessments attached to tests and calibration results via `dyn:hasScienceTrustCard`.

For the ontology authoring steps, see "Adding New Properties" in `src/dynamat/ontology/README.md`. For the per-module documentation standard, see `docs/DOCUMENTATION_STANDARDS.md`.

## Installation

Requires Python 3.11+ and a working PyQt6 install (with a system-level Qt 6 if your platform doesn't ship one). Pick one of the two paths below.

### Option A — conda (recommended for GPU / PyTorch users)

`environment.yml` provisions Python 3.11, PyTorch + CUDA 12.1 (Linux/Windows) and the heavy numeric stack from conda, and PyQt6 from pip, in one shot. macOS gets CPU PyTorch automatically. Qt comes from pip only: conda's PyQt6 lacks the WebEngine module the app needs, and pip's wheels carry their own Qt.

```bash
git clone --depth 1 https://github.com/Wino1301/DynaMat-Platform.git   # drop --depth 1 if you want full history
cd DynaMat-Platform

conda env create -f environment.yml          # creates `pinn311`
conda activate pinn311
pip install -e .                             # registers the `dynamat` console script
```

To refresh an existing env after a pull: `conda env update -f environment.yml --prune`.

### Option B — pip / venv (lighter, CPU-only PyTorch)

```bash
git clone --depth 1 https://github.com/Wino1301/DynaMat-Platform.git   # drop --depth 1 if you want full history
cd DynaMat-Platform

python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # macOS / Linux

pip install -e .
```

`pip install -e .` reads `pyproject.toml` and pulls the full runtime stack (PyQt6 + WebEngine, rdflib + pyshacl, NumPy / SciPy / pandas, matplotlib + plotly, PyTorch, scikit-image, trimesh). A flat dep list mirroring this lives in `requirements.txt` for callers that prefer it.

For CUDA-enabled PyTorch under venv: `pip install torch --index-url https://download.pytorch.org/whl/cu121` before `pip install -e .`.

### First-run note

Units come from a curated QUDT 2.1 unit dictionary shipped with the package (`src/dynamat/ontology/qudt/qudt_units.ttl`), so nothing is downloaded at startup and the units behind every calculation are fixed by the release. A lab can add units in `<data tree>/individuals/qudt_units_extension.ttl` (`dynamat --info` prints the path); see `src/dynamat/ontology/qudt/README.md`.

Your data is written as plain TTL / CSV files to a per-user folder (`dynamat --show-paths` prints it) and stays there. The only network access of a default install is the update check below; it sends nothing about you or your data.

### Updates

Installed from a clone as above, the app keeps itself up to date: each time the GUI starts it asks GitHub for a newer `main`, installs it, and opens with the new version. No git knowledge or GitHub account is needed, and an offline start just opens the installed version.

It never touches your own changes. If the program files were edited, the clone has commits of its own, or a new version needs a package you do not have, nothing is installed and the app says why. A clone on another branch or on a release tag stays where it is, as does a wheel or Zenodo install.

```bash
dynamat --no-update        # start once without updating
dynamat --set-update off   # stop updating on this computer (on = resume)
```

A clone made before this feature (December 2026) needs one last `git pull`.

### Optional: multi-machine data sync

A lab that shares one data tree across workstations can keep it in a git repository (any remote; we use a self-hosted Gitea hub) and let the app pull on launch and push on save. This is opt-in and off by default: enable it per machine with `dynamat --set-sync on`, or for one session with `dynamat --sync`. Setup is covered in [`tools/gitea/README.md`](tools/gitea/README.md).

### Verify

```bash
dynamat --info            # Python / PyQt / paths
dynamat --check-ontology  # confirm the ontology loads + dyn:Specimen form resolves
dynamat                   # launch the GUI
```

### If the window does not open

`DLL load failed while importing QtCore` (or `QtGui`, `QtWidgets`) in a conda environment on Windows: pip's PyQt6 (Qt 6.12 and later) uses the ICU library that ships with Windows, and the environment's own ICU copy gets loaded in its place. DynaMat loads Windows' copy first from the December 2026 version on, so the fix is to update:

```bash
git pull
dynamat
```

If it persists, `dynamat --info` prints the PyQt6 error (`PyQt6 version: not loadable (...)`); commands that need no window work either way. An environment rebuilt from the current `environment.yml` is the configuration the project tests:

```bash
conda deactivate
conda env remove -n pinn311
conda env create -f environment.yml
conda activate pinn311
pip install -e .
```

## Quick Start

Launch the GUI:

```bash
python -m dynamat
# or, after install:  dynamat
```

CLI side commands:

```bash
dynamat --check-ontology      # confirm the ontology loads + dyn:Specimen form resolves
dynamat --validate            # run the SHACL shapes over the whole data tree; exit 1 on a violation
dynamat --validate PATH ...   # ... or over the given folders / .ttl files
dynamat --info                # python / platform / Qt / path diagnostics
dynamat --debug               # GUI with DEBUG-level logging
```

Programmatic ontology access:

```python
from dynamat.ontology import OntologyManager

om = OntologyManager()
specimens = om.query_builder.find_specimens(material_name="Al6061-T6")

# Build a dyn:Specimen form definition
form = om.get_class_metadata_for_form("dyn:Specimen")
print([(p.uri, p.display_name) for p in form.properties])
```

SHPB analysis from a saved test:

```python
from dynamat.mechanical.shpb.core import PulseDetector, PulseAligner, StressStrainCalculator

detector = PulseDetector(pulse_points=15000, polarity="compressive")
window = detector.find_window(signal, lower_bound=10000)
# ... see src/dynamat/mechanical/shpb/core/README.md for full pipeline
```

## Project Layout

```
DynaMat-Platform/
├── src/dynamat/                  # Installable package
│   ├── ontology/                 # RDFLib + SPARQL + QUDT + SHACL
│   ├── gui/                      # PyQt6 form-generating UI
│   ├── mechanical/shpb/          # SHPB signal-processing pipeline
│   ├── models/                   # Constitutive models (JC, ZA) + calibration (PINN, fit, I/O)
│   ├── lattice_generation/       # Voxel-based lattice structures
│   ├── config.py                 # Paths, cache toggles, plot backend
│   ├── cli.py                    # Command line + GUI dispatch
│   ├── updater.py                # Code update at GUI launch
│   ├── code_version.py           # Git commit of the running code, recorded on every run
│   └── __main__.py               # Entry point: update, then cli
├── docs/                         # Standards + reference notes
├── guides/                       # Tutorial notebooks
├── notebooks/                    # Analysis + figure notebooks (JC-PINN, lattice, SHPB); rendered figures are not tracked, run the notebook
└── tools/                        # Validators, CI lints, knowledge-graph build (indexed in tools/README.md)
```

Every Python subpackage under `src/dynamat/` carries its own `README.md` written to the `docs/DOCUMENTATION_STANDARDS.md` schema. Start there for module-level API references — for example:

- `src/dynamat/ontology/README.md` — OntologyManager, query helpers, namespace conventions
- `src/dynamat/gui/README.md` — widget factory, form builders, dependency engine
- `src/dynamat/mechanical/shpb/core/README.md` — pulse detection, alignment, stress-strain
- `src/dynamat/models/calibration/pinn/README.md` — physics-informed constitutive-model calibration

## Documentation

| Audience | Document |
|---|---|
| External user / collaborator | This file |
| Contributor | `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` |
| Security policy + what the app does on your machine | `SECURITY.md` |
| Release notes | `CHANGELOG.md` |
| Per-module API | `src/dynamat/<module>/README.md` |
| Docstring + README standard | `docs/DOCUMENTATION_STANDARDS.md` |
| PINN calibration concepts (architecture, losses, curriculum) | `docs/JC_PINN_WORKFLOW.md` |
| Ontology authoring steps | `src/dynamat/ontology/README.md` ("Adding New Properties") |
| Tutorial notebooks | `guides/` |
| Development tools index | `tools/README.md` |
| Knowledge-graph build | `tools/kg/README.md` |

## Citation

If you use DynaMat Platform, its ontology, or results produced with it in research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) (GitHub renders a "Cite this repository" button from it). A journal article describing the platform is in preparation; once it is published, `CITATION.cff` will name it as the preferred citation. For questions, contact `ecazares3@miners.utep.edu`.

## License

DynaMat Platform is licensed by artefact type. The split is machine-readable in [`REUSE.toml`](REUSE.toml) and every file under the ontology tree carries an SPDX header.

| Artefact | Paths | Licence |
|---|---|---|
| Software: Python packages, tools, tests, notebooks, docs | everything not listed below | [MIT](LICENSES/MIT.txt) (also at [`LICENSE`](LICENSE)) |
| Ontology: core T-Box, class properties, SHACL shapes, GUI constraint vocabulary, predefined individuals | `src/dynamat/ontology/**/*.ttl` | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |

The ontology is CC BY 4.0 because that is the norm for reusable vocabularies (QUDT, DCMI, schema.org) and because it carries an attribution requirement: if you reuse or adapt the schema, credit DynaMat Platform, which the citation above satisfies. The SHACL shapes and GUI constraint vocabulary sit under the same licence as the schema they constrain, by path, rather than being carved out as configuration. The core ontology also states its licence in-graph as a `dc:license` triple on `<https://dynamat.utep.edu/ontology#>`.

## Third-party vocabularies

The ontology references the following external vocabularies by URI. None are redistributed in this repository; the QUDT vocabulary is downloaded from `qudt.org` at first run and cached locally (see the first-run note above).

| Vocabulary | Used for | Licence |
|---|---|---|
| [QUDT 2.1](https://qudt.org/) (`qudt:`, `unit:`, `quantitykind:`) | units and quantity kinds on every measurement | CC BY 4.0 |
| [W3C PROV-O](https://www.w3.org/TR/prov-o/) (`prov:`) | activity / entity / agent provenance | W3C Software and Document Licence |
| [W3C DQV](https://www.w3.org/TR/vocab-dqv/) (`dqv:`) | quality measurements on tests and calibrations | W3C Software and Document Licence |
| [DCMI Metadata Terms](https://www.dublincore.org/specifications/dublin-core/dcmi-terms/) (`dc:`) | creator, licence, source annotations | CC BY 4.0 |
| [W3C SHACL](https://www.w3.org/TR/shacl/), OWL 2, RDFS | validation shapes and the schema language itself | W3C Software and Document Licence |

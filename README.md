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

For the ontology curation workflow, see `.claude/agents/ontology-semantic-validator.md`. For the per-module documentation standard, see `docs/DOCUMENTATION_STANDARDS.md`.

## Installation

Requires Python 3.11+ and a working PyQt6 install (with a system-level Qt 6 if your platform doesn't ship one). Pick one of the two paths below.

### Option A — conda (recommended for GPU / PyTorch users)

`environment.yml` provisions Python 3.11, the Qt 6 + PyQt6 stack, PyTorch + CUDA 12.1 (Linux/Windows), and the heavy numeric stack in one shot. macOS gets CPU PyTorch automatically.

```bash
git clone https://github.com/utep-research/DynaMat-Platform.git
cd DynaMat-Platform

conda env create -f environment.yml          # creates `pinn311`
conda activate pinn311
pip install -e .                             # registers the `dynamat` console script
```

To refresh an existing env after a pull: `conda env update -f environment.yml --prune`.

### Option B — pip / venv (lighter, CPU-only PyTorch)

```bash
git clone https://github.com/utep-research/DynaMat-Platform.git
cd DynaMat-Platform

python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # macOS / Linux

pip install -e .
```

`pip install -e .` reads `pyproject.toml` and pulls the full runtime stack (PyQt6 + WebEngine, rdflib + pyshacl, NumPy / SciPy / pandas, matplotlib + plotly, PyTorch, scikit-image, trimesh). A flat dep list mirroring this lives in `requirements.txt` for callers that prefer it.

For CUDA-enabled PyTorch under venv: `pip install torch --index-url https://download.pytorch.org/whl/cu121` before `pip install -e .`.

### First-run note

The first ontology load downloads the QUDT 2.1 unit vocabulary from `https://qudt.org` (~10 MB) and caches it under the platform-appropriate per-user cache directory (`dynamat --info` prints the path); subsequent loads are instant and offline. `tools/rebuild_qudt_cache.py` refreshes or clears it.

### Verify

```bash
dynamat --info        # Python / PyQt / paths
dynamat --validate    # confirm the ontology loads + dyn:Specimen form resolves
dynamat               # launch the GUI
```

## Quick Start

Launch the GUI:

```bash
python -m dynamat
# or, after install:  dynamat
```

CLI side commands:

```bash
dynamat --validate   # confirm the ontology loads + dyn:Specimen form resolves
dynamat --info       # python / platform / Qt / path diagnostics
dynamat --debug      # GUI with DEBUG-level logging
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
│   └── __main__.py               # CLI entry point
├── user_data/                    # Generated lab data (specimens, individuals)
├── docs/                         # Standards + reference notes
├── guides/                       # Tutorial notebooks
├── notebooks/                    # Analysis notebooks (lattice, SHPB)
├── tools/                        # Validation scripts + knowledge-graph build
└── CLAUDE.md                     # Internal-developer guide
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
| Internal developer | `CLAUDE.md` |
| Per-module API | `src/dynamat/<module>/README.md` |
| Docstring + README standard | `docs/DOCUMENTATION_STANDARDS.md` |
| PINN calibration concepts (architecture, losses, curriculum) | `docs/JC_PINN_WORKFLOW.md` |
| Ontology curation workflow | `.claude/agents/ontology-semantic-validator.md` |
| Tutorial notebooks | `guides/` |
| Knowledge-graph build | `tools/kg/README.md` |

## Citation

If you use DynaMat Platform in research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) (GitHub renders a "Cite this repository" button from it). For questions, contact `research@utep.edu`.

## License

MIT. See [`LICENSE`](LICENSE).

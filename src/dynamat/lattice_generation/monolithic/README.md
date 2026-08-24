# Monolithic — single-material sibling pipeline

Single-material specimen-model generation alongside the lattice
pipeline. Same per-stage method shape on
:class:`MonolithicGenerator` as on :class:`LatticeGenerator`, so the
writers / GUI / notebooks can dispatch on instance class without
branching on pipeline shape.

## Role in the Platform

The single-material counterpart to the lattice pipeline, producing the
voxel grid and exported artefacts behind a `dyn:MonolithicDesign` run.
It consumes the shared `ExportConfig` and `SymmetryCropper`, borrows the
lattice pipeline's void-carving helper so porosity semantics stay
identical across both, and hands its `MonolithicResult` to
`gui.parsers.model_writer`, which writes the TTL bundle.

Every stage carries the same method name as its `LatticeGenerator`
counterpart, so the writers, GUI and notebooks dispatch on instance class
rather than branching on pipeline shape.

## Why a sibling pipeline (not a special-case lattice run)?

The full lattice pipeline carries baggage that doesn't apply to
monolithic specimens: topology evaluation (strut rasterizers, TPMS
field sampling), phase-2 dispersion, interface shells, outer-ring
and ring-extension manufacturing features. Forcing monolithic through
those branches would mean conditional skips at every stage. Cleaner
to ship a parallel orchestrator and reuse only the genuinely shared
infrastructure:

- :class:`SymmetryCropper` (geometry-agnostic crop)
- :class:`KFileExporter`, :class:`MeshExporter`, :func:`save_voxels`
  / :func:`load_voxels` (I/O layer)
- :class:`VoxelResult` (the unit of currency between stages — duck-typed
  on ``phases`` + ``voxel_to_mm``)
- :meth:`PorosityInjector._inject_voids` (the shared void-carving
  helper — used by
  :class:`MonolithicPorosityInjector` for bulk-phase-1 porosity)

## Pipeline

```
MonolithicConfig + (optional) MonolithicPorosityConfig + (optional) ExportConfig
                                |
                                ▼
           ┌──────────────────────────────────────────────┐
           │ MonolithicGenerator                          │
           │                                              │
           │   build_voxels()   → MonolithicVoxelBuilder  │
           │                     (uniform phase-1 fill)   │
           │                                              │
           │   inject_porosity()→ MonolithicPorosityInj.  │
           │                     (bulk-phase-1 only;      │
           │                      reuses _inject_voids)   │
           │                                              │
           │   shape_specimen() → MonolithicClipper       │
           │                     (cylinder clip; NO rings)│
           │                                              │
           │   apply_symmetry() → SymmetryCropper (reused)│
           │                                              │
           │   export()         → KFileExporter,          │
           │                     MeshExporter,            │
           │                     save_voxels (reused)     │
           └──────────────────────────────────────────────┘
                                |
                                ▼
                       MonolithicResult
```

## Public API

Classes:
- `MonolithicConfig` — geometry inputs; derives `target_shape_voxels` (half-up rounding, floored at one voxel per axis)
- `MonolithicPorosityConfig` — optional bulk-phase-1 porosity; fraction bounded to [0, 1]
- `MonolithicVoxelBuilder` — stage 1, uniform phase-1 fill
- `MonolithicPorosityInjector` — stage 2, optional void carving
- `MonolithicClipper` — stage 3, specimen-shape clip (no ring features)
- `MonolithicGenerator` — orchestrator plus per-stage entry points
- `MonolithicResult` — the bundle `generate()` returns

`ExportConfig` and `SymmetryCropper` are reused unchanged from the lattice pipeline.

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.lattice_generation.voxelization` — `VoxelResult`, the grid carrier
  - `dynamat.lattice_generation.porosity.injector` — `PorosityInjector._inject_voids`, the shared carving algorithm
  - `dynamat.lattice_generation.config.export` — `ExportConfig`
  - `dynamat.lattice_generation.shaping.symmetry` — `SymmetryCropper`
- **Downstream** (what imports this module):
  - `dynamat.gui.parsers.model_writer` — writes the TTL bundle for a run
  - `dynamat.gui.widgets.lattice` — the manufacturing / FEA model forms

## Ontology Terms Used

- :class:`dyn:MonolithicDesign` — reusable design (single material).
  Read by the future ``ManufacturingModelWriter`` to source the
  config.
- :class:`dyn:MonolithicManufacturingInstance` — per-batch
  realisation. Carries explicit geometry; no porosity, no rings,
  no specimen-derivation. SHACL forbids the lattice-specific
  branches.
- :class:`dyn:ModelInstance` — per-specimen realisation
  (family-agnostic; monolithic-design runs carry bulk-phase-1 porosity
  matched by the :class:`MonolithicPorosityConfig` here). The FEA
  writer derives geometry from the linked :class:`dyn:Specimen`.

## Field allocation (matches Phase 1-3 SHACL)

| Block | Mfg Instance | FEA Instance |
|---|:-:|:-:|
| voxel pitch, specimen size, shape, cylinder radius | ● | ● (derived from Specimen) |
| symmetry mode | ● | ● |
| bulk phase 1 porosity (`bulk_fraction`, `bulk_cluster_size`, `bulk_seed`) | — | ● |
| seed | — | ● |

SHACL forbids: phase-2 porosity, interface porosity, ring features,
and topology fields on every monolithic class.

## Usage

```python
from dynamat.lattice_generation.monolithic import (
    MonolithicConfig, MonolithicPorosityConfig, MonolithicGenerator,
)
from dynamat.lattice_generation.config import ExportConfig

cfg = MonolithicConfig(
    voxel_size_mm=0.05,
    specimen_size_mm=(10.0, 10.0, 10.0),
    specimen_shape="cylinder",
    cylinder_radius_mm=4.0,
    material_name="A356",
)
porosity = MonolithicPorosityConfig(
    bulk_fraction=0.03,         # 3% cast porosity
    bulk_cluster_size=2.0,      # clustered, not uniform
    bulk_seed=42,
)
export = ExportConfig(
    formats=("kfile", "stl", "npz"),
    output_dir="user_data/specimens/DYNML-A356-00001",
    project_name="DYNML-A356-00001",
    specimen_name="model_001",
    phase_names=("A356", ""),    # second slot unused
)

result = MonolithicGenerator(cfg, porosity=porosity, export=export).generate()
print(result.summary())
```

## What this module deliberately does **not** do

- Apply ring features (outer ring, ring extension) — those are
  lattice-specific fixturing artefacts; SHACL on
  :class:`dyn:MonolithicManufacturingInstance` forbids them.
- Inject interface or phase-2 porosity — there's no phase boundary
  in a monolithic grid; the monolithic pipeline ignores any such
  knobs the caller passes (the per-specimen :class:`dyn:ModelInstance`
  TTL class itself is family-agnostic and accepts them permissively).
- Write any ontology TTL — that lives in the upcoming model writers
  (Phase 6).

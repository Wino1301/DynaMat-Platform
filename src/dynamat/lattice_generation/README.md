# Lattice Generation

End-to-end pipeline for generating voxel-based TPMS and strut-based lattice specimens, with optional porosity injection, specimen shaping, symmetry cropping, and multi-format export (LS-DYNA `.k`, STL/OBJ, NPZ).

## Role in the Platform

The lattice-generation module is one of three analysis pillars of DynaMat (the others being `mechanical/shpb/` for split-Hopkinson-pressure-bar analysis and `models/` for constitutive-model calibration). It produces the lattice geometries that feed into LS-DYNA simulations of composite-lattice impact response.

Inputs are pure-physical: cell lengths in millimetres, voxel pitch in millimetres, specimen bounding box in millimetres. Every voxel-space quantity (grid shape, per-axis resolution, ring voxel counts) is derived. Outputs are runnable solver decks, surface meshes for visualisation, and reproducible NPZ archives.

`LatticeGenerator` is the canonical entry point — each pipeline stage is exposed as its own method, and `generate()` composes them in sequence. The notebook flow (`notebooks/lattice/Lattice_Pipeline_Run.ipynb`) drives the orchestrator stage-by-stage with intermediate visualisation; the eventual GUI implementation will use the same per-stage surface.

## Subpackage Layout

| Subpackage | Pipeline stage | Public surface |
|---|---|---|
| `config/` | n/a — input dataclasses | `LatticeConfig`, `PorosityConfig`, `ExportConfig` |
| `topologies/` | n/a — geometry definition | `TPMSTopology`, `StrutTopology`, `get_topology`, `TPMS_TYPES`, `STRUT_TYPES` |
| `voxelization/` | 1 — topology → phase grid | `VoxelGridBuilder`, `VoxelResult` |
| `porosity/` | 2 — void carving (optional) | `PorosityInjector` |
| `shaping/` | 3 — specimen clip + ring; 4a — symmetry crop (export-time) | `SpecimenClipper`, `SymmetryCropper`, `VALID_SYMMETRY_MODES` |
| `io/` | 4b — disk I/O | `KFileExporter`, `MeshExporter`, `save_voxels`, `load_voxels` (+ submodule-only `AleKFileExporter`) |
| package root | orchestration | `LatticeGenerator`, `LatticeResult` |

Each subpackage carries its own `README.md` with the full public API + Notes / Gotchas. Read those for stage-specific details.

## Ontology Terms Used

Pending — module-level ontology-schema pass scheduled. Every field on `LatticeConfig` / `PorosityConfig` / `ExportConfig` is a candidate `dyn:hasLattice*` property; `LatticeResult` is a candidate `dyn:LatticeRun` binding.

## Public API

Canonical orchestrator path:

- `LatticeGenerator(config, *, porosity=None, export=None)` — constructor pre-instantiates stage classes that depend only on `config`. Keyword-only optional configs.
  - `.build_voxels() -> VoxelResult` — stage 1.
  - `.inject_porosity(voxels) -> VoxelResult` — stage 2 (raises if no `PorosityConfig`).
  - `.shape_specimen(voxels) -> VoxelResult` — stage 3.
  - `.apply_symmetry(voxels, *, mode=None) -> VoxelResult` — stage 4a; `mode` falls back to `export_config.symmetry`.
  - `.export(voxels) -> dict[str, list[Path]]` — stage 4b (raises if no `ExportConfig`).
  - `.generate() -> LatticeResult` — composition of all five.
  - `.topology` (property) — the resolved `TopologyBase` instance.
- `LatticeResult(voxel_result, export_paths, config, porosity_config)` — immutable bundle returned by `generate()`. `.shape_mm`, `.phases`, `.summary()` convenience accessors.

Direct stage-class entry points (still available for ad-hoc use):

- `VoxelGridBuilder(config).build()` → `VoxelResult`.
- `PorosityInjector(porosity).inject(voxels, topology)` → `VoxelResult`.
- `SpecimenClipper(config).clip(voxels)` → `VoxelResult`.
- `SymmetryCropper(mode).crop(voxels)` → `VoxelResult`.
- `KFileExporter().export(voxels, path) -> (Path, MeshStats)`, `MeshExporter().export(voxels, path, fmt=...)`, `save_voxels(voxels, path)`, `load_voxels(path)`.

## Usage

Stage-by-stage (notebook flow):

```python
from dynamat.lattice_generation import (
    LatticeConfig, PorosityConfig, ExportConfig, LatticeGenerator,
)

cfg = LatticeConfig(
    topology_type="gyroid",
    cell_lengths_mm=(2.0, 2.0, 2.0),
    voxel_size_mm=0.05,
    specimen_size_mm=(10.0, 10.0, 50.0),
    specimen_shape="cylinder",
    cylinder_radius_mm=5.0,
    add_outer_ring=True,
    outer_ring_thickness_mm=0.3,
    add_ring_extension=True,
    ring_extension_mm=0.3,
)
porosity = PorosityConfig(
    interface_fraction=0.8,
    interface_width_pct=0.05,
    bulk_fraction_phase1=0.035,
    bulk_fraction_phase2=0.085,
    interface_seed=1234,
)
export = ExportConfig(
    formats=("kfile", "stl", "npz"),
    output_dir="output/my_specimen",
    project_name="gyroid",
    specimen_name="cyl_N50_5mm",
    phase_names=("SS316", "A356"),
    symmetry="full",
    mesh_step_size=2,
    mesh_simplify=0.3,
)

gen = LatticeGenerator(cfg, porosity=porosity, export=export)

voxels = gen.build_voxels()        # stage 1
# plot(voxels.phases) ...
voxels = gen.inject_porosity(voxels)  # stage 2
# plot(voxels.phases) ...
voxels = gen.shape_specimen(voxels)   # stage 3
# plot(voxels.phases) ...
voxels = gen.apply_symmetry(voxels)   # stage 4a (no-op when symmetry="full")
paths = gen.export(voxels)            # stage 4b
```

One-shot generation (batch / scripts):

```python
result = LatticeGenerator(cfg, porosity=porosity, export=export).generate()
print(result.summary())
```

## Dependencies

- **Upstream**:
  - `numpy`, `scipy.ndimage` — universal numerical backends.
  - `trimesh`, `skimage.measure.marching_cubes` — lazy-imported by `MeshExporter.export` (export-time-only).
- **Downstream**:
  - `notebooks/lattice/Lattice_Pipeline_Run.ipynb` — canonical pipeline notebook.
  - `tools/bench_mesh_decimation.py` — external benchmark consumer (uses `VoxelGridBuilder` + `MeshExporter` directly).
  - `dynamat/__main__.py` — does NOT depend on this module; the GUI launch path doesn't invoke lattice generation today.

## Notes / Gotchas

- **`LatticeGenerator` is the canonical entry point.** Per-stage methods exist so the notebook (and future GUI) can plot / inspect between stages without re-implementing the orchestration logic. Use direct stage-class instantiation only for ad-hoc scripts where the per-stage methods would be inconvenient.
- **Stage methods raise on missing config.** `inject_porosity` requires a `PorosityConfig`; `export` requires an `ExportConfig`. The guard rail catches "I forgot to pass the config" before the call site goes off into a misleading downstream error.
- **`apply_symmetry` is stage 4a, not part of the main pipeline.** It runs only when an `ExportConfig` is supplied — the rationale is that symmetry cropping is export-format-specific (FEA mesh users want it; STL viewers don't) and the full-extent geometry is more useful for diagnostics + NPZ round-trip.
- **`VoxelResult` is treated as immutable.** Every pipeline stage returns a new instance via `VoxelResult.replaced(...)` (a thin wrapper around `dataclasses.replace`). Holding earlier references is safe — the in-memory grid you saw at stage 1 stays valid even after stage 4 runs.
- **All physical inputs are in millimetres or unitless fractions.** Voxel-space quantities (grid shape, per-axis resolution, ring voxel counts) are derived via `@property` on `LatticeConfig` — never set them directly.
- **`raw_field` travels alongside `phases`** through every stage so porosity interface masks can be recomputed without re-running the topology evaluator. NPZ round-trip preserves the field for the same reason.
- **TYPE_CHECKING cycle-fix collateral.** Three modules (`shaping/clipper.py`, `voxelization/builder.py`, `voxelization/result.py`) defer their `LatticeConfig` runtime imports to `TYPE_CHECKING` because the live import would close a cycle when `config/export.py` transitively imports `shaping.symmetry.VALID_SYMMETRY_MODES`. All accesses on `LatticeConfig` inside those modules are attribute reads — duck-typed at runtime — so static type checkers see the class while Python's import machinery doesn't.
- **`ref/` is gone.** A ~900-LOC prototype tree under `lattice_generation/ref/` was deleted as part of the structural-split commit. Pre-refactor history lives in commits before `2ec12a5`.

## See Also

- `notebooks/lattice/Lattice_Pipeline_Run.ipynb` — canonical pipeline walkthrough.
- `tools/bench_mesh_decimation.py` — STL decimation tuning benchmark.
- `docs/DOCUMENTATION_STANDARDS.md` — per-module docstring + README schema this file follows.
- The top-level `CLAUDE.md` — internal-developer guide.
- `improvements/` directory (if present) — design docs for in-progress / future module work.

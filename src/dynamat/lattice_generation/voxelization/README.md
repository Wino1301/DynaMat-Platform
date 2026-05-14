# Lattice Generation — Voxelization

Pipeline stage 1: topology evaluation + phase assignment → voxel grid.

## Role in the Platform

First behaviour-bearing stage of the lattice-generation pipeline. `VoxelGridBuilder` reads the topology selector on a `LatticeConfig`, resolves it to a concrete `TopologyBase` instance via `get_topology`, evaluates the topology field over an oversized build region, assigns phases, and center-crops to the exact lattice region (`config.lattice_region_voxels`).

The output is a `VoxelResult` dataclass — the unit of currency for every downstream pipeline stage (porosity, shaping, export). `VoxelResult` is treated as immutable: stages modify the grid via `VoxelResult.replaced(...)` (a thin wrapper around `dataclasses.replace`) rather than mutating in place, so each stage's input remains valid for diagnostics.

This stage produces the **lattice region only**. Outer ring and ring extension are applied later in `SpecimenClipper`; the final grid shape after that step matches `config.target_shape_voxels`.

## Ontology Terms Used

Pending — module-level ontology-schema pass scheduled. Candidate bindings:

- The `LatticeConfig` fields read here (`topology_type`, `cell_lengths_mm`, `voxel_size_mm`, `specimen_size_mm`, `beta_deg`, `orientation_hkl`, `origin_offset_frac`, `rod_thickness_voxels`, `node_radius_voxels`) will become `dyn:hasLattice*` properties.
- The `VoxelResult` payload (phase grid + metadata) is a candidate `dyn:VoxelResult` class; `io/voxel_io.py` already serialises a subset of this into NPZ metadata.

## Public API

Classes:
- `VoxelGridBuilder(config)` — configure-once, compute-many builder. Resolves topology at construction; runs the three-step build on every `.build()` call.
- `VoxelResult` — dataclass bundling `phases`, `raw_field`, `config`, `voxel_to_mm` plus six derived properties (`shape_voxels`, `shape_mm`, `phase1_count`, `phase2_count`, `void_count`, `volume_fraction`) and two methods (`summary()`, `replaced(**changes)`).

## Usage

```python
from dynamat.lattice_generation import LatticeConfig, VoxelGridBuilder

cfg = LatticeConfig(
    topology_type="gyroid",
    cell_lengths_mm=(2.0, 2.0, 2.0),
    voxel_size_mm=0.1,
    specimen_size_mm=(2.0, 2.0, 2.0),
)

builder = VoxelGridBuilder(cfg)
voxels = builder.build()

print(voxels.summary())
# VoxelResult: (20, 20, 20) voxels (2.00 x 2.00 x 2.00 mm)
#   Phase 1: 4,000 voxels
#   Phase 2: 4,000 voxels
#   Void:    0 voxels
#   Volume fraction: 100.00%

# Downstream stages return modified copies; the original is preserved
shrunk = voxels.replaced(phases=voxels.phases[:10, :, :])
```

## Dependencies

- **Upstream** (what this subpackage imports from):
  - `dynamat.lattice_generation.topologies` — `TopologyBase`, `get_topology`, `compute_crop_slices`
  - `dynamat.lattice_generation.config.lattice.LatticeConfig` — `TYPE_CHECKING`-only import (annotation surface; runtime cycle through `shaping → config → shaping` would otherwise close)
  - `numpy` — `phases`, `raw_field` are `np.ndarray`
- **Downstream** (what imports this subpackage):
  - `dynamat.lattice_generation.porosity.injector.PorosityInjector` — calls `result.replaced(phases=...)`
  - `dynamat.lattice_generation.shaping.clipper.SpecimenClipper` — same pattern
  - `dynamat.lattice_generation.shaping.symmetry.SymmetryCropper` — same pattern
  - `dynamat.lattice_generation.io.voxel_io.{save_voxels, load_voxels}` — NPZ round-trip
  - `dynamat.lattice_generation.generator.LatticeGenerator` — orchestrator
  - `dynamat.lattice_generation.__init__` — re-exports the two classes

## Notes / Gotchas

- **`VoxelResult` is treated as immutable.** Downstream stages call `result.replaced(**changes)` to derive a modified copy rather than mutating fields directly. `replaced` is a thin wrapper around `dataclasses.replace` — pass any subset of dataclass field names as keyword arguments.
- **Topology resolution is one-shot.** `VoxelGridBuilder.__init__` resolves `config.topology_type` to a concrete `TopologyBase` instance and stores it on `self.topology`. Changing `config.topology_type` after construction has no effect — build a fresh `VoxelGridBuilder`.
- **Ring extension is *not* applied here.** This stage produces a grid of shape `config.lattice_region_voxels` — the lattice region only. `SpecimenClipper` pads to `config.target_shape_voxels` afterward.
- **`config.max_workers` is silently dropped.** `VoxelGridBuilder.build` passes `max_workers=cfg.max_workers` through to `topology.evaluate`, but neither `TPMSTopology.evaluate` nor `StrutTopology.evaluate` currently reads the kwarg. The field is reserved for future parallel-evaluation hooks; today's pipeline runs single-threaded regardless.
- **`raw_field` is preserved alongside `phases`** so downstream stages (porosity interface masks; debug visualisation) can re-threshold without re-running the topology evaluator. `PorosityInjector.inject(voxel_result, topology)` reads `voxel_result.raw_field` directly.

## See Also

- `../README.md` — top-level lattice_generation overview (pending)
- `../topologies/README.md` — upstream topology layer
- `../porosity/`, `../shaping/`, `../io/` — downstream consumers
- `notebooks/lattice/Lattice_Pipeline_Run.ipynb` — end-to-end pipeline notebook (step 3 is this stage)
- `docs/DOCUMENTATION_STANDARDS.md` — per-module docstring + README schema

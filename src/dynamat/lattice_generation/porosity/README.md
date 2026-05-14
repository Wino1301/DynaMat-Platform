# Lattice Generation — Porosity

Pipeline stage 2 (optional): interface + bulk void carving on the phase grid.

## Role in the Platform

Optional pipeline stage applied between `VoxelGridBuilder` and `SpecimenClipper`. Two independent void-carving mechanisms layered on top of the dense phase grid:

- **Interface porosity** — removes voxels in a thin shell straddling the phase 1 / phase 2 boundary. The mask comes from the topology's `get_interface_mask` (TPMS percentile of `|field - thickness|`; strut 3-lattice difference at `rod_thickness ± interface_depth`).
- **Bulk porosity** — uniformly removes voxels from each phase's interior, independently parameterised per phase.

Fully optional: omit `PorosityConfig` on `LatticeGenerator` (or leave every fraction at 0) to keep the lattice dense. Selection is reproducible whenever seeds are set.

## Ontology Terms Used

Pending — module-level ontology-schema pass scheduled. Every field on `PorosityConfig` (interface fraction/width/cluster/seed and per-phase bulk fraction/cluster/seed) is a candidate `dyn:hasLatticePorosity*` property.

## Public API

Classes:
- `PorosityInjector(config: PorosityConfig)` — configure-once, compute-many injector. `inject(voxel_result, topology) -> VoxelResult` applies the configured porosity and returns a new `VoxelResult` via `VoxelResult.replaced(phases=...)`.

## Usage

```python
from dynamat.lattice_generation import (
    LatticeConfig, PorosityConfig, VoxelGridBuilder, PorosityInjector,
)

cfg = LatticeConfig(
    topology_type="gyroid",
    cell_lengths_mm=(2.0, 2.0, 2.0),
    voxel_size_mm=0.1,
    specimen_size_mm=(2.0, 2.0, 2.0),
)
builder = VoxelGridBuilder(cfg)
voxels = builder.build()

porosity = PorosityConfig(
    interface_fraction=0.5,        # carve 50% of the interface shell
    interface_width_pct=0.05,      # shell = innermost 5% percentile of |field - thickness|
    interface_cluster_size=0.0,    # uniform random (no clustering)
    interface_seed=42,
    bulk_fraction_phase1=0.05,     # 5% bulk void in phase 1
    bulk_seed_phase1=123,
)
voxels = PorosityInjector(porosity).inject(voxels, builder.topology)
```

## Dependencies

- **Upstream** (what this subpackage imports from):
  - `dynamat.lattice_generation.config.porosity.PorosityConfig` — input dataclass.
  - `dynamat.lattice_generation.topologies.base.TopologyBase` — used as a type annotation; `inject()` calls `topology.get_interface_mask` at runtime.
  - `dynamat.lattice_generation.voxelization.result.VoxelResult` — consumed as input, returned via `replaced(phases=...)`.
  - `numpy`, `scipy.ndimage.gaussian_filter` — uniform-random and clustered void selection.
- **Downstream** (what imports this subpackage):
  - `dynamat.lattice_generation.generator.LatticeGenerator` — composes the injector when a `PorosityConfig` is supplied.
  - `dynamat.lattice_generation.__init__` — re-exports `PorosityInjector`.

## Notes / Gotchas

- **Selection strategy is set by `cluster_size`**: 0 (or negative) means uniform-random selection of exactly `int(n_masked * fraction)` voxels via `np.random.Generator.choice(replace=False)`. Positive means a gaussian-filtered random field (`scipy.ndimage.gaussian_filter` with `sigma=cluster_size`); the masked region's `fraction`-th percentile becomes the void threshold. Clustered selection's realised count tracks the target but may differ by a voxel or two due to percentile quantisation.
- **Order of operations matters**: interface porosity is applied first (sourced from the topology's interface mask), then bulk phase 1, then bulk phase 2. Interface void carving on phase-membership boundaries reduces the pool from which bulk porosity draws, so the realised bulk fractions are computed against the *post-interface* phase counts.
- **`voxel_result.raw_field` is required for interface porosity**. The topology's `get_interface_mask` recomputes the shell from the original continuous (TPMS) or binary (strut) field rather than from the phase grid — `VoxelGridBuilder` preserves the field on `VoxelResult` precisely for this reason.
- **`PorosityInjector.inject` returns a *new* `VoxelResult`** via `replaced(phases=...)`. The input is mutated in place internally on the copied `phases` array, but the original `voxel_result` and its `phases` remain valid for diagnostics.
- **Empty-mask paths emit a warning and short-circuit**, so a strut interface configured with `interface_depth_mm = 0` (which makes outer == inner and the difference empty) does not crash but produces no voids.
- **The two private helpers were collapsed into one** (`_inject_voids`) — see commit history for the pre-DRY structure. The bulk variant is now a thin wrapper that computes `mask = grid == phase_id` and delegates.

## See Also

- `../config/README.md` — `PorosityConfig` field reference (units, semantics, seed nullability).
- `../topologies/README.md` — `get_interface_mask` contract.
- `../voxelization/README.md` — `VoxelResult.replaced` immutability pattern.
- `notebooks/lattice/Lattice_Pipeline_Run.ipynb` — end-to-end pipeline notebook (steps 4–5 are this stage).
- `docs/DOCUMENTATION_STANDARDS.md` — per-module docstring + README schema.

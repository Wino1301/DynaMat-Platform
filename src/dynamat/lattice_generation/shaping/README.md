# Lattice Generation — Shaping

Pipeline stage 3: cylindrical specimen clip + structural outer ring + axial ring extension. Plus the export-time half/quarter/octant symmetry crop.

## Role in the Platform

Two independent shaping operations grouped under one subpackage because they share the "modify voxel grid via `VoxelResult.replaced` based on `LatticeConfig` geometry" pattern:

- **`SpecimenClipper`** — intrinsic specimen shaping. Runs as part of the main pipeline (between `PorosityInjector` and the export stage). Three optional steps, gated on `LatticeConfig` fields:
  1. Cylindrical clip — zeros voxels outside `cylinder_radius_mm` when `specimen_shape == "cylinder"`.
  2. Outer ring — paints phase 1 along the annular shell when `add_outer_ring` is true.
  3. Ring extension — pads the grid along Z with the outer-ring annulus when `add_ring_extension` is true.
- **`SymmetryCropper`** — export-specific. Invoked by `LatticeGenerator._export` rather than the main pipeline so the geometry stays full-extent for diagnostics and non-symmetric output formats. Crops to one of `VALID_SYMMETRY_MODES`, keeping the positive end of each cropped axis (so symmetry planes sit on `index 0` of the cropped grid — the natural LS-PrePost convention for symmetry boundary conditions).

## Ontology Terms Used

Pending — module-level ontology-schema pass scheduled. The `LatticeConfig` fields read by `SpecimenClipper` (`specimen_shape`, `cylinder_radius_mm`, `add_outer_ring`, `outer_ring_thickness_mm`, `add_ring_extension`, `ring_extension_mm`) and the `ExportConfig.symmetry` enumeration are candidate `dyn:hasLattice*` properties.

## Public API

Classes:
- `SpecimenClipper(config)` — `.clip(voxel_result) -> VoxelResult`.
- `SymmetryCropper(mode="full")` — `.crop(voxel_result) -> VoxelResult`.

Constants:
- `VALID_SYMMETRY_MODES: tuple[str, ...]` — `("full", "half_x", "half_y", "half_z", "quarter_xy", "octant")`. The single source of truth; also consumed by `ExportConfig` validation via the submodule path `dynamat.lattice_generation.shaping.symmetry`.

## Usage

```python
from dynamat.lattice_generation import (
    LatticeConfig, VoxelGridBuilder, SpecimenClipper, SymmetryCropper,
)

cfg = LatticeConfig(
    topology_type="gyroid",
    cell_lengths_mm=(2.0, 2.0, 2.0),
    voxel_size_mm=0.1,
    specimen_size_mm=(2.0, 2.0, 2.0),
    specimen_shape="cylinder",
    cylinder_radius_mm=0.8,
    add_outer_ring=True,
    outer_ring_thickness_mm=0.1,
    add_ring_extension=True,
    ring_extension_mm=0.2,
)
voxels = VoxelGridBuilder(cfg).build()

# Pipeline-time shaping
voxels = SpecimenClipper(cfg).clip(voxels)

# Export-time symmetry crop (one octant for FEA mesh)
voxels_octant = SymmetryCropper("octant").crop(voxels)
```

## Dependencies

- **Upstream** (what this subpackage imports from):
  - `dynamat.lattice_generation.config.lattice.LatticeConfig` — `TYPE_CHECKING`-only import in `clipper.py` (annotation surface; runtime cycle through `shaping/__init__.py → clipper.py → config/__init__.py → config/export.py → shaping.symmetry` would otherwise close).
  - `dynamat.lattice_generation.voxelization.result.VoxelResult` — consumed + returned via `replaced(...)`.
  - `numpy` — geometry math.
- **Downstream** (what imports this subpackage):
  - `dynamat.lattice_generation.generator.LatticeGenerator` — composes `SpecimenClipper` in the main pipeline; composes `SymmetryCropper` in `_export`.
  - `dynamat.lattice_generation.config.export.ExportConfig` — imports `VALID_SYMMETRY_MODES` via the leaf submodule path (`dynamat.lattice_generation.shaping.symmetry`) to keep the constant a single source of truth without closing the init-time cycle.
  - `dynamat.lattice_generation.__init__` — re-exports `SpecimenClipper`, `SymmetryCropper`, `VALID_SYMMETRY_MODES`.

## Notes / Gotchas

- **All geometry is in physical millimetres**. Voxel indices are converted to mm via per-axis `voxel_to_mm` before distance checks, so clipping is correct even when voxels are not perfectly isotropic (e.g. when `cell_lengths_mm` are not integer multiples of `voxel_size_mm`).
- **Lazy distance-array cache**. `SpecimenClipper.clip()` initialises `distances_mm = None` and computes it only on first need, so the cylindrical clip + outer ring + ring extension share a single XY radial-distance array per call rather than recomputing it three times.
- **Outer-ring annular mask is a shared helper**. `_outer_ring_mask(distances_mm)` is the single source of truth for the `(distances_mm <= r_mm) & (distances_mm >= r_mm - t_mm)` expression — used by both `_add_outer_ring` and `_add_ring_extension`.
- **Per-Z loop intentional**. `_cylindrical_clip` + `_add_outer_ring` iterate `for z in range(nz): grid[:, :, z] = np.where(mask, grid[:, :, z], 0)`. A vectorised `np.where(mask[:, :, None], grid, 0)` would be faster CPU-wise but allocates a fresh array of the same size — the loop trades cycles for lower peak memory pressure on tall grids. Vectorisation is deferred until a benchmark says it matters.
- **Symmetry crop is export-time, not pipeline-time**. `SymmetryCropper` is *not* invoked by `LatticeGenerator.generate()` — it runs inside `_export` so the in-memory `VoxelResult` stays full-extent for diagnostics, NPZ round-trip, and non-symmetric K-file output.
- **Kept octant is always positive**. `SymmetryCropper` keeps `[nx//2:, ...]` etc., so symmetry planes land on the cropped grid's `index 0`. Matches the natural LS-PrePost convention for `SPC` on `x=0` / `y=0` / `z=0` planes.
- **`VALID_SYMMETRY_MODES` is imported from `shaping.symmetry` directly by `config/export.py`** (not via `shaping/__init__.py`) to avoid closing an init-time cycle. See the comment on `config/export.py:35` and the README sections on the cycle topology.

## See Also

- `../README.md` — top-level lattice_generation overview (pending).
- `../config/README.md` — `LatticeConfig` field reference and the `VALID_SYMMETRY_MODES` cycle-avoidance pattern.
- `../voxelization/README.md` — `VoxelResult.replaced` immutability pattern.
- `notebooks/lattice/Lattice_Pipeline_Run.ipynb` — end-to-end pipeline (steps 6–7 are this stage).
- `docs/DOCUMENTATION_STANDARDS.md` — per-module docstring + README schema.

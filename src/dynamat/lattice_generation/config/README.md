# Lattice Generation — Configuration

Dataclass configs that drive the lattice-generation pipeline.

## Role in the Platform

Three independent configs, one per pipeline concern, kept in separate files for clarity and so future GUI / ontology bindings can target each class individually. Every config validates its inputs in `__post_init__` and is consumed by exactly one pipeline stage; the `LatticeGenerator` orchestrator composes them.

- `LatticeConfig` — primary geometry (cell, voxel pitch, specimen bbox), topology selector, crystal transforms, specimen shape (block / cylinder), outer ring + ring extension, and reproducibility knobs. Read by every downstream stage.
- `PorosityConfig` — optional interface + bulk porosity injection. Omit or leave fractions at 0 for a dense lattice.
- `ExportConfig` — output formats, symmetry crop (single source of truth lives in `shaping/symmetry.py::VALID_SYMMETRY_MODES`), and STL/OBJ face-count reduction tuning.

## Ontology Terms Used

Pending — module-level ontology-schema pass scheduled. Each public field on the three configs is a candidate `dyn:hasLattice*` property; the final URI binding will land in a follow-up session.

## Public API

Classes:
- `LatticeConfig` — see `lattice.py` for the full `Attributes` block.
- `PorosityConfig` — interface + bulk porosity dataclass.
- `ExportConfig` — export-stage dataclass.

Constants (re-used by callers):
- `VALID_SYMMETRY_MODES` — defined in `../shaping/symmetry.py`, imported by `ExportConfig` validation. The single source of truth for symmetry mode names.

## Usage

```python
from dynamat.lattice_generation import (
    LatticeConfig,
    PorosityConfig,
    ExportConfig,
    LatticeGenerator,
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
)

porosity = PorosityConfig(
    interface_fraction=0.8,
    interface_width_pct=0.05,
    bulk_fraction_phase1=0.035,
    bulk_fraction_phase2=0.085,
)

export = ExportConfig(
    formats=("kfile", "stl", "npz"),
    output_dir="output/my_specimen",
    project_name="gyroid",
    specimen_name="cyl_N50_5mm_radius",
    phase_names=("SS316", "A356"),
    symmetry="full",
    mesh_step_size=2,
    mesh_simplify=0.3,
)

result = LatticeGenerator(cfg, porosity=porosity, export=export).generate()
```

## Dependencies

- **Upstream** (what this subpackage imports from):
  - `dynamat.lattice_generation.shaping.symmetry` — `VALID_SYMMETRY_MODES` constant (direct submodule import to avoid an init-time cycle through `shaping/__init__.py`)
- **Downstream** (what imports this subpackage):
  - `dynamat.lattice_generation.voxelization.builder` — reads every geometry field on `LatticeConfig`
  - `dynamat.lattice_generation.porosity.injector` — reads `PorosityConfig`
  - `dynamat.lattice_generation.shaping.clipper` — reads cylinder / ring fields on `LatticeConfig`
  - `dynamat.lattice_generation.generator` — composes all three configs

## Notes / Gotchas

- **Voxel quantities are derived, never set.** Users always specify physical mm; the `@property` accessors on `LatticeConfig` (`target_shape_voxels`, `voxel_to_mm`, `resolution_per_axis`, `n_cells`, the ring counts) compute the voxel-space geometry on demand.
- **Half-up rounding** for voxel counts uses the `_round_half_up` helper to avoid Python's banker's rounding flipping e.g. 62.5 → 62. Lives in `lattice.py`.
- **`interface_width_pct` is a fraction**, despite the name — the topology's `get_interface_mask` reads it as a value in `(0, 1]`. The name is historical.
- **Cluster size = gaussian-filter sigma**. `0` means uniform-random void selection; positive values produce spatially-correlated void clusters via `scipy.ndimage.gaussian_filter`.
- **Cylinder + ring incompatibility**: a cylinder whose diameter exceeds the XY bbox would produce an empty annular ring mask. `LatticeConfig.__post_init__` raises `ValueError` if `add_outer_ring` / `add_ring_extension` is enabled in that case (warning-only when both rings are disabled).
- **`VALID_SYMMETRY_MODES` lives in `shaping/symmetry.py`**, not here, because the symmetry / cropping logic owns the semantic vocabulary. `ExportConfig` validates against the same tuple to keep one source of truth.

## See Also

- `../README.md` — top-level lattice_generation package overview (pending)
- `../shaping/symmetry.py` — `VALID_SYMMETRY_MODES` definition
- `../generator.py` — `LatticeGenerator` orchestrator that consumes all three configs
- `docs/DOCUMENTATION_STANDARDS.md` — per-module docstring + README schema

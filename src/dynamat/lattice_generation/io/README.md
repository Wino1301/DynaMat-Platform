# Lattice Generation — I/O

Serialization layer: LS-DYNA keyword files (Lagrangian + MMALE), STL/OBJ surface meshes, NPZ voxel round-trip.

## Role in the Platform

Final pipeline stage. The orchestrator (`LatticeGenerator._export`) dispatches over `ExportConfig.formats` and invokes the appropriate writer here. Four output formats:

- **LS-DYNA Lagrangian** (`KFileExporter`) — one hex element per non-void voxel; void voxels skipped. Phase 1 and phase 2 share interface nodes via a coordinate→node-id lookup, so the mesh is conforming at the phase boundary. Emits `*PART`, `*SECTION_SOLID` (ELFORM=1), `*MAT_ELASTIC` (placeholder, overridable), `*NODE`, `*ELEMENT_SOLID`.
- **LS-DYNA MMALE** (`AleKFileExporter`) — every voxel becomes a hex element with ELFORM=11; void voxels participate as AMMG 3 (low-density air). Specialised for FSI / impact workflows. Materials and EOS cards are **not** written — the user `*INCLUDE`s a companion keyword file with MIDs 1, 2, 3.
- **STL / OBJ surface mesh** (`MeshExporter`) — per-phase marching-cubes extraction via `skimage.measure.marching_cubes`. Two orthogonal face-count reduction knobs (`step_size`, `simplify`) compose multiplicatively.
- **NPZ voxel round-trip** (`save_voxels` / `load_voxels`) — compressed numpy archive with a JSON metadata blob. Three format versions supported by `load_voxels`; current saves use version 3.

All four writers consume a `VoxelResult` and produce one or more on-disk files; none modify the input.

## Ontology Terms Used

None — these are pure file-format serialisers. The downstream FEA / CAD tools bind format-specific concepts (LS-DYNA keyword schema, STL binary header, etc.) that live outside the DynaMat ontology. The metadata that travels with the NPZ payload mirrors `LatticeConfig` fields but is bound as plain JSON, not RDF.

## Public API

Eagerly re-exported by `io/__init__.py`:

- `KFileExporter()` — `.export(voxel_result, path, phase_names=("Phase1", "Phase2"), materials=None) -> Path`.
- `MeshExporter()` — `.export(voxel_result, path, fmt="stl", phase_names=..., step_size=1, simplify=None) -> list[Path]`.
- `save_voxels(voxel_result, path) -> Path`.
- `load_voxels(path) -> VoxelResult`.

Submodule-only (specialized):

- `AleKFileExporter()` — import via `from dynamat.lattice_generation.io.ale_kfile import AleKFileExporter`. Not eagerly re-exported because it's MMALE-specific and the FSI workflow that needs it is opt-in.

## Usage

```python
from pathlib import Path
from dynamat.lattice_generation import (
    LatticeConfig, ExportConfig, LatticeGenerator,
    KFileExporter, MeshExporter, save_voxels, load_voxels,
)

cfg = LatticeConfig(
    topology_type="gyroid",
    cell_lengths_mm=(2.0, 2.0, 2.0),
    voxel_size_mm=0.1,
    specimen_size_mm=(2.0, 2.0, 2.0),
)

# Via the orchestrator (idiomatic)
export = ExportConfig(
    formats=("kfile", "stl", "npz"),
    output_dir="output/my_specimen",
    project_name="gyroid",
    specimen_name="cyl_5mm",
    mesh_step_size=2,
    mesh_simplify=0.3,
)
result = LatticeGenerator(cfg, export=export).generate()

# Direct invocation (for ad-hoc scripts / notebooks)
voxels = result.voxel_result
kfile_path, mesh_stats = KFileExporter().export(voxels, Path("scratch/mesh.k"))
MeshExporter().export(voxels, Path("scratch/mesh.stl"), fmt="stl", step_size=2)
save_voxels(voxels, Path("scratch/mesh.npz"))

# NPZ round-trip
voxels_reloaded = load_voxels(Path("scratch/mesh.npz"))
assert voxels_reloaded.shape_voxels == voxels.shape_voxels

# MMALE specialist path
from dynamat.lattice_generation.io.ale_kfile import AleKFileExporter
AleKFileExporter().export(voxels, Path("scratch/mesh_ale.k"))
```

## Dependencies

- **Upstream** (what this subpackage imports from):
  - `dynamat.lattice_generation.voxelization.result.VoxelResult` — input type (lazy-imported inside `load_voxels` to defer the runtime cycle).
  - `dynamat.lattice_generation.config.lattice.LatticeConfig` — lazy-imported inside `load_voxels` for `VoxelResult` reconstruction.
  - `numpy` — universal.
  - `skimage.measure.marching_cubes`, `trimesh` — lazy-imported inside `MeshExporter.export` (export-time-only dependencies).
- **Downstream** (what imports this subpackage):
  - `dynamat.lattice_generation.generator.LatticeGenerator` — composes the writers in `_export` based on `ExportConfig.formats`.
  - `dynamat.lattice_generation.__init__` — re-exports the four public-API names.
  - `tools/bench_mesh_decimation.py` — external benchmark consumer.

## Notes / Gotchas

- **Fixed-format keyword fields**. Both K-file writers use I8 / F16 columns so line lengths stay predictable on large meshes — free-format lines grow with ID digit count and can exceed the 80-column limit on very large meshes, silently truncating node IDs. The 8-digit limit caps usable grids at ~99.9 M nodes / elements; both writers raise `ValueError` rather than emitting a corrupt file.
- **Same bytes on every machine** (2026-12-27). Both K-file writers open the file with `encoding="utf-8", newline="\n"`, so a mesh's SHA-256 does not depend on the platform that wrote it. The model writer records that checksum on the mesh file's node and every simulation that reads the mesh records it again, so a Windows and a Linux regeneration of the same mesh must agree. Before, a text-mode `open(path, "w")` wrote CRLF on Windows: the SS316 batch mesh of 2026-08-07 (Windows) and its 2026-08-28 regeneration (Linux) differed in every line end.
- **Conforming mesh** in `KFileExporter`. Phase 1 and phase 2 share interface nodes via the `grid_to_node` lookup. A neighbouring pair of voxels with different phases will reference the same node IDs at their shared corners.
- **MMALE void cells are not skipped**. `AleKFileExporter` meshes the entire bounding box; void voxels become AMMG 3 (air). This is required for MMALE advection — the velocity field must be defined everywhere, not just inside the solid material.
- **Marching-cubes boundary pad**. `MeshExporter` pads the phase mask by one voxel of zeros before running `marching_cubes` so the iso-surface closes cleanly at the grid edge; vertex coords are shifted back by one voxel in physical units to undo the pad.
- **QEM backend optionality**. `mesh_simplify` requires `fast-simplification` or `open3d`. If neither is installed, `_simplify_mesh` logs a WARNING and falls back to the un-simplified mesh — the file still writes but at the full face count.
- **NPZ format-version evolution**. `save_voxels` writes version 3 (`_FORMAT_VERSION`). `load_voxels` upgrades v1 (scalar `cell_size_mm`) and v2 (per-axis `cell_lengths_mm` + `voxel_to_mm`) on the fly. Derived `LatticeConfig` fields not in the metadata (e.g. strut topology's `rod_thickness_fraction`) default to `LatticeConfig` defaults at load time — not round-trip safe for those.
- **Lazy import in `load_voxels`**. Imports `LatticeConfig` and `VoxelResult` from inside the function body to defer the runtime cycle that would otherwise close `io/__init__.py → voxel_io.py → config/...` during eager package load.
- **AleKFileExporter is submodule-only**. The decision is intentional — eager re-export from `io/__init__.py` would publicise an MMALE-specialised writer on the same surface as the general-purpose `KFileExporter`, confusing the API. Import via the submodule path when needed.

## See Also

- `../README.md` — top-level lattice_generation overview (pending).
- `../voxelization/README.md` — input type (`VoxelResult`) + immutability contract.
- `../config/README.md` — `ExportConfig` field reference.
- `notebooks/lattice/Lattice_Pipeline_Run.ipynb` — end-to-end pipeline (steps 9–12 are the I/O stage; step 10b is the decimation sweep that benchmarks `MeshExporter` knob combinations).
- `docs/DOCUMENTATION_STANDARDS.md` — per-module docstring + README schema.

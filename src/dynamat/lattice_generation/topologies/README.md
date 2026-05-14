# Lattice Generation — Topologies

Geometry-defining layer of the lattice-generation pipeline: TPMS and strut topologies plus shared crystallographic transforms.

## Role in the Platform

Every lattice run starts here. `LatticeConfig.topology_type` resolves through `get_topology()` to a concrete `TopologyBase` subclass that produces the raw 3D field consumed by `VoxelGridBuilder`. Two abstract families:

- `TPMSTopology` — implicit-surface formulas (gyroid, Schwarz P, BCC, FCC). Evaluates a continuous scalar field via inverse-transform mapping; `assign_phases` thresholds it on `LatticeConfig.thickness`.
- `StrutTopology` — explicit node-edge graphs (simple cubic, monoclinic primitive, monoclinic centred). Tiles a unit cell through the build region and rasterises struts via one of three painter strategies (`bresenham`, `capsule_sdf`, `cylinder_sdf`) dispatched through `_STRUT_PAINTERS`.

The `transforms.py` module hosts the pure-numpy crystallographic helpers — basis matrix, reciprocal vectors, Rodrigues rotation, build-region sizing, center-crop slices — shared by both subclasses and the upstream voxelization stage.

## Ontology Terms Used

Pending — module-level ontology-schema pass scheduled. Candidate bindings:

- `TPMS_TYPES` + `STRUT_TYPES` members → `dyn:LatticeTopology` individuals.
- Rasterizer choices (`bresenham`, `capsule_sdf`, `cylinder_sdf`) → `dyn:StrutRasterizer` (or similar) individuals.

## Public API

Classes:
- `TopologyBase` — abstract; subclasses implement `evaluate`, `assign_phases`, `get_interface_mask`.
- `TPMSTopology(surface_name)` — implicit-surface topology.
- `StrutTopology(cell_name="simple_cubic", custom_cell=None)` — node-edge topology.

Factory:
- `get_topology(topology_type) -> TopologyBase` — resolves a name string to the concrete instance.

Enumerations:
- `TPMS_TYPES: tuple[str, ...]` — `("gyroid", "schwarz_p", "bcc", "fcc")`.
- `STRUT_TYPES: tuple[str, ...]` — `("simple_cubic", "monoclinic_p", "monoclinic_c")`.

Transforms (`transforms.py`):
- `crystal_basis_matrix(a, b, c, beta_deg=90.0) -> np.ndarray` — monoclinic basis with unique axis b.
- `reciprocal_vectors(M) -> np.ndarray` — `2π * (M⁻¹)ᵀ`.
- `orientation_rotation(hkl, M) -> np.ndarray` — Rodrigues rotation aligning `(hkl)` plane normal with Z.
- `build_total_transform(cell_lengths_mm, resolution, beta_deg=90.0, orientation_hkl=None) -> np.ndarray` — composes basis with optional rotation.
- `compute_n_build(n_cells, M_total, resolution, origin_offset=(0, 0, 0)) -> tuple[int, int, int]` — cell tile count covering the target region.
- `compute_build_shape(M_total, n_build, resolution) -> tuple[int, int, int]` — bounding-box voxel size.
- `compute_crop_slices(build_shape, target_shape) -> tuple[slice, slice, slice]` — center-crop slices.

Shared helpers (`base.py`):
- `ResolutionLike` — type alias for `int | tuple[int, int, int]`.
- `_unpack_topology_config(config)` — pulls `cell_lengths_mm`, `beta_deg`, `orientation_hkl`, `origin_offset_frac` off a `LatticeConfig` (or returns neutral defaults when `config=None`).

## Usage

```python
from dynamat.lattice_generation import LatticeConfig, VoxelGridBuilder
from dynamat.lattice_generation.topologies import get_topology

# Idiomatic path — the orchestrator does this for you
cfg = LatticeConfig(
    topology_type="gyroid",
    cell_lengths_mm=(2.0, 2.0, 2.0),
    voxel_size_mm=0.1,
    specimen_size_mm=(2.0, 2.0, 2.0),
)
voxels = VoxelGridBuilder(cfg).build()

# Direct topology usage (e.g. for testing without a full LatticeConfig)
topo = get_topology("gyroid")
field = topo.evaluate(resolution=(10, 10, 10), n_cells=(2, 2, 2))
# field.shape == (20, 20, 20), values in roughly [-1.5, 1.5]
```

## Dependencies

- **Upstream** (what this subpackage imports from):
  - `numpy` — every field is an `np.ndarray`.
  - `dynamat.lattice_generation.config.lattice.LatticeConfig` — TYPE_CHECKING-only import in `base.py` (annotation surface, no runtime cycle).
- **Downstream** (what imports this subpackage):
  - `dynamat.lattice_generation.voxelization.builder.VoxelGridBuilder` — calls `get_topology(config.topology_type)` and runs `evaluate` + `assign_phases`.
  - `dynamat.lattice_generation.porosity.injector.PorosityInjector` — calls `topology.get_interface_mask` for interface porosity.
  - `dynamat.lattice_generation.__init__` — re-exports the three classes and the factory.

## Notes / Gotchas

- **Painter-strategy dispatch is table-driven**. `_STRUT_PAINTERS` maps each rasterizer name to a `(paint_node, paint_strut)` pair. Adding a new rasterizer is a one-line dict entry once the painter callables exist; the shared `_voxelize_with_transform_generic` body covers the tile-and-paint loop.
- **Bresenham painter wraps the integer-grid primitives** (`_add_node_voxels`, `_add_rod_voxels`) with the float-coord painter signature plus an OOB gate. The SDF painters clip internally so the gate is bresenham-only.
- **The 3-lattice interface trick** (`StrutTopology.get_interface_mask`) re-voxelises the cell at `rod_thickness ± interface_depth` and returns `outer AND NOT inner`. Produces a shell exactly `interface_depth` thick centred on the strut surface for `PorosityInjector` to carve.
- **`_monoclinic_p_cell` currently delegates to `_simple_cubic_cell`**. The distinguishing feature of a monoclinic-primitive lattice is the shear, which lives at the transform layer (`beta_deg` / `orientation_hkl`), not in the node-edge graph itself. Kept as a separate registry entry so `get_topology("monoclinic_p")` works and so a future variant with distinct internal connections can land without breaking the public API.
- **`_as_res_tuple` is leading-underscore but used cross-module** (by `tpms.py` and `strut.py`). Treat as package-internal — sibling submodule access only.
- **TPMS surface scaling**: each axis is scaled by `2π / resolution[axis]` so one full sine/cosine period spans exactly one cell along that axis regardless of anisotropy.
- **Unit-norm basis in `build_total_transform`**: resolution scaling is applied externally at the `extents` / `ijk` / `scale` level inside the topology evaluators. Doing the scaling twice (here and externally) would over-stretch the lattice.
- **Magic constants are named**: `_HKL_NORMAL_ZERO_TOLERANCE`, `_ROTATION_DEGENERACY_TOLERANCE` (transforms.py); `_SEGMENT_LENGTH_TOLERANCE_SQ`, `_DEFAULT_ROD_THICKNESS_FRACTION` (strut.py).

## See Also

- `../README.md` — top-level lattice_generation overview (pending)
- `../config/README.md` — `LatticeConfig` field reference
- `../voxelization/builder.py` — primary consumer
- `notebooks/lattice/Lattice_Pipeline_Run.ipynb` — end-to-end pipeline notebook
- `docs/DOCUMENTATION_STANDARDS.md` — per-module docstring + README schema

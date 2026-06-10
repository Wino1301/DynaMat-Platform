# Lattice Configuration Runs — GUI Input Notes

Working scratch for planned lattice specimen configuration runs, to be entered into
the GUI later. Each run records the `SPECIMEN_NAME` plus the full `LatticeConfig` as
specified, including the derived (`->`) values for cross-check against the GUI's own
computed fields.

---

## Run 1 — gyroid cylinder, 12 mm dia × 50 mm tall, 33% porosity

**SPECIMEN_NAME:** `gyroid_cyl_N50_12mmDiam_50mmTall_33pctPorosity`

**LatticeConfig (gyroid):**

| Field | Value |
|---|---|
| `cell_lengths_mm` | (2.0, 2.0, 2.0) |
| `voxel_size_mm` | 0.05 |
| `specimen_size_mm` | (12.0, 12.0, 50.0) |
| `cylinder_radius_mm` | 6.0 |
| `outer_ring_thickness_mm` | 0.3  (-> 6 voxels) |
| `ring_extension_mm` | 1.0 per side  (-> 20 voxels per side) |

**Derived:**

| Field | Value | Check |
|---|---|---|
| `resolution_per_axis` | (40, 40, 40) | 2.0 / 0.05 |
| `n_cells` | (6, 6, 24) | lattice_region / cell_length (z uses 48 mm) |
| `voxel_to_mm` | (0.05, 0.05, 0.05) | = voxel_size |
| `build_shape_voxels` | (240, 240, 960) | n_cells × resolution |
| `lattice_region_mm` | (12.0, 12.0, 48.0) | z = 50 − 2×1.0 ring ext |
| `target_shape_voxels` | (240, 240, 1000) | specimen_size / voxel (z uses full 50 mm) |

**Notes:**
- z-axis: build region is 960 voxels (48 mm lattice), padded to 1000 voxels (50 mm)
  total by the 20-voxel ring extension on each end → 960 + 2×20 = 1000.
- 33% porosity is in the specimen name only; not an explicit `LatticeConfig` field here.

---

## Run 2 — gyroid cylinder, 12 mm dia × 50 mm tall, 66% SS316

**SPECIMEN_NAME:** `gyroid_cyl_N50_12mmDiam_50mmTall_66pctSS316`

**LatticeConfig (gyroid):** identical to Run 1 — all fields and derived values match.

| Field | Value |
|---|---|
| `cell_lengths_mm` | (2.0, 2.0, 2.0) |
| `voxel_size_mm` | 0.05 |
| `specimen_size_mm` | (12.0, 12.0, 50.0) |
| `cylinder_radius_mm` | 6.0 |
| `outer_ring_thickness_mm` | 0.3  (-> 6 voxels) |
| `ring_extension_mm` | 1.0 per side  (-> 20 voxels per side) |
| `resolution_per_axis` | (40, 40, 40) |
| `n_cells` | (6, 6, 24) |
| `voxel_to_mm` | (0.05, 0.05, 0.05) |
| `build_shape_voxels` | (240, 240, 960) |
| `lattice_region_mm` | (12.0, 12.0, 48.0) |
| `target_shape_voxels` | (240, 240, 1000) |

**Notes:**
- Same geometry as Run 1; only `SPECIMEN_NAME` differs. Naming flips perspective:
  Run 1 = 33% porosity, Run 2 = 66% SS316 (solid fraction). 67% solid ≈ 66% material.
- Material (SS316) is in the name only; not an explicit `LatticeConfig` field.

---

## Run 3 — monoclinic_p cylinder, 12 mm dia × 50 mm tall, β=60, 33% SS316

**SPECIMEN_NAME:** `monoclinic_cyl_N50_12mmDiam_50mmTall_beta60_33pctSS316`

**LatticeConfig (monoclinic_p):**

| Field | Value |
|---|---|
| `cell_lengths_mm` | (1.5, 1.5, 1.5) |
| `voxel_size_mm` | 0.05 |
| `specimen_size_mm` | (12.0, 12.0, 50.0) |
| `cylinder_radius_mm` | 6.0 |
| `outer_ring_thickness_mm` | 0.3  (-> 6 voxels) |
| `ring_extension_mm` | 1.0 per side  (-> 20 voxels per side) |
| **Strut-specific** | |
| `rod_thickness_fraction` | 0.38 |
| `node_radius_fraction` | 0.0 |
| `interface_depth_mm` | 0.0 |
| `strut_rasterizer` | `"cylinder_sdf"` |
| **Crystal transforms** (applied during step 3 voxelization) | |
| `beta_deg` | 60.0 |
| `orientation_hkl` | (0, 0, 1)   *(alt: None — commented out)* |
| `origin_offset_frac` | (0.0, 0.0, 0.0) |

**Derived:**

| Field | Value | Check |
|---|---|---|
| `resolution_per_axis` | (30, 30, 30) | 1.5 / 0.05 |
| `n_cells` | (8, 8, 32) | lattice_region / cell_length (z uses 48 mm) |
| `voxel_to_mm` | (0.05, 0.05, 0.05) | = voxel_size |
| `build_shape_voxels` | (240, 240, 960) | n_cells × resolution |
| `lattice_region_mm` | (12.0, 12.0, 48.0) | z = 50 − 2×1.0 ring ext |
| `target_shape_voxels` | (240, 240, 1000) | specimen_size / voxel (z uses full 50 mm) |

**Notes:**
- Smaller cell (1.5 mm vs Run 1/2's 2.0 mm) → 30 voxels/cell, 8×8×32 cells.
  build/target voxel shapes still land at (240,240,960)/(240,240,1000), same as Run 1/2.
- `beta_deg=60.0`, `orientation_hkl=(0,0,1)` (single-tilt; `None` alternative commented
  out in the notebook). Per the orientation reference (`project_lattice_orientation_geometry.md`):
  `(0,0,1)` ≡ `None` → c-axis tilts at **90° − β = 30° from Z**, a/b horizontal, b always ⊥ Z.
  `origin_offset_frac=(0,0,0)` → no axial centering shift (recompute per-height if a
  midplane node / symmetric end gap is needed; this 50 mm-tall run does not set one).
- `strut_rasterizer="cylinder_sdf"`, `rod_thickness_fraction=0.38`, `node_radius_fraction=0.0`,
  `interface_depth_mm=0.0`.
- Material (SS316) + porosity (33%) are in the name only; not explicit config fields.

---

## Run 4 — monoclinic_p cylinder, 12 mm dia × 50 mm tall, β=60, 66% SS316

**SPECIMEN_NAME:** `monoclinic_cyl_N50_12mmDiam_50mmTall_beta60_66pctSS316`

**LatticeConfig (monoclinic_p):** identical to Run 3 — geometry, strut-specific, and
crystal-transform fields all match. Only `SPECIMEN_NAME` differs.

| Field | Value |
|---|---|
| `cell_lengths_mm` | (1.5, 1.5, 1.5) |
| `voxel_size_mm` | 0.05 |
| `specimen_size_mm` | (12.0, 12.0, 50.0) |
| `cylinder_radius_mm` | 6.0 |
| `outer_ring_thickness_mm` | 0.3  (-> 6 voxels) |
| `ring_extension_mm` | 1.0 per side  (-> 20 voxels per side) |
| `rod_thickness_fraction` | 0.38 |
| `node_radius_fraction` | 0.0 |
| `interface_depth_mm` | 0.0 |
| `strut_rasterizer` | `"cylinder_sdf"` |
| `beta_deg` | 60.0 |
| `orientation_hkl` | (0, 0, 1)   *(alt: None — commented out)* |
| `origin_offset_frac` | (0.0, 0.0, 0.0) |
| `resolution_per_axis` | (30, 30, 30) |
| `n_cells` | (8, 8, 32) |
| `build_shape_voxels` | (240, 240, 960) |
| `lattice_region_mm` | (12.0, 12.0, 48.0) |
| `target_shape_voxels` | (240, 240, 1000) |

**Notes:**
- **NAMING/SOLID-FRACTION DISCREPANCY — resolve before GUI entry:** Run 3 is named
  `33pctSS316` and Run 4 `66pctSS316`, but both use the SAME `rod_thickness_fraction=0.38`.
  Strut thickness fraction is what sets solid fraction, so two genuinely different
  fractions (33% vs 66%) cannot share rod=0.38. Two possibilities:
  - (a) Run 3 & Run 4 are the SAME specimen named two ways (porosity-view vs solid-view,
    like Run 1↔Run 2). Then 0.38 is correct for both, and Run 3's name likely should be
    `33pctPorosity` (33% porosity ≈ 67% ≈ 66% solid SS316).
  - (b) They are meant to be DIFFERENT solid fractions. Then `rod_thickness_fraction` must
    differ between the two runs — 0.38 can't be right for both.
- **RESOLVED by Run 5's inline comment `# mon 60 - 0.38, 0.6`:** interpretation (b) is
  correct. For β=60 monoclinic, rod=0.38 is the 33% run and **rod=0.6 is the 66% run**.
  So this Run 4 (`66pctSS316`) should use **`rod_thickness_fraction=0.6`**, not 0.38 —
  the 0.38 above is a likely copy-paste carryover from Run 3. Confirm and I'll correct it.
- All else identical to Run 3 (β=60, hkl=(0,0,1) → c-axis 30° from Z, cylinder_sdf, etc.).

---

## Run 5 — monoclinic_p cylinder, 12 mm dia × 50 mm tall, β=30, 33% SS316

**SPECIMEN_NAME:** `monoclinic_cyl_N50_12mmDiam_50mmTall_beta30_33pctSS316`

**LatticeConfig (monoclinic_p):**

| Field | Value |
|---|---|
| `topology_type` | `"monoclinic_p"` |
| `cell_lengths_mm` | (1.5, 1.5, 1.5) |
| `voxel_size_mm` | 0.05 |
| `specimen_size_mm` | (12.0, 12.0, 50.0) |
| **Strut-specific** | |
| `rod_thickness_fraction` | 0.30   *(comment: "mon 60 - 0.38, 0.6")* |
| `node_radius_fraction` | 0.0 |
| `interface_depth_mm` | 0.0 |
| `strut_rasterizer` | `"cylinder_sdf"` |
| **Crystal transforms** | |
| `beta_deg` | 30.0 |
| `orientation_hkl` | (0, 0, 1)   *(alt: None — commented out)* |
| `origin_offset_frac` | (0.0, 0.0, 0.0) |
| **Specimen shape + outer ring** | |
| `specimen_shape` | `"cylinder"` |
| `cylinder_radius_mm` | 6.0 |
| `add_outer_ring` | True |
| `outer_ring_thickness_mm` | 0.3  (-> 6 voxels) |
| `add_ring_extension` | True |
| `ring_extension_mm` | 1.0 per side  (-> 20 voxels per side) |

**Derived** (same geometry as Run 3 — cell 1.5 mm):

| Field | Value |
|---|---|
| `resolution_per_axis` | (30, 30, 30) |
| `n_cells` | (8, 8, 32) |
| `voxel_to_mm` | (0.05, 0.05, 0.05) |
| `build_shape_voxels` | (240, 240, 960) |
| `lattice_region_mm` | (12.0, 12.0, 48.0) |
| `target_shape_voxels` | (240, 240, 1000) |

**Notes:**
- β=**30** here (vs β=60 in Runs 3/4). Single-tilt hkl=(0,0,1) → c-axis at 90°−β =
  **60° from Z** (a/b horizontal, b always ⊥ Z). Lower β = steeper strut tilt.
- `rod_thickness_fraction=0.30` for the β=30 / 33% case. The inline comment "mon 60 -
  0.38, 0.6" documents the β=60 pair's rod values; the β=30 33% value (0.30) differs
  because the shear angle changes the strut-volume → solid-fraction relationship.
- Material (SS316) + porosity (33%) are in the name only; not explicit config fields.

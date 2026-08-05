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

---

## Run 6 — monoclinic_p cylinder, 10 mm dia × 48 mm tall, wide X-brace (60°), 33% SS316

**SPECIMEN_NAME:** `monoclinic_cyl_N50_10mmDiam_48mmTall_X60deg_33SS316`

**LatticeConfig (monoclinic_p):**

| Field | Value |
|---|---|
| `topology_type` | `"monoclinic_p"` |
| `cell_lengths_mm` | (1.5, 1.5, 1.5) |
| `voxel_size_mm` | 0.05 |
| `specimen_size_mm` | (10, 10, 48) |
| **Strut-specific** | |
| `rod_thickness_fraction` | 0.40   *(comment: "mon 60 - 0.38, 0.6  mon 30 - 0.30, 0.5")* |
| `node_radius_fraction` | 0.0 |
| `interface_depth_mm` | 0.0 |
| `strut_rasterizer` | `"cylinder_sdf"` |
| **Crystal transforms** | |
| `beta_deg` | 60.0 |
| `orientation_hkl` | (-1, 0, 1)   *(alt: None — commented out)* |
| `origin_offset_frac` | (0.167, 0.0, 0.0) |
| **Specimen shape + outer ring** | |
| `specimen_shape` | `"cylinder"` |
| `cylinder_radius_mm` | 5 |
| `add_outer_ring` | True |
| `outer_ring_thickness_mm` | 0.3  (-> 6 voxels) |
| `add_ring_extension` | True |
| `ring_extension_mm` | 1.0 per side  (-> 20 voxels per side) |

**Derived** (cell 1.5 mm, specimen 10×10×48):

| Field | Value | Check |
|---|---|---|
| `resolution_per_axis` | (30, 30, 30) | 1.5 / 0.05 |
| `n_cells` | (7, 7, 31) | lattice_region / cell_length (z uses 46 mm) |
| `voxel_to_mm` | (0.05, 0.05, 0.05) | = voxel_size |
| `build_shape_voxels` | (210, 210, 930) | n_cells × resolution |
| `lattice_region_mm` | (10, 10, 46) | z = 48 − 2×1.0 ring ext |
| `target_shape_voxels` | (200, 200, 960) | specimen_size / voxel (z uses full 48 mm) |

**Notes:**
- **Wide X-brace, 60° strut tilt.** `orientation_hkl=(-1,0,1)` (negative a → wide) with
  `origin_offset_frac=(0.167,0,0)` puts both a,c struts at 90°−β/2 = 60° from Z. Name
  renamed `X30deg → X60deg` to match (was originally mislabeled). The narrow X-brace (30°
  tilt) would instead be `orientation_hkl=(1,0,1)` with `origin_offset_frac=(0,0,0.205)`.
- First X-brace run (Runs 1-5 were TPMS / single-tilt). X-brace has **two** struts crossing
  per cell, so `rod_thickness_fraction` no longer maps to the single-tilt solid fractions —
  0.40 here is a first guess for 33%; expect to run-and-measure to hit the target.
- `origin_offset_frac=(0.167,0,0)` centers the wide-X node planes: step L·cos(60°)=0.75 mm,
  61 full steps over 46 mm = 45.75 mm → 0.125 mm gap/end → fa = 0.125/0.75 = 0.167.
- Material (SS316) + porosity (33%) are in the name only; not explicit config fields.

---

## Run 7 — monoclinic_p cylinder, 10 mm dia × 48 mm tall, wide X-brace (60°), 50% SS316

**SPECIMEN_NAME:** `monoclinic_cyl_N50_10mmDiam_48mmTall_X60deg_50SS316`

**LatticeConfig (monoclinic_p):** identical geometry + crystal transforms to Run 6 —
only `rod_thickness_fraction` differs (0.55 vs 0.40) and the name (50 vs 33 SS316).

| Field | Value |
|---|---|
| `topology_type` | `"monoclinic_p"` |
| `cell_lengths_mm` | (1.5, 1.5, 1.5) |
| `voxel_size_mm` | 0.05 |
| `specimen_size_mm` | (10, 10, 48) |
| **Strut-specific** | |
| `rod_thickness_fraction` | 0.55   *(comment: "mon 60 - 0.38, 0.6  mon 30 - 0.30, 0.5")* |
| `node_radius_fraction` | 0.0 |
| `interface_depth_mm` | 0.0 |
| `strut_rasterizer` | `"cylinder_sdf"` |
| **Crystal transforms** | |
| `beta_deg` | 60.0 |
| `orientation_hkl` | (-1, 0, 1)   *(alt: None — commented out)* |
| `origin_offset_frac` | (0.167, 0.0, 0.0) |
| **Specimen shape + outer ring** | |
| `specimen_shape` | `"cylinder"` |
| `cylinder_radius_mm` | 5 |
| `add_outer_ring` | True |
| `outer_ring_thickness_mm` | 0.3  (-> 6 voxels) |
| `add_ring_extension` | True |
| `ring_extension_mm` | 1.0 per side  (-> 20 voxels per side) |

**Derived** (identical to Run 6 — cell 1.5 mm, specimen 10×10×48):

| Field | Value |
|---|---|
| `resolution_per_axis` | (30, 30, 30) |
| `n_cells` | (7, 7, 31) |
| `voxel_to_mm` | (0.05, 0.05, 0.05) |
| `build_shape_voxels` | (210, 210, 930) |
| `lattice_region_mm` | (10, 10, 46) |
| `target_shape_voxels` | (200, 200, 960) |

**Notes:**
- **Wide X-brace, 60° strut tilt** — same orientation as Run 6. `origin_offset_frac=(0.167,0,0)`
  is unchanged and correct: centering depends only on geometry (cell, β, hkl, lattice-region
  height), all identical to Run 6. `rod_thickness_fraction` has no effect on centering.
- `rod_thickness_fraction=0.55` is the first guess for **50%** SS316. Two struts cross per
  cell in the X-brace, so this won't map to the single-tilt rod values — run-and-measure to
  confirm it lands near 50% solid.
- Material (SS316) + porosity (50%) are in the name only; not explicit config fields.

---

# AUG26 batch — 7 mm dia × 33 mm tall (Runs 8–17)

Ten specimens generated 2026-07-31 / 2026-08-01 into
`output/LatticesAUG26/AUG26_<Topology>_N50_7mmDiam_33mmTall_<Variant>_<NN>SS316/`.
Five topology variants × two infill levels. All solid fractions below are **measured**
from the voxel model over the lattice-region cylinder (`r <= 3.5 mm`), not estimated —
these are the first runs where the rod/thickness → fraction mapping was measured rather
than guessed. Exported STL bounding boxes verified at exactly 7.0 × 7.0 × 33.0 mm.

## Shared geometry — identical across all ten runs

| Field | Value |
|---|---|
| `voxel_size_mm` | 0.05 |
| `specimen_size_mm` | (7, 7, 33) |
| `cell_lengths_mm` | (2.0, 2.0, 2.0) |
| `specimen_shape` | `"cylinder"` |
| `cylinder_radius_mm` | 3.5 |
| `add_outer_ring` | True |
| `outer_ring_thickness_mm` | 0.3  (-> 6 voxels) |
| `add_ring_extension` | True |
| `ring_extension_mm` | 2.5 per side  (-> 50 voxels per side) |
| `origin_offset_frac` | (0.0, 0.0, 0.0)  — **zero for every run, see Findings** |

**Derived** (same for all ten — the 2.0 mm cell makes the monoclinic and gyroid grids agree):

| Field | Value | Check |
|---|---|---|
| `resolution_per_axis` | (40, 40, 40) | 2.0 / 0.05 |
| `n_cells` | (4, 4, 14) | lattice_region / cell_length |
| `voxel_to_mm` | (0.05, 0.05, 0.05) | = voxel_size |
| `build_shape_voxels` | (160, 160, 560) | n_cells × resolution |
| `lattice_region_mm` | (7.0, 7.0, 28.0) | z = 33 − 2×2.5 ring ext |
| `target_shape_voxels` | (140, 140, 660) | specimen_size / voxel |

## Run index

| Run | Variant | Topology / orientation | Infill knob | SS316 | End faces (bot/top) |
|---|---|---|---|---|---|
| 8  | `Gyroid_..._33SS316`  | gyroid | `thickness=0.5` | 33.65 % | 35.99 % / 35.53 % |
| 9  | `Gyroid_..._66SS316`  | gyroid | `thickness=-0.5` | 66.49 % | 64.42 % / 64.52 % |
| 10 | `..._Beta30_33SS316`  | monoclinic_p, β=30, hkl (0,0,1) | `rod=0.30` | 31.92 % | 53.89 % / 50.12 % |
| 11 | `..._Beta30_66SS316`  | monoclinic_p, β=30, hkl (0,0,1) | `rod=0.50` | 67.62 % | 77.20 % / 74.80 % |
| 12 | `..._Beta60_33SS316`  | monoclinic_p, β=60, hkl (0,0,1) | `rod=0.40` | 33.31 % | 62.14 % / 62.14 % |
| 13 | `..._Beta60_66SS316`  | monoclinic_p, β=60, hkl (0,0,1) | `rod=0.625` | 65.25 % | 86.47 % / 86.47 % |
| 14 | `..._XWide_33SS316`   | monoclinic_p, β=60, hkl (−1,0,1) | `rod=0.40` | 32.84 % | 26.14 % / 27.98 % |
| 15 | `..._XWide_66SS316`   | monoclinic_p, β=60, hkl (−1,0,1) | `rod=0.625` | 64.52 % | 46.86 % / 49.23 % |
| 16 | `..._XNarrow_33SS316` | monoclinic_p, β=60, hkl (1,0,1) | `rod=0.40` | 32.90 % | 39.31 % / 39.06 % |
| 17 | `..._XNarrow_66SS316` | monoclinic_p, β=60, hkl (1,0,1) | `rod=0.625` | 64.65 % | 66.12 % / 65.08 % |

Strut-topology runs (10–17) all share `node_radius_fraction=0.0`, `interface_depth_mm=0.0`,
`strut_rasterizer="cylinder_sdf"`. "End faces" is the phase-1 area fraction of the first and
last lattice slice inside the cylinder — the contact area available to bond to the end collars.

## Findings — read before specifying the next batch

### 1. TPMS `thickness` runs backwards, and 66 % needs a negative value
`TPMSTopology.assign_phases` sets phase 1 where `field > thickness`, so **raising `thickness`
shrinks SS316**. At 2.0 mm cells: −1.0 → 83.2 %, −0.5 → 66.5 %, 0.0 → 50.1 %, +0.5 → 33.7 %,
+1.0 → 16.9 %. Runs 8/9 are an exact complementary pair at ∓0.5. `thickness=1.0` is *not*
the 66 % config — it is the 17 % one.

### 2. `origin_offset_frac` must be (0,0,0) here — the Run 6/7 recipe does not transfer
A nonzero offset changes the build-grid registration and the center-crop, which breaks the
Z-commensurability that offset 0 gives for free. Measured at this geometry: wide X drops from
93.4 % → 81.7 % end-face agreement at the Run 6 value 0.167; narrow X collapses to 57 % at
0.205. The Run 6 offsets were derived for a 46 mm lattice region at 1.5 mm cells and are
specific to that height.

### 3. `orientation_hkl=(0,0,1)` is a no-op, identical to `None`
The (001) plane normal is already along Z for a unique-axis-b monoclinic cell, so
`orientation_rotation` returns the identity — verified bitwise (0 of 10,976,000 voxels differ).
The tilt comes from β alone: c sits at 90° − β from Z. Confirms the note in
`project_lattice_orientation_geometry.md`.

### 4. Rod anchors from the 1.5 mm-cell runs do not carry to 2.0 mm cells
The old `mon 60 - 0.38, 0.6 / mon 30 - 0.30, 0.5` comment undershoots at 2.0 mm cells in a
7 mm cylinder: 0.38 → 30.5 %, 0.6 → 61.4 %. Corrected anchors for **2.0 mm cells, 7 mm dia**:

| Variant | 33 % | 66 % |
|---|---|---|
| single-tilt β=30 | 0.30 (31.9 %) | 0.50 (67.6 %) |
| single-tilt β=60 | 0.40 (33.3 %) | 0.625 (65.3 %) |
| wide X (−1,0,1)  | 0.40 (32.8 %) | 0.625 (64.5 %) |
| narrow X (1,0,1) | 0.40 (32.9 %) | 0.625 (64.7 %) |

`rod_thickness_fraction` is quantised to 1/40 (= 0.025) at this cell/voxel ratio — the values
above are the closest reachable, and intermediate fractions round to the same voxel diameter.

### 5. End-face matching depends on Z-commensurability, and 2.5 mm suits β=60 but not β=30
The lattice's pure-Z repeat distance decides whether the two end faces land on the same phase:

| Variant | node step in Z | pure-Z period | 28.0 mm region | verdict at `ring_ext=2.5` |
|---|---|---|---|---|
| β=60 single-tilt | 1.7321 mm | 3.4641 mm | 16.17 steps | **bitwise identical faces (xor = 0)** |
| wide X | 2.0000 mm | 2.0000 mm | 14.000 periods | commensurate, artifact-limited |
| narrow X | 1.7321 mm | 3.4641 mm | 8.083 periods | 99.4 % — steep struts, insensitive |
| β=30 single-tilt | 1.0000 mm | 2.0000 mm | 28.000 periods | matched but lands **mid-strut** |

Runs 10/11 (β=30) are the weak case: the faces agree, but at `ring_ext=2.5` they sit
mid-strut, giving only ~13 % contact at `rod=0.30`. `ring_extension_mm=1.5` (30 node steps)
would put them on node planes at ~54 % contact — at the cost of a 30 mm lattice region
instead of 28 mm, breaking uniformity with the rest of the batch. Kept at 2.5 for a common
collar; revisit if collar debonding shows up in testing.

### 6. Measuring end-face agreement — control for the one-voxel artifact
Comparing slice `[0]` against slice `[-1]` compares voxel *centers* 27.95 mm apart, not the
28.00 mm physical face separation, so a perfectly commensurate design still scores below
100 %. Compare `IoU(slice0, slice-1)` against the baseline `IoU(slice0, slice1)`: when they
are equal the mismatch is entirely sampling and the physical faces match. Every AUG26 strut
run at offset 0 satisfies this.

### 7. Contact area ranks narrow X > β=60 > wide X
At matched infill the end-face contact differs sharply — narrow X 39 %, wide X 26 % at 33 %
infill. Wide X's phase-0 plane happens to fall mid-strut and cannot be shifted without an
offset that breaks finding 2. If wide-X collar bonding fails in the print,
`ring_extension_mm=2.7` raises it to ~33 % at the cost of dropping agreement to 90 %.

---

# Infiltration-driven design — BCC candidate (2026-08-01)

Not yet generated. Recorded from the parameter search that followed the AUG26 batch,
when infiltration (not stiffness or fraction) became the binding constraint.

## Context — what actually constrains these specimens

Printed rods are **turned down to 0.25 in (6.35 mm)** for the infiltration process, which
removes the outer ring entirely. Consequences for how these designs get evaluated:

- **End-face / collar contact and the `IoU` commensurability checks are irrelevant here.**
  Those matter for the as-printed part; the turned part keeps only `r <= 3.175 mm`.
- The metric that *does* matter is the **throat diameter**: the largest sphere that can
  traverse the A356 (phase 2 + void) network end-to-end within `r <= 3.175 mm`. Measured
  by Euclidean distance transform + axial percolation bisection on `{EDT >= r}`.
- Fractions below are quoted over the **turned core**, not the full 7 mm cylinder.

## Throat baselines

| Design | SS316 | throat |
|---|---|---|
| `monoclinic_p` β=60 rod 0.40 (Run 12) | 33.31 % | 1.166 mm |
| `gyroid` thickness 0.5 (Run 8) | 33.65 % | 1.039 mm |
| `monoclinic_c` β=60 rod 0.27, cell 2.0 | 34.06 % | 0.300 mm |

`monoclinic_c` chokes the melt path to 3–4× narrower than anything in the AUG26 batch at
matched infill — its 21-edge cell splits the same material into more, thinner struts, which
subdivides the void space rather than shrinking it.

## BCC is a TPMS, not a strut cell

`bcc` lives in `TPMS_TYPES` and routes to `TPMSTopology` — it is an implicit-surface
approximation of body-centred-cubic symmetry, **not** a node-and-edge strut lattice. Phase
assignment is the TPMS rule (`field > thickness` -> phase 1), so it is tuned with
`thickness`, not `rod_thickness_fraction`. Surface function (`topologies/tpms.py::_bcc`):

```
f(x,y,z) = sin(x)sin(y)sin(z)
         + sin(x)cos(y)cos(z)
         + cos(x)sin(y)cos(z)
         + cos(x)cos(y)sin(z)
```

with `x = 2*pi*u`, `y = 2*pi*v`, `z = 2*pi*w` for fractional cell coordinates `(u,v,w)` —
i.e. period `2*pi` per unit cell. The cyclic sum of one sine and two cosines, plus the
triple-sine term, produces the BCC-style symmetry. For comparison, the other three:

```
gyroid    : sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x)
schwarz_p : cos(x) + cos(y) + cos(z)
fcc       : 2[cos(x)cos(y) + cos(y)cos(z) + cos(z)cos(x)]
            - [cos(2x) + cos(2y) + cos(2z)]
```

## Calibrated BCC config — throat ~1.0 mm

7 × 7 × 33 mm, `voxel_size_mm=0.05`, `cylinder_radius_mm=3.5`, `outer_ring_thickness_mm=0.3`,
`ring_extension_mm=2.5`, `origin_offset_frac=(0,0,0)`.

| `cell_lengths_mm` | `thickness` | SS316 | throat | cells across 0.25 in |
|---|---|---|---|---|
| 2.20 | 0.45 | 31.52 % | 0.911 mm | 2.89 |
| **2.40** | **0.45** | **31.71 %** | **1.020 mm** | 2.65 |
| 2.50 | 0.45 | 31.67 % | 1.063 mm | 2.54 |
| 2.60 | 0.45 | 31.61 % | 1.100 mm | 2.44 |
| 2.40 | 0.55 | 27.51 % | 1.063 mm | 2.65 |

**Pick: `cell_lengths_mm=(2.4, 2.4, 2.4)`, `thickness=0.45`.** 2.4/0.05 = 48 voxels per
cell exactly.

### Two scaling laws that make BCC easy to tune

1. **SS316 fraction is cell-invariant at fixed `thickness`** — 31.5–31.7 % across cells
   2.2–2.6, and 35.52 % (cell 2.0) vs 35.54 % (cell 2.2) at thickness 0.35.
2. **Throat is linear in cell size** — `throat ~= 0.423 * cell` at thickness 0.45; all four
   points fit within 3 %. Solving for exactly 1.000 mm gives cell 2.364; 2.40 was chosen
   for the integer voxel count and a small overshoot.

So `thickness` sets the fraction and `cell_lengths_mm` sets the throat, near-independently.
Thickness sweep at cell 2.0 for reference: 0.25 -> 40.0 %, 0.35 -> 35.5 %, 0.45 -> 32.1 %,
0.0 -> 50.0 %, −0.5 -> 71.1 %. A 66 % partner needs `thickness ~= -0.36` (interpolated,
**not measured** — confirm before printing), and its throat will be far below 1.0 mm since
thicker walls constrict the melt path; re-run the search if a 66 % variant is needed.

## Negative result — monoclinic_c cannot reach a 1.0 mm throat

Searched cell 2.5–3.5 × rod 0.12–0.20:

| cell | rod | SS316 | throat | cells across |
|---|---|---|---|---|
| 2.50 | 0.12 | 7.46 % | 0.781 mm | 2.54 |
| 3.00 | 0.12 | 7.09 % | 0.922 mm | 2.12 |
| 3.50 | 0.12 | 7.35 % | 1.100 mm | 1.81 |
| 3.50 | 0.20 | 20.22 % | 0.800 mm | 1.81 |

The only combination clearing 1.0 mm sits at **7.35 % SS316 with 1.81 cells across** — a
sparse skeleton, not a lattice specimen. At 33 % infill throat scales as ~`0.15 * cell`, so
1.0 mm would need a ~6.7 mm cell inside a 6.35 mm part: under one cell across. Cell size and
rod fraction trade along a curve that never passes through (throat 1.0, SS316 ~33 %).

If the C-centred connectivity is wanted as a scientific variable, the route is to **thin the
edge list** rather than scale the cell: `_monoclinic_c_cell()` adds 9 edges over the
primitive cell (8 diagonals to the two face-centre nodes + the (8,9) vertical strut).
Dropping the vertical strut or half the diagonals would land between `monoclinic_p`
(12 edges, 1.166 mm) and `monoclinic_c` (21 edges, 0.300 mm), making connectivity an
independent knob. Needs a new `UNIT_CELLS` entry — e.g. `monoclinic_c_open`.

## Interference: interface porosity is NOT an infiltration lever

Tested on monoclinic_c cell 2.0 rod 0.27. At `interface_fraction=1.0` it is bit-for-bit
equivalent to thinning the struts (24.81 % / 0.400 mm — identical to plain rod 0.22). At
`interface_fraction=0.5` it costs 4.6 points of SS316 and moves the throat **not at all**
(0.300 mm), because random partial removal leaves the tightest constriction intact and the
throat is set by that constriction. Useful for seeding debond/damage sites; useless for
opening melt paths.

## BUG — interface porosity is broken for all strut topologies

`StrutTopology.get_interface_mask` (`topologies/strut.py:766`) re-voxelizes at
`config.n_cells * config.resolution_per_axis` (**build** shape) while
`VoxelGridBuilder.build()` center-crops phases to `config.lattice_region_voxels`.
`PorosityInjector._inject_voids` then indexes the cropped grid with build-shape indices:

```
IndexError: index 159 is out of bounds for axis 0 with size 140
```

Fires for any config where the build box exceeds the lattice region — i.e. every cylindrical
specimen. Consistent with `PorosityConfig` never having been exercised in any run.
`TPMSTopology.get_interface_mask` derives its mask from the passed `raw_field`, which *is*
cropped, so it should be unaffected (not exercised — unverified). Fix is one
`compute_crop_slices` call before returning the mask. **Not yet fixed.**

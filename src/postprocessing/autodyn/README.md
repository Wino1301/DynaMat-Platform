# Autodyn Binary Post-Processing

Reverse-engineered exporters for Autodyn FEA simulation output files. None of these formats are documented by Ansys; each script in `exploration/` is one experiment in cracking the layout. The `exporters/` directory holds the canonical "winner" per format.

Located at `src/postprocessing/autodyn/`. **Not** part of the installable `dynamat` package — sits at `src/postprocessing/` (a sibling of `src/dynamat/`), since these are FEA-post-processing tools rather than core platform code. Promote individual exporters into `src/dynamat/...` if/when they need ontology bindings or proper test coverage.

## Formats targeted

| Format | What it is | Layout |
|---|---|---|
| `.adf` | Field Output (per-cycle snapshot) | Labeled blocks (`GEOMETRY`, `PRESSURE`); cycle-0 self-describes the mesh via the GEOMETRY block; subsequent cycles reuse the mesh implicitly. Zlib chunks of f64 cell-centered values. |
| `.adres` | Cycle snapshot, full specimen | Flat zlib chunks of exactly 1,000,000 f32 values each. Coordinate chunks identified by value range (X/Y in [-6.5, +6.5], Z in [-0.1, +1.4]). |
| `.ad` | Restart file — full simulation state | FORTRAN unformatted records `[len][payload][len]` (big-endian). Sparse AME (Active Mesh Element) chunks with `~2e+11` sentinel for inactive slots. |
| `.slb_eulerianme` | State library, Eulerian multi-material | Buffer-aligned chunks (262×262×32 padded layout); inactive cells use sentinel `~1e+11`. **No production exporter yet** — see `exploration/probe_volfrac3.py` for the latest layout discovery. |

The canonical mesh for these runs (per the project's `.prt` files):

- Eulerian: `261 × 261 × 31` nodes → `260 × 260 × 30` cells = 2,028,000 cells
- CuFlyer: `101 × 101 × 11` nodes → `100 × 100 × 10` cells = 100,000 cells
- Origin `(-6.5, -6.5, -0.1)` mm, spacing `0.05` mm, units mm-kg-ms ⇒ pressure in GPa, velocity in m/s

## Directory layout

```
autodyn/
├── exporters/          3 canonical exporters — one per working format
├── helpers/            5 verification + visualization scripts
├── exploration/        25 reverse-engineering scripts (scans / probes / parsers / analyzers)
├── obsolete/           6 superseded earlier iterations
├── notebooks/          companion Jupyter notebook
└── outputs/            artifacts produced by these scripts (.png, .npz, .csv, .txt)
```

## Canonical exporters (`exporters/`)

| Script | Format | Output |
|---|---|---|
| `export_pressure_vti.py` | `.adf` → VTI/VTR + PVD | Time-series ParaView dataset, pressure + active mask |
| `export_adres_vti.py` | `.adres` → VTI | Single-cycle ParaView ImageData, full Eulerian grid |
| `export_ad_vti_v3.py` | `.ad` → VTI | Tracker-snap-to-grid on regular 0.05 mm Eulerian grid, active mask |

The `.adf` canonical exporter is also documented in `~/.claude/projects/D--DynaMat-Platform/memory/reference_autodyn_adf_format.md`.

## Verification helpers (`helpers/`)

- `verify_ad_vti.py` — slice sanity check of the multi-variable VTI from `export_ad_*`
- `reconstruct_ad_field.py` — scatter-plot validation of the AME → spatial mapping
- `viz_pressure.py` — subprocess-isolated pressure visualizer (was crashing notebook kernels)
- `viz_pressure_3slices.py` — three-axis slice viewer for the 1M-cell pressure chunk
- `plot_pressure_slices.py` — quick midplane sanity plots before opening ParaView

## Exploration (`exploration/`)

The reverse-engineering history that produced the canonical exporters. Kept for design reference — when a future format change breaks the canonical exporters, these are the scaffolding to retrace.

Grouped by target-format prefix in the filename:

- **`.ad` (12 scripts)** — `analyze_ad_*`, `scan_ad_*`, `parse_ad_records.py`, `identify_ad_vars.py`, `dump_ame_index.py`, `find_*_coord*`, `find_spatial_index.py`, `force_f32_scan.py`, `test_ame_layout.py`
- **`.adres` (5)** — `parse_adres.py`, `scan_adres_*`, `extract_adres_coords.py`, `reconstruct_adres.py`
- **`.adf` (3)** — `parse_adf.py`, `parse_adf_geometry.py`, `extract_adf_pressure.py`
- **`.slb_eulerianme` (5)** — `sample_slb_chunk.py`, `extract_slb_state.py`, `diff_slb_states.py`, `probe_layout.py`, `probe_volfrac3.py`

## Obsolete (`obsolete/`)

Earlier iterations superseded by a later sibling. Kept until any downstream design doc / RE notes referencing them are resolved; can be deleted once cross-references are updated.

| Obsolete | Superseded by |
|---|---|
| `export_ad_full.py` | `exporters/export_ad_vti_v3.py` — same target, v3 adds grid-snap + active mask |
| `export_ad_vtu.py` | `exporters/export_ad_vti_v3.py` — VTU detour, abandoned |
| `export_ad_vtu_v2.py` | `exporters/export_ad_vti_v3.py` |
| `decode_adres.py` | `exporters/export_adres_vti.py` |
| `probe_volfrac.py` | `exploration/probe_volfrac3.py` |
| `probe_volfrac2.py` | `exploration/probe_volfrac3.py` |

## Outputs (`outputs/`)

Artifacts produced by the scripts during reverse-engineering. Includes `PRESSURE_cycle125_*.png` (pressure-field slices at various aspect ratios), `pressure_data.npz` (cached field), `chunk_stats.csv` (output of `parse_adres.py`), `ad_base_analysis.txt` (output of `analyze_ad_base.py`), `adres_cycle125_verify.png`, and one monoclinic-lattice verification PNG.

## Suggested next steps

1. **Promote the 3 canonical exporters into `src/dynamat/postprocessing/` or similar** alongside a proper module README — parallel to `src/dynamat/lattice_generation/io/`. The exporters would gain ontology bindings for simulation outputs + test coverage.
2. **Build a `.slb_eulerianme` exporter** — the only format that didn't reach a winning exporter. `exploration/probe_volfrac3.py` documented the `(262, 262, 32)` C-order layout; the next step is a VolFrac VTI writer.
3. **Document `.adres`, `.ad`, `.slb` formats** in their own memory references — only `.adf` has one today (`reference_autodyn_adf_format.md`).
4. **Delete `obsolete/`** once you're confident no design docs or external notes reference those scripts.

## Related

- `../../../notebooks/lattice/Lattice_Pipeline_Run.ipynb` — the lattice-generation pipeline that produces the specimens these Autodyn runs simulate
- `../../../notebooks/lattice/Lattice_Generation.ipynb`, `Lattice_Orientation_Exploration.ipynb` — sibling lattice notebooks
- `~/.claude/projects/D--DynaMat-Platform/memory/reference_autodyn_adf_format.md` — the only memory entry currently documenting one of these formats

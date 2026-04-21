"""Benchmark mesh-decimation modes across a standard structure set.

Generates three reference lattices (smooth TPMS, flat-faced strut, sheared
strut) at a moderate resolution and exports each as STL under four modes:

    raw                  : step_size=1, simplify=None
    step=2               : step_size=2, simplify=None
    simplify=0.3         : step_size=1, simplify=0.3
    step=2 + simplify=0.3: step_size=2, simplify=0.3

Reports face count, vertex count, STL file size, and wall time per mode
per phase. Requires ``fast-simplification`` or ``open3d`` installed; if
neither is available, the ``simplify`` rows will fall back to raw output
with a warning.

Run
---
    python tools/bench_mesh_decimation.py
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dynamat.lattice_generation import (  # noqa: E402
    LatticeConfig,
    MeshExporter,
    SpecimenClipper,
    VoxelGridBuilder,
    VoxelResult,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("bench_mesh")


@dataclass
class Structure:
    name: str
    config: LatticeConfig


def _make_structures() -> List[Structure]:
    # Moderate resolution: ~80-100 voxels/axis for fast iteration but
    # enough surface detail that decimation gains are meaningful.
    return [
        Structure(
            name="gyroid",
            config=LatticeConfig(
                topology_type="gyroid",
                cell_lengths_mm=(1.0, 1.0, 1.0),
                voxel_size_mm=0.05,
                specimen_size_mm=(4.0, 4.0, 4.0),
                thickness=0.5,
                specimen_shape="block",
            ),
        ),
        Structure(
            name="simple_cubic",
            config=LatticeConfig(
                topology_type="simple_cubic",
                cell_lengths_mm=(1.0, 1.0, 1.0),
                voxel_size_mm=0.05,
                specimen_size_mm=(4.0, 4.0, 4.0),
                rod_thickness_fraction=0.25,
                strut_rasterizer="cylinder_sdf",
                specimen_shape="block",
            ),
        ),
        Structure(
            name="monoclinic_p_sheared",
            config=LatticeConfig(
                topology_type="monoclinic_p",
                cell_lengths_mm=(1.0, 1.0, 1.0),
                voxel_size_mm=0.05,
                specimen_size_mm=(4.0, 4.0, 4.0),
                rod_thickness_fraction=0.25,
                strut_rasterizer="cylinder_sdf",
                beta_deg=60.0,
                orientation_hkl=(-1, 0, 1),
                specimen_shape="block",
            ),
        ),
    ]


MODES: List[Tuple[str, int, Optional[float]]] = [
    ("raw",                   1, None),
    ("step=2",                2, None),
    ("simplify=0.3",          1, 0.3),
    ("step=2 + simplify=0.3", 2, 0.3),
]


def _build(struct: Structure) -> VoxelResult:
    builder = VoxelGridBuilder(struct.config)
    voxels = builder.build()
    voxels = SpecimenClipper(struct.config).clip(voxels)
    return voxels


def _measure(
    voxels: VoxelResult,
    out_dir: Path,
    mode_label: str,
    step_size: int,
    simplify: Optional[float],
) -> List[dict]:
    """Export under one mode and return per-phase stats."""
    import trimesh

    base = out_dir / f"{mode_label.replace(' ', '_').replace('=', '')}"
    t0 = time.perf_counter()
    paths = MeshExporter().export(
        voxels, base, fmt="stl",
        step_size=step_size, simplify=simplify,
    )
    elapsed = time.perf_counter() - t0

    rows = []
    for p in paths:
        mesh = trimesh.load(str(p), process=False)
        rows.append({
            "mode": mode_label,
            "phase": p.stem.rsplit("_", 1)[-1],
            "faces": len(mesh.faces),
            "verts": len(mesh.vertices),
            "size_kb": p.stat().st_size / 1024,
            "seconds": elapsed,
            "path": p,
        })
    return rows


def _format_table(rows: List[dict], baseline_label: str = "raw") -> str:
    """Render results as an aligned text table with % vs raw."""
    # Find raw baseline per phase for face-count ratios.
    baseline = {
        r["phase"]: r["faces"]
        for r in rows
        if r["mode"] == baseline_label
    }
    header = f"{'mode':24s}  {'phase':10s}  {'faces':>10s}  {'vs raw':>8s}  {'verts':>10s}  {'size KB':>10s}  {'seconds':>8s}"
    lines = [header, "-" * len(header)]
    for r in rows:
        base = baseline.get(r["phase"])
        ratio = (f"{r['faces'] / base:.2%}" if base else "-")
        lines.append(
            f"{r['mode']:24s}  {r['phase']:10s}  "
            f"{r['faces']:>10,}  {ratio:>8s}  "
            f"{r['verts']:>10,}  {r['size_kb']:>10,.1f}  {r['seconds']:>8.3f}"
        )
    return "\n".join(lines)


def main() -> int:
    structures = _make_structures()
    work_root = Path(tempfile.mkdtemp(prefix="bench_mesh_"))
    logger.info("work dir: %s", work_root)

    try:
        for s in structures:
            print(f"\n=== {s.name} ===")
            print(
                f"specimen={s.config.specimen_size_mm} mm, "
                f"voxel={s.config.voxel_size_mm} mm, "
                f"target_shape={s.config.target_shape_voxels}"
            )
            voxels = _build(s)
            print(
                f"voxels: {voxels.shape_voxels}, "
                f"phase1={voxels.phase1_count:,}, phase2={voxels.phase2_count:,}"
            )
            struct_dir = work_root / s.name
            struct_dir.mkdir(exist_ok=True)

            rows = []
            for label, step_size, simplify in MODES:
                mode_dir = struct_dir / label.replace(" ", "_").replace("=", "")
                mode_dir.mkdir(exist_ok=True)
                rows.extend(_measure(voxels, mode_dir, label, step_size, simplify))

            print(_format_table(rows))
    finally:
        # Keep output around for manual inspection? Clean up by default.
        shutil.rmtree(work_root, ignore_errors=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())

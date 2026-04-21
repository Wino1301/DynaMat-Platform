"""LatticeGenerator: end-to-end orchestrator for lattice generation.

Follows the JC-PINN Trainer pattern: __init__ captures config,
.generate() runs the full pipeline and returns an immutable result.
Each pipeline step is also usable standalone.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dynamat.lattice_generation.config import (
    ExportConfig,
    LatticeConfig,
    PorosityConfig,
)
from dynamat.lattice_generation.postprocessing import SpecimenClipper, SymmetryCropper
from dynamat.lattice_generation.voxelizer import VoxelGridBuilder, VoxelResult

logger = logging.getLogger(__name__)


@dataclass
class LatticeResult:
    """Immutable output of the full generation pipeline."""

    voxel_result: VoxelResult
    export_paths: Dict[str, List[Path]]
    config: LatticeConfig
    porosity_config: Optional[PorosityConfig]

    @property
    def shape_mm(self) -> Tuple[float, float, float]:
        return self.voxel_result.shape_mm

    @property
    def phases(self) -> np.ndarray:
        return self.voxel_result.phases

    def summary(self) -> str:
        lines = [self.voxel_result.summary()]
        if self.export_paths:
            lines.append("Exports:")
            for fmt, paths in self.export_paths.items():
                for p in paths:
                    lines.append(f"  [{fmt}] {p}")
        return "\n".join(lines)


class LatticeGenerator:
    """End-to-end lattice generation orchestrator.

    Usage
    -----
    One-shot generation::

        result = LatticeGenerator(config).generate()

    With porosity::

        result = LatticeGenerator(config, porosity=porosity_cfg).generate()

    With export::

        result = LatticeGenerator(config, export=export_cfg).generate()
    """

    def __init__(
        self,
        config: LatticeConfig,
        porosity: Optional[PorosityConfig] = None,
        export: Optional[ExportConfig] = None,
    ):
        self.config = config
        self.porosity_config = porosity
        self.export_config = export

    def generate(self) -> LatticeResult:
        """Run the full pipeline: voxelize -> porosity -> clip -> export."""
        # Step 1: Voxelize
        builder = VoxelGridBuilder(self.config)
        voxels = builder.build()

        # Step 2: Porosity (optional)
        if self.porosity_config is not None:
            from dynamat.lattice_generation.porosity import PorosityInjector

            injector = PorosityInjector(self.porosity_config)
            voxels = injector.inject(voxels, builder.topology)

        # Step 3: Post-processing
        clipper = SpecimenClipper(self.config)
        voxels = clipper.clip(voxels)

        # Step 4: Export (optional)
        paths: Dict[str, List[Path]] = {}
        if self.export_config is not None:
            paths = self._export(voxels)

        result = LatticeResult(
            voxel_result=voxels,
            export_paths=paths,
            config=self.config,
            porosity_config=self.porosity_config,
        )
        logger.info("Generation complete.\n%s", result.summary())
        return result

    def _export(self, voxels: VoxelResult) -> Dict[str, List[Path]]:
        """Run all requested export formats."""
        cfg = self.export_config
        output_dir = Path(cfg.output_dir)
        base = f"{cfg.project_name}_{cfg.specimen_name}"
        paths: Dict[str, List[Path]] = {}

        # Symmetry crop applies to every export format in this pass.
        if cfg.symmetry != "full":
            voxels = SymmetryCropper(cfg.symmetry).crop(voxels)

        for fmt in cfg.formats:
            if fmt == "kfile":
                from dynamat.lattice_generation.exporters.kfile import KFileExporter

                p = KFileExporter().export(
                    voxels,
                    output_dir / f"{base}.k",
                    phase_names=cfg.phase_names,
                )
                paths["kfile"] = [p]

            elif fmt in ("stl", "obj"):
                from dynamat.lattice_generation.exporters.mesh import MeshExporter

                ps = MeshExporter().export(
                    voxels,
                    output_dir / base,
                    fmt=fmt,
                    phase_names=cfg.phase_names,
                    step_size=cfg.mesh_step_size,
                    simplify=cfg.mesh_simplify,
                )
                paths[fmt] = ps

            elif fmt == "npz":
                from dynamat.lattice_generation.exporters.voxel_io import save_voxels

                p = save_voxels(voxels, output_dir / f"{base}.npz")
                paths["npz"] = [p]

            else:
                logger.warning("Unknown export format: %s", fmt)

        return paths

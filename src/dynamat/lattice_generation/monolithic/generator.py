"""
``MonolithicGenerator`` — end-to-end orchestrator for monolithic specimens.

Role
----
Sibling of :class:`LatticeGenerator` for single-material cast / AM
specimens. Same per-stage method shape (``build_voxels`` →
``inject_porosity`` → ``shape_specimen`` → ``apply_symmetry`` →
``export``) so notebooks / GUIs can drive either pipeline through the
same surface, with :meth:`generate` composing them.

Pipeline order
--------------
1. :meth:`build_voxels`    — :class:`MonolithicVoxelBuilder` produces
                              a dense phase-1 fill
2. :meth:`inject_porosity` — :class:`MonolithicPorosityInjector`
                              optional; bulk phase 1 only
3. :meth:`shape_specimen`  — :class:`MonolithicClipper` cylinder clip
                              (no ring features)
4. :meth:`apply_symmetry`  — reuses :class:`SymmetryCropper`
5. :meth:`export`          — reuses :class:`KFileExporter`,
                              :class:`MeshExporter`, :func:`save_voxels`

Differences from the lattice pipeline (matching ontology constraints):
- No topology evaluation or strut rasterizer
- No phase 2; ``raw_field`` is meaningless (phase-1 mask)
- No ring features (outer ring + ring extension) — forbidden by
  SHACL on :class:`dyn:MonolithicManufacturingInstance`
- Porosity is bulk phase 1 only — no interface, no phase 2 — the
  monolithic pipeline ignores any interface / phase-2 knobs the
  caller passes (the per-specimen instance class :class:`dyn:ModelInstance`
  is family-agnostic and accepts them permissively)

Ontology Terms
--------------
- :class:`dyn:MonolithicDesign` — design ttl bound to the orchestrator's
  ``config``
- :class:`dyn:MonolithicManufacturingInstance` (batch-level) +
  :class:`dyn:ModelInstance` (per-specimen, family-agnostic) — instance
  ttls written by the model writers
- :class:`dyn:ModelGenerationActivity` — wraps each invocation
  (writer-level, not generator-level)

Related Modules
---------------
- :mod:`dynamat.lattice_generation.generator` — sibling
  :class:`LatticeGenerator` for lattice designs
- :mod:`dynamat.lattice_generation.config.export` — reuses
  :class:`ExportConfig` unchanged
- :mod:`dynamat.lattice_generation.shaping.symmetry` — shared with
  the lattice pipeline
- :mod:`dynamat.lattice_generation.io` — shared I/O layer
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from dynamat.lattice_generation.config import ExportConfig
from dynamat.lattice_generation.monolithic.builder import MonolithicVoxelBuilder
from dynamat.lattice_generation.monolithic.clipper import MonolithicClipper
from dynamat.lattice_generation.monolithic.config import (
    MonolithicConfig,
    MonolithicPorosityConfig,
)
from dynamat.lattice_generation.monolithic.porosity import MonolithicPorosityInjector
from dynamat.lattice_generation.shaping import SymmetryCropper
from dynamat.lattice_generation.voxelization import VoxelResult

logger = logging.getLogger(__name__)


@dataclass
class MonolithicResult:
    """
    Immutable bundle returned by :meth:`MonolithicGenerator.generate`.

    Parallel to :class:`LatticeResult` for the monolithic pipeline.
    Carries the final :class:`VoxelResult`, on-disk artefact paths,
    and the originating configs for diagnostics + replays.

    Parameters
    ----------
    voxel_result : VoxelResult
        Final phase grid after every enabled pipeline stage.
    export_paths : dict[str, list[Path]]
        Per-format paths written by :meth:`MonolithicGenerator.export`.
        Empty when no :class:`ExportConfig` was supplied.
    config : MonolithicConfig
        Geometry config that produced this run.
    porosity_config : MonolithicPorosityConfig or None
        Porosity config used; ``None`` if porosity was disabled.
    """

    voxel_result: VoxelResult
    export_paths: dict[str, list[Path]]
    config: MonolithicConfig
    porosity_config: MonolithicPorosityConfig | None
    #: Per-format mesh stats from solid-element exporters (currently
    #: just ``"kfile"``).  Empty dict when no FEA-style mesh was
    #: emitted; see :class:`LatticeResult.export_stats`.
    export_stats: dict[str, list] = field(default_factory=dict)

    @property
    def shape_mm(self) -> tuple[float, float, float]:
        """Per-axis physical extent of the final phase grid in millimetres."""
        return self.voxel_result.shape_mm

    @property
    def phases(self) -> np.ndarray:
        """Final phase grid (uint8)."""
        return self.voxel_result.phases

    def summary(self) -> str:
        """
        Multi-line string describing the result + any written artefacts.

        Returns
        -------
        str
            The voxel summary, followed by one line per exported file.
        """
        lines = [self.voxel_result.summary()]
        if self.export_paths:
            lines.append("Exports:")
            for fmt, paths in self.export_paths.items():
                for p in paths:
                    lines.append(f"  [{fmt}] {p}")
        return "\n".join(lines)


class MonolithicGenerator:
    """
    End-to-end orchestrator with per-stage entry points for monolithic specimens.

    Mirrors the :class:`LatticeGenerator` interface — same method
    names, same composition pattern — so the writer / GUI / notebook
    layers can dispatch on instance class without branching on
    pipeline shape.

    Parameters
    ----------
    config : MonolithicConfig
        Primary geometry configuration.
    porosity : MonolithicPorosityConfig, optional
        Enables :meth:`inject_porosity` when present. Keyword-only.
    export : ExportConfig, optional
        Enables :meth:`apply_symmetry` and :meth:`export` when present.
        Keyword-only. Reuses the existing :class:`ExportConfig` from
        the lattice pipeline.

    See Also
    --------
    MonolithicResult : value returned by :meth:`generate`.
    LatticeGenerator : sibling for lattice designs.

    Examples
    --------
    One-shot:

    >>> result = MonolithicGenerator(MonolithicConfig()).generate()

    Stage-by-stage:

    >>> gen = MonolithicGenerator(cfg, porosity=pcfg, export=ecfg)
    >>> voxels = gen.build_voxels()
    >>> voxels = gen.inject_porosity(voxels)
    >>> voxels = gen.shape_specimen(voxels)
    >>> voxels = gen.apply_symmetry(voxels)
    >>> paths = gen.export(voxels)
    """

    def __init__(
        self,
        config: MonolithicConfig,
        *,
        porosity: MonolithicPorosityConfig | None = None,
        export: ExportConfig | None = None,
    ):
        self.config = config
        self.porosity_config = porosity
        self.export_config = export

        self._builder = MonolithicVoxelBuilder(config)
        self._clipper = MonolithicClipper(config)
        self._injector: MonolithicPorosityInjector | None = (
            MonolithicPorosityInjector(porosity) if porosity is not None else None
        )

        # Per-format mesh stats collected during :meth:`export`.  See
        # :class:`LatticeGenerator` for the rationale.
        self._last_export_stats: dict[str, list] = {}

    # ------------------------------------------------------------------
    # Per-stage entry points
    # ------------------------------------------------------------------

    def build_voxels(self) -> VoxelResult:
        """
        Stage 1 — uniform-fill phase-1 grid at ``target_shape_voxels``.

        Returns
        -------
        VoxelResult
            A dense phase-1 grid sized from the config.
        """
        return self._builder.build()

    def inject_porosity(self, voxels: VoxelResult) -> VoxelResult:
        """
        Stage 2 (optional) — bulk-phase-1 porosity injection.

        Parameters
        ----------
        voxels : VoxelResult
            The dense grid from :meth:`build_voxels`.

        Returns
        -------
        VoxelResult
            A new grid with voids carved. The input is not mutated.

        Raises
        ------
        RuntimeError
            If the orchestrator was constructed without a
            ``porosity`` argument.
        """
        if self._injector is None:
            raise RuntimeError(
                "inject_porosity() requires MonolithicGenerator(..., porosity=...) "
                "at construction; got porosity=None."
            )
        return self._injector.inject(voxels)

    def shape_specimen(self, voxels: VoxelResult) -> VoxelResult:
        """
        Stage 3 — cylindrical clip (no ring features for monolithic).

        Parameters
        ----------
        voxels : VoxelResult
            Grid to clip.

        Returns
        -------
        VoxelResult
            The clipped grid, or the input unchanged for a block specimen.
        """
        return self._clipper.clip(voxels)

    def apply_symmetry(
        self,
        voxels: VoxelResult,
        *,
        mode: str | None = None,
    ) -> VoxelResult:
        """
        Stage 4a (optional) — symmetry crop. Reuses :class:`SymmetryCropper`.

        Parameters
        ----------
        voxels : VoxelResult
            Grid to crop, normally the shape-clipped output of
            :meth:`shape_specimen`.
        mode : str or None, keyword-only, optional
            Symmetry mode. ``None`` falls back to the orchestrator's
            ``ExportConfig.symmetry``.

        Returns
        -------
        VoxelResult
            The cropped grid.

        Raises
        ------
        RuntimeError
            If ``mode`` is ``None`` and no ``ExportConfig`` was
            supplied to the orchestrator.
        """
        if mode is None:
            if self.export_config is None:
                raise RuntimeError(
                    "apply_symmetry() needs either an explicit `mode=...` or "
                    "an ExportConfig on the orchestrator; got neither."
                )
            mode = self.export_config.symmetry
        return SymmetryCropper(mode).crop(voxels)

    def export(self, voxels: VoxelResult) -> dict[str, list[Path]]:
        """
        Stage 4b — write the configured output formats to disk.

        Same format dispatch as :meth:`LatticeGenerator.export`. For
        the mesh exporters, ``phase_names`` is overridden to
        ``(config.material_name, "")`` so only one phase emits.

        Parameters
        ----------
        voxels : VoxelResult
            The final grid, after every enabled pipeline stage.

        Returns
        -------
        dict of str to list of pathlib.Path
            Written paths keyed by format name. Mesh stats collected on
            the way are stashed for :class:`MonolithicResult`.

        Raises
        ------
        RuntimeError
            If the orchestrator was constructed without an
            ``export`` argument.
        """
        if self.export_config is None:
            raise RuntimeError(
                "export() requires MonolithicGenerator(..., export=...) at "
                "construction; got export=None."
            )

        cfg = self.export_config
        output_dir = Path(cfg.output_dir)
        base = f"{cfg.project_name}_{cfg.specimen_name}"
        paths: dict[str, list[Path]] = {}
        self._last_export_stats = {}

        # Override phase_names for monolithic — only phase 1 has material.
        phase_names = (self.config.material_name, "")
        # Pass the real (ro, e, pr) placeholder when the caller resolved it
        # from the specimen's material; else the exporter uses its generic
        # default. Monolithic grids emit a single phase, so one tuple suffices.
        materials = (
            [self.config.material_properties]
            if self.config.material_properties is not None
            else None
        )

        for fmt in cfg.formats:
            if fmt == "kfile":
                from dynamat.lattice_generation.io import KFileExporter

                p, stats = KFileExporter().export(
                    voxels,
                    output_dir / f"{base}.k",
                    phase_names=phase_names,
                    materials=materials,
                )
                paths["kfile"] = [p]
                self._last_export_stats["kfile"] = [stats]

            elif fmt in ("stl", "obj"):
                from dynamat.lattice_generation.io import MeshExporter

                ps = MeshExporter().export(
                    voxels,
                    output_dir / base,
                    fmt=fmt,
                    phase_names=phase_names,
                    step_size=cfg.mesh_step_size,
                    simplify=cfg.mesh_simplify,
                )
                paths[fmt] = ps

            elif fmt == "npz":
                from dynamat.lattice_generation.io import save_voxels

                p = save_voxels(voxels, output_dir / f"{base}.npz")
                paths["npz"] = [p]

            else:
                logger.warning("Unknown export format: %s", fmt)

        return paths

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------

    def generate(
        self,
        *,
        progress_callback: Callable[[str], None] | None = None,
    ) -> MonolithicResult:
        """
        Run the full pipeline by composing the per-stage methods.

        Parameters
        ----------
        progress_callback : callable, optional
            Invoked with a short human-readable label as each pipeline
            stage starts; see
            :meth:`LatticeGenerator.generate` for the contract.

        Returns
        -------
        MonolithicResult
            Bundles the final :class:`VoxelResult`, every written
            artefact path, and the originating configs.
        """
        def _emit(msg: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(msg)
                except Exception:
                    logger.warning("progress_callback raised; ignoring.", exc_info=True)

        _emit("Building voxels...")
        voxels = self.build_voxels()
        if self.porosity_config is not None:
            _emit("Injecting porosity...")
            voxels = self.inject_porosity(voxels)
        _emit("Shaping specimen...")
        voxels = self.shape_specimen(voxels)

        paths: dict[str, list[Path]] = {}
        if self.export_config is not None:
            _emit("Cropping symmetry...")
            voxels = self.apply_symmetry(voxels)
            _emit(f"Exporting ({', '.join(self.export_config.formats)})...")
            paths = self.export(voxels)

        result = MonolithicResult(
            voxel_result=voxels,
            export_paths=paths,
            config=self.config,
            porosity_config=self.porosity_config,
            export_stats=dict(self._last_export_stats),
        )
        logger.info("Monolithic generation complete.\n%s", result.summary())
        return result

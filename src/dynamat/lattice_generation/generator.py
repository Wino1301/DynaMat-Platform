"""
``LatticeGenerator`` — end-to-end orchestrator + per-stage entry points.

Role
----
Public face of the lattice-generation pipeline. Each behaviour-bearing
stage (voxelisation, porosity, shaping, symmetry, export) is exposed
as its own method on the orchestrator; :meth:`LatticeGenerator.generate`
composes them in the canonical order and returns an immutable
:class:`LatticeResult`. This split lets the notebook drive the
pipeline stage-by-stage (with intermediate visualisation between
stages) without re-implementing the orchestration logic, and gives
the eventual GUI a single entry point per stage.

Follows the PINN ``Trainer`` pattern: ``__init__`` captures the
configuration trio (``config``, ``porosity``, ``export``) and
pre-instantiates the stage classes that depend only on the base
config. Per-stage methods then drive those instances.

Pipeline order
--------------
1. :meth:`build_voxels`     — :class:`VoxelGridBuilder`
2. :meth:`inject_porosity`  — :class:`PorosityInjector` (optional)
3. :meth:`shape_specimen`   — :class:`SpecimenClipper`
4. :meth:`apply_symmetry`   — :class:`SymmetryCropper` (optional;
                              part of export, not the main pipeline)
5. :meth:`export`           — :class:`KFileExporter` /
                              :class:`MeshExporter` /
                              :func:`save_voxels` per format

Stages 4 and 5 only run if an :class:`ExportConfig` was supplied at
construction; stage 2 only runs if a :class:`PorosityConfig` was
supplied. The optional-stage guards live in :meth:`generate`, not in
the individual methods — calling :meth:`inject_porosity` or
:meth:`export` without the matching config raises ``RuntimeError``.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. The
orchestrator state ties together every ``dyn:hasLattice*`` field
across the three configs; the future ``dyn:LatticeRun`` (or similar)
class is a candidate for binding the :class:`LatticeResult` payload.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config` — input configs
- :mod:`dynamat.lattice_generation.voxelization`,
  :mod:`dynamat.lattice_generation.porosity`,
  :mod:`dynamat.lattice_generation.shaping`,
  :mod:`dynamat.lattice_generation.io` — per-stage subpackages
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from dynamat.lattice_generation.config import (
    ExportConfig,
    LatticeConfig,
    PorosityConfig,
)
from dynamat.lattice_generation.porosity import PorosityInjector
from dynamat.lattice_generation.shaping import SpecimenClipper, SymmetryCropper
from dynamat.lattice_generation.topologies import TopologyBase
from dynamat.lattice_generation.voxelization import VoxelGridBuilder, VoxelResult

logger = logging.getLogger(__name__)


@dataclass
class LatticeResult:
    """
    Immutable bundle returned by :meth:`LatticeGenerator.generate`.

    Carries the post-pipeline :class:`VoxelResult`, the on-disk
    artefact paths per export format, and the originating configs so
    diagnostics + replays don't need access to the orchestrator
    instance itself.

    Parameters
    ----------
    voxel_result : VoxelResult
        Final phase grid after every enabled pipeline stage. If an
        export with a non-``"full"`` ``symmetry`` mode ran, this is the
        cropped grid; otherwise it's the full-extent post-shape grid.
    export_paths : dict[str, list[Path]]
        Per-format paths written by :meth:`LatticeGenerator.export`.
        Empty dict when no :class:`ExportConfig` was supplied.
    config : LatticeConfig
        The geometry config that produced this run.
    porosity_config : PorosityConfig or None
        The porosity config used (``None`` if porosity was disabled
        for this run).

    Attributes
    ----------
    shape_mm : tuple[float, float, float]
        Convenience accessor for ``voxel_result.shape_mm``.
    phases : np.ndarray
        Convenience accessor for ``voxel_result.phases``.

    See Also
    --------
    LatticeGenerator.generate : the producer.
    VoxelResult : the underlying grid payload.
    """

    voxel_result: VoxelResult
    export_paths: dict[str, list[Path]]
    config: LatticeConfig
    porosity_config: PorosityConfig | None
    #: Per-format mesh stats from solid-element exporters (currently
    #: just ``"kfile"``).  Empty dict when no FEA-style mesh was
    #: emitted (e.g. STL / OBJ / NPZ only runs).  Indexed identically
    #: to :attr:`export_paths` so callers can zip the two together.
    export_stats: dict[str, list] = field(default_factory=dict)

    @property
    def shape_mm(self) -> tuple[float, float, float]:
        """Per-axis physical extent of the final phase grid in millimetres."""
        return self.voxel_result.shape_mm

    @property
    def phases(self) -> np.ndarray:
        """Final phase grid (``uint8``)."""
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


class LatticeGenerator:
    """
    End-to-end orchestrator with per-stage entry points.

    Each pipeline stage has a dedicated method so callers can drive
    the pipeline incrementally (notebook flow, future GUI) without
    re-implementing the composition. :meth:`generate` runs all
    enabled stages in sequence and returns a :class:`LatticeResult`.

    Parameters
    ----------
    config : LatticeConfig
        Primary geometry + topology configuration. Used to construct
        the topology, the voxel grid builder, and the specimen
        clipper at ``__init__`` time.
    porosity : PorosityConfig, optional
        Enables :meth:`inject_porosity` when present. Keyword-only.
    export : ExportConfig, optional
        Enables :meth:`apply_symmetry` and :meth:`export` when
        present. Keyword-only.

    Attributes
    ----------
    config : LatticeConfig
        Echo of the geometry input.
    porosity_config : PorosityConfig or None
        Echo of the porosity input.
    export_config : ExportConfig or None
        Echo of the export input.
    topology : TopologyBase
        The resolved topology instance shared with
        :class:`PorosityInjector` (for interface mask computation).

    See Also
    --------
    LatticeResult : the value returned by :meth:`generate`.
    VoxelGridBuilder, PorosityInjector, SpecimenClipper,
    SymmetryCropper : the underlying stage classes.

    Examples
    --------
    One-shot generation:

    >>> result = LatticeGenerator(config).generate()

    Stage-by-stage (notebook flow):

    >>> gen = LatticeGenerator(config, porosity=porosity_cfg, export=export_cfg)
    >>> voxels = gen.build_voxels()
    >>> voxels = gen.inject_porosity(voxels)
    >>> voxels = gen.shape_specimen(voxels)
    >>> voxels = gen.apply_symmetry(voxels)
    >>> paths = gen.export(voxels)
    """

    def __init__(
        self,
        config: LatticeConfig,
        *,
        porosity: PorosityConfig | None = None,
        export: ExportConfig | None = None,
    ):
        self.config = config
        self.porosity_config = porosity
        self.export_config = export

        # Pre-instantiate every stage class whose constructor only needs
        # a config we already hold. Stateless export writers and the
        # symmetry cropper (which takes a mode arg) are instantiated
        # on demand inside their stage methods.
        self._builder = VoxelGridBuilder(config)
        self._clipper = SpecimenClipper(config)
        self._injector: PorosityInjector | None = (
            PorosityInjector(porosity) if porosity is not None else None
        )

        # Per-format mesh stats collected during :meth:`export`.
        # Populated only for solid-element exporters (k-file).  Surfaced
        # on :class:`LatticeResult.export_stats` after :meth:`generate`
        # so the bundle writer can mint per-artifact FEAMeshDescriptors.
        self._last_export_stats: dict[str, list] = {}

    @property
    def topology(self) -> TopologyBase:
        """Resolved topology instance — shared with :class:`PorosityInjector`."""
        return self._builder.topology

    # ------------------------------------------------------------------
    # Per-stage entry points
    # ------------------------------------------------------------------

    def build_voxels(self) -> VoxelResult:
        """
        Stage 1 — evaluate the topology and assign phases.

        Returns
        -------
        VoxelResult
            Phase grid of shape ``config.lattice_region_voxels``
            (ring extension not yet applied).
        """
        return self._builder.build()

    def inject_porosity(self, voxels: VoxelResult) -> VoxelResult:
        """
        Stage 2 (optional) — carve interface + bulk porosity.

        Parameters
        ----------
        voxels : VoxelResult
            Output of :meth:`build_voxels`.

        Returns
        -------
        VoxelResult
            New result with void voxels carved per the configured
            :class:`PorosityConfig`.

        Raises
        ------
        RuntimeError
            If the orchestrator was constructed without a
            ``porosity`` argument.
        """
        if self._injector is None:
            raise RuntimeError(
                "inject_porosity() requires LatticeGenerator(..., porosity=...) "
                "at construction; got porosity=None."
            )
        return self._injector.inject(voxels, self.topology)

    def shape_specimen(self, voxels: VoxelResult) -> VoxelResult:
        """
        Stage 3 — apply cylindrical clip + outer ring + ring extension.

        Parameters
        ----------
        voxels : VoxelResult
            Output of :meth:`build_voxels` (or
            :meth:`inject_porosity` when porosity is enabled).

        Returns
        -------
        VoxelResult
            New result with shape ``config.target_shape_voxels``
            (the final voxel-grid size, after ring extension).
        """
        return self._clipper.clip(voxels)

    def apply_symmetry(
        self,
        voxels: VoxelResult,
        *,
        mode: str | None = None,
    ) -> VoxelResult:
        """
        Stage 4a (optional) — crop to a symmetry octant for FEA meshes.

        Parameters
        ----------
        voxels : VoxelResult
            Output of :meth:`shape_specimen`.
        mode : str, optional
            Symmetry mode override. Must be in
            :data:`VALID_SYMMETRY_MODES`. When ``None``, falls back to
            ``export_config.symmetry`` — which requires an
            ``ExportConfig`` to have been supplied at construction.

        Returns
        -------
        VoxelResult
            Cropped result. When ``mode`` resolves to ``"full"`` the
            input is returned unchanged.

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

        Iterates over ``export_config.formats`` and dispatches each
        entry to the appropriate writer. Unknown format names are
        logged at WARNING level and skipped.

        Parameters
        ----------
        voxels : VoxelResult
            Grid to export. Typically the output of
            :meth:`apply_symmetry`, but any post-shape grid works
            (the symmetry crop is its own stage, not bundled here).

        Returns
        -------
        dict[str, list[Path]]
            Per-format list of on-disk paths. ``"kfile"`` and
            ``"npz"`` produce one path; ``"stl"`` and ``"obj"``
            produce one per material phase.

        Raises
        ------
        RuntimeError
            If the orchestrator was constructed without an
            ``export`` argument.
        """
        if self.export_config is None:
            raise RuntimeError(
                "export() requires LatticeGenerator(..., export=...) at "
                "construction; got export=None."
            )

        cfg = self.export_config
        output_dir = Path(cfg.output_dir)
        base = f"{cfg.project_name}_{cfg.specimen_name}"
        paths: dict[str, list[Path]] = {}
        # Reset stats for this export() call so repeated invocations
        # don't accumulate stale entries.
        self._last_export_stats = {}

        for fmt in cfg.formats:
            if fmt == "kfile":
                from dynamat.lattice_generation.io import KFileExporter

                p, stats = KFileExporter().export(
                    voxels,
                    output_dir / f"{base}.k",
                    phase_names=cfg.phase_names,
                )
                paths["kfile"] = [p]
                self._last_export_stats["kfile"] = [stats]

            elif fmt in ("stl", "obj"):
                from dynamat.lattice_generation.io import MeshExporter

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
    ) -> LatticeResult:
        """
        Run the full pipeline by composing the per-stage methods.

        Equivalent to the explicit notebook flow but with no
        intermediate state exposed to the caller — use the per-stage
        methods (:meth:`build_voxels`, :meth:`inject_porosity`,
        :meth:`shape_specimen`, :meth:`apply_symmetry`, :meth:`export`)
        when you need to plot or inspect between stages.

        Parameters
        ----------
        progress_callback : callable, optional
            Invoked with a short human-readable label as each pipeline
            stage starts (``"Building voxels..."``,
            ``"Injecting porosity..."``, ``"Shaping specimen..."``,
            ``"Cropping symmetry..."``, ``"Exporting (kfile, npz)..."``).
            Called from whichever thread runs :meth:`generate` — GUI
            callers must marshal back to the main thread themselves
            (typically via a Qt signal).

        Returns
        -------
        LatticeResult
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

        result = LatticeResult(
            voxel_result=voxels,
            export_paths=paths,
            config=self.config,
            porosity_config=self.porosity_config,
            export_stats=dict(self._last_export_stats),
        )
        logger.info("Generation complete.\n%s", result.summary())
        return result

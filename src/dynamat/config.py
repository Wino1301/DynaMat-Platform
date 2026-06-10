"""
Central application configuration for paths, caches, and runtime toggles.

Role
----
Single source of truth for filesystem locations (project root, ontology
directory, user-data directories) and runtime toggles (plot backend, cache
gates, consensus thresholds) used across the platform. The class-level
attributes are read directly — no instantiation needed — and both ``Config``
and the pre-built ``config`` instance are exported for convenience.

User-data paths resolve through :mod:`platformdirs` so they land in the
OS-appropriate per-user location, while ontology + cache paths sit inside
the installed package tree.

Ontology Terms
--------------
None — this module is path/runtime configuration only. The actual ontology
namespace (``https://dynamat.utep.edu/ontology#``) is owned by
:class:`dynamat.ontology.namespace_manager.NamespaceManager`, not here.

Related Modules
---------------
- :mod:`dynamat.ontology.core.ontology_loader` — reads ``ONTOLOGY_DIR``
  and ``USER_INDIVIDUALS_DIR``
- :mod:`dynamat.ontology.qudt.qudt_manager` — reads ``QUDT_CACHE_DIR``
- :mod:`dynamat.ontology.consensus.consensus_runner` — reads
  ``MIN_CONSENSUS_TESTS``, ``ELASTIC_DIR``, ``SPECIMENS_DIR``
- :mod:`dynamat.gui.core.form_manager` — gated on ``USE_METADATA_CACHE``
- :mod:`dynamat.ontology.schema.gui_schema_builder` — gated on
  ``USE_SCHEMA_CACHE``
- :mod:`dynamat.gui.widgets.plotting.plot_widget_factory` — reads
  ``PLOT_BACKEND``
"""
from __future__ import annotations

from pathlib import Path

import platformdirs

from .__version__ import __version__ as DYNAMAT_APP_VERSION


class Config:
    """
    Application-wide paths, cache toggles, and consensus settings.

    All attributes are class-level constants. Read them directly off the
    class (``Config.SPECIMENS_DIR``) or off the module-level ``config``
    instance (``config.SPECIMENS_DIR``) — they resolve to the same value.

    Attributes
    ----------
    APP_NAME : str
        platformdirs application key.
    VERSION : str
        Re-exported from :mod:`dynamat.__version__`; also feeds platformdirs.
    PROJECT_ROOT : Path
        Repository root, three levels up from this file.
    ONTOLOGY_DIR : Path
        Installed-package ontology TTL tree at ``src/dynamat/ontology/``.
    QUDT_CACHE_DIR : Path
        On-disk cache for QUDT unit lookups, used by
        :class:`QUDTManager`.
    USER_DATA_ROOT, USER_DATA_DIR : Path
        Per-user OS-appropriate data location resolved via
        :mod:`platformdirs`. Contents survive across upgrades.
    SPECIMENS_DIR, ELASTIC_DIR, USER_INDIVIDUALS_DIR, CALIBRATION_DIR : Path
        Subdirectories under ``USER_DATA_DIR`` holding specimen TTLs,
        elastic-test artefacts, user-defined catalog individuals, and
        promoted strength-model calibration activities.
    RESTRICTED_DATA_DIR : Path
        Local-only sibling of ``USER_DATA_DIR`` for export-controlled
        material data.  Never synced, never a git repository.
    LATTICE_DESIGNS_DIR, BATCHES_DIR : Path
        Derived-artifact subdirectories under ``USER_DATA_DIR`` for
        geometry designs and manufacturing-batch model bundles.
    RESTRICTED_SPECIMENS_DIR, RESTRICTED_INDIVIDUALS_DIR, RESTRICTED_CALIBRATION_DIR, RESTRICTED_LATTICE_DESIGNS_DIR, RESTRICTED_BATCHES_DIR : Path
        Restricted twins of the specimen / individuals / calibration /
        design / batch subdirectories.  Writers route here when the
        governing material carries ``dyn:isExportControlled true``
        (directly or one object-link away — phase descriptions,
        batches); readers union both roots (see :func:`specimen_roots`
        and friends).
    MIN_CONSENSUS_TESTS : int
        Minimum measured tests before the consensus aggregator will
        replace a Consensus QV BNode (see
        :class:`ConsensusRunner`).
    CONSENSUS_TRIGGER_INTERVAL : int
        Recompute consensus every Nth saved test (consumed by the
        SHPB wizard export page).
    PLOT_BACKEND : str
        Default plotting backend; ``"matplotlib"`` or ``"plotly"``. Read at
        widget construction time by
        :func:`dynamat.gui.widgets.plotting.create_plot_widget`.
    USE_METADATA_CACHE : bool
        Gate for the form-metadata cache in
        :class:`FormManager`.
    USE_SCHEMA_CACHE : bool
        Gate for the GUI schema cache in
        :class:`GUISchemaBuilder`.
    """

    APP_NAME: str = "dynamat"
    VERSION: str = DYNAMAT_APP_VERSION

    # Project root: assumes this file lives at src/dynamat/config.py
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent

    # Installed-package ontology + cache
    ONTOLOGY_DIR: Path = Path(__file__).parent / "ontology"
    QUDT_CACHE_DIR: Path = ONTOLOGY_DIR / "qudt" / "cache"

    # Per-user data (platformdirs resolves the OS-appropriate location)
    USER_DATA_ROOT: Path = Path(platformdirs.user_data_dir(
        appname=APP_NAME,
        appauthor="",
        version=VERSION,
        ensure_exists=True,
    ))
    USER_DATA_DIR: Path = USER_DATA_ROOT / "data"
    SPECIMENS_DIR: Path = USER_DATA_DIR / "specimens"
    ELASTIC_DIR: Path = USER_DATA_DIR / "shpb_elastic"
    USER_INDIVIDUALS_DIR: Path = USER_DATA_DIR / "individuals"
    CALIBRATION_DIR: Path = USER_DATA_DIR / "calibration"
    LATTICE_DESIGNS_DIR: Path = USER_DATA_DIR / "lattice_designs"
    BATCHES_DIR: Path = USER_DATA_DIR / "batches"

    # Export-controlled data lives in a sibling tree OUTSIDE the syncable
    # USER_DATA_DIR so the git/sync boundary and the export-control
    # boundary are the same filesystem boundary.  This tree is never a
    # git repository and must never be added to one.  Material-scoped:
    # a material flagged dyn:isExportControlled routes its individual,
    # specimens, and calibration runs here (see
    # dynamat.ontology.query.export_control).  ELASTIC_DIR has no
    # restricted twin — bar/equipment calibration is not material-derived.
    RESTRICTED_DATA_DIR: Path = USER_DATA_ROOT / "data_restricted"
    RESTRICTED_SPECIMENS_DIR: Path = RESTRICTED_DATA_DIR / "specimens"
    RESTRICTED_INDIVIDUALS_DIR: Path = RESTRICTED_DATA_DIR / "individuals"
    RESTRICTED_CALIBRATION_DIR: Path = RESTRICTED_DATA_DIR / "calibration"
    RESTRICTED_LATTICE_DESIGNS_DIR: Path = RESTRICTED_DATA_DIR / "lattice_designs"
    RESTRICTED_BATCHES_DIR: Path = RESTRICTED_DATA_DIR / "batches"

    # Consensus aggregator settings
    MIN_CONSENSUS_TESTS: int = 3
    CONSENSUS_TRIGGER_INTERVAL: int = 5

    # Plotting backend
    PLOT_BACKEND: str = "matplotlib"

    # Cache gates
    USE_METADATA_CACHE: bool = True
    USE_SCHEMA_CACHE: bool = True

    # Windows-only: opt out of EcoQoS / process power throttling so
    # background calibration training doesn't get slowed to a crawl
    # when the window loses focus.  Default ``True`` (= opt out;
    # full speed even when minimised) matches the user expectation
    # that a long training run keeps going while they work elsewhere.
    # Set to ``False`` to honour Windows' default background-app
    # throttling (saves power on battery, training visibly stalls on
    # focus loss).  Ignored on non-Windows platforms.  Overridable
    # from the CLI via ``dynamat --allow-power-throttling``.
    DISABLE_POWER_THROTTLING: bool = True

    @classmethod
    def ensure_directories(cls) -> None:
        """
        Create every on-disk directory referenced by this class if missing.

        Idempotent. Called at application start by
        :mod:`dynamat.__main__` so first-run installations land the user-data
        tree before any writer hits it. ``USER_DATA_ROOT`` itself is created
        by :mod:`platformdirs` at class-import time via the ``ensure_exists``
        flag, so this only needs to create the QUDT cache, the four
        ``USER_DATA_DIR`` subdirectories, and the three restricted twins
        under ``RESTRICTED_DATA_DIR``.
        """
        cls.QUDT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cls.USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.SPECIMENS_DIR.mkdir(parents=True, exist_ok=True)
        cls.ELASTIC_DIR.mkdir(parents=True, exist_ok=True)
        cls.USER_INDIVIDUALS_DIR.mkdir(parents=True, exist_ok=True)
        cls.CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        cls.LATTICE_DESIGNS_DIR.mkdir(parents=True, exist_ok=True)
        cls.BATCHES_DIR.mkdir(parents=True, exist_ok=True)
        cls.RESTRICTED_SPECIMENS_DIR.mkdir(parents=True, exist_ok=True)
        cls.RESTRICTED_INDIVIDUALS_DIR.mkdir(parents=True, exist_ok=True)
        cls.RESTRICTED_CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        cls.RESTRICTED_LATTICE_DESIGNS_DIR.mkdir(parents=True, exist_ok=True)
        cls.RESTRICTED_BATCHES_DIR.mkdir(parents=True, exist_ok=True)

    # The root-pair helpers below are instance methods on purpose —
    # call them via the module-level ``config`` singleton.  Reading
    # through ``self`` means a monkeypatched instance attribute (the
    # established test pattern) is respected, with normal fallback to
    # the class attribute when only that is patched.

    def specimen_roots(self) -> tuple[Path, Path]:
        """Both specimen roots, open (syncable) first."""
        return (self.SPECIMENS_DIR, self.RESTRICTED_SPECIMENS_DIR)

    def calibration_roots(self) -> tuple[Path, Path]:
        """Both calibration roots, open (syncable) first."""
        return (self.CALIBRATION_DIR, self.RESTRICTED_CALIBRATION_DIR)

    def individuals_roots(self) -> tuple[Path, Path]:
        """Both user-individuals roots, open (syncable) first."""
        return (self.USER_INDIVIDUALS_DIR, self.RESTRICTED_INDIVIDUALS_DIR)

    def lattice_designs_roots(self) -> tuple[Path, Path]:
        """Both lattice-design roots, open (syncable) first."""
        return (self.LATTICE_DESIGNS_DIR, self.RESTRICTED_LATTICE_DESIGNS_DIR)

    def batches_roots(self) -> tuple[Path, Path]:
        """Both manufacturing-batch roots, open (syncable) first."""
        return (self.BATCHES_DIR, self.RESTRICTED_BATCHES_DIR)

    def resolve_batch_dir(self, batch_id: str) -> Path:
        """
        Return the folder for *batch_id*, searching both batch roots.

        Existence-based twin of :meth:`resolve_specimen_dir` for
        manufacturing-batch bundles.  Checks the open (syncable) root
        first, then the restricted root; when neither holds the folder,
        returns the open-root path.  Creation of restricted batch
        folders routes through
        :func:`dynamat.ontology.query.export_control.batches_root_for_batch`,
        which consults the batch's material flag.
        """
        for root in self.batches_roots():
            candidate = root / batch_id
            if candidate.exists():
                return candidate
        return self.BATCHES_DIR / batch_id

    def resolve_specimen_dir(self, specimen_id: str) -> Path:
        """
        Return the folder for *specimen_id*, searching both specimen roots.

        Existence-based resolution for specimens that already have a
        folder on disk — no ontology lookup needed.  Checks the open
        (syncable) root first, then the restricted root.  When neither
        holds the folder, returns the open-root path so new unrestricted
        specimens default to the syncable tree; *creation* of restricted
        specimens must instead route through
        :func:`dynamat.ontology.query.export_control.specimens_root_for_material`,
        which consults the material's ``dyn:isExportControlled`` flag.

        Parameters
        ----------
        specimen_id : str
            Specimen folder name, e.g. ``DYNML-A356-00001``.

        Returns
        -------
        Path
            Existing folder under whichever root holds it, else the
            (possibly not-yet-created) open-root path.
        """
        for root in self.specimen_roots():
            candidate = root / specimen_id
            if candidate.exists():
                return candidate
        return self.SPECIMENS_DIR / specimen_id


config = Config()

__all__ = ["Config", "config"]

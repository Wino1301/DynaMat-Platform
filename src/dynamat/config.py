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
        flag, so this only needs to create the QUDT cache and the four
        ``USER_DATA_DIR`` subdirectories.
        """
        cls.QUDT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cls.USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.SPECIMENS_DIR.mkdir(parents=True, exist_ok=True)
        cls.ELASTIC_DIR.mkdir(parents=True, exist_ok=True)
        cls.USER_INDIVIDUALS_DIR.mkdir(parents=True, exist_ok=True)
        cls.CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)


config = Config()

__all__ = ["Config", "config"]

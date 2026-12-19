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
OS-appropriate per-user location, while ontology paths sit inside the
installed package tree.

Relocation
----------
The syncable data tree (``USER_DATA_DIR``) and the export-controlled tree
(``RESTRICTED_DATA_DIR``) can each be relocated independently — e.g. to an
external device that carries the Gitea repo — via a machine-local
``paths.json`` pointer file under :func:`platformdirs.user_config_dir`.
That file lives outside both the repo and the data tree, so it is never
committed and need not be per-user version-controlled.  The subfolder
structure below each anchor is unchanged by relocation.  Write it with
:meth:`Config.set_path_overrides` (or the ``dynamat --set-data-dir`` /
``--set-restricted-dir`` CLI commands); inspect it with
:meth:`Config.active_overrides` / ``dynamat --show-paths``.  Overrides are
read once at import; changes take effect on the next start.  A relocated
tree whose volume is not mounted fails loudly at startup rather than
silently writing to the default location, and the two roots are forbidden
from overlapping (equal or nested) so export-controlled data can never
land inside the synced repository.

Ontology Terms
--------------
None — this module is path/runtime configuration only. The actual ontology
namespace (``https://dynamat.utep.edu/ontology#``) is owned by
:class:`dynamat.ontology.namespace_manager.NamespaceManager`, not here.

Related Modules
---------------
- :mod:`dynamat.code_version` — the commit of the running code (``CODE``)
- :mod:`dynamat.ontology.core.ontology_loader` — reads ``ONTOLOGY_DIR``
  and ``USER_INDIVIDUALS_DIR``
- :mod:`dynamat.ontology.qudt.qudt_manager` — reads ``QUDT_UNITS_EXTENSION``
- :mod:`dynamat.ontology.consensus.consensus_runner` — reads
  ``MIN_CONSENSUS_TESTS``, ``ELASTIC_DIR``, ``specimen_roots()`` and
  (through :mod:`dynamat.ontology.catalog`) the individuals roots
- :mod:`dynamat.gui.core.form_manager` — gated on ``USE_METADATA_CACHE``
- :mod:`dynamat.ontology.schema.gui_schema_builder` — gated on
  ``USE_SCHEMA_CACHE``
- :mod:`dynamat.gui.widgets.plotting.plot_widget_factory` — reads
  ``PLOT_BACKEND``
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import platformdirs

from .__version__ import __version__ as DYNAMAT_APP_VERSION
from .code_version import CodeState, read_code_state

logger = logging.getLogger(__name__)

# Sentinel distinguishing "argument omitted" (leave override unchanged)
# from an explicit ``None`` (clear the override, revert to default).
_UNSET = object()

# Folder the per-user data sits in, named after the first release.  It is a
# fixed name, not ``VERSION``: a name that followed the release would open an
# empty data folder at the next release and leave the user's data behind.
_DATA_FOLDER = "0.1.0"

# The pointer file lives in the OS per-user *config* dir — NOT the repo and
# NOT the data tree — so it is machine-local, never committed, and travels
# with the machine rather than the project.  It optionally relocates the
# syncable data tree and/or the export-controlled tree, and carries the
# workstation-specific LS-DYNA solver settings, without any code or
# committed-config change.  Schema (all keys optional):
#     {
#       "data_dir": "E:/dynamat-data",
#       "restricted_dir": "C:/dynamat-restricted",
#       "lsdyna_exe": "C:/Program Files/ANSYS Inc/v241/ansys/bin/winx64/lsdyna_dp.exe",
#       "sim_ncpu": 24,
#       "sim_memory_gb": 80,
#       "sim_cpu_affinity": "8-23",
#       "sync_enabled": true,
#       "auto_update": false
#     }
_CONFIG_DIR: Path = Path(platformdirs.user_config_dir(appname="dynamat", appauthor=""))
_PATHS_FILE: Path = _CONFIG_DIR / "paths.json"

# LS-DYNA solver defaults — conservative; a workstation overrides them
# (along with the exe path) via Config.set_solver_settings / the GUI.
_DEFAULT_SIM_NCPU: int = 4
_DEFAULT_SIM_MEMORY_GB: int = 16


def _read_pointer_file() -> dict:
    """
    Parse the machine-local ``paths.json`` pointer file into a raw dict.

    Single source of truth for reading the pointer file shared by the
    path-override and solver-settings loaders.  A missing file is the
    common case and yields an empty dict silently; an unreadable or
    malformed file is logged and treated as "no settings" so a corrupt
    pointer never blocks startup.
    """
    try:
        raw = _PATHS_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        logger.warning("Could not read pointer file at %s: %s", _PATHS_FILE, exc)
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Ignoring malformed pointer file at %s: %s", _PATHS_FILE, exc)
        return {}
    if not isinstance(data, dict):
        logger.warning("Ignoring non-object pointer file at %s", _PATHS_FILE)
        return {}
    return data


def _load_path_overrides() -> dict[str, str]:
    """
    Read the data-tree relocation overrides from the pointer file.

    Returns the override mapping (a subset of ``{"data_dir",
    "restricted_dir"}``) with non-empty string values only.
    """
    data = _read_pointer_file()
    return {
        key: value
        for key, value in data.items()
        if key in ("data_dir", "restricted_dir") and isinstance(value, str) and value
    }


def _load_solver_settings() -> dict:
    """
    Read the LS-DYNA solver settings from the pointer file.

    Returns a subset of ``{"lsdyna_exe": str, "sim_ncpu": int,
    "sim_memory_gb": int}`` with only well-typed positive values; absent
    or malformed entries are dropped so callers fall back to defaults.
    """
    data = _read_pointer_file()
    out: dict = {}
    exe = data.get("lsdyna_exe")
    if isinstance(exe, str) and exe:
        out["lsdyna_exe"] = exe
    for key in ("sim_ncpu", "sim_memory_gb"):
        value = data.get(key)
        # bool is an int subclass — exclude it explicitly.
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and value > 0:
            out[key] = int(value)
    affinity = data.get("sim_cpu_affinity")
    if isinstance(affinity, str) and affinity.strip():
        out["sim_cpu_affinity"] = affinity.strip()
    return out


def _read_bool_setting(key: str) -> bool | None:
    """Read a yes/no choice from the pointer file; ``None`` when never made."""
    value = _read_pointer_file().get(key)
    return value if isinstance(value, bool) else None


def _write_bool_setting(key: str, value: bool | None) -> Path:
    """Write a yes/no choice to the pointer file (``None`` removes it), keeping the other keys."""
    data = _read_pointer_file()
    if value is None:
        data.pop(key, None)
    else:
        data[key] = bool(value)
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _PATHS_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return _PATHS_FILE


def _load_sync_setting() -> bool | None:
    """
    Read the ``sync_enabled`` choice from the pointer file.

    Returns ``None`` when the key is absent or is not a JSON boolean, so
    callers can tell "this machine never chose" (hub sync stays at its
    off default) from an explicit ``false``.
    """
    return _read_bool_setting("sync_enabled")


def parse_cpu_list(spec: str) -> set[int]:
    """
    Parse a ``taskset``-style CPU list into a set of core indices.

    Accepts comma-separated indices and inclusive ranges, e.g.
    ``"8-23"``, ``"0,2,4"``, ``"0-3,8-11"``.

    Parameters
    ----------
    spec : str
        The CPU list.

    Returns
    -------
    set of int
        The selected core indices.

    Raises
    ------
    ValueError
        If *spec* is malformed or selects no cores.
    """
    cores: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, _, hi = part.partition("-")
            start, stop = int(lo), int(hi)
            if start > stop:
                raise ValueError(f"inverted CPU range {part!r} in {spec!r}")
            cores.update(range(start, stop + 1))
        else:
            cores.add(int(part))
    if not cores:
        raise ValueError(f"CPU list {spec!r} selects no cores")
    return cores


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
        Release number, from :mod:`dynamat.__version__`.  Every saved
        record is stamped with it (``dyn:hasAppVersion``).
    CODE : CodeState or None
        Git commit of the running code, and whether it has uncommitted
        edits; read once at import by
        :func:`dynamat.code_version.read_code_state`, ``None`` outside a
        git checkout.  Every computation records it on its run
        (``dyn:hasAppCommit``).
    PROJECT_ROOT : Path
        Repository root, three levels up from this file.
    ONTOLOGY_DIR : Path
        Installed-package ontology TTL tree at ``src/dynamat/ontology/``.
    USER_DATA_ROOT, USER_DATA_DIR : Path
        Per-user OS-appropriate data location resolved via
        :mod:`platformdirs`. Contents survive across upgrades: the folder
        name (``_DATA_FOLDER``) does not follow the release.
        ``USER_DATA_DIR`` honours a ``data_dir`` override from the
        machine-local ``paths.json`` pointer file (see the module
        "Relocation" note); ``USER_DATA_ROOT`` is always the platformdirs
        location.
    SPECIMENS_DIR, ELASTIC_DIR, USER_INDIVIDUALS_DIR, CALIBRATION_DIR : Path
        Subdirectories under ``USER_DATA_DIR`` holding specimen TTLs,
        elastic-test artefacts, user-defined catalog individuals, and
        promoted strength-model calibration activities.
    QUDT_UNITS_EXTENSION : Path
        Optional lab extension of the packaged QUDT unit dictionary,
        ``USER_INDIVIDUALS_DIR / "qudt_units_extension.ttl"`` (so it
        follows a ``data_dir`` override).  Read by :class:`QUDTManager`
        after the packaged ``qudt_units.ttl`` when the file exists;
        additive only (see :mod:`dynamat.ontology.qudt.qudt_manager`).
    RESTRICTED_DATA_DIR : Path
        Local-only tree for export-controlled material data.  Never
        synced, never a git repository.  Defaults under ``USER_DATA_ROOT``
        and stays on the internal disk even when ``USER_DATA_DIR`` is
        relocated; relocate it only via its own ``restricted_dir`` override.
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
    CONSENSUS_INDEX_CACHE : Path or None
        The consensus's per-test facts, kept between sessions
        (:class:`~dynamat.ontology.consensus.measured_tests.MeasuredTestIndex`)
        so a fresh process reads only the test files that changed.
        Under ``USER_DATA_ROOT/cache``: local, never in the synced tree
        (it holds restricted tests' facts too).  ``None`` (a non-empty
        ``DYNAMAT_NO_CONSENSUS_CACHE``, set by the test suite) keeps the
        index in memory only.
    PREFER_CONSENSUS_VALUES : bool
        When a catalog property holds several provenanced values, the
        SHPB property reader takes the ``"Consensus"`` one first (else
        it ranks behind ``"User"`` / ``"Experimental"`` /
        ``"Literature"``); see
        :class:`~dynamat.ontology.query.shpb_domain_queries.SHPBDomainQueries`.
        On since 2026-10-28.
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
    SYNC_ENABLED : bool
        Gate for in-app hub sync.  Opt-in: ``False`` unless ``paths.json``
        carries ``"sync_enabled": true`` (see :meth:`set_sync_enabled`) or
        the session was started with ``dynamat --sync``.
    """

    APP_NAME: str = "dynamat"

    # Project root: assumes this file lives at src/dynamat/config.py
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent

    VERSION: str = DYNAMAT_APP_VERSION

    # Read here, not at the first save: the code in memory is the code the
    # app started with, whatever git does to the files while it runs.
    CODE: CodeState | None = read_code_state(PROJECT_ROOT)

    # Installed-package ontology
    ONTOLOGY_DIR: Path = Path(__file__).parent / "ontology"

    # Per-user data (platformdirs resolves the OS-appropriate location)
    USER_DATA_ROOT: Path = Path(platformdirs.user_data_dir(
        appname=APP_NAME,
        appauthor="",
        version=_DATA_FOLDER,
        ensure_exists=True,
    ))

    # Path overrides read once at import from the machine-local pointer
    # file.  Empty in the common (non-relocated) case.
    _PATH_OVERRIDES: dict[str, str] = _load_path_overrides()

    # The syncable data tree.  Defaults under USER_DATA_ROOT; a
    # ``data_dir`` override relocates it (e.g. to an external device that
    # carries the Gitea repo) while leaving the entire subfolder structure
    # below it unchanged — every SPECIMENS_DIR/CALIBRATION_DIR/... constant
    # derives from this single anchor.
    USER_DATA_DIR: Path = (
        Path(_PATH_OVERRIDES["data_dir"])
        if "data_dir" in _PATH_OVERRIDES
        else USER_DATA_ROOT / "data"
    )
    SPECIMENS_DIR: Path = USER_DATA_DIR / "specimens"
    ELASTIC_DIR: Path = USER_DATA_DIR / "shpb_elastic"
    USER_INDIVIDUALS_DIR: Path = USER_DATA_DIR / "individuals"
    # Lab additions to the packaged QUDT unit dictionary (optional file).
    QUDT_UNITS_EXTENSION: Path = USER_INDIVIDUALS_DIR / "qudt_units_extension.ttl"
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
    #
    # The restricted tree has its OWN independent override
    # (``restricted_dir``), separate from ``data_dir``.  It defaults under
    # USER_DATA_ROOT (internal disk) and stays there even when the syncable
    # tree is relocated, so export-controlled data never rides along on a
    # removable device by accident.  Relocate it only deliberately.
    RESTRICTED_DATA_DIR: Path = (
        Path(_PATH_OVERRIDES["restricted_dir"])
        if "restricted_dir" in _PATH_OVERRIDES
        else USER_DATA_ROOT / "data_restricted"
    )
    RESTRICTED_SPECIMENS_DIR: Path = RESTRICTED_DATA_DIR / "specimens"
    RESTRICTED_INDIVIDUALS_DIR: Path = RESTRICTED_DATA_DIR / "individuals"
    RESTRICTED_CALIBRATION_DIR: Path = RESTRICTED_DATA_DIR / "calibration"
    RESTRICTED_LATTICE_DESIGNS_DIR: Path = RESTRICTED_DATA_DIR / "lattice_designs"
    RESTRICTED_BATCHES_DIR: Path = RESTRICTED_DATA_DIR / "batches"

    # Consensus aggregator settings
    MIN_CONSENSUS_TESTS: int = 3
    CONSENSUS_TRIGGER_INTERVAL: int = 5
    CONSENSUS_INDEX_CACHE: Path | None = (
        None if os.environ.get("DYNAMAT_NO_CONSENSUS_CACHE")
        else USER_DATA_ROOT / "cache" / "consensus_tests.json"
    )
    PREFER_CONSENSUS_VALUES: bool = True

    # Plotting backend
    PLOT_BACKEND: str = "matplotlib"

    # Cache gates
    USE_METADATA_CACHE: bool = True
    USE_SCHEMA_CACHE: bool = True

    # Hub sync: gate for the in-app SyncManager wiring in the main
    # window (pull on launch, commit+push on save/exit).  Opt-in: off
    # unless this machine's ``paths.json`` carries ``"sync_enabled": true``
    # (``dynamat --set-sync on``) or the session is started with
    # ``dynamat --sync``.  A fresh install therefore never syncs its data,
    # and no hub is needed to use the app.  The GUI
    # additionally treats a non-empty ``DYNAMAT_NO_SYNC`` environment
    # variable as a hard off-switch (set by the test-suite conftest) that
    # wins over every opt-in.  When off, the toolbar shows no hub
    # indicator at all.
    SYNC_ENABLED: bool = _load_sync_setting() is True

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
        :mod:`dynamat.cli` so first-run installations land the user-data
        tree before any writer hits it. ``USER_DATA_ROOT`` itself is created
        by :mod:`platformdirs` at class-import time via the ``ensure_exists``
        flag, so this only needs to create the four
        ``USER_DATA_DIR`` subdirectories and the three restricted twins
        under ``RESTRICTED_DATA_DIR``.

        Raises
        ------
        RuntimeError
            If a relocated tree (``data_dir`` / ``restricted_dir``
            override) points at a volume that is not currently mounted —
            see :meth:`_verify_relocated_volumes`.
        ValueError
            If the syncable and restricted trees overlap (a hand-edited
            pointer could nest one inside the other) — see
            :meth:`_check_export_boundary`.
        """
        cls._verify_relocated_volumes()
        cls._check_export_boundary(cls.USER_DATA_DIR, cls.RESTRICTED_DATA_DIR)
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

    @classmethod
    def _verify_relocated_volumes(cls) -> None:
        """
        Fail loudly when a relocated tree's volume is not mounted.

        A machine-local ``paths.json`` can point ``data_dir`` /
        ``restricted_dir`` at an external device.  If that device is absent
        at startup, creating the folder on whatever the drive letter
        currently resolves to — or splitting writes between the override
        and the default — would scatter data silently.  Refuse instead:
        raise with the offending path and the pointer-file location so the
        user can mount the device or edit the file.  No-op when neither
        tree is overridden (the common case).
        """
        for key, path in (
            ("data_dir", cls.USER_DATA_DIR),
            ("restricted_dir", cls.RESTRICTED_DATA_DIR),
        ):
            if key not in cls._PATH_OVERRIDES:
                continue
            anchor = Path(path.anchor) if path.anchor else path
            if not anchor.exists():
                raise RuntimeError(
                    f"Configured {key}={path} but its volume {anchor} is "
                    f"not available (external device not mounted?). Mount "
                    f"it, or edit/remove {_PATHS_FILE}. Refusing to fall "
                    f"back to the default location to avoid splitting data "
                    f"across two roots."
                )

    @staticmethod
    def _check_export_boundary(data_dir: Path, restricted_dir: Path) -> None:
        """
        Raise if the syncable and restricted trees overlap.

        The export-control invariant requires the restricted tree to lie
        entirely *outside* the syncable (git / Gitea) tree, so the sync
        boundary and the export-control boundary remain the same
        filesystem boundary.  Equal paths, or either nested inside the
        other, would place export-controlled data inside the synced
        repository.  Both paths are resolved before comparison so relative
        segments or symlinks cannot sneak an overlap past the check.

        Parameters
        ----------
        data_dir, restricted_dir : Path
            The effective syncable and restricted roots to compare.

        Raises
        ------
        ValueError
            If the two roots are equal or one is nested in the other.
        """
        data = data_dir.resolve()
        restricted = restricted_dir.resolve()
        if (
            data == restricted
            or data.is_relative_to(restricted)
            or restricted.is_relative_to(data)
        ):
            raise ValueError(
                f"Export-control boundary violation: data_dir ({data_dir}) "
                f"and restricted_dir ({restricted_dir}) must not overlap. "
                f"The restricted tree must lie entirely outside the syncable "
                f"tree so export-controlled data never enters the synced repo."
            )

    @classmethod
    def set_path_overrides(
        cls,
        *,
        data_dir: str | Path | None = _UNSET,  # type: ignore[assignment]
        restricted_dir: str | Path | None = _UNSET,  # type: ignore[assignment]
    ) -> Path:
        """
        Write or update the machine-local ``paths.json`` pointer file.

        The pointer file lives in the OS per-user *config* dir (outside
        both the repo and the data tree) so it is never committed and
        travels with the machine, not the project.  Merges with any
        existing file: pass a path to set an override, ``None`` to clear it
        (revert that tree to the platformdirs default), or omit the
        argument to leave it unchanged.

        Changes take effect on the next process start — the path constants
        are resolved once at import time.

        Parameters
        ----------
        data_dir : str or Path or None, optional
            New location for the syncable data tree, ``None`` to clear, or
            omit to leave unchanged.
        restricted_dir : str or Path or None, optional
            New location for the export-controlled tree, ``None`` to clear,
            or omit to leave unchanged.

        Returns
        -------
        Path
            The pointer file that was written.

        Raises
        ------
        ValueError
            If the resulting syncable and restricted roots would overlap —
            see :meth:`_check_export_boundary`.  Validated before the
            pointer is written, so a rejected call leaves the file
            unchanged.
        """
        # Start from the FULL pointer file (not just the path keys) so a
        # rewrite preserves any sibling solver settings (lsdyna_exe etc.).
        overrides = _read_pointer_file()
        for key, value in (
            ("data_dir", data_dir),
            ("restricted_dir", restricted_dir),
        ):
            if value is _UNSET:
                continue
            if value is None:
                overrides.pop(key, None)
            else:
                overrides[key] = str(Path(value))
        # Validate the EFFECTIVE pair (override or platformdirs default for
        # whichever key is absent) before writing, so the pointer can never
        # persist an export-control boundary violation.
        effective_data = (
            Path(overrides["data_dir"]) if "data_dir" in overrides
            else cls.USER_DATA_ROOT / "data"
        )
        effective_restricted = (
            Path(overrides["restricted_dir"]) if "restricted_dir" in overrides
            else cls.USER_DATA_ROOT / "data_restricted"
        )
        cls._check_export_boundary(effective_data, effective_restricted)
        _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        _PATHS_FILE.write_text(
            json.dumps(overrides, indent=2) + "\n", encoding="utf-8"
        )
        return _PATHS_FILE

    @classmethod
    def pointer_file(cls) -> Path:
        """Absolute path to the machine-local ``paths.json`` (may not exist)."""
        return _PATHS_FILE

    @classmethod
    def active_overrides(cls) -> dict[str, str]:
        """Path overrides currently on disk, freshly read from the pointer file."""
        return _load_path_overrides()

    # ------------------------------------------------------------------
    # Hub sync opt-in (machine-local, in the same paths.json)
    # ------------------------------------------------------------------

    @classmethod
    def sync_setting(cls) -> bool | None:
        """
        This machine's persisted hub-sync choice, freshly read.

        Returns
        -------
        bool or None
            The ``sync_enabled`` value in ``paths.json``; ``None`` when the
            machine never chose, in which case sync stays off.
        """
        return _load_sync_setting()

    @classmethod
    def set_sync_enabled(cls, enabled: bool | None) -> Path:
        """
        Persist the hub-sync opt-in to the machine-local ``paths.json``.

        Mirrors :meth:`set_path_overrides`: sibling keys are preserved and
        the change takes effect on the next process start, because
        ``SYNC_ENABLED`` is resolved once at import.

        Parameters
        ----------
        enabled : bool or None
            ``True`` to sync with the hub on every launch, ``False`` to
            record a deliberate opt-out (which also silences the launch
            notice), ``None`` to remove the key.

        Returns
        -------
        Path
            The pointer file that was written.
        """
        return _write_bool_setting("sync_enabled", enabled)

    @classmethod
    def auto_update_setting(cls) -> bool | None:
        """
        This machine's persisted code-update choice, freshly read.

        Returns
        -------
        bool or None
            The ``auto_update`` value in ``paths.json``; ``None`` when the
            machine never chose, in which case updates are on (see
            :mod:`dynamat.updater`).
        """
        return _read_bool_setting("auto_update")

    @classmethod
    def set_auto_update(cls, enabled: bool | None) -> Path:
        """
        Persist whether GUI launches update the code checkout.

        Parameters
        ----------
        enabled : bool or None
            ``False`` to stop updating this machine, ``True`` or ``None``
            (remove the key) to update at every GUI launch.

        Returns
        -------
        Path
            The pointer file that was written.
        """
        return _write_bool_setting("auto_update", enabled)

    @classmethod
    def hub_remote_configured(cls) -> bool:
        """
        Whether the syncable data tree is a git clone that has a remote.

        Reads ``USER_DATA_DIR/.git/config`` directly rather than invoking
        git, so the check is free, works without git installed, and never
        touches the network.  Used only to decide whether the "sync is
        off" launch notice is worth showing: a plain local folder has
        nothing to sync and gets no notice.
        """
        git_config = cls.USER_DATA_DIR / ".git" / "config"
        try:
            text = git_config.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        return '[remote "' in text

    # ------------------------------------------------------------------
    # LS-DYNA solver settings (machine-local, in the same paths.json)
    #
    # Read fresh on each call rather than resolved at import time: the
    # user may set the exe path / core / memory via the GUI mid-session,
    # and the FEA Batch Runner must pick it up without a restart.
    # ------------------------------------------------------------------

    @classmethod
    def lsdyna_exe(cls) -> Path | None:
        """The configured LS-DYNA executable path, or ``None`` when unset.

        Workstation-specific (the solver binary differs per machine), so
        it lives in the machine-local ``paths.json`` rather than committed
        config. ``None`` means the FEA Batch Runner cannot solve here —
        the deck still assembles, but the run step is unavailable.
        """
        exe = _load_solver_settings().get("lsdyna_exe")
        return Path(exe) if exe else None

    @classmethod
    def sim_ncpu(cls) -> int:
        """Configured solver core count (defaults to ``_DEFAULT_SIM_NCPU``)."""
        return _load_solver_settings().get("sim_ncpu", _DEFAULT_SIM_NCPU)

    @classmethod
    def sim_memory_gb(cls) -> int:
        """Configured solver memory allocation in GB (defaults to ``_DEFAULT_SIM_MEMORY_GB``)."""
        return _load_solver_settings().get("sim_memory_gb", _DEFAULT_SIM_MEMORY_GB)

    @classmethod
    def sim_cpu_affinity(cls) -> str | None:
        """
        ``taskset``-style CPU list to pin the solver to, or ``None``.

        Machine-local because it encodes one box's core topology. On a
        hybrid CPU the right set is not always "all cores": this
        workstation's LS-DYNA runs ~2.7x faster on its 16 E-cores
        (``"8-23"``) than on its 8 P-cores at matched thread count, and
        spanning both is slower than the E-cores alone. Unset means the
        OS places threads freely.
        """
        return _load_solver_settings().get("sim_cpu_affinity")

    @classmethod
    def set_solver_settings(
        cls,
        *,
        lsdyna_exe: str | Path | None = _UNSET,
        sim_ncpu: int | None = _UNSET,
        sim_memory_gb: int | None = _UNSET,
        sim_cpu_affinity: str | None = _UNSET,
    ) -> Path:
        """
        Persist LS-DYNA solver settings to the machine-local ``paths.json``.

        Mirrors :meth:`set_path_overrides`: pass a value to set it,
        ``None`` to clear it, or omit the argument (the ``_UNSET``
        sentinel) to leave it unchanged. Preserves any sibling path
        overrides (``data_dir`` / ``restricted_dir``) by rewriting the
        full pointer file.

        Parameters
        ----------
        lsdyna_exe : str or Path or None, optional
            LS-DYNA executable path, ``None`` to clear, or omit to leave.
        sim_ncpu : int or None, optional
            Solver core count (must be positive), ``None`` to clear.
        sim_memory_gb : int or None, optional
            Solver memory allocation in GB (must be positive), ``None`` to
            clear.
        sim_cpu_affinity : str or None, optional
            ``taskset``-style CPU list (e.g. ``"8-23"``) to pin the solver
            to, ``None`` to clear, or omit to leave.

        Returns
        -------
        Path
            The pointer file that was written.

        Raises
        ------
        ValueError
            If ``sim_ncpu`` or ``sim_memory_gb`` is non-positive, or
            ``sim_cpu_affinity`` is not a parseable CPU list.
        """
        data = _read_pointer_file()
        if lsdyna_exe is not _UNSET:
            if lsdyna_exe is None:
                data.pop("lsdyna_exe", None)
            else:
                data["lsdyna_exe"] = str(Path(lsdyna_exe))
        for key, value in (("sim_ncpu", sim_ncpu), ("sim_memory_gb", sim_memory_gb)):
            if value is _UNSET:
                continue
            if value is None:
                data.pop(key, None)
            else:
                ivalue = int(value)
                if ivalue <= 0:
                    raise ValueError(f"{key} must be positive, got {value!r}")
                data[key] = ivalue
        if sim_cpu_affinity is not _UNSET:
            if sim_cpu_affinity is None:
                data.pop("sim_cpu_affinity", None)
            else:
                # Parse for validation only — a bad list must fail here,
                # not at solve time after the deck is already assembled.
                parse_cpu_list(sim_cpu_affinity)
                data["sim_cpu_affinity"] = sim_cpu_affinity
        _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        _PATHS_FILE.write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
        return _PATHS_FILE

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

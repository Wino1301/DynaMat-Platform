"""
Command line of the DynaMat Platform: argument parsing and dispatch.

Role
----
Wires up logging, ensures the user-data tree exists, and dispatches to the
PyQt6 GUI or to one of the non-GUI side commands: headless reprocess /
regenerate, system diagnostics (``--info``), an ontology load check
(``--check-ontology``), a SHACL pass over the data tree (``--validate``),
and the machine-local path / solver / sync / update settings. The actual GUI
bootstrap lives in :func:`dynamat.gui.app.main`; this module owns argument
parsing and the non-GUI side commands.

Only the GUI launch imports Qt (:mod:`dynamat.gui.app` is imported there,
not at module level), so every side command works on a machine whose PyQt6
does not load.  A GUI launch on such a machine prints the import error and
the README's troubleshooting section, and exits 1; ``--info`` reports PyQt6
as not loadable.  The known Windows cause, conda's ICU shadowing Windows'
own, is handled before any of that (:mod:`dynamat._windows_icu`).

``--validate [PATH ...]`` runs the ontology's SHACL shapes over the data
tree (default roots: ``Config.USER_DATA_DIR``, plus
``Config.RESTRICTED_DATA_DIR`` when it exists) or over the given files and
folders, prints the per-file report, and exits 1 on any ``sh:Violation``
or unparseable file; the engine is
:func:`dynamat.ontology.tree_validation.validate_data_tree`.
``--check-ontology`` only confirms the ontology loads and the
``dyn:Specimen`` form resolves; it checks no record.

``dynamat specimen create|update --from FILE --user URI [--apply]
[--renumber]`` and ``dynamat specimen export ID`` enter specimens from a
CSV or JSON file under the specimen form's rules, without the GUI (dry
run by default); :func:`main` hands every argument after ``specimen`` to
:func:`dynamat.services.cli.main`.  ``dynamat shpb setup|analyze ...``
records SHPB test conditions from a lab log and analyses a test's raw
signal the same way (:func:`dynamat.services.shpb_cli.main`).

Reached through :mod:`dynamat.__main__` (``python -m dynamat`` or the
installed ``dynamat`` script), which updates the code before importing this
module.

Ontology Terms
--------------
- ``dyn:Specimen`` — exercised by ``--check-ontology`` to confirm the
  ontology loaded with a non-empty form-property catalogue
- ``sh:Violation`` — the severity that makes ``--validate`` exit 1
  (``sh:Warning`` / ``sh:Info`` results are printed but do not fail)

Related Modules
---------------
- :mod:`dynamat.__main__` — the process entry point, the only caller of :func:`main`
- :mod:`dynamat.updater` — the launch-time code update; its notice is logged here
- :mod:`dynamat.gui.app` — owns :class:`DynaMatApp` and the GUI ``main()``
- :mod:`dynamat.ontology.manager` — loaded for ``--check-ontology`` and
  ``--validate``
- :mod:`dynamat.ontology.tree_validation` — ``--validate`` engine and
  report formatting
- :mod:`dynamat.config` — paths (the ``--validate`` default roots) and
  ``ensure_directories``
- :mod:`dynamat.services.cli` — the ``dynamat specimen`` command
- :mod:`dynamat.services.shpb_cli` — the ``dynamat shpb`` command
- :mod:`dynamat.services.catalog_cli` — the ``dynamat catalog`` command
- :mod:`dynamat.services.design_cli` — the ``dynamat design`` command
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from pyparsing import ParserElement

# Claim pyparsing's packrat cache with an *unbounded* backing store.
# ``matplotlib._mathtext`` calls
# ``ParserElement.enablePackrat()`` at import time, which installs a
# size-128 ``_FifoCache``.  That cache is process-global and shared with
# rdflib's SPARQL parser, and its eviction path
# (``cache_pop(next(iter(cache)))``) iterates the dict without a lock — so
# two threads parsing SPARQL concurrently raise
# ``RuntimeError: dictionary changed size during iteration``.  Observed
# 2026-07-29: the calibration Export page runs SHACL validation on a
# QThread (``ValidationWorker``); navigating pages meanwhile issues
# ontology SPARQL on the GUI thread, and the export died mid-validation.
#
# ``_UnboundedCache.set_`` is a bare ``cache[key] = value`` (atomic under
# the GIL) with no eviction scan, so the race disappears while memoisation
# is kept.  Growth is bounded because ``parse_string`` resets the cache on
# every top-level parse.
#
# ``force=True`` because we cannot rely on winning the import race:
# ``enable_packrat`` early-returns once the cache is enabled, so whoever
# imports first would otherwise pin their choice.  Under ``python -m
# dynamat`` we do come first, but under pytest (and any embedding that
# imports matplotlib early) matplotlib does — and would leave the racy
# ``_FifoCache`` installed.  ``force`` resets memoisation first, making
# the outcome independent of import order.  Safe here: startup is
# single-threaded, well before any QThread exists.
ParserElement.enable_packrat(None, force=True)

from dynamat import updater  # noqa: E402
from dynamat._windows_icu import prefer_system_icu  # noqa: E402
from dynamat.config import Config, config  # noqa: E402
from dynamat.ontology import OntologyManager  # noqa: E402
from dynamat.ontology.tree_validation import (  # noqa: E402
    format_report,
    validate_data_tree,
)

PROJECT_ROOT: Path = Path(__file__).parent.parent.parent

# Before this module's own PyQt6 imports (the GUI probe, ``--info``): in a
# conda env on Windows, Qt would otherwise load conda's ICU and fail.
prefer_system_icu()


#: Dead sessions' logs to keep when pruning.  A live session's log is
#: never a pruning candidate regardless of this number.
_LOG_RETENTION = 10

#: Printed when PyQt6 does not import at GUI launch, even after
#: :func:`prefer_system_icu` (the known conda-on-Windows cause) has run.
_QT_LOAD_HELP = (
    "The DynaMat window cannot open: PyQt6 failed to load.\n"
    "  {error}\n\n"
    "See \"If the window does not open\" in README.md. Commands that\n"
    "need no window (--check-ontology, --set-data-dir, --info, ...)\n"
    "still work."
)

# Windows process-probe constants (see _pid_is_live_windows).
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000  # weakest OpenProcess right; cannot terminate
_STILL_ACTIVE = 259  # GetExitCodeProcess exit code while a process runs
_ERROR_ACCESS_DENIED = 5  # OpenProcess failure that still proves the PID is owned


def _pid_is_live(pid: int) -> bool:
    """Whether ``pid`` names a running process.

    Errs toward ``True``: an ambiguous answer (permission denied, or a
    recycled PID now owned by something else) keeps the log rather than
    deleting one a live session is writing.
    """
    if sys.platform == "win32":
        return _pid_is_live_windows(pid)
    return _pid_is_live_posix(pid)


def _pid_is_live_posix(pid: int) -> bool:
    """POSIX signal-0 liveness probe.

    See Also
    --------
    _pid_is_live : platform dispatch and the err-toward-live contract.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _pid_is_live_windows(pid: int) -> bool:
    """Windows liveness probe via a query-only process handle.

    ``os.kill(pid, 0)`` is NOT a probe on Windows: any signal other than
    the two console-control events maps to ``TerminateProcess``, so it
    would kill the very concurrent session it was checking on — and for
    a dead PID CPython surfaces the ``OpenProcess`` failure as
    ``SystemError`` (WinError 87 chained underneath), which escapes
    ``except OSError`` and crashes startup.  Opening the process with
    the weakest access right instead can terminate nothing; the
    ``STILL_ACTIVE`` exit-code check catches PIDs kept allocated only
    by an open handle to an already-exited process.

    See Also
    --------
    _pid_is_live : platform dispatch and the err-toward-live contract.
    """
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD),
    )
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(
        _PROCESS_QUERY_LIMITED_INFORMATION, False, pid,
    )
    if not handle:
        # ERROR_INVALID_PARAMETER -> no such process.  ACCESS_DENIED
        # proves something owns the PID -> err toward live.
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return True
        return exit_code.value == _STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _prune_session_logs(log_dir: Path, keep: int | None = None) -> None:
    """Drop the oldest *dead* session logs, keeping the newest ``keep``.

    ``keep`` defaults to :data:`_LOG_RETENTION`, read at call time so the
    constant stays tunable (and patchable) rather than frozen into this
    signature's default.

    Replaces the single-slot ``dynamat.log.prev`` rotation, which could
    not survive concurrent sessions: a second launch renamed the first
    session's *live* file and a third ``unlink``-ed it, so the first
    session went on writing to a file nobody could read and lost the lot
    when it exited.  Pruning by liveness has no such window — a running
    session's log is skipped no matter how old it is.

    Best-effort throughout; a logging-housekeeping failure never blocks
    startup.
    """
    keep = _LOG_RETENTION if keep is None else keep
    dead: list[tuple[float, Path]] = []
    for path in log_dir.glob("dynamat-*.log"):
        stem = path.stem.rsplit("-", 1)[-1]
        if not stem.isdigit():
            continue
        if _pid_is_live(int(stem)):
            continue
        try:
            dead.append((path.stat().st_mtime, path))
        except OSError:
            continue

    dead.sort(reverse=True)
    for _mtime, path in dead[keep:]:
        try:
            path.unlink()
        except OSError:
            pass


def setup_logging(debug: bool = False) -> None:
    """
    Configure root logging to a per-process log file and stdout.

    Creates the ``logs/`` directory under ``PROJECT_ROOT`` on first call
    and opens ``logs/dynamat-<pid>.log``.  The PID in the name is what
    makes concurrent sessions safe: seed campaigns are routinely run two
    or three at a time on one workstation, and the previous fixed-name +
    rotate scheme had them destroying each other's logs — the second
    launch renamed the first's live file to ``dynamat.log.prev`` (its
    handle followed the inode, so it kept writing to a file under
    another name) and a third launch deleted it outright, taking the
    whole campaign's log with it.

    ``logs/dynamat-latest.log`` is a convenience symlink to the most
    recent launch's file, for "just show me the log" use.  It is only
    ever created or replaced when absent or already a symlink, so a
    pre-existing regular ``dynamat.log`` from an older build is left
    untouched rather than deleted.

    Old logs are pruned by :func:`_prune_session_logs`, which only ever
    removes files belonging to processes that are no longer running.

    Quiets ``rdflib`` and ``PyQt6`` to WARNING regardless of the requested
    level — both are too chatty at DEBUG to be useful.

    Parameters
    ----------
    debug : bool, optional
        If True, root level is DEBUG; otherwise INFO. Default False.
    """
    level = logging.DEBUG if debug else logging.INFO
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    log_path = log_dir / f"dynamat-{os.getpid()}.log"
    _prune_session_logs(log_dir)

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, mode='w', encoding='utf-8'),
            logging.StreamHandler(sys.stdout),
        ],
    )

    latest = log_dir / "dynamat-latest.log"
    try:
        if latest.is_symlink():
            latest.unlink()
        if not latest.exists():
            latest.symlink_to(log_path.name)
    except OSError:
        # Symlinks are unavailable on some filesystems / platforms;
        # the per-PID file is the real log either way.
        pass

    logging.getLogger('rdflib').setLevel(logging.WARNING)
    logging.getLogger('PyQt6').setLevel(logging.WARNING)
    # matplotlib.font_manager emits one DEBUG record per font in
    # C:\Windows\Fonts (~300) on every findfont call — pure noise
    # that buries real signal.  PIL.PngImagePlugin is similarly
    # chatty on figure saves.  WARNING keeps actual problems
    # visible while dropping the per-font scoring spam.
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)


def check_ontology() -> bool:
    """
    Load the ontology and confirm the ``dyn:Specimen`` form catalogue resolves.

    Used by the ``--check-ontology`` CLI flag for a fast sanity check during
    install / upgrade. Loads the full ontology graph, fetches form metadata
    for ``dyn:Specimen``, and lists the form groups. Prints status to stdout
    in CLI-tool style (this is a user-facing command). No record is checked
    against any shape; ``--validate`` does that (:func:`run_validate`).

    Returns
    -------
    bool
        True on successful load + lookup, False on any exception.
    """
    print("Checking DynaMat ontology...")
    try:
        manager = OntologyManager()
        print(f"Ontology loaded successfully with {len(manager.graph)} triples")

        specimen_uri = "https://dynamat.utep.edu/ontology#Specimen"
        class_metadata = manager.get_class_metadata_for_form(specimen_uri)
        print(f"[OK] Specimen class found with {len(class_metadata.properties)} properties")

        form_groups = class_metadata.get_ordered_groups()
        print(f"[OK] Form groups found: {', '.join(form_groups)}")

        print("\nOntology check passed!")
        return True

    except Exception as e:
        print(f"[FAIL] Ontology check failed: {e}")
        return False


def default_validation_roots() -> list[Path]:
    """
    The data trees ``--validate`` scans when given no paths.

    ``Config.USER_DATA_DIR``, plus ``Config.RESTRICTED_DATA_DIR`` when it
    exists; a root missing on disk is skipped (a fresh install or a CI
    runner may have no tree at all).

    Returns
    -------
    list of pathlib.Path
        Existing roots, syncable tree first.
    """
    return [
        root for root in (Config.USER_DATA_DIR, Config.RESTRICTED_DATA_DIR)
        if root.exists()
    ]


def run_validate(paths: list[str]) -> int:
    """
    Run the SHACL shapes over the data tree and print the per-file report.

    Used by ``--validate [PATH ...]``. With no paths, scans
    :func:`default_validation_roots`; otherwise each path may be a folder
    (searched recursively for ``*.ttl``) or a single TTL file. CLI-tool
    style (stdout); the engine and the report text live in
    :mod:`dynamat.ontology.tree_validation`.

    Parameters
    ----------
    paths : list of str
        Files / folders from the command line; empty for the default roots.

    Returns
    -------
    int
        0 when no ``sh:Violation`` and no unparseable file (warnings and
        infos are printed but do not fail), also when nothing was found;
        1 otherwise, or when a given path does not exist.
    """
    if paths:
        roots = [Path(p) for p in paths]
        missing = [root for root in roots if not root.exists()]
        if missing:
            for root in missing:
                print(f"[FAIL] No such file or folder: {root}")
            return 1
    else:
        roots = default_validation_roots()

    print("Validating the data tree against the SHACL shapes...")
    if not roots:
        print(
            "No TTL files found: no data tree on disk at "
            f"{Config.USER_DATA_DIR}. Nothing to validate."
        )
        return 0
    for root in roots:
        print(f"  {root}")
    print()

    manager = OntologyManager()
    report = validate_data_tree(roots, manager)
    print(format_report(report))
    return 0 if report.conforms else 1


def show_data_paths() -> None:
    """
    Print resolved data locations and any active relocation overrides.

    Used by ``--show-paths``.  Shows the syncable + restricted roots as
    resolved this run, the pointer-file location, and which trees (if any)
    are currently relocated via ``paths.json``.  CLI-tool style (stdout).
    """
    overrides = Config.active_overrides()
    print("DynaMat data locations")
    print("======================")
    print(f"Data tree (syncable):   {config.USER_DATA_DIR}")
    print(f"Restricted tree:        {config.RESTRICTED_DATA_DIR}")
    print(f"Pointer file:           {Config.pointer_file()}")
    if overrides:
        print("\nActive overrides (paths.json):")
        for key, value in overrides.items():
            print(f"  {key} = {value}")
    else:
        print("\nNo overrides set — both trees use the default platformdirs location.")

    exe = Config.lsdyna_exe()
    print("\nLS-DYNA solver settings (paths.json):")
    if exe is not None:
        print(f"  lsdyna_exe = {exe}" + ("" if exe.exists() else "  [MISSING ON DISK]"))
    else:
        print("  lsdyna_exe = (unset — SHPB sim runner can only assemble decks)")
    print(f"  sim_ncpu = {Config.sim_ncpu()}")
    print(f"  sim_memory_gb = {Config.sim_memory_gb()}")

    setting = Config.sync_setting()
    print("\nHub sync (paths.json):")
    if setting is None:
        print("  sync_enabled = (unset — sync is off; enable with --set-sync on)")
    else:
        print(f"  sync_enabled = {str(setting).lower()}")

    print("\nCode updates at launch (paths.json):")
    if Config.auto_update_setting() is False:
        print("  auto_update = false")
    else:
        print("  auto_update = on (stop with --set-update off)")


def set_data_path(*, data_dir: str | None = None, restricted_dir: str | None = None) -> None:
    """
    Write a relocation override to the machine-local pointer file.

    Used by ``--set-data-dir`` / ``--set-restricted-dir``.  The sentinel
    string ``"default"`` clears the override (reverts that tree to the
    platformdirs location).  CLI-tool style (stdout).

    Parameters
    ----------
    data_dir : str or None, optional
        New syncable-tree path, ``"default"`` to clear, or None to leave
        unchanged.
    restricted_dir : str or None, optional
        New restricted-tree path, ``"default"`` to clear, or None to leave
        unchanged.
    """
    kwargs: dict[str, str | None] = {}
    if data_dir is not None:
        kwargs["data_dir"] = None if data_dir.lower() == "default" else data_dir
    if restricted_dir is not None:
        kwargs["restricted_dir"] = (
            None if restricted_dir.lower() == "default" else restricted_dir
        )
    pointer = Config.set_path_overrides(**kwargs)
    print(f"Updated {pointer}")
    for key, value in kwargs.items():
        if value is None:
            print(f"  {key} reverted to default")
        else:
            print(f"  {key} -> {value}")
    print("Restart the application for the change to take effect.")


def set_solver_settings_cli(
    *,
    lsdyna_exe: str | None = None,
    sim_ncpu: int | None = None,
    sim_memory_gb: int | None = None,
) -> None:
    """
    Write LS-DYNA solver settings to the machine-local pointer file.

    Used by ``--set-lsdyna-exe`` / ``--set-sim-ncpu`` / ``--set-sim-memory``.
    For ``--set-lsdyna-exe`` the sentinel string ``"default"`` clears the
    override. Mirrors :func:`set_data_path` (CLI-tool style, stdout) and
    delegates to :meth:`Config.set_solver_settings`, which preserves the
    sibling path overrides.

    Parameters
    ----------
    lsdyna_exe : str or None, optional
        LS-DYNA executable path, ``"default"`` to clear, or None to leave
        unchanged.
    sim_ncpu : int or None, optional
        Solver core count, or None to leave unchanged.
    sim_memory_gb : int or None, optional
        Solver memory allocation (GB), or None to leave unchanged.
    """
    kwargs: dict[str, str | int | None] = {}
    if lsdyna_exe is not None:
        kwargs["lsdyna_exe"] = None if lsdyna_exe.lower() == "default" else lsdyna_exe
    if sim_ncpu is not None:
        kwargs["sim_ncpu"] = sim_ncpu
    if sim_memory_gb is not None:
        kwargs["sim_memory_gb"] = sim_memory_gb
    pointer = Config.set_solver_settings(**kwargs)
    print(f"Updated {pointer}")
    for key, value in kwargs.items():
        if value is None:
            print(f"  {key} cleared")
        else:
            print(f"  {key} -> {value}")


def set_sync_cli(choice: str) -> None:
    """
    Persist this machine's hub-sync choice to the pointer file.

    Used by ``--set-sync``.  Mirrors :func:`set_data_path` (CLI-tool
    style, stdout) and delegates to :meth:`Config.set_sync_enabled`.

    Parameters
    ----------
    choice : str
        ``"on"``, ``"off"``, or ``"default"`` (remove the setting; sync
        stays off and the launch notice may show again).
    """
    enabled = {"on": True, "off": False, "default": None}[choice]
    pointer = Config.set_sync_enabled(enabled)
    print(f"Updated {pointer}")
    print(f"  sync_enabled {'removed' if enabled is None else '-> ' + str(enabled).lower()}")
    print("Restart the application for the change to take effect.")


def set_update_cli(choice: str) -> None:
    """
    Persist whether GUI launches update this machine's code checkout.

    Used by ``--set-update``; delegates to :meth:`Config.set_auto_update`.

    Parameters
    ----------
    choice : str
        ``"on"``, ``"off"``, or ``"default"`` (remove the setting; on).
    """
    enabled = {"on": True, "off": False, "default": None}[choice]
    pointer = Config.set_auto_update(enabled)
    print(f"Updated {pointer}")
    print(f"  auto_update {'removed (on)' if enabled is None else '-> ' + str(enabled).lower()}")


def sync_off_notice(*, explicit_off: bool) -> str | None:
    """
    One-line launch notice for a hub-linked data tree that is not syncing.

    Hub sync is opt-in, so a machine that synced under the old on-by-default
    behaviour would otherwise stop silently after an upgrade.  The notice
    fires only when nobody chose "off": sync is disabled, no ``--no-sync``
    flag or ``DYNAMAT_NO_SYNC`` variable asked for that, ``paths.json``
    carries no ``sync_enabled`` key, and the data tree is a git clone with
    a remote.  A plain local data folder never sees it.

    Parameters
    ----------
    explicit_off : bool
        Whether the session was started with ``--no-sync``.

    Returns
    -------
    str or None
        The notice text, or ``None`` when there is nothing to say.
    """
    if (
        Config.SYNC_ENABLED
        or explicit_off
        or os.environ.get("DYNAMAT_NO_SYNC")
        or Config.sync_setting() is not None
        or not Config.hub_remote_configured()
    ):
        return None
    return (
        f"Hub sync is off, but {config.USER_DATA_DIR} is linked to a git "
        "remote: changes stay local. Run 'dynamat --set-sync on' to sync on "
        "every launch, or '--set-sync off' to silence this notice."
    )


def show_system_info() -> None:
    """
    Print DynaMat, Python, platform, PyQt6, and project-path diagnostics to stdout.

    Used by the ``--info`` CLI flag. Imports :mod:`PyQt6` here, inside a
    guard, so a machine whose Qt does not load still gets the Python and
    path state, with the import error in place of the Qt version.
    """
    import platform

    try:
        from PyQt6.QtCore import QT_VERSION_STR
        qt_line = QT_VERSION_STR
    except ImportError as exc:
        qt_line = f"not loadable ({exc})"

    print("DynaMat Platform - System Information")
    print("=====================================")
    print(f"DynaMat version: {config.VERSION}")
    code = config.CODE
    if code is None:
        print("Code commit: not known (not a git checkout, or git could not read it)")
    else:
        edits = " (with uncommitted edits)" if code.uncommitted else ""
        print(f"Code commit: {code.commit}{edits}")
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"PyQt6 version: {qt_line}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Ontology directory: {config.ONTOLOGY_DIR}")
    print(f"QUDT unit extension: {config.QUDT_UNITS_EXTENSION}")
    print(f"User data directory: {config.USER_DATA_DIR}")

    if sys.base_prefix != sys.prefix:
        print(f"Virtual environment: {sys.prefix}")
    else:
        print("Virtual environment: Not detected")

    print()


def _run_reprocess(specimen_ids: list[str], *, apply: bool) -> int:
    """Recompute (and optionally rewrite) SHPB series uncertainties headlessly.

    Loads the ontology once, then runs the reprocessor over every requested
    specimen.  Prints a per-specimen summary (reproduction-gate error, number
    of series changed, or the skip reason) and a final tally.  Returns a
    non-zero exit code if any specimen was skipped (gate failure / missing
    inputs) so a batch run surfaces problems.
    """
    from .mechanical.shpb.reprocess import reprocess_specimen
    from .ontology import OntologyManager

    mode = "APPLY" if apply else "DRY RUN"
    print(f"SHPB uncertainty reprocess [{mode}] — {len(specimen_ids)} specimen(s)\n")
    om = OntologyManager()

    skipped = 0
    written = 0
    for specimen_id in specimen_ids:
        result = reprocess_specimen(specimen_id, om, apply=apply)
        if result.skipped:
            skipped += 1
            print(f"  SKIP  {specimen_id}: {result.skipped}")
            continue
        tag = "wrote" if result.applied else "would change"
        print(
            f"  OK    {specimen_id}: gate {result.gate_error:.1e}, "
            f"{tag} {len(result.changes)} series"
        )
        if result.applied:
            written += 1

    print(
        f"\nDone: {len(specimen_ids) - skipped} ok, {skipped} skipped"
        + (f", {written} file(s) written" if apply else " (dry run — no files written)")
    )
    return 1 if skipped else 0


def _select_regenerate_targets(
    *, all_: bool, missing: bool, single_runs: list[str] | None,
) -> tuple[list[str], str] | None:
    """Resolve the three selection modes to a specimen list plus a label.

    Returns ``None`` when no mode was given or the selection is empty; the
    caller reports and exits.  Exactly one mode is expected — argparse
    enforces mutual exclusion.
    """
    from .mechanical.shpb.regenerate import discover_missing, discover_specimens

    if single_runs:
        return list(single_runs), "single-runs"
    if all_:
        found = discover_specimens()
        if not found:
            print("No specimens with an SHPB test TTL found.")
            return None
        return found, "all"
    if missing:
        found = discover_missing()
        if not found:
            print(
                "Nothing missing — every specimen with an SHPB test TTL "
                "already has processed/ output."
            )
            return None
        return found, "missing"
    print(
        "--regenerate needs one of --all, --missing, or "
        "--single-runs ID [ID ...]."
    )
    return None


def _run_regenerate(
    *, all_: bool, missing: bool, single_runs: list[str] | None,
    apply: bool, force: bool,
) -> int:
    """Rebuild SHPB ``processed/`` signal files from ``raw/`` + TTL headlessly.

    The counterpart to :func:`_run_reprocess`: that one *reads* ``processed/``
    to refresh uncertainties, this one *writes* ``processed/`` and touches no
    triples.  Stored alignment shifts are applied; the stochastic search is
    never re-run.  Returns non-zero if any specimen was skipped.

    Three selection modes, because sweeping the whole tree on every run
    re-derives work already on disk and re-opens the gate on archives nobody
    asked to touch: ``--all``, ``--missing`` (the fresh-clone case), and
    ``--single-runs`` (named specimens).
    """
    from .mechanical.shpb.io import SpecimenLoader
    from .mechanical.shpb.regenerate import regenerate_specimen
    from .ontology import OntologyManager
    from .ontology.payload_checksum import DIFFERS

    selection = _select_regenerate_targets(
        all_=all_, missing=missing, single_runs=single_runs,
    )
    if selection is None:
        return 1
    specimen_ids, selector = selection

    mode = "APPLY" if apply else "DRY RUN"
    print(
        f"SHPB processed/ regenerate [{mode}] [--{selector}] — "
        f"{len(specimen_ids)} specimen(s)\n"
    )
    om = OntologyManager()

    # Catalog equipment queries only: the specimen tree is not parsed into
    # the ontology graph (each specimen's record is read through the
    # instance index).
    specimen_loader = SpecimenLoader(om)

    skipped = 0
    written = 0
    gated = 0
    for specimen_id in specimen_ids:
        result = regenerate_specimen(
            specimen_id, om, apply=apply, force=force,
            specimen_loader=specimen_loader,
        )
        for pulse, (detected, stored) in result.window_mismatch.items():
            print(f"  WARN  {specimen_id}: {pulse} window re-detects as {detected}, "
                  f"stored {stored}; the stored window is used")
        if result.wave_speed_from_catalog:
            print(f"  WARN  {specimen_id}: the record has no wave speed; today's catalog value is used")
        if result.raw_status == DIFFERS:
            print(f"  WARN  {specimen_id}: the raw CSV changed after the record was written")
        if result.csv_status == DIFFERS:
            print(f"  WARN  {specimen_id}: the regenerated CSV is not the one the record describes")
        if result.skipped:
            skipped += 1
            if result.gate is not None and result.gate.drifted():
                gated += 1
            print(f"  SKIP  {specimen_id}: {result.skipped}")
            continue
        gate = f", gate: {result.gate.summary()}" if result.gate else ""
        tag = (
            f"wrote {len(result.written)} file(s)" if result.written
            else "would write 2 file(s)"
        )
        print(
            f"  OK    {specimen_id}: {result.rows} rows x "
            f"{result.columns} cols{gate}, {tag}"
        )
        if result.written:
            written += 1

    print(
        f"\nDone: {len(specimen_ids) - skipped} ok, {skipped} skipped"
        + (f" ({gated} on gate drift)" if gated else "")
        + (f", {written} specimen(s) written" if apply
           else " (dry run — no files written)")
    )
    return 1 if skipped else 0


def main() -> int:
    """
    Parse argv, set up logging, and dispatch to the GUI or a side command.

    ``dynamat specimen ...`` is dispatched to
    :func:`dynamat.services.cli.main` and ``dynamat shpb ...`` to
    :func:`dynamat.services.shpb_cli.main` before anything else (their
    own parsers, logging and exit codes).  Path / solver / sync settings
    commands run first (before ``ensure_directories``); then
    ``--reprocess``, ``--regenerate``,
    ``--info``, ``--check-ontology`` and ``--validate``, first match wins;
    otherwise the GUI (or the ``--nogui`` banner).

    Returns
    -------
    int
        Process exit code. 0 on success, 1 on a failed check, a
        ``--validate`` violation, or an unhandled exception.
    """
    parser = argparse.ArgumentParser(
        prog="dynamat",
        description="DynaMat Platform - Dynamic Materials Testing Data Management",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    dynamat                  # Launch GUI application
    dynamat --debug          # Launch with debug logging
    dynamat --check-ontology # Confirm the ontology loads, then exit
    dynamat --validate       # SHACL-check the whole data tree (exit 1 on violation)
    dynamat --validate path/to/specimens/DYNML-SS316-0040 run.ttl
    dynamat --info           # Show system information
    dynamat specimen create --from specimens.csv --user dyn:User_X           # dry run
    dynamat specimen create --from specimens.csv --user dyn:User_X --apply   # write
    dynamat specimen --help  # create / update / export specimens headlessly
    dynamat shpb --help      # SHPB setup records from a lab log, headless analysis
    dynamat --set-lsdyna-exe "C:/Program Files/ANSYS Inc/v241/ansys/bin/winx64/lsdyna_dp.exe"
        """,
    )
    parser.add_argument('--debug', action='store_true', help='Enable debug logging')
    parser.add_argument(
        '--check-ontology', action='store_true',
        help='Load the ontology and confirm the dyn:Specimen form resolves, then exit',
    )
    parser.add_argument(
        '--validate', nargs='*', metavar='PATH',
        help=(
            'Run the SHACL shapes over the data tree (or the given '
            'files/folders) and report violations per file'
        ),
    )
    parser.add_argument('--info', action='store_true', help='Show system information and exit')
    parser.add_argument('--nogui', action='store_true', help='Run without GUI (command-line mode)')
    parser.add_argument(
        '--show-paths', action='store_true',
        help='Show resolved data locations + any active relocation overrides, then exit',
    )
    parser.add_argument(
        '--set-data-dir', metavar='PATH',
        help=(
            'Relocate the syncable data tree to PATH (e.g. an external '
            'device carrying the Gitea repo).  Writes the machine-local '
            'paths.json pointer file and exits; takes effect next launch.  '
            'Pass "default" to revert to the platformdirs location.'
        ),
    )
    parser.add_argument(
        '--set-restricted-dir', metavar='PATH',
        help=(
            'Relocate the export-controlled (restricted) data tree to PATH, '
            'independently of --set-data-dir.  Writes paths.json and exits.  '
            'Pass "default" to revert to the platformdirs location.'
        ),
    )
    parser.add_argument(
        '--set-lsdyna-exe', metavar='PATH',
        help=(
            'Set the machine-local LS-DYNA executable path for the SHPB '
            'simulation runner.  Writes paths.json and exits.  Pass '
            '"default" to clear it.'
        ),
    )
    parser.add_argument(
        '--set-sim-ncpu', type=int, metavar='N',
        help='Set the LS-DYNA solver core count. Writes paths.json and exits.',
    )
    parser.add_argument(
        '--set-sim-memory', type=int, metavar='GB',
        help='Set the LS-DYNA solver memory allocation (GB). Writes paths.json and exits.',
    )
    parser.add_argument(
        '--allow-power-throttling', action='store_true',
        help=(
            'Honour the OS default background-app throttling.  '
            'Without this flag (the default), the app opts out of '
            'Windows EcoQoS so calibration training keeps full clock '
            'when the window loses focus.  No effect on non-Windows '
            'platforms.'
        ),
    )
    sync_mode = parser.add_mutually_exclusive_group()
    sync_mode.add_argument(
        '--sync', action='store_true',
        help=(
            'Enable in-app hub sync for this session (pull on launch, push '
            'on save and exit).  Sync is off by default; use --set-sync on '
            'to enable it permanently on this machine.'
        ),
    )
    sync_mode.add_argument(
        '--no-sync', action='store_true',
        help=(
            'Disable in-app hub sync for this session, overriding a '
            'machine-level --set-sync on.  The app is fully usable offline; '
            'the data tree stays exactly as it is on disk.'
        ),
    )
    parser.add_argument(
        '--set-sync', choices=('on', 'off', 'default'),
        help=(
            'Persist the hub-sync choice for this machine.  "on" syncs the '
            'data tree with its git remote on every launch; "off" records a '
            'deliberate opt-out; "default" removes the setting (sync off).  '
            'Writes paths.json and exits; takes effect next launch.'
        ),
    )
    parser.add_argument(
        '--no-update', action='store_true',
        help=(
            'Launch without updating the code first.  By default a GUI '
            'launch from a git checkout on main fast-forwards to the newest '
            'published version; see dynamat.updater.'
        ),
    )
    parser.add_argument(
        '--set-update', choices=('on', 'off', 'default'),
        help=(
            'Persist whether GUI launches update the code on this machine '
            '(default: on).  Writes paths.json and exits.'
        ),
    )
    parser.add_argument(
        '--reprocess', nargs='+', metavar='SPECIMEN',
        help=(
            'Headlessly recompute saved SHPB series uncertainties for one or '
            'more specimens from their current dimensions, reusing the saved '
            'aligned pulses (no GUI, no alignment re-run).  Reads existing '
            'processed/ files and rewrites TTL uncertainty literals only — it '
            'does NOT regenerate processed/ (see --regenerate).  Dry run by '
            'default — reports the per-series old->new deltas; add --apply to '
            'rewrite each test TTL (only if the reproduction gate passes).'
        ),
    )
    parser.add_argument(
        '--regenerate', action='store_true',
        help=(
            'Headlessly rebuild specimens\' processed/ signal files from raw/ '
            'plus the parameters stored on the test TTL — the inverse of '
            '--reprocess, and what makes a fresh clone usable (processed/ is '
            'gitignored as regenerable).  Select targets with exactly one of '
            '--all, --missing, or --single-runs.  Stored alignment shifts are '
            'applied; the stochastic search is never re-run.  Dry run by '
            'default; add --apply to write.  Where a processed/ file already '
            'exists every shared column is compared, not overwritten, unless '
            '--force.'
        ),
    )
    regen_mode = parser.add_mutually_exclusive_group()
    regen_mode.add_argument(
        '--all', dest='regen_all', action='store_true',
        help='With --regenerate, target every specimen holding an SHPB test '
             'TTL.',
    )
    regen_mode.add_argument(
        '--missing', dest='regen_missing', action='store_true',
        help='With --regenerate, target only specimens whose processed/ '
             'output is absent — the fresh-clone case.  Leaves existing '
             'archives untouched.',
    )
    regen_mode.add_argument(
        '--single-runs', dest='regen_single', nargs='+', metavar='SPECIMEN',
        help='With --regenerate, target the named specimens, e.g. '
             '--single-runs DYNML-SS316-0040 DYNML-SS316-0033.',
    )
    parser.add_argument(
        '--apply', action='store_true',
        help='With --reprocess or --regenerate, write to disk '
             '(default is a dry run).',
    )
    parser.add_argument(
        '--force', action='store_true',
        help='With --regenerate, write even when the regenerated data '
             'disagrees with an existing processed/ file, or when the '
             'comparison could not run at all — needed when that reference '
             'predates a deliberate analysis change.',
    )

    if sys.argv[1:2] == ["specimen"]:
        from dynamat.services.cli import main as specimen_main

        return specimen_main(sys.argv[2:])
    if sys.argv[1:2] == ["shpb"]:
        from dynamat.services.shpb_cli import main as shpb_main

        return shpb_main(sys.argv[2:])
    if sys.argv[1:2] == ["catalog"]:
        from dynamat.services.catalog_cli import main as catalog_main

        return catalog_main(sys.argv[2:])
    if sys.argv[1:2] == ["design"]:
        from dynamat.services.design_cli import main as design_main

        return design_main(sys.argv[2:])

    args = parser.parse_args()

    # Path-management commands run before ensure_directories: the user may
    # be setting a location precisely because the current one is missing
    # (unmounted device), and they write-and-exit without touching the
    # data tree.
    if args.set_data_dir is not None or args.set_restricted_dir is not None:
        set_data_path(
            data_dir=args.set_data_dir,
            restricted_dir=args.set_restricted_dir,
        )
        return 0
    if (
        args.set_lsdyna_exe is not None
        or args.set_sim_ncpu is not None
        or args.set_sim_memory is not None
    ):
        set_solver_settings_cli(
            lsdyna_exe=args.set_lsdyna_exe,
            sim_ncpu=args.set_sim_ncpu,
            sim_memory_gb=args.set_sim_memory,
        )
        return 0
    if args.set_sync is not None:
        set_sync_cli(args.set_sync)
        return 0
    if args.set_update is not None:
        set_update_cli(args.set_update)
        return 0
    if args.show_paths:
        show_data_paths()
        return 0

    Config.ensure_directories()
    if args.allow_power_throttling:
        Config.DISABLE_POWER_THROTTLING = False
    if args.sync:
        Config.SYNC_ENABLED = True
    elif args.no_sync:
        Config.SYNC_ENABLED = False
    setup_logging(args.debug)
    logger = logging.getLogger(__name__)

    try:
        if args.reprocess:
            return _run_reprocess(args.reprocess, apply=args.apply)

        if args.regenerate:
            return _run_regenerate(
                all_=args.regen_all,
                missing=args.regen_missing,
                single_runs=args.regen_single,
                apply=args.apply, force=args.force,
            )

        if args.info:
            show_system_info()
            return 0

        if args.check_ontology:
            return 0 if check_ontology() else 1

        if args.validate is not None:
            return run_validate(args.validate)

        if args.nogui:
            logger.info("Running in command-line mode")
            print("DynaMat Platform - Command Line Mode")
            print("GUI disabled (--nogui).")
            print("Use --help for available options.")
            return 0

        try:
            import PyQt6.QtWidgets  # noqa: F401 — probe: Qt loads at all
        except ImportError as e:
            logger.error("GUI not available: %s", e)
            print(_QT_LOAD_HELP.format(error=e), file=sys.stderr)
            return 1
        # Imported only on this branch, so no side command above loads Qt.
        from dynamat.gui.app import main as gui_main

        notice = sync_off_notice(explicit_off=args.no_sync)
        if notice:
            logger.warning(notice)
        if updater.launch_notice is not None:
            logger.info("Code update: %s", updater.launch_notice.summary)
            if updater.launch_notice.detail:
                logger.warning(updater.launch_notice.detail)
        logger.info("Launching GUI application")
        return gui_main()

    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        return 0

    except Exception as e:
        logger.error(f"Application failed to start: {e}", exc_info=True)
        print(f"\nError: {e}")
        print("Use --debug for more detailed error information.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""
Command-line entry point for the DynaMat Platform desktop application.

Role
----
Wires up logging, ensures the user-data tree exists, and dispatches to one
of three commands: launch the PyQt6 GUI, validate the ontology, or print
system diagnostics. The actual GUI bootstrap lives in
:func:`dynamat.gui.app.main`; this module owns argument parsing and the
non-GUI side commands.

Invoked via ``python -m dynamat`` or the installed ``dynamat`` console
script.

Ontology Terms
--------------
- ``dyn:Specimen`` — exercised by ``--validate`` to confirm the ontology
  loaded with a non-empty form-property catalogue

Related Modules
---------------
- :mod:`dynamat.gui.app` — owns :class:`DynaMatApp` and the GUI ``main()``
- :mod:`dynamat.ontology.manager` — loaded for ``--validate``
- :mod:`dynamat.config` — paths and ``ensure_directories``
"""
from __future__ import annotations

import argparse
import logging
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

from dynamat.config import Config, config  # noqa: E402
from dynamat.gui.app import main as gui_main  # noqa: E402
from dynamat.ontology import OntologyManager  # noqa: E402

PROJECT_ROOT: Path = Path(__file__).parent.parent.parent


def setup_logging(debug: bool = False) -> None:
    """
    Configure root logging to ``logs/dynamat.log`` and stdout.

    Creates the ``logs/`` directory under ``PROJECT_ROOT`` on first call.
    The file handler opens in write mode (``'w'``) so every launch starts
    with a clean log — paste-friendly when surfacing bugs to a reviewer
    or to Claude.  The previous run's log can be recovered from
    ``dynamat.log.prev`` (rotated in here before truncation).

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

    log_path = log_dir / "dynamat.log"
    prev_path = log_dir / "dynamat.log.prev"
    # Keep the previous run available as ``dynamat.log.prev`` so a crash
    # one launch ago isn't lost when the new launch truncates the file.
    if log_path.exists():
        try:
            if prev_path.exists():
                prev_path.unlink()
            log_path.replace(prev_path)
        except OSError:
            # Best-effort rotation; never block startup on a logging
            # housekeeping failure.
            pass

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, mode='w', encoding='utf-8'),
            logging.StreamHandler(sys.stdout),
        ],
    )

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


def validate_ontology() -> bool:
    """
    Load the ontology and confirm the ``dyn:Specimen`` form catalogue resolves.

    Used by the ``--validate`` CLI flag for a fast sanity check during
    install / upgrade. Loads the full ontology graph, fetches form metadata
    for ``dyn:Specimen``, and lists the form groups. Prints status to stdout
    in CLI-tool style (this is a user-facing command).

    Returns
    -------
    bool
        True on successful load + lookup, False on any exception.
    """
    print("Validating DynaMat ontology...")
    try:
        manager = OntologyManager()
        print(f"Ontology loaded successfully with {len(manager.graph)} triples")

        specimen_uri = "https://dynamat.utep.edu/ontology#Specimen"
        class_metadata = manager.get_class_metadata_for_form(specimen_uri)
        print(f"[OK] Specimen class found with {len(class_metadata.properties)} properties")

        form_groups = class_metadata.get_ordered_groups()
        print(f"[OK] Form groups found: {', '.join(form_groups)}")

        print("\nOntology validation passed!")
        return True

    except Exception as e:
        print(f"[FAIL] Ontology validation failed: {e}")
        return False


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


def show_system_info() -> None:
    """
    Print Python, platform, PyQt6, and project-path diagnostics to stdout.

    Used by the ``--info`` CLI flag. Loads :mod:`PyQt6` lazily so callers
    without Qt installed can still inspect Python + path state without an
    ImportError.
    """
    import platform
    from PyQt6.QtCore import QT_VERSION_STR

    print("DynaMat Platform - System Information")
    print("=====================================")
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"PyQt6 version: {QT_VERSION_STR}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Ontology directory: {config.ONTOLOGY_DIR}")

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

    # Built once: the specimen tree is the same for every target, and
    # re-parsing it per specimen made a sweep quadratic in tree size.
    specimen_loader = SpecimenLoader(om)
    specimen_loader.load_specimen_files()

    skipped = 0
    written = 0
    gated = 0
    for specimen_id in specimen_ids:
        result = regenerate_specimen(
            specimen_id, om, apply=apply, force=force,
            specimen_loader=specimen_loader,
        )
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
    Parse argv, set up logging, and dispatch to GUI / validate / info.

    Returns
    -------
    int
        Process exit code. 0 on success, 1 on validation failure or
        unhandled exception.
    """
    parser = argparse.ArgumentParser(
        prog="dynamat",
        description="DynaMat Platform - Dynamic Materials Testing Data Management",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    dynamat                  # Launch GUI application
    dynamat --debug          # Launch with debug logging
    dynamat --validate       # Validate ontology only
    dynamat --info           # Show system information
    dynamat --set-lsdyna-exe "C:/Program Files/ANSYS Inc/v241/ansys/bin/winx64/lsdyna_dp.exe"
        """,
    )
    parser.add_argument('--debug', action='store_true', help='Enable debug logging')
    parser.add_argument('--validate', action='store_true', help='Validate ontology and exit')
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
    parser.add_argument(
        '--no-sync', action='store_true',
        help=(
            'Disable in-app hub sync for this session (no pull on launch, '
            'no push on exit).  The app is fully usable offline; the data '
            'tree stays exactly as it is on disk.'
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
    if args.show_paths:
        show_data_paths()
        return 0

    Config.ensure_directories()
    if args.allow_power_throttling:
        Config.DISABLE_POWER_THROTTLING = False
    if args.no_sync:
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

        if args.validate:
            return 0 if validate_ontology() else 1

        if not args.nogui:
            try:
                import PyQt6.QtWidgets  # noqa: F401 — import-only availability probe
                gui_available = True
            except Exception as e:
                logger.warning(f"GUI not available: {e}")
                gui_available = False
                args.nogui = True
        else:
            gui_available = False

        if args.nogui or not gui_available:
            logger.info("Running in command-line mode")
            print("DynaMat Platform - Command Line Mode")
            print("GUI mode not available or disabled.")
            print("Use --help for available options.")
            return 0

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

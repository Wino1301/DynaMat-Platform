"""
Orchestrate one (or a batch of) SHPB LS-DYNA simulation runs.

Role
----
The consumer half of the SHPB-sim pipeline. For each specimen it:

1. resolves inputs + verdicts readiness (:func:`...sim.resolver`);
2. allocates a ``SimRun_NNN`` folder under the specimen;
3. strips the placeholder ``*MAT`` from the sets-bearing mesh k-file so
   the deck owns the calibrated material card (the LOCKED "strip at run
   time" decision — a duplicate ``mid`` in both the ``*INCLUDE``'d mesh
   and the deck would error in LS-DYNA);
4. assembles the deck (:func:`...sim.deck_builder.build_deck`);
5. solves with LS-DYNA (``run_dyna``) — **gated**, workstation-only —
   and reads the build that solved from the solver's banner
   (:func:`read_solver_build`);
6. post-processes the ``binout`` into a stress-strain CSV (:mod:`...sim.
   postprocess`) — **gated**, needs ``ansys.dpf.core``;
7. writes the SimRun bundle TTL (:func:`...gui.parsers.simulation_writer`).

Portability split
-----------------
The mesh ``*MAT`` strip + specimen-geometry read are pure and unit-tested.
Deck assembly needs ``ansys.dyna.core`` (lazy). The solve + ``binout``
read need the LS-DYNA executable + ``ansys.dpf.core`` and a real solver
output — not reproducible in CI. ``solve=False`` assembles the deck and
writes a ``Planned`` bundle without solving, useful for inspecting the
assembled deck off-workstation.

Ontology Terms
--------------
- ``dyn:hasOriginalHeight`` / ``dyn:hasOriginalCrossSection`` /
  ``dyn:hasOriginalDiameter`` — specimen geometry read by
  :func:`specimen_geometry` for the stress-strain reduction
- ``dyn:SHPBSimulationActivity`` — the run record written per solve via
  :mod:`dynamat.gui.parsers.simulation_writer`
- ``dyn:hasSolverVersion`` / ``dyn:hasSolverRevision`` /
  ``dyn:hasSolverPrecision`` — the solver build, as
  :func:`read_solver_build` reads it from the run's logs

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.resolver` — input resolution
- :mod:`dynamat.mechanical.shpb.sim.deck_builder` — deck assembly
- :mod:`dynamat.mechanical.shpb.sim.postprocess` — binout → stress-strain
- :mod:`dynamat.gui.parsers.simulation_writer` — SimRun bundle TTL
"""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from ._rdf import DYN, parse_ttl, qv_numeric
from .resolver import (
    ResolvedSimInputs,
    list_specimen_mesh_candidates,
    mesh_file,
    resolve_specimen_sim_inputs,
    source_file,
)

if TYPE_CHECKING:
    from ....ontology.manager import OntologyManager
    from .deck_config import SimDeckConfig

logger = logging.getLogger(__name__)

#: A *MAT keyword whose block is dropped when stripping a mesh for a deck.
_MAT_KEYWORD = re.compile(r"^\s*\*MAT", re.IGNORECASE)
_KEYWORD = re.compile(r"^\s*\*")
#: The *PART keyword whose data cards carry the EOSID field to be stamped.
_PART_KEYWORD = re.compile(r"^\s*\*PART\b", re.IGNORECASE)
#: A *PART data card: whitespace-separated integers (pid, secid, mid, ...).
_PART_DATA = re.compile(r"^\s*\d+(?:\s+\d+)+\s*$")
#: LS-DYNA reads *PART card 2 as 8I10 — ten columns per field, unlike the
#: I8 used for *ELEMENT_SOLID / *NODE. A card written 8-wide still parses
#: while every field after `mid` is zero (the spaces absorb the shift), but
#: a non-zero EOSID lands half in field 4 and half in field 5: an 8-wide
#: "...       1       0" reads back as EOS ID 10, not 1. Cards are always
#: re-emitted at this width, whatever the source used.
_PART_FIELD_WIDTH = 10

#: LS-DYNA prints its termination banner letter-spaced ("E r r o r   t ...").
_ERROR_TERMINATION = re.compile(
    r"E\s+r\s+r\s+o\s+r\s+t\s+e\s+r\s+m\s+i\s+n\s+a\s+t\s+i\s+o\s+n"
)
#: A solver diagnostic header, e.g. "*** Error 20386 (STR+386)".
_SOLVER_ERROR = re.compile(r"^\s*\*\*\*\s+Error\s+\d+", re.IGNORECASE)
#: Solver outputs scanned for an error termination, in reporting order.
_SOLVER_LOGS: tuple[str, ...] = ("messag", "lsrun.out.txt", "d3hsp")
#: Cap on solver-error lines quoted into the raised message.
_MAX_REPORTED_ERROR_LINES = 12
#: One field of LS-DYNA's start-up banner, e.g. "|  Revision: R14.1.1-8-g2ef819c24f   |".
_BANNER_FIELD = re.compile(r"^\s*\|\s*(Version|Revision|Precision)\s*:\s*(.*?)\s*\|\s*$")
#: Lines read from the top of a log for the banner (it ends near line 75; d3hsp runs to MBs).
_BANNER_LINES = 200

#: Whether this platform can pin the solver to a CPU set. The
#: sched_*affinity pair is Linux-only — absent on Windows and macOS.
_CAN_PIN_CPUS: bool = hasattr(os, "sched_setaffinity")


# ----------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------

def strip_materials_from_kfile(text: str) -> str:
    """
    Remove every ``*MAT...`` keyword block from LS-DYNA k-file *text*.

    A keyword block is its ``*KEYWORD`` header plus the following lines
    (``$`` comments + data) up to — but excluding — the next line starting
    with ``*``. Dropping the mesh's placeholder ``*MAT_ELASTIC`` lets the
    assembled deck supply the calibrated material card without a duplicate
    ``mid`` (which LS-DYNA rejects). Idempotent — a mesh already exported
    with ``emit_materials=False`` passes through unchanged.

    Parameters
    ----------
    text : str
        Full k-file contents.

    Returns
    -------
    str
        The k-file with all ``*MAT`` blocks removed.
    """
    out: list[str] = []
    skipping = False
    for line in text.splitlines(keepends=True):
        if _KEYWORD.match(line):
            skipping = bool(_MAT_KEYWORD.match(line))
        if not skipping:
            out.append(line)
    return "".join(out)


def set_part_eos_ids(text: str, eos_by_mid: Mapping[int, int]) -> str:
    """
    Stamp the ``EOSID`` field of ``*PART`` cards whose ``mid`` needs an EOS.

    A ``*PART`` data card is ``pid, secid, mid, eosid, hgid, grav, adpopt,
    tmid``; the mesh exporter writes ``eosid = 0`` because it does not know
    the material. Deviatoric-only materials (``*MAT_MODIFIED_ZERILLI_
    ARMSTRONG``) need the part to point at their EOS or LS-DYNA aborts the
    input phase with ``*** Error 20386``, so the deck assembler stamps the
    field on its own stripped copy of the mesh.

    A rewritten card is re-emitted at :data:`_PART_FIELD_WIDTH` regardless
    of the source's column layout — the width the solver actually reads, and
    the one an 8-wide mesh card silently violates once ``EOSID`` is non-zero.
    Parts whose ``mid`` is absent from *eos_by_mid* pass through
    byte-identical, so the function is a no-op for self-contained materials
    and idempotent.

    Parameters
    ----------
    text : str
        Full k-file contents.
    eos_by_mid : mapping of int to int
        ``{mid: eosid}``, as returned by
        :func:`~dynamat.mechanical.shpb.sim.material_cards.eos_ids_for_specs`.

    Returns
    -------
    str
        The k-file with the matching ``*PART`` cards updated.

    Notes
    -----
    Only the plain ``*PART`` keyword is handled — its optional variants
    (``*PART_CONTACT`` and friends) carry extra data cards that would need
    their own card-position tracking. The lattice exporter writes plain
    ``*PART`` cards only.
    """
    if not eos_by_mid:
        return text

    out: list[str] = []
    in_part = False
    for line in text.splitlines(keepends=True):
        if _KEYWORD.match(line):
            in_part = bool(_PART_KEYWORD.match(line))
        if in_part and _PART_DATA.match(line):
            fields = line.split()
            eosid = eos_by_mid.get(int(fields[2]))
            if eosid is not None:
                while len(fields) < 4:
                    fields.append("0")
                fields[3] = str(eosid)
                line = "".join(
                    f"{f:>{_PART_FIELD_WIDTH}}" for f in fields
                ) + "\n"
        out.append(line)
    return "".join(out)


def write_material_free_mesh(
    src_kfile: Path,
    dst_kfile: Path,
    *,
    eos_by_mid: Mapping[int, int] | None = None,
) -> Path:
    """
    Write a ``*MAT``-stripped copy of *src_kfile* to *dst_kfile*.

    Parameters
    ----------
    src_kfile : pathlib.Path
        The sets-bearing mesh k-file, which carries a placeholder ``*MAT``.
    dst_kfile : pathlib.Path
        Destination for the stripped copy; parent directories are created.
    eos_by_mid : mapping of int to int, optional
        ``{mid: eosid}`` for materials whose card needs a paired ``*EOS_*``;
        the matching ``*PART`` cards get their ``EOSID`` stamped
        (:func:`set_part_eos_ids`). Omit when every material is
        self-contained.

    Returns
    -------
    pathlib.Path
        ``dst_kfile``. The deck ``*INCLUDE``s this copy and owns the
        calibrated material card itself — leaving the placeholder in place
        would duplicate the ``mid`` and error in LS-DYNA.
    """
    src_kfile = Path(src_kfile)
    dst_kfile = Path(dst_kfile)
    dst_kfile.parent.mkdir(parents=True, exist_ok=True)
    text = strip_materials_from_kfile(src_kfile.read_text(errors="ignore"))
    if eos_by_mid:
        text = set_part_eos_ids(text, eos_by_mid)
    dst_kfile.write_text(text, encoding="utf-8")
    return dst_kfile


def scan_solver_output(text: str) -> tuple[bool, list[str]]:
    """
    Read an LS-DYNA log for an error termination and its diagnostics.

    Pure — takes the log text so it is testable without a solver.

    Parameters
    ----------
    text : str
        Contents of a solver log (``messag``, ``lsrun.out.txt``, ``d3hsp``).

    Returns
    -------
    tuple[bool, list[str]]
        ``(error_terminated, error_lines)``. The lines are the ``*** Error
        NNNNN`` headers with their indented continuation text, whitespace-
        collapsed and de-duplicated in first-seen order — the solver repeats
        each diagnostic across its logs.
    """
    lines = text.splitlines()
    errors: list[str] = []
    i = 0
    while i < len(lines):
        if _SOLVER_ERROR.match(lines[i]):
            block = [lines[i].strip()]
            i += 1
            # Continuation lines are indented and non-empty.
            while i < len(lines) and lines[i].startswith(" ") and lines[i].strip():
                block.append(lines[i].strip())
                i += 1
            message = " ".join(block)
            if message not in errors:
                errors.append(message)
        else:
            i += 1
    return bool(_ERROR_TERMINATION.search(text)), errors


class SolverBuild(NamedTuple):
    """The solver build a run used, each field as the solver printed it (``None``: not printed)."""

    version: str | None
    revision: str | None
    precision: str | None


def parse_solver_banner(text: str) -> SolverBuild | None:
    """
    Read the version, revision and precision from LS-DYNA's start-up banner.

    Parameters
    ----------
    text : str
        The top of a solver log (``messag``, ``lsrun.out.txt``, ``d3hsp``).

    Returns
    -------
    SolverBuild or None
        The first ``Version :``, ``Revision:`` and ``Precision :`` fields
        of the banner, whitespace-trimmed; ``None`` when the text prints
        none of them.
    """
    found: dict[str, str] = {}
    for line in text.splitlines():
        match = _BANNER_FIELD.match(line)
        if match:
            found.setdefault(match.group(1).lower(), match.group(2))
    if not found:
        return None
    return SolverBuild(found.get("version"), found.get("revision"), found.get("precision"))


def read_solver_build(work_dir: Path) -> SolverBuild | None:
    """
    Read the build that solved in *work_dir* from the first log that prints the banner.

    Scans :data:`_SOLVER_LOGS` in order, the first :data:`_BANNER_LINES`
    lines of each.

    Parameters
    ----------
    work_dir : pathlib.Path
        The run folder the solver wrote into.

    Returns
    -------
    SolverBuild or None
        ``None`` when no log exists or none prints the banner.
    """
    for name in _SOLVER_LOGS:
        log = Path(work_dir) / name
        if not log.is_file():
            continue
        with log.open(encoding="utf-8", errors="ignore") as handle:
            head = "".join(line for _, line in zip(range(_BANNER_LINES), handle))
        build = parse_solver_banner(head)
        if build is not None:
            return build
    return None


def check_error_termination(work_dir: Path) -> None:
    """
    Raise if LS-DYNA error-terminated in *work_dir*.

    Scans :data:`_SOLVER_LOGS` in order and raises on the first log that
    reports an error termination, quoting the solver's own ``*** Error``
    diagnostics so the failure is actionable without opening the run folder.
    Silent when no log reports one — including when no log exists at all,
    since a solve that never started is caught by the caller's own failure.

    Parameters
    ----------
    work_dir : pathlib.Path
        The run folder the solver wrote into.

    Raises
    ------
    RuntimeError
        When a log reports an error termination.
    """
    for name in _SOLVER_LOGS:
        log = Path(work_dir) / name
        if not log.is_file():
            continue
        terminated, errors = scan_solver_output(log.read_text(errors="ignore"))
        if not terminated:
            continue
        detail = (
            "; ".join(errors[:_MAX_REPORTED_ERROR_LINES])
            if errors else "no *** Error diagnostic in the log"
        )
        raise RuntimeError(
            f"LS-DYNA error termination (see {log.name}): {detail}"
        )


def specimen_geometry(specimen_dir: Path) -> tuple[float | None, float | None]:
    """
    Read ``(height_mm, cross_section_mm2)`` from a specimen's TTL.

    Both come from QuantityValue BNodes on the specimen
    (``dyn:hasOriginalHeight`` + ``dyn:hasOriginalCrossSection``). When the
    cross-section is absent it is derived from ``dyn:hasOriginalDiameter``
    (πd²/4). Either element may be ``None`` when the specimen TTL lacks it.

    Parameters
    ----------
    specimen_dir : pathlib.Path
        Specimen folder; the first ``*_specimen.ttl`` in it is read.

    Returns
    -------
    tuple of (float or None, float or None)
        ``(height_mm, cross_section_mm2)``. Both are ``None`` when no
        specimen TTL is present or it fails to parse.
    """
    ttl = next(Path(specimen_dir).glob("*_specimen.ttl"), None)
    if ttl is None:
        return None, None
    g = parse_ttl(ttl)
    if g is None:
        return None, None

    subj = next(iter(g.subjects(DYN.hasOriginalHeight, None)), None)
    if subj is None:
        subj = next(iter(g.subjects(DYN.hasMaterial, None)), None)
    if subj is None:
        return None, None

    height = qv_numeric(g, subj, DYN.hasOriginalHeight)
    area = qv_numeric(g, subj, DYN.hasOriginalCrossSection)
    if area is None:
        diameter = qv_numeric(g, subj, DYN.hasOriginalDiameter)
        if diameter is not None:
            import math
            area = math.pi * (diameter ** 2) / 4.0
    return height, area


# ----------------------------------------------------------------------
# Outcome
# ----------------------------------------------------------------------

@dataclass
class SimRunOutcome:
    """
    Result of one specimen's simulation attempt.

    Attributes
    ----------
    specimen_id : str
        The specimen run.
    status : str
        ``Completed`` / ``Failed`` / ``Planned`` / ``Skipped``.
    resolved : ResolvedSimInputs
        The resolver verdict (carries ``issues`` / ``warnings``).
    run_number : int or None
        Allocated ``SimRun_NNN`` slot (None when skipped before allocation).
    deck_path, csv_path, ttl_path : pathlib.Path or None
        Assembled deck, stress-strain CSV, and bundle TTL when produced.
    message : str
        Human-readable summary / failure reason.
    """

    specimen_id: str
    status: str
    resolved: ResolvedSimInputs
    run_number: int | None = None
    deck_path: Path | None = None
    csv_path: Path | None = None
    ttl_path: Path | None = None
    message: str = ""
    warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# Deck assembly (needs ansys.dyna.core — lazy)
# ----------------------------------------------------------------------

def prepare_deck(
    resolved: ResolvedSimInputs,
    run_dir: Path,
    *,
    deck_config: "SimDeckConfig | None" = None,
    mid: int = 1,
    deck_filename: str | None = None,
    mesh_filename: str = "mesh.k",
) -> tuple[Path, Path]:
    """
    Strip the mesh + assemble the LS-DYNA deck into *run_dir*.

    Writes a ``*MAT``-free copy of the resolved mesh k-file, reads the
    incident-velocity IC, and assembles + exports the deck (``*INCLUDE``ing
    the stripped mesh by basename so the run folder is portable). Requires
    a sim-ready :class:`ResolvedSimInputs` (mesh + spec + processed CSV present).

    When the resolved material is deviatoric-only (Zerilli-Armstrong /
    MAT_065) the mesh copy also gets its ``*PART`` ``EOSID`` stamped, to
    match the ``*EOS_*`` card the deck assembler emits beside the material.

    The deck opens with ``$`` comment lines naming the card, the ranges it
    was trained over and where this deck's loading signal leaves them
    (:func:`~.applicability.deck_comment`, from the resolver's
    ``range_warnings``); each warning is also logged, for headless runs.

    Parameters
    ----------
    resolved : ResolvedSimInputs
        Must carry ``mesh_kfile``, ``material_spec``, ``processed_csv``.
    run_dir : pathlib.Path
        Destination folder (created if absent).
    deck_config : SimDeckConfig, optional
        Run-invariant deck settings; defaults to :class:`SimDeckConfig`.
    mid : int, optional
        Material id (must match the mesh ``*PART`` mid).
    deck_filename : str, optional
        Output deck filename; defaults to ``deck.k``.
    mesh_filename : str, optional
        Stripped-mesh filename inside *run_dir* (``*INCLUDE`` target).

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        ``(mesh_path, deck_path)``.

    Raises
    ------
    ValueError
        When a required resolved input is missing.
    """
    from .applicability import deck_comment
    from .deck_builder import build_deck, export_deck
    from .ic import read_incident_velocity
    from .material_cards import eos_ids_for_specs

    if resolved.mesh_kfile is None:
        raise ValueError("resolved.mesh_kfile is None — nothing to assemble")
    if resolved.material_spec is None:
        raise ValueError("resolved.material_spec is None — no material card")
    if resolved.processed_csv is None:
        raise ValueError("resolved.processed_csv is None — no incident velocity")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    ic = read_incident_velocity(resolved.processed_csv)

    spec = resolved.material_spec
    if spec.mid != mid:
        from dataclasses import replace
        spec = replace(spec, mid=mid)

    # Stamp *PART EOSID before writing the mesh — deviatoric-only materials
    # (MAT_065) need the part to reference the EOS the deck emits.
    mesh_path = write_material_free_mesh(
        resolved.mesh_kfile, run_dir / mesh_filename,
        eos_by_mid=eos_ids_for_specs([spec]),
    )

    deck = build_deck(
        mesh_filename=mesh_filename,
        material_specs=[spec],
        incident_velocity=ic,
        config=deck_config,
        title=f"DynaMat SHPB Simulation - {resolved.specimen_id}",
    )
    # Which card the deck holds, what it was trained over, and where this
    # deck's signal leaves it, for whoever opens the deck.
    deck.comment_header = deck_comment(
        resolved.card_run_name, resolved.jc_card_uri, resolved.card_ranges,
        resolved.range_warnings)
    for warning in resolved.range_warnings:
        logger.warning("%s: %s", resolved.specimen_id, warning)
    deck_path = export_deck(deck, run_dir / (deck_filename or "deck.k"))
    return mesh_path, deck_path


# ----------------------------------------------------------------------
# Solve + post-process (gated — workstation-only)
# ----------------------------------------------------------------------

def solve_lsdyna(
    deck_path: Path,
    *,
    exe: str,
    ncpu: int,
    memory_gb: int,
    cpu_affinity: str | None = None,
) -> None:
    """
    Run LS-DYNA on *deck_path* (gated — needs the solver + ansys.dyna.core).

    Thin wrapper over ``ansys.dyna.core.run.run_dyna``. Runs in the deck's
    directory so solver outputs (``binout`` / ``d3plot``) land beside it.

    The configured *exe* is passed through as ``executable``; without it
    ``run_dyna`` ignores our path entirely and probes for a unified Ansys
    install, which this workstation does not have (LS-DYNA is a standalone
    ``/opt/lsdyna`` tree), raising ``ValueError: No Ansys installation
    found``.

    ``memory_unit`` is ``MemoryUnit.MB`` and *not* ``.GB``, despite the
    caller's value being named ``memory_gb`` — do not "fix" this. pydyna
    only appends a suffix (``m`` / ``G``); LS-DYNA reads the number as a
    count of **words**, not bytes, and the workstation solver is single
    precision (I4R4), so its word count must fit in a 32-bit int. ``16G``
    is 1.6e10 words and dies before the input phase with ``*** Error 10904
    ... Integer in *KEYWORD or command line overflows the machine limits``.
    ``16m`` is 16 Mwords = 64 MB, which is what the run actually gets. See
    the ``memory_gb`` note below.

    Parameters
    ----------
    deck_path : pathlib.Path
        The assembled ``.k`` deck to solve.
    exe : str, keyword-only
        Path to the LS-DYNA executable.
    ncpu : int, keyword-only
        Processor count passed to the solver.
    memory_gb : int, keyword-only
        Solver memory pool. Named GB for historical reasons but passed as
        Mwords (see above) — 16 is 64 MB, not 16 GB. LS-DYNA reports the
        pool it actually needs in ``d3hsp`` when the allocation is short.
        Measured flat from 6m to 400m on a 58k-element specimen deck, so
        it is a floor to clear, not a knob to tune.
    cpu_affinity : str or None, keyword-only
        ``taskset``-style CPU list (e.g. ``"8-23"``) to confine the solver
        to, or ``None`` to let the OS place threads. Applied with
        :func:`os.sched_setaffinity` on the calling thread rather than by
        wrapping the command, because ``run_dyna`` shells out through
        ``os.system`` and the child inherits the forking thread's mask.
        The previous mask is restored afterwards so a GUI worker thread
        does not leak the pin.

        ``os.sched_setaffinity`` is Linux-only. On Windows and macOS the
        request is logged and skipped rather than raised: pinning is a
        throughput optimisation, not a correctness requirement, so a
        ``paths.json`` shared between a Linux and a Windows workstation
        must not turn into a failed solve on the latter.

    Raises
    ------
    RuntimeError
        When LS-DYNA error-terminated. ``run_dyna`` returns normally on a
        failed solve, so the solver logs are scanned afterwards
        (:func:`check_error_termination`); without that the run is recorded
        ``Completed`` and the failure only surfaces downstream as an opaque
        post-processing error on the ``binout`` that was never written.
    """
    from ansys.dyna.core.run import run_dyna
    from ansys.dyna.core.run.options import MemoryUnit

    deck_path = Path(deck_path)
    previous_mask: set[int] | None = None
    if cpu_affinity and not _CAN_PIN_CPUS:
        logger.warning(
            "Ignoring sim_cpu_affinity=%s: CPU pinning needs "
            "os.sched_setaffinity, which this platform does not provide.",
            cpu_affinity,
        )
    elif cpu_affinity:
        from ....config import parse_cpu_list
        previous_mask = os.sched_getaffinity(0)
        os.sched_setaffinity(0, parse_cpu_list(cpu_affinity))
        logger.info("Pinned LS-DYNA to CPUs %s", cpu_affinity)
    try:
        run_dyna(
            str(deck_path),
            executable=str(exe),
            ncpu=ncpu,
            memory=memory_gb,
            memory_unit=MemoryUnit.MB,
            working_directory=str(deck_path.parent),
            stream=True,
        )
    finally:
        if previous_mask is not None:
            os.sched_setaffinity(0, previous_mask)
    check_error_termination(deck_path.parent)


def postprocess_run(
    binout_path: Path,
    *,
    specimen_dir: Path,
    out_csv: Path,
) -> Path:
    """
    Reduce a solved ``binout`` into a stress-strain CSV (gated).

    Reads the displacement / force series (:func:`...postprocess.
    read_binout_series`, needs ``ansys.dpf.core``), reduces them with the
    specimen geometry (:func:`...postprocess.compute_stress_strain`, pure),
    and writes the CSV.

    Parameters
    ----------
    binout_path : pathlib.Path
        The solver's ``binout`` file.
    specimen_dir : pathlib.Path, keyword-only
        Specimen folder whose TTL supplies height + cross-section for the
        stress-strain reduction.
    out_csv : pathlib.Path, keyword-only
        Destination CSV path; parent directories are created.

    Returns
    -------
    pathlib.Path
        The written CSV path (``out_csv``, resolved).

    Raises
    ------
    ValueError
        When the specimen geometry can't be read — a missing height or
        cross-section makes the reduction meaningless rather than merely
        imprecise, so it fails loudly instead of emitting a wrong curve.
    """
    from .postprocess import compute_stress_strain, read_binout_series

    height_mm, area_mm2 = specimen_geometry(specimen_dir)
    if not height_mm or not area_mm2:
        raise ValueError(
            f"Specimen geometry missing (height={height_mm}, area={area_mm2}) "
            f"for {specimen_dir}"
        )

    time, disp_z, force_z = read_binout_series(binout_path)
    result = compute_stress_strain(
        time, disp_z, force_z,
        specimen_height_mm=height_mm, specimen_area_mm2=area_mm2,
    )
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_dataframe().to_csv(out_csv, index=False)
    return out_csv


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------

# Raised when a run would be written without an operator (review finding
# H8): the SimRun activity must name its dyn:hasUser / dyn:hasCreatedBy.
_MISSING_OPERATOR_MESSAGE = (
    "operator_uri is required: a SimRun activity records the user who ran "
    "it as dyn:hasUser and dyn:hasCreatedBy. Pass that user's dyn:User URI."
)


def run_specimen_simulation(
    om: "OntologyManager",
    specimen_id: str,
    *,
    mesh_bundle: Path | None = None,
    deck_config: "SimDeckConfig | None" = None,
    solve: bool = True,
    operator_uri: str | None = None,
    app_version: str | None = None,
    skip_validation: bool = False,
) -> SimRunOutcome:
    """
    Resolve → assemble → (solve) → post-process → write one specimen run.

    Skips (without allocating a slot) when the specimen is not sim-ready.
    When ``solve`` is False or the LS-DYNA executable is unconfigured, the
    deck is assembled and a ``Planned`` bundle is written without solving.

    Parameters
    ----------
    om : OntologyManager
        Ontology access.
    specimen_id : str
        Specimen folder id.
    mesh_bundle : pathlib.Path, optional
        Exact ModelGen bundle to solve against; defaults to the resolver's
        auto-select (specimen override, else highest-numbered batch mesh).
        The batch runner passes one per (specimen, mesh) pair.
    deck_config : SimDeckConfig, optional
        Run-invariant deck settings; defaults pull ncpu / memory from
        :class:`~dynamat.config.Config`.
    solve : bool, optional
        Run LS-DYNA + post-process (default True). False assembles + writes
        a Planned bundle only.
    operator_uri : str
        ``dyn:User`` URI of the person running the simulation; written
        as the activity's operator (``dyn:hasUser``) and creator
        (``dyn:hasCreatedBy``). Required for any run that is not
        skipped: a missing one raises before the deck is assembled, so
        a long solve is never wasted on a bundle the save gate would
        reject.
    app_version : str, optional
        ``dyn:hasAppVersion`` stamp; defaults to
        :data:`dynamat.config.Config.VERSION`.
    skip_validation : bool, optional
        Skip the bundle's SHACL validation.

    Returns
    -------
    SimRunOutcome

    Raises
    ------
    ValueError
        If ``operator_uri`` is empty and the specimen is sim-ready.
    """
    from dynamat.config import config
    from dynamat.ontology.kept_analyses import unkept_note
    from dynamat.ontology.provenance import running_code
    from .deck_config import SimDeckConfig
    from ....gui.parsers.simulation_writer import (
        SimArtifact, SimRunRecord, next_simrun_number, simrun_local_name,
        write_sim_run_bundle,
    )

    resolved = resolve_specimen_sim_inputs(om, specimen_id, mesh_bundle=mesh_bundle)
    if not resolved.is_ready:
        return SimRunOutcome(
            specimen_id=specimen_id, status="Skipped", resolved=resolved,
            message="; ".join(resolved.issues), warnings=list(resolved.warnings),
        )
    if not operator_uri:
        raise ValueError(_MISSING_OPERATOR_MESSAGE)
    if app_version is None:
        app_version = config.VERSION

    ncpu = config.sim_ncpu()
    memory_gb = config.sim_memory_gb()
    cfg = deck_config or SimDeckConfig(ncpu=ncpu, memory_gb=memory_gb)

    specimen_dir = resolved.specimen_dir
    n = next_simrun_number(specimen_dir, specimen_id)
    run_dir = specimen_dir / simrun_local_name(specimen_id, n)
    base = specimen_id

    started = datetime.now()
    status = "Planned"
    csv_path: Path | None = None
    message = ""
    duration_s: float | None = None

    try:
        mesh_files = mesh_file(resolved)
        _, deck_path = prepare_deck(
            resolved, run_dir, deck_config=cfg,
            deck_filename=f"{base}_Sim_{n:03d}.k",
        )
        source_files, source_analysis = source_file(resolved)
    except Exception as exc:
        logger.exception("Deck assembly failed for %s", specimen_id)
        return SimRunOutcome(
            specimen_id=specimen_id, status="Failed", resolved=resolved,
            run_number=n, message=f"Deck assembly failed: {exc}",
            warnings=list(resolved.warnings),
        )

    exe = config.lsdyna_exe()
    warnings = list(resolved.warnings)
    build: SolverBuild | None = None
    if solve and not exe:
        message = "LS-DYNA executable not configured (paths.json lsdyna_exe); deck assembled only"
        logger.warning(message)
    elif solve:
        import time as _time
        t0 = _time.perf_counter()
        try:
            solve_lsdyna(
                deck_path, exe=exe, ncpu=ncpu, memory_gb=memory_gb,
                cpu_affinity=config.sim_cpu_affinity(),
            )
            status = "Completed"
        except Exception as exc:
            status = "Failed"
            message = f"LS-DYNA solve failed: {exc}"
            logger.exception("Solve failed for %s", specimen_id)
        duration_s = _time.perf_counter() - t0
        build = read_solver_build(run_dir)
        if build is None:
            warnings.append(
                f"LS-DYNA printed no version banner in {', '.join(_SOLVER_LOGS)}: "
                "the record states no solver version"
            )

        if status == "Completed":
            binout = next(run_dir.glob("binout*"), run_dir / "binout")
            try:
                csv_path = postprocess_run(
                    binout, specimen_dir=specimen_dir,
                    out_csv=run_dir / "processed" / f"{base}_Sim_{n:03d}_stress_strain.csv",
                )
            except Exception as exc:
                status = "Failed"
                message = f"Post-processing failed: {exc}"
                logger.exception("Post-process failed for %s", specimen_id)

    # ── Assemble + write the bundle ──────────────────────────
    ended = datetime.now()
    artifacts = [SimArtifact(path=deck_path, role="deck")]
    if csv_path is not None:
        artifacts.append(
            SimArtifact(path=csv_path, role="stress_strain", attach_to="result")
        )
        for raw_name, role in (("binout", "binout"), ("d3plot", "d3plot")):
            hit = next(run_dir.glob(f"{raw_name}*"), None)
            if hit is not None:
                artifacts.append(SimArtifact(path=hit, role=role))

    record = SimRunRecord(
        specimen_id=specimen_id,
        specimen_uri=resolved.specimen_uri,
        mesh_model_uri=resolved.mesh_model_uri,
        mesh_files=mesh_files,
        jc_card_uri=resolved.jc_card_uri,
        jc_card_digest=resolved.jc_card_digest,
        source_test_uri=resolved.source_test_uri,
        source_files=source_files,
        source_analysis_uri=source_analysis,
        status=status,
        ncpu=ncpu, memory_gb=float(memory_gb),
        run_duration_s=duration_s,
        started_at=started.isoformat(),
        ended_at=ended.isoformat(),
        operator_uri=operator_uri,
        created_by_uri=operator_uri,
        created_date=ended.isoformat(),
        app_version=app_version,
        code=running_code(),
        solver_version=build.version if build else None,
        solver_revision=build.revision if build else None,
        solver_precision=build.precision if build else None,
        artifacts=artifacts,
    )
    write_result = write_sim_run_bundle(
        om, record, run_number=n, skip_validation=skip_validation,
    )
    # The test analysed again while the solver ran, or a copy that failed.
    note = unkept_note(run_dir)

    return SimRunOutcome(
        specimen_id=specimen_id, status=status, resolved=resolved,
        run_number=n, deck_path=deck_path, csv_path=csv_path,
        ttl_path=write_result.ttl_path,
        message=". ".join(part for part in (message or f"{status} (SimRun_{n:03d})", note) if part),
        warnings=warnings,
    )


def _build_run_plan(
    om: "OntologyManager",
    specimen_ids: list[str],
    mesh_bundles: list[Path] | None,
) -> list[tuple[str, Path | None]]:
    """Expand specimens into ordered ``(specimen_id, mesh_bundle)`` run pairs.

    ``mesh_bundles is None`` → one auto-resolve run per specimen (the legacy
    single-mesh path; used by the "All specimens" scope). Otherwise each
    specimen is expanded via :func:`list_specimen_mesh_candidates`, keeping
    the batch variants the caller selected (by resolved path) plus every
    specimen-specific override, in batch-first order.
    """
    if mesh_bundles is None:
        return [(sid, None) for sid in specimen_ids]
    selected = {Path(b).resolve() for b in mesh_bundles}
    plan: list[tuple[str, Path | None]] = []
    for sid in specimen_ids:
        for cand in list_specimen_mesh_candidates(om, sid):
            if cand.source == "specimen" or cand.bundle.resolve() in selected:
                plan.append((sid, cand.bundle))
    return plan


def run_batch(
    om: "OntologyManager",
    specimen_ids: list[str],
    *,
    mesh_bundles: list[Path] | None = None,
    deck_config: "SimDeckConfig | None" = None,
    solve: bool = True,
    operator_uri: str | None = None,
    app_version: str | None = None,
    progress: Callable[[int, int, SimRunOutcome], None] | None = None,
) -> list[SimRunOutcome]:
    """
    Run :func:`run_specimen_simulation` over the (specimen, mesh) run plan.

    When *mesh_bundles* is given, each specimen is solved against every
    selected batch variant (matched by path) plus its own ``*_ModelGen_*``
    overrides — batch meshes first, then specimen-specific — so a specimen
    with N meshes yields N runs with first-come SimRun slots. When omitted,
    each specimen gets a single auto-resolved run (legacy behavior).

    Each run is independent — one failure does not abort the batch.
    *progress*, when given, is called ``progress(i, n, outcome)`` after each.

    Parameters
    ----------
    mesh_bundles : list of pathlib.Path, optional
        Selected batch-variant bundle directories (from the runner panel).
        ``None`` runs one auto-resolved mesh per specimen.
    operator_uri : str
        Required; see :func:`run_specimen_simulation`.

    Returns
    -------
    list[SimRunOutcome]
        One outcome per (specimen, mesh) run, in plan order.

    Raises
    ------
    ValueError
        If ``operator_uri`` is empty (checked once, before any run).
    """
    if not operator_uri:
        raise ValueError(_MISSING_OPERATOR_MESSAGE)
    plan = _build_run_plan(om, specimen_ids, mesh_bundles)
    outcomes: list[SimRunOutcome] = []
    total = len(plan)
    for i, (sid, mesh_bundle) in enumerate(plan, start=1):
        try:
            outcome = run_specimen_simulation(
                om, sid, mesh_bundle=mesh_bundle, deck_config=deck_config,
                solve=solve, operator_uri=operator_uri, app_version=app_version,
            )
        except Exception as exc:
            logger.exception("Unexpected failure running %s", sid)
            outcome = SimRunOutcome(
                specimen_id=sid, status="Failed",
                resolved=resolve_specimen_sim_inputs(om, sid, mesh_bundle=mesh_bundle),
                message=f"Unexpected error: {exc}",
            )
        outcomes.append(outcome)
        if progress is not None:
            progress(i, total, outcome)
    return outcomes

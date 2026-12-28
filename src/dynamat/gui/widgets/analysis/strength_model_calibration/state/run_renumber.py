"""Move an exported calibration run to a different run sequence.

Role
----
A seed campaign allocates sequentially — a 100-seed sweep occupies
``_200`` through ``_299`` — and most members fail their surface gate.
Once the failures are deleted the survivors are left scattered across a
range with holes, and ``_next_run_sequence`` never fills a hole (it
returns ``max(NNN) + 1``), so nothing reclaims the low numbers.  This
module renumbers a survivor into the slot the user wants.

Renumber, not re-export.  The Export page's in-place re-export rewrites
a loaded run's *cards*; it cannot retarget the run, because
:func:`~.calibration_writer.prepare_calibration_artefacts` derives the
file prefixes and the ``dyn:<run>_CalibActivity`` / ``_CalibCard`` URIs
from the destination basename while the trainer tree already on disk
(``<run>_checkpoint_final.pt``, TTL path literals) still carries the old
token.  Pointing the destination elsewhere would leave two identities in
one folder.  So the move is a *rename* — through
:func:`~dynamat.sync.reconcile.rename_calibration_run`, the same engine
the export's contested-slot re-claim uses, which rewrites the token
across every TTL term, every JSON, every filename and the folder itself
— followed by a referrer sweep.  A re-export, if one is wanted, then
runs in place against the renamed folder.

The rename engine is **idempotent and resumable**: a term already
rewritten replaces to itself, and a file already renamed no longer
matches, so a pass interrupted by a locked file completes on a retry
rather than leaving a half-identity behind.  That is what makes the
occupant handling below safe with a single move-aside.

Referential integrity
---------------------
Two ``prov:hadMember`` questions arise, and they are not the same
question:

- **The run being moved** may be an ensemble's member.  Renaming it is
  allowed: :func:`~dynamat.sync.reconcile.rewrite_referrers` retargets
  the ensemble's link to the new card URI in the same pass, so nothing
  dangles.  The caller is told which ensembles will be touched.
- **The run being replaced** may be an ensemble's member, and that is
  refused.  Its card URI is derived from its folder name, so overwriting
  the slot leaves the ensemble's ``prov:hadMember`` resolving to a
  *different run's* card — silent member substitution that no later
  check can detect.  Deleting such a run is already blocked on the Model
  Browser (see
  :func:`~dynamat.ontology.query.ensembles_referencing_any`); replacing
  it is strictly worse than deleting it, so it is blocked too.

Both are answered in one lookup, over both card URIs at once.

A parent link or a simulation raises the same question, asked of the
target slot's card name whether or not a run holds the slot:

- **A card name still held** by a fork's ``prov:wasDerivedFrom`` or by
  a simulation's ``prov:used`` is refused, even when its run is gone (a
  delete leaves the name behind, which still means the deleted run).
  Moving a run there would make every such link name the moved run's
  card.  The case that made this a rule: on 2026-08-28 a fork was
  renumbered into its own parent's slot, the parent was deleted as the
  occupant, and the fork's parent link came to name the fork itself.
- **The run being moved** may be a parent or have been simulated; the
  referrer sweep retargets those links like the ensemble's.

Ontology Terms
--------------
- ``prov:hadMember`` — ensemble parameter card → its constituent
  single-seed cards.  Read (never written) through
  :func:`~dynamat.ontology.query.ensembles_referencing_any` to answer
  the two questions above.
- ``prov:wasDerivedFrom`` / ``prov:used`` — a forked or continued run's
  card → its parent's card; a simulation → the card it ran on.  Read
  (never written) through
  :func:`~dynamat.ontology.query.runs_naming_cards` for the target
  slot's card.
- ``dyn:isActive`` — global per-material singleton on a parameter card.
  Read off the *occupant's* card so the caller can warn that replacing
  it leaves the material with no active card for the FEA Batch Runner
  to pull.  Never written here; promotion stays with
  :func:`~.calibration_writer.set_run_active`.

Related Modules
---------------
- :mod:`dynamat.models.calibration.io.run_names` — the identity token's
  grammar; :func:`~dynamat.models.calibration.io.run_names.renumbered_run_name`
  substitutes the sequence and nothing else, so a renumber cannot move a
  run between materials, models or counters.
- :mod:`dynamat.sync.reconcile` — :func:`rename_calibration_run` and
  :func:`rewrite_referrers`, the rewrite engines.
- :mod:`dynamat.gui.parsers.rdf_core` — :func:`safe_delete_path`, the
  guarded chokepoint the occupant's removal goes through.
- :mod:`..pages.export_page` — the caller.  Presents
  :attr:`RenumberVerdict.blockers` as a refusal and
  :attr:`RenumberVerdict.warnings` as the confirm text, then calls
  :func:`renumber_run`.
- :mod:`..pages.calibration_launcher_page` — the Model Browser, whose
  multi-delete clears a campaign's failures; renumbering the survivors
  is the step after it.

Notes
-----
Known limit, inherited from the rename engine: TTL and JSON content is
token-rewritten, CSV content is not (filenames are, in all three cases).
``ensemble_summary/*.csv`` keys on seed *labels* (``seed_01``) rather
than run names, so no CSV on disk today embeds the token — but a future
writer that emits run names into a CSV would need the engine widened,
not this module.

Public API
----------
- :class:`RenumberVerdict`
- :class:`RenumberResult`
- :exc:`RenumberBlocked`
- :func:`check_renumberable`
- :func:`renumber_run`
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from dynamat.config import config
from dynamat.file_moves import rename_when_free
from dynamat.models.calibration.io.run_names import (
    card_local_name, parse_run_name, renumbered_run_name,
)

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

# Sequence field is a zero-padded 3-digit token by construction of the
# run-name scheme, so 999 is the representable ceiling and 0 is reserved
# by the Export page's spinner for its "auto" special value.
_MIN_SEQUENCE = 1
_MAX_SEQUENCE = 999

# The most runs a refusal names one by one; the rest are counted.  A card
# the FEA matrix ran on is named by dozens of simulations.
_MAX_NAMED = 5

# File contents the rename engine rewrites.  A post-rename sweep for the
# old token is only meaningful over these — a CSV that still mentions it
# is the documented limit, not a failed rewrite.
_REWRITTEN_SUFFIXES = frozenset({".ttl", ".json"})


@dataclass
class RenumberVerdict:
    """Outcome of the renumber pre-flight.

    Attributes
    ----------
    ok : bool
        ``True`` when the renumber may proceed.  ``warnings`` may still
        be non-empty — they are confirms, not refusals.
    old_name, new_name : str
        Run names before and after.  ``new_name`` is empty when the
        target could not be derived (unparseable name, bad sequence).
    new_dir : pathlib.Path or None
        Where the run would land — always a sibling of the source, so
        the material / run-type folder never changes.
    blockers : list of str
        Reasons the renumber is refused, each naming what is in the way.
        Empty when ``ok``.
    warnings : list of str
        Consequences the user must confirm: an occupied target slot, an
        occupant that holds the material's active card, and the
        ensembles whose ``prov:hadMember`` this move retargets.  Present
        even when ``ok`` — the caller must surface them.
    occupant : pathlib.Path or None
        Non-empty folder already sitting in the target slot, which
        :func:`renumber_run` will permanently delete.  ``None`` when the
        slot is free.
    occupant_is_active : bool
        Whether *occupant* holds a card with ``dyn:isActive true``.
    member_of : list of str
        Local names of the ensembles that aggregate the run being moved.
        Their links are retargeted, not broken — informational.
    referrers : list of pathlib.Path
        Every record outside the run that names it (forks, simulations,
        ensembles; :func:`~dynamat.sync.reconcile.find_referrers` over
        :func:`~dynamat.sync.reconcile.referrer_roots`): what the move
        rewrites besides the run.  Counted in ``warnings``; the caller
        lists them all.
    """

    ok: bool
    old_name: str = ""
    new_name: str = ""
    new_dir: Path | None = None
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    occupant: Path | None = None
    occupant_is_active: bool = False
    member_of: list[str] = field(default_factory=list)
    referrers: list[Path] = field(default_factory=list)


@dataclass
class RenumberResult:
    """What a completed :func:`renumber_run` actually did.

    Attributes
    ----------
    old_dir, new_dir : pathlib.Path
        The run folder before and after.  ``old_dir`` no longer exists;
        the caller pushes both to the hub so the rename reaches it as a
        delete plus an add rather than a duplicate.
    old_name, new_name : str
        The identity token before and after.
    referrers : list of pathlib.Path
        TTL files outside the run that were retargeted — ensembles that
        aggregate it, FEA bundles that ``prov:used`` its card.
    replaced : pathlib.Path or None
        The occupant folder that was deleted to free the slot.
    residual : list of str
        Run-relative paths that still mention the old token after the
        rewrite.  Expected empty; a non-empty list is a defect the
        caller should surface rather than swallow.
    stale : list of pathlib.Path
        Records outside the run that still name the old token after the
        rewrite: the retargeted ones and the ones the pre-flight listed,
        read again.  Expected empty; surfaced like ``residual``.
    """

    old_dir: Path
    new_dir: Path
    old_name: str
    new_name: str
    referrers: list[Path] = field(default_factory=list)
    replaced: Path | None = None
    residual: list[str] = field(default_factory=list)
    stale: list[Path] = field(default_factory=list)


class RenumberBlocked(RuntimeError):
    """Raised when a renumber is attempted against a failing verdict.

    Carries the :class:`RenumberVerdict` so a caller that skipped the
    pre-flight still gets the same explanation it would have given.
    """

    def __init__(self, verdict: RenumberVerdict) -> None:
        super().__init__("; ".join(verdict.blockers) or "renumber blocked")
        self.verdict = verdict


def _under_calibration_root(path: Path) -> bool:
    """Whether *path* sits inside either calibration root."""
    for root in config.calibration_roots():
        try:
            if path.resolve().is_relative_to(Path(root).resolve()):
                return True
        except (OSError, ValueError):
            continue
    return False


def _is_occupied(directory: Path) -> bool:
    """Whether *directory* exists and holds anything at all."""
    try:
        return directory.is_dir() and any(directory.iterdir())
    except OSError:
        # Unreadable is not empty — treat it as in the way.
        return True


def _occupant_is_active(occupant: Path) -> bool:
    """Whether the run in *occupant* carries ``dyn:isActive true``.

    Reads the run's own ``<name>_parameter_card.ttl``; a folder holding
    stray files rather than a run has no card and reads ``False``.
    """
    from .calibration_writer import _read_is_active_from_ttl

    card = occupant / f"{occupant.name}_parameter_card.ttl"
    return bool(_read_is_active_from_ttl(card))


def _records_naming(
    ontology_manager: "OntologyManager", card: str, old_name: str,
) -> list[str]:
    """Who still names *card* as a parent or an input, described for a refusal.

    Parent links are listed one by one (the moved run's own link said so);
    the runs that used the card are counted, the first
    :data:`_MAX_NAMED` of them named.  Empty when nothing names it.
    """
    from dynamat.ontology.query import runs_naming_cards

    ns = ontology_manager.namespace_manager
    moved_card = str(ns.resolve_prefixed_uri(card_local_name(old_name)))
    parents: list[str] = []
    users: list[str] = []
    for ref in runs_naming_cards(ontology_manager, [card]):
        holder = ns.extract_local_name(ref.referrer_uri)
        if ref.predicate == "prov:wasDerivedFrom":
            text = (
                f"{old_name}'s own parent link" if ref.referrer_uri == moved_card
                else f"the parent link of {holder}"
            )
            if text not in parents:
                parents.append(text)
        elif holder not in users:
            users.append(holder)
    if users:
        shown = ", ".join(users[:_MAX_NAMED])
        if len(users) > _MAX_NAMED:
            shown += f" and {len(users) - _MAX_NAMED} more"
        parents.append(f"{len(users)} run{'' if len(users) == 1 else 's'} that used it ({shown})")
    return parents


def check_renumberable(
    run_dir: Path | str,
    sequence: int,
    ontology_manager: "OntologyManager",
) -> RenumberVerdict:
    """Decide whether *run_dir* may be moved to *sequence*.

    Read-only.  Every filesystem and graph question the move depends on
    is answered here so the caller can refuse, or confirm, before
    anything is touched.

    Parameters
    ----------
    run_dir : pathlib.Path or str
        The exported single-seed run folder to move.
    sequence : int
        Target 3-digit sequence, 1-999.
    ontology_manager : OntologyManager
        Supplies namespace resolution and the shared reference indexes
        for the ``prov:hadMember``, ``prov:wasDerivedFrom`` and
        ``prov:used`` lookups.

    Returns
    -------
    RenumberVerdict

    Notes
    -----
    Ensembles are refused wholesale.  Renumbering an aggregate means
    renaming its folder *and* reallocating its member slots as a family,
    which is not wired — the same reason the export's contested-slot
    handler surfaces an ensemble contest instead of auto-renumbering it.
    """
    from dynamat.ontology.query import ensembles_referencing_any
    from dynamat.sync.reconcile import find_referrers, referrer_roots

    from .calibration_writer import records_holding_runs

    path = Path(run_dir)
    old_name = path.name
    verdict = RenumberVerdict(ok=False, old_name=old_name)

    if not path.is_dir():
        verdict.blockers.append(f"{path} is not a directory on disk.")
        return verdict
    if not _under_calibration_root(path):
        verdict.blockers.append(
            f"{old_name} does not live under a calibration root — only an "
            "exported run can be renumbered, not a staged training "
            "directory."
        )
        return verdict

    parsed = parse_run_name(old_name)
    if parsed is None:
        verdict.blockers.append(
            f"{old_name!r} does not match the run-name scheme "
            "({MODEL}{METHOD}_{material}_{NNN}), so its sequence cannot "
            "be substituted safely."
        )
        return verdict
    if parsed.is_ensemble:
        verdict.blockers.append(
            f"{old_name} is an ensemble.  Renumbering an aggregate means "
            "renaming its folder and reallocating its member slots "
            "together, which is not supported — renumber the members "
            "individually, or rebuild the ensemble at the slot you want."
        )
        return verdict
    if not _MIN_SEQUENCE <= sequence <= _MAX_SEQUENCE:
        verdict.blockers.append(
            f"Run sequence {sequence} is outside the 3-digit range "
            f"{_MIN_SEQUENCE}-{_MAX_SEQUENCE}."
        )
        return verdict
    if sequence == parsed.sequence:
        verdict.blockers.append(f"{old_name} already holds sequence {sequence:03d}.")
        return verdict

    new_name = renumbered_run_name(old_name, sequence)
    new_dir = path.with_name(new_name)
    verdict.new_name = new_name
    verdict.new_dir = new_dir

    # One lookup answers both membership questions — the run being moved
    # (retargeted) and the run being replaced (refused).
    moved_card = card_local_name(old_name)
    occupant = new_dir if _is_occupied(new_dir) else None
    occupant_card = card_local_name(new_name) if occupant is not None else None
    referrers = ensembles_referencing_any(
        ontology_manager, [c for c in (moved_card, occupant_card) if c]
    )

    ns = ontology_manager.namespace_manager
    moved_target = str(ns.resolve_prefixed_uri(moved_card))
    holders_of_moved: list[str] = []
    holders_of_occupant: list[str] = []
    for ref in referrers:
        holder = ns.extract_local_name(ref.referrer_uri)
        bucket = (
            holders_of_moved if ref.target_uri == moved_target
            else holders_of_occupant
        )
        if holder not in bucket:
            bucket.append(holder)
    verdict.member_of = sorted(holders_of_moved)

    if holders_of_occupant:
        verdict.blockers.append(
            f"Slot {sequence:03d} holds {new_name}, whose card is a "
            "prov:hadMember of "
            + ", ".join(sorted(holders_of_occupant))
            + ".  Replacing it would leave that ensemble pointing at a "
            "different run's card under the same URI.  Delete the "
            "ensemble first, or pick another slot."
        )
        return verdict

    # Held is decided as the allocator decides it (any record outside
    # the slot naming the card or the activity); the reference index is
    # asked only for the wording, and only once the slot is held.
    held_by = records_holding_runs([new_dir]).get(new_name)
    if held_by:
        named_by = _records_naming(ontology_manager, card_local_name(new_name), old_name)
        if named_by:
            held = (
                f"Slot {sequence:03d} holds {new_name}, whose card"
                if occupant is not None
                else f"{new_name} is gone, but its card"
            )
            what = "; ".join(named_by)
        else:
            held = (
                f"Slot {sequence:03d} holds {new_name}, which"
                if occupant is not None
                else f"{new_name} is gone, but it"
            )
            what = _record_list(held_by)
        verdict.blockers.append(
            f"{held} is still named by {what}.  Moving {old_name} there "
            "would give its card that name, and every such link would "
            "then point at it instead.  Pick another slot."
        )
        return verdict

    if occupant is not None:
        verdict.occupant = occupant
        verdict.occupant_is_active = _occupant_is_active(occupant)
        verdict.warnings.append(
            f"Slot {sequence:03d} is not empty: {new_name} is already "
            "there and will be permanently deleted."
        )
        if verdict.occupant_is_active:
            verdict.warnings.append(
                f"{new_name} holds this material's active card "
                "(dyn:isActive true).  Deleting it leaves the material "
                "with no active card, and the FEA Batch Runner with "
                "nothing to pull until one is promoted."
            )

    if verdict.member_of:
        verdict.warnings.append(
            f"{old_name} is a member of "
            + ", ".join(verdict.member_of)
            + ".  Their prov:hadMember links are retargeted to "
            f"{new_name} in the same pass — nothing is left dangling."
        )

    verdict.referrers = find_referrers(old_name, referrer_roots(), skip_dir=path)
    if verdict.referrers:
        verdict.warnings.append(
            f"Records outside {old_name} that name it, each rewritten to "
            f"name {new_name}: {_record_list(verdict.referrers)}."
        )

    verdict.ok = True
    return verdict


def _record_list(paths: list[Path]) -> str:
    """``"2 records (a/x.ttl, b/y.ttl)"``, the first :data:`_MAX_NAMED` named."""
    shown = ", ".join(f"{p.parent.name}/{p.name}" for p in paths[:_MAX_NAMED])
    if len(paths) > _MAX_NAMED:
        shown += f" and {len(paths) - _MAX_NAMED} more"
    return f"{len(paths)} record{'' if len(paths) == 1 else 's'} ({shown})"


def _residual_token_hits(root: Path, token: str) -> list[str]:
    """Run-relative paths under *root* that still mention *token*.

    Names are checked for every entry; contents only for the suffixes
    the rename engine rewrites (see :data:`_REWRITTEN_SUFFIXES`), so a
    CSV that embeds the token is not reported as a failed rewrite when
    the engine never claimed to touch it.
    """
    hits: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if token in path.name:
            hits.append(rel)
            continue
        if not (path.is_file() and path.suffix.lower() in _REWRITTEN_SUFFIXES):
            continue
        try:
            if token in path.read_text(encoding="utf-8"):
                hits.append(rel)
        except (OSError, UnicodeDecodeError) as exc:
            logger.debug("Could not re-read %s after rename: %s", path, exc)
    return hits


def renumber_run(
    run_dir: Path | str,
    sequence: int,
    ontology_manager: "OntologyManager",
    *,
    verdict: RenumberVerdict | None = None,
) -> RenumberResult:
    """Move *run_dir* to *sequence*, rewriting its identity everywhere.

    Steps, in order:

    1. Re-check via :func:`check_renumberable` unless *verdict* is
       supplied; refuse on a failing one.
    2. Move any occupant aside to a sibling scratch name.  Aside, not
       deleted: if the rename below fails the occupant is put back, so a
       failed renumber cannot cost the user a run it never replaced.
    3. Rename the run (:func:`~dynamat.sync.reconcile.rename_calibration_run`).
    4. Delete the moved-aside occupant through
       :func:`~dynamat.gui.parsers.rdf_core.safe_delete_path`.
    5. Retarget external referrers across every root a record may name
       the run from (:func:`~dynamat.sync.reconcile.referrer_roots`) —
       not calibration alone.  An FEA ``SimRun`` bundle
       records ``prov:used <card_uri>`` under ``batches/``, and
       :func:`~dynamat.models.calibration.io.run_names.run_name_from_card_uri`
       exists precisely because that link carries the run identity.
    6. Sweep the renamed folder for surviving mentions of the old token,
       and read again every record outside it that was retargeted or
       that the pre-flight listed: none may still name the old token.

    Parameters
    ----------
    run_dir : pathlib.Path or str
        The run folder to move.
    sequence : int
        Target 3-digit sequence.
    ontology_manager : OntologyManager
        Forwarded to the pre-flight.
    verdict : RenumberVerdict or None, default None
        A pre-flight the caller already ran and presented.  Supplying it
        avoids a second ``prov:hadMember`` lookup (a stat pass over the
        calibration roots); it is trusted, so pass only a verdict
        computed for this same run and sequence.

    Returns
    -------
    RenumberResult

    Raises
    ------
    RenumberBlocked
        When the verdict refuses the move.
    OSError
        From the rename itself.  The occupant, if any, has been restored
        by then; the run may be left partly renamed, which a retry
        completes — the engine is idempotent.
    """
    from dynamat.gui.parsers import rdf_core
    from dynamat.sync.reconcile import (
        find_referrers, referrer_roots, rename_calibration_run, rewrite_referrers,
    )

    path = Path(run_dir)
    if verdict is None:
        verdict = check_renumberable(path, sequence, ontology_manager)
    if not verdict.ok:
        raise RenumberBlocked(verdict)

    old_name = verdict.old_name
    new_name = verdict.new_name
    new_dir = path.with_name(new_name)

    aside: Path | None = None
    if verdict.occupant is not None:
        aside = path.with_name(f"{new_name}__replaced")
        if aside.exists():
            rdf_core.safe_delete_path(aside)
        rename_when_free(verdict.occupant, aside)
        logger.info("Moved %s aside to %s", verdict.occupant.name, aside.name)
    elif new_dir.exists():
        # An existing but *empty* folder raises no warning — there is
        # nothing in it to lose — yet it still makes ``Path.rename``
        # fail on Windows, so clear it before the move.
        rdf_core.safe_delete_path(new_dir)

    try:
        new_dir = rename_calibration_run(path, old_name, new_name)
    except Exception:
        if aside is not None:
            rename_when_free(aside, path.with_name(new_name))
            logger.warning(
                "Renumber of %s failed; restored the occupant at %s",
                old_name, new_name,
            )
        raise

    if aside is not None:
        rdf_core.safe_delete_path(aside)
        logger.info("Deleted the run replaced at slot %s", new_name)

    referrers = rewrite_referrers(
        old_name, new_name, referrer_roots(), skip_dir=new_dir,
    )
    residual = _residual_token_hits(new_dir, old_name)
    if residual:
        logger.error(
            "Renumber %s -> %s left %d path(s) mentioning the old token: %s",
            old_name, new_name, len(residual), ", ".join(residual[:5]),
        )
    stale = find_referrers(old_name, (*referrers, *verdict.referrers))
    if stale:
        logger.error(
            "Renumber %s -> %s: %d record(s) still name %s: %s",
            old_name, new_name, len(stale), old_name,
            ", ".join(str(p) for p in stale[:5]),
        )
    logger.info(
        "Renumbered calibration run %s -> %s (%d referrer(s) retargeted)",
        old_name, new_name, len(referrers),
    )
    return RenumberResult(
        old_dir=path,
        new_dir=new_dir,
        old_name=old_name,
        new_name=new_name,
        referrers=referrers,
        replaced=verdict.occupant,
        residual=residual,
        stale=stale,
    )

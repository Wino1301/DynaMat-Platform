"""Parse and present calibration run names.

Role
----
A calibration run's name — ``{MODEL}{METHOD}_{material}_{NNN}``, e.g.
``JCPINN_SS316_003``, or ``ZAFIT_A356_Ensemble_002`` for an aggregate —
is a **single-spelling identity token**: the run folder, every filename
prefix inside it, and the activity / card URIs
(``dyn:JCPINN_SS316_003_CalibCard``) all use it verbatim.  Several
modules need to read meaning back out of that token rather than merely
match it, so the pattern and its decomposition live here instead of
being re-spelled per consumer.

Two things are derivable from a run name and nothing else:

- **What was calibrated and how** — the prefix concatenates the
  constitutive model's abbreviation (``JC`` / ``ZA``) with the method
  tag (``PINN`` / ``FIT``).  A JC-PINN run and a ZA-PINN run against the
  same dataset are different physics, and the run name is the only place
  that distinction survives into a plot legend or a folder listing.
- **Which run within that family** — the 3-digit sequence, allocated
  independently per scope, with ``_Ensemble`` marking the aggregate
  counter.

Ontology Terms
--------------
None read or written.  Run names appear *inside* URI local names
(``dyn:<run_name>_CalibCard``), but this module is pure string work.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer`
  — mints run names (``_run_prefix`` + ``_next_run_sequence``) and
  imports :data:`RUN_NAME_RE` from here so the minting and parsing
  patterns cannot drift.
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.comparison_curves` —
  turns the card URI recorded on a ``SimRun`` bundle into a legend
  label via :func:`run_display_label`.
- :mod:`dynamat.sync.reconcile` — renames runs wholesale
  (``rename_calibration_run``); relies on the same single-spelling
  property this module documents.

Public API
----------
- :data:`RUN_NAME_RE`
- :class:`RunName`
- :func:`parse_run_name`
- :func:`renumbered_run_name`
- :func:`run_display_label`
- :func:`card_local_name`
- :func:`run_name_from_card_uri`
- :func:`validation_set_uri`
"""

from __future__ import annotations

import re
from typing import NamedTuple

#: Canonical run-name pattern.  ``{PREFIX}_{material}_{NNN}`` for
#: single-seed runs and ``{PREFIX}_{material}_Ensemble_{NNN}`` for the
#: aggregate.  The material slug contains only ``[A-Za-z0-9_-]`` (see the
#: writer's ``_material_slug``) so it cannot itself contain the literal
#: ``_Ensemble_`` boundary — the ``ensemble`` group therefore
#: disambiguates the two layouts unambiguously.
RUN_NAME_RE = re.compile(
    r"^(?P<prefix>[A-Z]+)_(?P<material>[A-Za-z0-9_-]+?)"
    r"(?P<ensemble>_Ensemble)?_(?P<seq>\d{3})$"
)

#: Method tag (as it appears in a run prefix) -> display spelling.  The
#: tags are the values of the writer's ``_METHOD_PREFIX`` table; the
#: display forms are what a legend or a status line should read.
#: Ordered longest-tag-first so a future tag that suffixes another
#: still splits correctly.
_METHOD_TAGS: tuple[tuple[str, str], ...] = (
    ("PINN", "PINN"),
    ("FIT", "Fit"),
)

#: Suffix the calibration writers append to a run name to form the
#: parameter-card URI local name.
_CARD_URI_SUFFIX = "_CalibCard"

#: Suffix of a calibration activity's URI local name, which the
#: activity's validation set swaps for :data:`_VALIDATION_SET_URI_SUFFIX`.
_ACTIVITY_URI_SUFFIX = "_CalibActivity"
_VALIDATION_SET_URI_SUFFIX = "_ValidationSet"


class RunName(NamedTuple):
    """One decomposed calibration run name.

    Attributes
    ----------
    raw : str
        The name as parsed, unchanged.
    prefix : str
        Full prefix (``"JCPINN"``) — model abbreviation and method tag
        concatenated.
    model : str
        Model abbreviation (``"JC"`` / ``"ZA"``).  Empty when the prefix
        carries no recognised method tag, in which case the whole prefix
        lands in :attr:`method` instead.
    method : str
        Method display spelling (``"PINN"`` / ``"Fit"``), or the whole
        prefix when no known tag matched — an unrecognised prefix is
        surfaced verbatim rather than dropped.
    material : str
        Material slug embedded in the name.
    sequence : int
        The 3-digit counter, as an int.
    is_ensemble : bool
        ``True`` for an aggregate run (``_Ensemble`` segment present).
    """

    raw: str
    prefix: str
    model: str
    method: str
    material: str
    sequence: int
    is_ensemble: bool


def parse_run_name(name: str | None) -> RunName | None:
    """Decompose a calibration run name, or ``None`` when it doesn't match.

    Never raises on malformed input — a name that predates the scheme,
    or a folder that simply isn't a calibration run, returns ``None`` so
    callers can fall back to whatever they were displaying before.

    Parameters
    ----------
    name : str or None
        Run name, e.g. ``"JCPINN_SS316_003"``.  ``None`` and the empty
        string both return ``None``.

    Returns
    -------
    RunName or None

    Examples
    --------
    >>> parse_run_name("ZAFIT_A356_Ensemble_002").model
    'ZA'
    >>> parse_run_name("ZAFIT_A356_Ensemble_002").method
    'Fit'
    >>> parse_run_name("not-a-run") is None
    True
    """
    if not name:
        return None
    match = RUN_NAME_RE.match(name)
    if match is None:
        return None

    prefix = match.group("prefix")
    model, method = "", prefix
    for tag, display in _METHOD_TAGS:
        if prefix.endswith(tag) and len(prefix) > len(tag):
            model, method = prefix[: -len(tag)], display
            break

    return RunName(
        raw=name,
        prefix=prefix,
        model=model,
        method=method,
        material=match.group("material"),
        sequence=int(match.group("seq")),
        is_ensemble=match.group("ensemble") is not None,
    )


def renumbered_run_name(name: str | None, sequence: int) -> str | None:
    """Same run name with a different 3-digit sequence.

    Substitution, not re-minting: the prefix, material slug and any
    ``_Ensemble`` segment are carried over verbatim from *name*, so a
    renumber can never silently move a run between materials, models or
    counters.  That is the whole contract the Export page's Run # control
    advertises — "only the NNN sequence is adjustable".

    Parameters
    ----------
    name : str or None
        Run name to renumber.
    sequence : int
        New sequence, 1-999 (the zero-padded 3-digit field the scheme
        reserves).

    Returns
    -------
    str or None
        ``None`` when *name* doesn't parse or *sequence* is outside the
        representable range — callers treat both as "cannot renumber"
        rather than emitting a malformed name.

    Examples
    --------
    >>> renumbered_run_name("JCPINN_SS316_287", 3)
    'JCPINN_SS316_003'
    >>> renumbered_run_name("ZAFIT_A356_Ensemble_002", 11)
    'ZAFIT_A356_Ensemble_011'
    >>> renumbered_run_name("JCPINN_SS316_287", 1000) is None
    True
    """
    parsed = parse_run_name(name)
    if parsed is None or not 1 <= sequence <= 999:
        return None
    marker = "_Ensemble" if parsed.is_ensemble else ""
    return f"{parsed.prefix}_{parsed.material}{marker}_{sequence:03d}"


def run_display_label(name: str | None) -> str | None:
    """Short human label for a run name — ``"JC-PINN 003"``.

    Drops the material slug: every consumer so far renders these
    alongside a material that is already fixed by context (one
    specimen's plot, one material's run table), so repeating it costs
    legend width and adds nothing.  Ensembles carry an ``E`` before the
    sequence so an aggregate never reads as seed 001.

    Parameters
    ----------
    name : str or None
        Run name.

    Returns
    -------
    str or None
        ``None`` when *name* doesn't parse — callers fall back rather
        than render a half-formed label.

    Examples
    --------
    >>> run_display_label("JCPINN_SS316_003")
    'JC-PINN 003'
    >>> run_display_label("ZAPINN_SS316_Ensemble_001")
    'ZA-PINN E001'
    """
    parsed = parse_run_name(name)
    if parsed is None:
        return None
    family = f"{parsed.model}-{parsed.method}" if parsed.model else parsed.method
    marker = "E" if parsed.is_ensemble else ""
    return f"{family} {marker}{parsed.sequence:03d}"


def card_local_name(run_name: str | None) -> str | None:
    """Parameter-card URI local name for *run_name* — the inverse map.

    :func:`run_name_from_card_uri` reads a run identity *out* of a card
    URI; this writes one *in*, so a caller holding only a run folder can
    ask referential-integrity questions about its card without
    re-spelling the writers' ``_CalibCard`` suffix.  Returns a bare local
    name, not a prefixed or absolute URI: the reference-check helpers
    resolve whatever they are handed through
    :meth:`~dynamat.ontology.core.namespace_manager.NamespaceManager.resolve_prefixed_uri`.

    Parameters
    ----------
    run_name : str or None
        Run name, e.g. ``"JCPINN_SS316_003"``.  Not validated against
        :data:`RUN_NAME_RE` — a caller that already holds a folder name
        should not have it rejected for predating the scheme.

    Returns
    -------
    str or None
        ``None`` for empty input.

    Examples
    --------
    >>> card_local_name("JCPINN_SS316_003")
    'JCPINN_SS316_003_CalibCard'
    """
    if not run_name:
        return None
    return f"{run_name}{_CARD_URI_SUFFIX}"


def validation_set_uri(activity_uri: str) -> str:
    """URI of the validation set a calibration activity held out.

    The set is a named node of the activity's own file,
    ``dyn:<run>_ValidationSet`` beside ``dyn:<run>_CalibActivity``, so the
    activity's config and its card's measurements name the same node, and
    a renumbered run's set moves with the run-name token.

    Parameters
    ----------
    activity_uri : str
        The activity's URI, absolute or prefixed.  One without the
        ``_CalibActivity`` suffix gets ``_ValidationSet`` appended.

    Returns
    -------
    str
        The set's URI, in the same form as *activity_uri*.

    Examples
    --------
    >>> validation_set_uri("dyn:JCPINN_SS316_028_CalibActivity")
    'dyn:JCPINN_SS316_028_ValidationSet'
    """
    base = activity_uri.removesuffix(_ACTIVITY_URI_SUFFIX)
    return f"{base}{_VALIDATION_SET_URI_SUFFIX}"


def run_name_from_card_uri(card_uri: str | None) -> str | None:
    """Recover the run name from a parameter-card URI.

    The calibration writers mint card URIs as
    ``dyn:<run_name>_CalibCard``, so a ``prov:used`` link recorded on a
    downstream artefact (an FEA ``SimRun`` bundle, say) carries the full
    run identity without that artefact having to denormalise it.

    Parameters
    ----------
    card_uri : str or None
        Full, prefixed, or bare-local-name card URI — all three forms
        are normalised through
        :meth:`~dynamat.ontology.core.namespace_manager.NamespaceManager.extract_local_name`,
        the platform's canonical local-name extractor.

    Returns
    -------
    str or None
        The run name, or ``None`` when *card_uri* is empty or does not
        end in the card suffix.

    Examples
    --------
    >>> run_name_from_card_uri(
    ...     "https://dynamat.utep.edu/ontology#JCPINN_SS316_003_CalibCard")
    'JCPINN_SS316_003'
    """
    if not card_uri:
        return None
    from dynamat.ontology.core.namespace_manager import NamespaceManager

    local = NamespaceManager.extract_local_name(str(card_uri))
    if not local.endswith(_CARD_URI_SUFFIX):
        return None
    return local[: -len(_CARD_URI_SUFFIX)] or None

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
- :func:`run_display_label`
- :func:`run_name_from_card_uri`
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

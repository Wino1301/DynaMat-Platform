"""
Specimen-bundle reconciliation: classify and merge two copies of a
specimen that share an ID.

Role
----
When two workstations independently produce a ``DYNML-{code}-{seq}``
specimen bundle with the same ID, one of three things is true and this
module decides which (roadmap Track 0, "reconcile"):

- **DEDUPE** — the two bundles are the same data (every shared TTL is
  RDF-isomorphic and neither side has extra files). Drop one.
- **UNION** — complementary additions: the shared TTLs match, but one
  side has extra files the other lacks (the common case — a collaborator
  copied a base specimen folder and added their own test TTLs). Merge by
  copying the missing files in.
- **CONFLICT** — a *shared* file differs between the two (e.g. both
  recorded the same specimen with different geometry). A human must pick
  which one renumbers; :func:`rename_specimen` then rewrites the loser's
  bundle to a free ID.

Why file-centric, not triple-diff
----------------------------------
Every measurement in a specimen is a ``qudt:QuantityValue`` blank node,
so a triple-level ``graph_diff`` is dominated by BNode-matching noise and
cannot cleanly separate "complementary" from "contradictory". Comparing
**per-file graph isomorphism** for shared files, plus **file-set
presence**, maps directly onto the three real cases and is BNode-robust
(isomorphism handles blank nodes correctly).

The two consumers are the bundle-merge CLI (``tools/reconcile_user_data.py``)
and the sync collision dialog (raised when a ``contested`` ID claim comes
back from the hub).

The rename engine is shared with **calibration runs**: a
``JCPINN_<material>_<NNN>`` run folder is the same identity-token shape
as a specimen bundle (token woven through URIs, filenames, and the
folder), so :func:`rename_calibration_run` reuses the bundle rewriter
for the calibration export's contested-slot re-claim.

Ontology Terms
--------------
None queried directly — the specimen identity token
(``DYNML_{code}_{seq}`` / ``DYNML-{code}-{seq}``) is embedded in every
URI, literal, filename and folder of a bundle, so :func:`rename_specimen`
rewrites that token throughout rather than reasoning about specific
predicates.

Related Modules
---------------
- :mod:`dynamat.sync.manager` — the pull/push cycle that surfaces the
  collisions reconciled here
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.run_renumber`
  — drives :func:`rename_calibration_run`, the same rename engine
- :mod:`dynamat.sync.specimen_ids` — :func:`renumber_specimen`, the
  in-app specimen renumber, and ``tools/rename_specimen.py``, its
  command-line counterpart

Notes
-----
A rename rewrites the identity token in the *text* of each TTL it
touches (:func:`_rewrite_ttl_tokens`), so every other byte of the file is
kept: its line ends, its layout and every number as written.  Parsing
and re-serialising instead would write each double back with rdflib's 7
significant digits, which clips the exact ``dyn:hasPulseSpeed`` a test
record stores (see :func:`dynamat.gui.parsers.rdf_core.save_graph`).
Before a file is written, its new text is parsed and compared with the
term-by-term rewrite of the old graph; a file where the two differ is
refused, not written.

Records that may name a renamed specimen, test or run live under every
data root (:func:`referrer_roots`): specimen bundles (a simulation names
the card it ran on), calibration runs (a run names the tests it read, a
fork names its parent), batches (model generations) and the catalog (a
consensus value names the tests it was computed from).
"""

from __future__ import annotations

import logging
import shutil
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.compare import isomorphic, to_isomorphic

from dynamat.file_moves import rename_when_free

logger = logging.getLogger(__name__)

_TTL_GLOB = "*.ttl"

# Stands in for every blank node when a rewritten file is compared with
# the term-by-term rewrite of its old graph (blank-node labels differ
# between two parses of the same text).
_BLANK = object()


class Verdict(Enum):
    """Outcome of comparing two same-ID specimen bundles."""

    DEDUPE = "dedupe"
    UNION = "union"
    CONFLICT = "conflict"


@dataclass(frozen=True)
class BundleComparison:
    """
    Result of :func:`classify` for one specimen ID present in two trees.

    Attributes
    ----------
    specimen_id : str
        The shared specimen ID (``DYNML-{code}-{seq}``).
    verdict : Verdict
        DEDUPE / UNION / CONFLICT — see the module docstring.
    conflicting_files : tuple[str, ...]
        Bundle-relative paths of shared TTLs that differ (non-empty iff
        CONFLICT).
    extra_in_incoming, extra_in_local : tuple[str, ...]
        Bundle-relative paths present on only one side (drive UNION).
    """

    specimen_id: str
    verdict: Verdict
    conflicting_files: tuple[str, ...] = ()
    extra_in_incoming: tuple[str, ...] = ()
    extra_in_local: tuple[str, ...] = ()

    @property
    def summary(self) -> str:
        """One-line human-readable verdict for the reconciliation dialog."""
        if self.verdict is Verdict.DEDUPE:
            return f"{self.specimen_id}: identical (dedupe)"
        if self.verdict is Verdict.UNION:
            n = len(self.extra_in_incoming) + len(self.extra_in_local)
            return f"{self.specimen_id}: complementary, {n} file(s) to union"
        return (
            f"{self.specimen_id}: CONFLICT in "
            f"{', '.join(self.conflicting_files)}"
        )


# -- helpers ----------------------------------------------------------


def _rel_files(bundle_dir: Path, *, pattern: str | None = None) -> dict[str, Path]:
    """
    Map bundle-relative POSIX path → absolute path for files in a bundle.

    ``pattern`` (e.g. ``"*.ttl"``) restricts by glob; ``None`` includes
    every file. Directories are not entries.
    """
    out: dict[str, Path] = {}
    if not bundle_dir.exists():
        return out
    it = bundle_dir.rglob(pattern) if pattern else bundle_dir.rglob("*")
    for path in it:
        if path.is_file():
            out[path.relative_to(bundle_dir).as_posix()] = path
    return out


def _graphs_isomorphic(a: Path, b: Path) -> bool:
    """Whether two TTL files parse to RDF-isomorphic graphs."""
    ga, gb = Graph(), Graph()
    ga.parse(str(a), format="turtle")
    gb.parse(str(b), format="turtle")
    return isomorphic(to_isomorphic(ga), to_isomorphic(gb))


# -- classification ---------------------------------------------------


def classify(local_dir: Path, incoming_dir: Path) -> BundleComparison:
    """
    Classify two same-ID specimen bundles as DEDUPE / UNION / CONFLICT.

    Parameters
    ----------
    local_dir, incoming_dir : Path
        The two bundle folders (``DYNML-{code}-{seq}/``) to compare.

    Returns
    -------
    BundleComparison
        The verdict plus the file-set evidence behind it.

    Notes
    -----
    A shared TTL that fails isomorphism makes the verdict CONFLICT
    regardless of any complementary files. Extra files (TTL or data) on
    either side with no conflicting shared TTL make it UNION. Identical
    file sets with all shared TTLs isomorphic make it DEDUPE.
    """
    specimen_id = local_dir.name

    local_ttls = _rel_files(local_dir, pattern=_TTL_GLOB)
    incoming_ttls = _rel_files(incoming_dir, pattern=_TTL_GLOB)
    shared_ttls = sorted(set(local_ttls) & set(incoming_ttls))

    conflicting = tuple(
        rel for rel in shared_ttls
        if not _graphs_isomorphic(local_ttls[rel], incoming_ttls[rel])
    )

    # File-set presence over ALL files (data included), so an added raw
    # CSV counts toward UNION just like an added TTL.
    local_all = set(_rel_files(local_dir))
    incoming_all = set(_rel_files(incoming_dir))
    extra_incoming = tuple(sorted(incoming_all - local_all))
    extra_local = tuple(sorted(local_all - incoming_all))

    if conflicting:
        verdict = Verdict.CONFLICT
    elif extra_incoming or extra_local:
        verdict = Verdict.UNION
    else:
        verdict = Verdict.DEDUPE

    return BundleComparison(
        specimen_id=specimen_id,
        verdict=verdict,
        conflicting_files=conflicting,
        extra_in_incoming=extra_incoming,
        extra_in_local=extra_local,
    )


# -- union ------------------------------------------------------------


def union_into(local_dir: Path, incoming_dir: Path) -> list[str]:
    """
    Copy files present only in ``incoming_dir`` into ``local_dir``.

    The UNION execution primitive: brings a collaborator's extra files
    (e.g. their test TTLs added to a copied base specimen) into the local
    bundle without touching files that already exist locally. Shared files
    are left as-is (classification guarantees they were isomorphic).

    Parameters
    ----------
    local_dir : pathlib.Path
        The bundle that receives the missing files; existing files are
        never overwritten.
    incoming_dir : pathlib.Path
        The collaborator's copy, read only.

    Returns
    -------
    list[str]
        Bundle-relative paths copied in.
    """
    local_all = set(_rel_files(local_dir))
    incoming = _rel_files(incoming_dir)
    copied: list[str] = []
    for rel, src in sorted(incoming.items()):
        if rel in local_all:
            continue
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        copied.append(rel)
    logger.info("Unioned %d file(s) into %s", len(copied), local_dir.name)
    return copied


# -- rename -----------------------------------------------------------


def _identity_tokens(old_id: str, new_id: str) -> list[tuple[str, str]]:
    """
    Replacement pairs for both spellings of the specimen identity token.

    URIs use the underscore form (``DYNML_A356_0001``); the
    ``hasSpecimenID`` literal and filenames/folders use the hyphen form
    (``DYNML-A356-0001``). Both are rewritten.
    """
    return [
        (old_id.replace("-", "_"), new_id.replace("-", "_")),
        (old_id, new_id),
    ]


def _rewrite_term(term: object, replacements: list[tuple[str, str]]) -> object:
    """Rewrite the identity token inside a URIRef or Literal; pass others through."""
    if isinstance(term, URIRef):
        s = str(term)
        for old, new in replacements:
            s = s.replace(old, new)
        return URIRef(s)
    if isinstance(term, Literal):
        s = str(term)
        new_s = s
        for old, new in replacements:
            new_s = new_s.replace(old, new)
        if new_s != s:
            return Literal(new_s, datatype=term.datatype, lang=term.language)
    return term


def rename_specimen(bundle_dir: Path, old_id: str, new_id: str) -> Path:
    """
    Rewrite a specimen bundle to a new ID, in graph content and on disk.

    Rewrites the identity token (both ``_`` and ``-`` spellings) across
    every URI and literal in every TTL of the bundle — specimen, tests,
    FEA models, every derived DataSeries and data-file reference, and the
    ``hasSpecimenID`` literal — then renames the matching files and
    folders, and finally the bundle folder itself.

    Parameters
    ----------
    bundle_dir : Path
        The bundle folder to rewrite (``DYNML-{code}-{seq}/``).
    old_id, new_id : str
        Hyphen-form IDs, e.g. ``DYNML-A356-0001`` → ``DYNML-A356-0099``.

    Returns
    -------
    Path
        The new bundle folder path after the rename.

    Notes
    -----
    Bundle-scoped: rewrites references *within* the bundle. Cross-bundle
    referrers (e.g. a calibration run that rests on one of this
    specimen's tests) are handled by :func:`rewrite_referrers`, the
    tree-level companion — call it after this when renumbering within a
    single coherent data tree.
    """
    new_dir = _rename_bundle(bundle_dir, _identity_tokens(old_id, new_id))
    logger.info("Renamed specimen %s → %s", old_id, new_id)
    return new_dir


def rename_calibration_run(run_dir: Path, old_name: str, new_name: str) -> Path:
    """
    Rewrite a calibration run folder to a new run name, in content and on disk.

    The run name (``{MODEL}{METHOD}_{material}_{NNN}``, e.g.
    ``JCPINN_SS316_021``) is a **single-spelling** identity token —
    unlike specimen IDs there is no hyphen/underscore split: the run
    folder, every filename prefix, and the activity/card URIs
    (``dyn:JCPINN_SS316_021_CalibCard``) all use it verbatim, so one
    replacement pair covers the bundle.  Substring-safe for the same
    reason the specimen rename is: the zero-padded 3-digit sequence is
    equal-length and segment-final, so no run name is a prefix of
    another (and the ``_Ensemble_`` segment keeps the two counters'
    names disjoint).

    The primary consumer is the export-time contested re-claim: a
    second workstation already pushed a run under the same slot, so the
    freshly exported local run renumbers to the next free sequence and
    re-claims.  For that case the run is brand new and nothing outside
    the folder references it yet; a Fork/Continue *parent* URI inside
    the run points outward and is unaffected.  When renaming an older
    run that ensembles or children may reference, follow with
    :func:`rewrite_referrers(old_name, new_name, ...)` — same
    single-coherent-tree caveat as the specimen flow.

    Parameters
    ----------
    run_dir : Path
        The run folder to rewrite
        (``.../<material>/single_seed/JCPINN_SS316_021/``).
    old_name, new_name : str
        Full run names, e.g. ``JCPINN_SS316_021`` → ``JCPINN_SS316_023``.

    Returns
    -------
    Path
        The new run folder path after the rename.
    """
    new_dir = _rename_bundle(run_dir, [(old_name, new_name)])
    logger.info("Renamed calibration run %s → %s", old_name, new_name)
    return new_dir


def _rename_bundle(bundle_dir: Path, replacements: list[tuple[str, str]]) -> Path:
    """
    Apply identity-token replacements across a bundle's content and names.

    Shared engine behind :func:`rename_specimen` and
    :func:`rename_calibration_run`:

    1. every TTL has the token replaced in its text
       (:func:`_rewrite_ttl_tokens`: URIs and literals, every other byte
       kept);
    2. every JSON is text-rewritten (calibration ``training_card.json``
       carries no run URIs today, but the blanket pass keeps the engine
       safe if a future field embeds the token);
    3. files + nested folders are renamed bottom-up (deepest first), so
       a parent rename never invalidates a child path mid-walk;
    4. the bundle folder itself is renamed.
    """
    for ttl in _rel_files(bundle_dir, pattern=_TTL_GLOB).values():
        _rewrite_ttl_tokens(ttl, replacements)

    for json_path in sorted(bundle_dir.rglob("*.json")):
        try:
            text = json_path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("_rename_bundle: could not read %s: %s", json_path, exc)
            continue
        new_text = text
        for old, new in replacements:
            new_text = new_text.replace(old, new)
        if new_text != text:
            json_path.write_text(new_text, encoding="utf-8")

    def _renamed(name: str) -> str:
        for old, new in replacements:
            name = name.replace(old, new)
        return name

    for path in sorted(bundle_dir.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        new_name = _renamed(path.name)
        if new_name != path.name:
            rename_when_free(path, path.with_name(new_name))

    new_dir = bundle_dir.with_name(_renamed(bundle_dir.name))
    if new_dir != bundle_dir:
        rename_when_free(bundle_dir, new_dir)
    return new_dir


def _masked_triples(graph: Graph) -> Counter:
    """The triples of *graph*, every blank node replaced by :data:`_BLANK`."""
    def mask(term: object) -> object:
        return _BLANK if isinstance(term, BNode) else term

    return Counter((mask(s), mask(p), mask(o)) for s, p, o in graph)


def _rewrite_ttl_tokens(path: Path, replacements: list[tuple[str, str]]) -> bool:
    """
    Replace the identity token in the text of the TTL file *path*.

    Every other byte is kept (line ends, layout, numbers as written).
    The new text is checked before it is written: parsed, it must hold
    the same triples as the old graph with each term rewritten by
    :func:`_rewrite_term` (blank nodes compared by count and position,
    not label).

    Parameters
    ----------
    path : pathlib.Path
        The TTL file to rewrite in place.
    replacements : list of (str, str)
        ``(old, new)`` token pairs, applied in order.

    Returns
    -------
    bool
        ``True`` when the file mentioned a token and was rewritten.

    Raises
    ------
    ValueError
        When the new text does not hold the rewritten graph (the token
        sits somewhere a term rewrite would not reach); the file is left
        as it was.
    """
    text = path.read_bytes().decode("utf-8")
    new_text = text
    for old, new in replacements:
        new_text = new_text.replace(old, new)
    if new_text == text:
        return False
    base = path.resolve().as_uri()
    before = Graph().parse(data=text, format="turtle", publicID=base)
    expected = Graph()
    for s, p, o in before:
        expected.add((
            _rewrite_term(s, replacements),
            _rewrite_term(p, replacements),
            _rewrite_term(o, replacements),
        ))
    after = Graph().parse(data=new_text, format="turtle", publicID=base)
    if _masked_triples(after) != _masked_triples(expected):
        raise ValueError(
            f"{path}: replacing the identity token in its text does not give "
            "the same triples as rewriting its graph; the file was not changed."
        )
    path.write_bytes(new_text.encode("utf-8"))
    return True


# -- cross-bundle referrers -------------------------------------------


def referrer_roots(data_root: Path | None = None) -> tuple[Path, ...]:
    """
    Every root whose records may name a specimen, a test or a calibration run.

    Specimen bundles (a simulation names the card it ran on), calibration
    runs (a run names the tests it read, a fork its parent, an ensemble
    its members), batches (model generations) and the catalog (a
    consensus value names the tests it was computed from), the
    export-controlled roots included.

    Parameters
    ----------
    data_root : pathlib.Path or None, default None
        A data tree to search instead of the configured one: its
        ``specimens/``, ``calibration/``, ``batches/`` and
        ``individuals/`` folders.

    Returns
    -------
    tuple of pathlib.Path
        The roots, each once; a root that does not exist is kept (the
        searches skip it).
    """
    if data_root is not None:
        root = Path(data_root)
        return tuple(root / name for name in ("specimens", "calibration", "batches", "individuals"))
    from dynamat.config import config
    roots = (
        *config.specimen_roots(),
        *config.calibration_roots(),
        *config.batches_roots(),
        *config.individuals_roots(),
    )
    return tuple(dict.fromkeys(Path(r) for r in roots))


def find_referrers(
    old_id: str,
    search_roots: Iterable[Path],
    *,
    skip_dir: Path | None = None,
) -> list[Path]:
    """
    Return every TTL under *search_roots* that names *old_id*, outside *skip_dir*.

    The files :func:`rewrite_referrers` would rewrite: read-only, for a
    rename's confirmation (which records will change) and for its check
    afterwards (none may still name the old ID: pass the renamed folder
    and the rewritten files, so the check reads only those).

    Parameters
    ----------
    old_id : str
        A specimen ID (either spelling is searched) or a run name.
    search_roots : Iterable of pathlib.Path
        Directories searched recursively, or TTL files checked
        themselves; missing ones are skipped, overlapping ones read once.
    skip_dir : pathlib.Path or None, default None
        A folder left out: the renamed bundle or run itself.

    Returns
    -------
    list of pathlib.Path
        Sorted; empty when nothing names *old_id*.
    """
    needles = [old for old, _ in _identity_tokens(old_id, old_id)]
    found: list[Path] = []
    seen: set[Path] = set()
    for root in search_roots:
        root = Path(root)
        if not root.exists():
            continue
        candidates = [root] if root.is_file() else root.rglob(_TTL_GLOB)
        for ttl in candidates:
            resolved = ttl.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if skip_dir is not None and _is_within(ttl, skip_dir):
                continue
            try:
                text = ttl.read_text(encoding="utf-8")
            except OSError as exc:
                logger.warning("find_referrers: could not read %s: %s", ttl, exc)
                continue
            if any(needle in text for needle in needles):
                found.append(ttl)
    return sorted(found)


def _is_within(path: Path, directory: Path) -> bool:
    """Whether *path* lives inside *directory* (both resolved)."""
    try:
        return path.resolve().is_relative_to(directory.resolve())
    except (OSError, ValueError):
        return False


def rewrite_referrers(
    old_id: str,
    new_id: str,
    search_roots: Iterable[Path],
    *,
    skip_dir: Path | None = None,
    files: Iterable[Path] | None = None,
) -> list[Path]:
    """
    Rewrite a renamed specimen's identity token in TTLs *outside* its bundle.

    The tree-level companion to :func:`rename_specimen`, which only
    rewrites references *within* the renamed bundle.  A specimen's tests
    are referenced from elsewhere in the data tree — most commonly a
    ``dyn:JCCalibrationActivity`` that rests on one of its
    ``dyn:SHPBCompression`` tests — and those references would dangle
    after a rename.  This walks every ``*.ttl`` under *search_roots*,
    skipping the already-renamed bundle, and rewrites the same identity
    token (both the ``DYNML_{code}_{seq}`` URI spelling and the
    ``DYNML-{code}-{seq}`` literal/filename spelling) wherever it appears.

    Safety — single coherent tree only
    ----------------------------------
    Call this only when *every* reference to *old_id* across
    *search_roots* unambiguously means the renamed specimen — i.e. a
    **local renumber within one user's data tree** (the in-app contested
    re-claim, or ``tools/rename_specimen.py``).  Do **not** use it during
    a two-tree merge: there a referrer authored against the *base* tree's
    specimen of the same ID would be wrongly redirected to the renamed
    incoming one.  The merge CLI keeps its documented manual-fix caveat.

    Parameters
    ----------
    old_id, new_id : str
        Hyphen-form specimen IDs (e.g. ``DYNML-SS316-0009`` →
        ``DYNML-SS316-0099``), or run names.
    search_roots : Iterable[Path]
        Directories to scan recursively for referring TTLs: normally
        :func:`referrer_roots`, every root a record may name the ID from
        (the catalog included).  Non-existent roots are skipped.
    skip_dir : Path, optional
        The renamed bundle's folder; any TTL inside it is left untouched
        (``rename_specimen`` already rewrote it, and its references are
        intra-bundle, not referrers).
    files : Iterable of Path or None, default None
        The referrers a confirmation already listed
        (:func:`find_referrers`), rewritten without searching the roots
        again; ``None`` searches *search_roots*.

    Returns
    -------
    list[Path]
        The TTL files that were modified.  Empty when nothing referenced
        the specimen (the common case for a freshly created one).

    Raises
    ------
    ValueError
        From :func:`_rewrite_ttl_tokens`, when a file's token sits where
        a term rewrite would not reach; that file and the ones after it
        are left unchanged, and a retry after the fix completes the pass.

    Notes
    -----
    The files are those :func:`find_referrers` lists: a cheap substring
    pre-check skips files that never mention the token, so untouched
    TTLs are neither parsed nor rewritten.  A rewritten file keeps every
    byte but the token (:func:`_rewrite_ttl_tokens`).  The token
    spellings are equal-length, zero-padded sequences, so no ID is a
    substring-prefix of another — the same rewrite assumption
    :func:`rename_specimen` relies on.
    """
    replacements = _identity_tokens(old_id, new_id)
    if files is None:
        files = find_referrers(old_id, search_roots, skip_dir=skip_dir)
    modified: list[Path] = []
    for ttl in files:
        if _rewrite_ttl_tokens(ttl, replacements):
            modified.append(ttl)
            logger.info("Rewrote referrer %s (%s → %s)", ttl.name, old_id, new_id)
    return modified

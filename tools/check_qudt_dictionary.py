"""
DynaMat Platform - QUDT Unit Dictionary Check (maintainer tool)

Checks the packaged unit dictionary (``src/dynamat/ontology/qudt/qudt_units.ttl``)
against QUDT online and helps curate it.  Not run by CI or the tests: the
default mode and ``--kind`` download the QUDT 2.1 vocabularies (network).

Modes
-----
(default)
    Download ``https://qudt.org/2.1/vocab/unit`` and ``.../quantitykind`` and
    verify every QUDT-sourced entry (``dc:source`` = the QUDT vocabulary):
    the unit URI exists, and its symbol, label, factor, offset and every
    quantity-kind membership not marked project-defined match QUDT; a
    QUDT-sourced kind exists in the quantity-kind vocabulary.  Any mismatch
    is a FAIL.  Project-defined entries (``dc:source dyn:DynaMatDefined``
    and the reified project memberships) are listed in a separate table,
    with whether QUDT has since added them, for a maintainer to re-check.
    Project-defined units (``dyn:`` URIs QUDT lacks, e.g.
    ``dyn:MicroSTRAIN``) are only listed there, never checked against
    QUDT: their symbol, label, factor and kinds are ours.
--kind KIND
    List QUDT's units for one quantity kind (``Length`` or ``qkdv:Length``),
    marking the ones already in the dictionary.  Use it to curate.
--scan-data
    Offline.  Scan ``src/dynamat/**/*.{ttl,py}`` and the data trees
    (``Config.USER_DATA_DIR``, plus ``Config.RESTRICTED_DATA_DIR`` when it
    exists) for unit references and report any that the dictionary (plus
    the lab extension) cannot resolve.

Usage:
    python tools/check_qudt_dictionary.py
    python tools/check_qudt_dictionary.py --kind Length
    python tools/check_qudt_dictionary.py --scan-data
    python tools/check_qudt_dictionary.py --units-source qudt_unit.ttl --kinds-source qudt_qk.ttl

Exit codes:
    0 - no drift / every referenced unit resolves
    1 - drift found / unresolved units
    2 - execution error (download or parse failure, bad arguments)
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from rdflib import RDF, Graph, Namespace, URIRef
from rdflib.namespace import DCTERMS, RDFS

from dynamat.config import Config
from dynamat.ontology.qudt import QUDTManager
from dynamat.ontology.qudt.qudt_manager import DICTIONARY_PATH

QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
DYN = Namespace("https://dynamat.utep.edu/ontology#")

# QUDT 2.1 vocabularies; also the dc:source values of QUDT-sourced entries.
_QUDT_UNITS_URL = "https://qudt.org/2.1/vocab/unit"
_QUDT_KINDS_URL = "https://qudt.org/2.1/vocab/quantitykind"
_PROJECT_SOURCE = DYN.DynaMatDefined

# Factors are stored to full QUDT precision; anything looser is drift.
_FACTOR_REL_TOL = 1e-12

# Unit references in code and TTL: prefixed or full-URI form.
_UNIT_REF = re.compile(r"(?:unit:|http://qudt\.org/vocab/unit/)([A-Za-z0-9_\-]+)")

_REPO_SRC = Path(__file__).resolve().parents[1] / "src" / "dynamat"


def _local(uri) -> str:
    return str(uri).rsplit("/", 1)[-1].rsplit("#", 1)[-1]


def _unit_name(uri) -> str:
    """``unit:X`` for a QUDT unit, ``dyn:X`` for a project-defined one."""
    return f"dyn:{_local(uri)}" if str(uri).startswith(str(DYN)) else f"unit:{_local(uri)}"


def _is_project_unit(dictionary: Graph, unit: URIRef) -> bool:
    """True for a unit QUDT lacks altogether (comment "Project-defined unit: ...")."""
    return (dictionary.value(unit, DCTERMS.source) == _PROJECT_SOURCE
            and str(dictionary.value(unit, RDFS.comment)).startswith("Project-defined unit:"))


def _load(source: str, what: str) -> Graph:
    graph = Graph()
    print(f"Loading QUDT {what} from {source} ...")
    graph.parse(source, format="turtle")
    return graph


def _english_labels(graph: Graph, unit: URIRef) -> set[str]:
    return {
        str(label) for label in graph.objects(unit, RDFS.label)
        if (label.language or "").lower() in ("en", "")
    }


def _project_memberships(dictionary: Graph) -> dict[tuple[URIRef, URIRef], str]:
    """(unit, kind) -> reason, from the reified project-defined memberships."""
    out = {}
    for st in dictionary.subjects(RDF.type, RDF.Statement):
        if dictionary.value(st, DCTERMS.source) == _PROJECT_SOURCE:
            key = (dictionary.value(st, RDF.subject), dictionary.value(st, RDF.object))
            out[key] = str(dictionary.value(st, RDFS.comment))
    return out


def check_drift(units_source: str, kinds_source: str) -> int:
    dictionary = Graph()
    dictionary.parse(DICTIONARY_PATH, format="turtle")
    qudt_units = _load(units_source, "units")
    qudt_kinds = _load(kinds_source, "quantity kinds")

    project_members = _project_memberships(dictionary)
    failures: list[str] = []
    project_rows: list[tuple[str, str, str, str]] = []  # entry, aspect, QUDT status, reason
    checked_units = checked_kinds = 0

    for kind in sorted(dictionary.subjects(RDF.type, QUDT.QuantityKind)):
        source = dictionary.value(kind, DCTERMS.source)
        in_qudt = (kind, RDF.type, QUDT.QuantityKind) in qudt_kinds
        if source == _PROJECT_SOURCE:
            project_rows.append((f"qkdv:{_local(kind)}", "kind", f"in QUDT now: {in_qudt}",
                                 str(dictionary.value(kind, RDFS.comment))))
        else:
            checked_kinds += 1
            if not in_qudt:
                failures.append(f"qkdv:{_local(kind)}: kind not in the QUDT quantity-kind vocabulary")

    not_carried: list[str] = []
    our_kinds = set(dictionary.subjects(RDF.type, QUDT.QuantityKind))
    for unit in sorted(dictionary.subjects(RDF.type, QUDT.Unit)):
        name = _unit_name(unit)
        source = dictionary.value(unit, DCTERMS.source)
        if _is_project_unit(dictionary, unit):
            kinds = ", ".join(sorted(f"qkdv:{_local(k)}"
                                     for k in dictionary.objects(unit, QUDT.hasQuantityKind)))
            in_qudt = (URIRef(str(UNIT) + _local(unit)), RDF.type, QUDT.Unit) in qudt_units
            project_rows.append((f"{name} ({kinds})", "unit",
                                 f"unit:{_local(unit)} in QUDT now: {in_qudt}",
                                 str(dictionary.value(unit, RDFS.comment))))
            continue
        ours_factor = float(dictionary.value(unit, QUDT.conversionMultiplier))
        offset_node = dictionary.value(unit, QUDT.conversionOffset)
        ours_offset = float(offset_node) if offset_node is not None else 0.0
        exists = (unit, RDF.type, QUDT.Unit) in qudt_units
        qudt_factors = [float(v) for v in qudt_units.objects(unit, QUDT.conversionMultiplier)]
        qudt_offsets = [float(v) for v in qudt_units.objects(unit, QUDT.conversionOffset)]
        qudt_kinds_of = set(qudt_units.objects(unit, QUDT.hasQuantityKind))

        for kind in qudt_kinds_of & our_kinds:
            if (unit, QUDT.hasQuantityKind, kind) not in dictionary:
                not_carried.append(f"{name} under qkdv:{_local(kind)}")

        for kind in dictionary.objects(unit, QUDT.hasQuantityKind):
            if (unit, kind) in project_members:
                project_rows.append((f"{name} qkdv:{_local(kind)}", "membership",
                                     f"in QUDT now: {kind in qudt_kinds_of}",
                                     project_members[(unit, kind)]))
            elif kind not in qudt_kinds_of:
                failures.append(f"{name}: membership qkdv:{_local(kind)} is not in QUDT "
                                f"and not marked project-defined")

        if source == _PROJECT_SOURCE:
            qudt_value = ", ".join(repr(f) for f in qudt_factors) or "none"
            project_rows.append((name, "factor", f"QUDT factor: {qudt_value}; ours: {ours_factor!r}",
                                 str(dictionary.value(unit, RDFS.comment))))
            continue

        checked_units += 1
        if not exists:
            failures.append(f"{name}: unit not in QUDT")
            continue
        symbol = str(dictionary.value(unit, QUDT.symbol))
        qudt_symbols = {str(s) for s in qudt_units.objects(unit, QUDT.symbol)}
        if symbol not in qudt_symbols:
            failures.append(f"{name}: symbol {symbol!r} not in QUDT {sorted(qudt_symbols)}")
        label = str(dictionary.value(unit, RDFS.label))
        if label not in _english_labels(qudt_units, unit):
            failures.append(f"{name}: label {label!r} not in QUDT {sorted(_english_labels(qudt_units, unit))}")
        if not qudt_factors:
            failures.append(f"{name}: QUDT has no factor (ours {ours_factor!r}); mark it project-defined")
        elif not math.isclose(ours_factor, qudt_factors[0], rel_tol=_FACTOR_REL_TOL):
            failures.append(f"{name}: factor {ours_factor!r} != QUDT {qudt_factors[0]!r}")
        qudt_offset = qudt_offsets[0] if qudt_offsets else 0.0
        if not math.isclose(ours_offset, qudt_offset, rel_tol=_FACTOR_REL_TOL, abs_tol=0.0):
            failures.append(f"{name}: offset {ours_offset!r} != QUDT {qudt_offset!r}")

    print(f"\nChecked {checked_units} QUDT-sourced units and {checked_kinds} QUDT-sourced kinds.")

    print(f"\nProject-defined (not in QUDT): {len(project_rows)} entries")
    print("-" * 78)
    for entry, aspect, status, reason in sorted(project_rows, key=lambda r: (r[1], r[0])):
        print(f"  [{aspect}] {entry}  ({status})")
        print(f"      {reason}")

    if not_carried:
        print(f"\nQUDT memberships in our kinds that the dictionary does not carry (info): {len(not_carried)}")
        for line in sorted(not_carried):
            print(f"  {line}")

    if failures:
        print(f"\nFAIL: {len(failures)} drift finding(s)")
        for line in failures:
            print(f"  FAIL {line}")
        return 1
    print("\nOK: no drift against QUDT.")
    return 0


def list_kind(kind: str, units_source: str) -> int:
    local = kind.split(":", 1)[1] if kind.startswith("qkdv:") else _local(kind)
    kind_uri = QKDV[local]
    qudt_units = _load(units_source, "units")
    dictionary = QUDTManager()
    dictionary.load()
    rows = []
    for unit in qudt_units.subjects(QUDT.hasQuantityKind, kind_uri):
        factors = [float(v) for v in qudt_units.objects(unit, QUDT.conversionMultiplier)]
        symbols = sorted(str(s) for s in qudt_units.objects(unit, QUDT.symbol))
        labels = sorted(_english_labels(qudt_units, unit), key=len)
        rows.append((
            "*" if str(unit) in dictionary.units_by_uri else " ",
            f"unit:{_local(unit)}",
            symbols[0] if symbols else "",
            factors[0] if factors else None,
            labels[0] if labels else "",
        ))
    print(f"\nQUDT units for qkdv:{local}: {len(rows)} (* = in the dictionary)")
    for mark, name, symbol, factor, label in sorted(rows, key=lambda r: (r[3] is None, r[3] or 0.0, r[1])):
        factor_text = "no factor" if factor is None else repr(factor)
        print(f"  {mark} {name:28s} {symbol:12s} {factor_text:>24s}  {label}")
    return 0


def scan_data() -> int:
    manager = QUDTManager()
    manager.load()
    roots: list[tuple[Path, tuple[str, ...]]] = [(_REPO_SRC, ("*.ttl", "*.py"))]
    for data_root in (Config.USER_DATA_DIR, Config.RESTRICTED_DATA_DIR):
        if Path(data_root).is_dir():
            roots.append((Path(data_root), ("*.ttl",)))

    references: dict[str, set[Path]] = defaultdict(set)
    files = 0
    for root, patterns in roots:
        for pattern in patterns:
            for path in root.rglob(pattern):
                if path.resolve() == DICTIONARY_PATH.resolve():
                    continue
                files += 1
                text = path.read_text(encoding="utf-8", errors="replace")
                for match in _UNIT_REF.finditer(text):
                    references[match.group(1)].add(path)

    unresolved = {name: paths for name, paths in references.items()
                  if manager.get_unit_by_uri(f"unit:{name}") is None}
    print(f"Scanned {files} files under: " + ", ".join(str(r) for r, _ in roots))
    print(f"{len(references)} distinct unit references; "
          f"{len(references) - len(unresolved)} resolve in the dictionary.")
    if unresolved:
        print(f"\nFAIL: {len(unresolved)} unresolved unit(s)")
        for name in sorted(unresolved):
            sample = sorted(str(p) for p in unresolved[name])[:3]
            print(f"  unit:{name}  ({len(unresolved[name])} files, e.g. {sample})")
        return 1
    print("OK: every referenced unit resolves.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check the curated QUDT unit dictionary against QUDT online.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--kind", metavar="KIND",
                      help="list QUDT's units for a quantity kind (e.g. Length)")
    mode.add_argument("--scan-data", action="store_true",
                      help="offline: report unit references the dictionary cannot resolve")
    parser.add_argument("--units-source", default=_QUDT_UNITS_URL,
                        help="QUDT unit vocabulary URL or local file (default: QUDT 2.1 online)")
    parser.add_argument("--kinds-source", default=_QUDT_KINDS_URL,
                        help="QUDT quantity-kind vocabulary URL or local file")
    args = parser.parse_args()

    try:
        if args.scan_data:
            return scan_data()
        if args.kind:
            return list_kind(args.kind, args.units_source)
        return check_drift(args.units_source, args.kinds_source)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

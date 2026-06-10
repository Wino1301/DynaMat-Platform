"""
DynaMat Platform - Export-Control Boundary Validator

Scans the syncable user-data tree (``Config.USER_DATA_DIR``) for any
trace of export-controlled materials and exits non-zero on a leak.
Designed as the pre-push gate for the (future) SyncManager and as a
manual audit command before committing ``dynamat-data``.

A material is export-controlled when its individual carries
``dyn:isExportControlled true``.  Controlled materials and everything
derived from them (specimens, tests, calibration runs, consensus
values) must live exclusively under ``Config.RESTRICTED_DATA_DIR`` —
a sibling tree that is never a git repository.  This validator checks
the *other* side of that contract: nothing controlled may appear in
the syncable tree.

Checks
------
1. **Flag in the open tree** — any individual declared
   ``dyn:isExportControlled true`` inside ``USER_DATA_DIR`` (the flag
   itself belongs in the restricted tree).
2. **URI references** — any TTL in the open tree that mentions a
   controlled material URI (subject, predicate target, or
   ``prov:wasDerivedFrom`` chain member).
3. **Folder names** — any specimen / calibration folder in the open
   tree whose name embeds a controlled material code
   (``DYNML-{code}-NNNNN`` bundles, calibration material slugs).

Controlled materials are discovered from BOTH individuals trees so a
mis-filed flag (check 1) is still detected by checks 2-3.

Usage:
    python tools/validate_export_boundary.py
    python tools/validate_export_boundary.py --verbose
    python tools/validate_export_boundary.py --data-dir path/to/data --restricted-dir path/to/data_restricted

Exit codes:
    0 — boundary clean (or no controlled materials exist)
    1 — at least one violation found
    2 — execution error (unreadable tree, bad arguments)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rdflib import Graph, Literal, URIRef

DYN_NS = "https://dynamat.utep.edu/ontology#"
EXPORT_CONTROLLED = URIRef(f"{DYN_NS}isExportControlled")
MATERIAL_CODE = URIRef(f"{DYN_NS}hasMaterialCode")


def _parse_ttl(path: Path) -> Graph | None:
    """Parse one TTL file, returning ``None`` (with a stderr note) on failure."""
    try:
        g = Graph()
        g.parse(path, format="turtle")
        return g
    except Exception as e:
        print(f"  [warn] could not parse {path}: {e}", file=sys.stderr)
        return None


def discover_controlled_materials(
    individuals_dirs: list[Path],
) -> tuple[dict[str, Path], dict[str, str]]:
    """Collect flagged material URIs (and codes) from the individuals trees.

    Parameters
    ----------
    individuals_dirs : list of Path
        Directories holding ``*_individuals.ttl`` files — typically the
        open and the restricted user-individuals dirs.

    Returns
    -------
    (uris, codes) : tuple
        ``uris`` maps controlled material URI -> file it was declared
        in; ``codes`` maps URI -> ``dyn:hasMaterialCode`` (only for
        materials that have one).
    """
    uris: dict[str, Path] = {}
    codes: dict[str, str] = {}
    for individuals_dir in individuals_dirs:
        if not individuals_dir.exists():
            continue
        for ttl in sorted(individuals_dir.glob("*.ttl")):
            g = _parse_ttl(ttl)
            if g is None:
                continue
            for subject, value in g.subject_objects(EXPORT_CONTROLLED):
                if isinstance(value, Literal) and bool(value.toPython()):
                    uris[str(subject)] = ttl
                    code = g.value(subject, MATERIAL_CODE)
                    if code is not None:
                        codes[str(subject)] = str(code)
    return uris, codes


def check_flags_in_open_tree(data_dir: Path) -> list[str]:
    """Check 1 — flagged individuals declared inside the syncable tree."""
    violations: list[str] = []
    for ttl in sorted(data_dir.rglob("*.ttl")):
        g = _parse_ttl(ttl)
        if g is None:
            continue
        for subject, value in g.subject_objects(EXPORT_CONTROLLED):
            if isinstance(value, Literal) and bool(value.toPython()):
                violations.append(
                    f"flag-in-open-tree: {subject} declared export-controlled "
                    f"in syncable file {ttl}"
                )
    return violations


def check_uri_references(
    data_dir: Path, controlled_uris: dict[str, Path]
) -> list[str]:
    """Check 2 — controlled material URIs referenced from the syncable tree."""
    if not controlled_uris:
        return []
    targets = {URIRef(u) for u in controlled_uris}
    violations: list[str] = []
    for ttl in sorted(data_dir.rglob("*.ttl")):
        g = _parse_ttl(ttl)
        if g is None:
            continue
        hits = set()
        for s, p, o in g:
            if s in targets:
                hits.add(str(s))
            if o in targets:
                hits.add(str(o))
        for hit in sorted(hits):
            violations.append(
                f"uri-reference: {ttl} references controlled material {hit}"
            )
    return violations


def check_folder_names(
    data_dir: Path, controlled_codes: dict[str, str]
) -> list[str]:
    """Check 3 — folder names embedding a controlled material code."""
    if not controlled_codes:
        return []
    codes_upper = {code.upper(): uri for uri, code in controlled_codes.items()}
    violations: list[str] = []
    for folder in sorted(p for p in data_dir.rglob("*") if p.is_dir()):
        name_upper = folder.name.upper()
        for code_upper, uri in codes_upper.items():
            # Specimen bundles: DYNML-{code}-NNNNN; calibration slugs
            # contain the material name/code directly.  Substring match
            # with the surrounding separators avoids short-code false
            # positives (e.g. code "A3" inside "A356").
            if (
                f"-{code_upper}-" in f"-{name_upper}-"
                or f"_{code_upper}_" in f"_{name_upper}_"
            ):
                violations.append(
                    f"folder-name: {folder} matches controlled material "
                    f"code '{controlled_codes[uri]}' ({uri})"
                )
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate that no export-controlled data sits in the syncable tree."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help="Syncable tree to scan (default: Config.USER_DATA_DIR)",
    )
    parser.add_argument(
        "--restricted-dir", type=Path, default=None,
        help="Restricted tree (default: Config.RESTRICTED_DATA_DIR)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="List discovered controlled materials even when clean",
    )
    args = parser.parse_args()

    if args.data_dir is None or args.restricted_dir is None:
        from dynamat.config import config
        data_dir = args.data_dir or config.USER_DATA_DIR
        restricted_dir = args.restricted_dir or config.RESTRICTED_DATA_DIR
    else:
        data_dir = args.data_dir
        restricted_dir = args.restricted_dir

    if not data_dir.exists():
        print(f"Syncable tree not found: {data_dir}", file=sys.stderr)
        return 2

    individuals_dirs = [
        data_dir / "individuals",
        restricted_dir / "individuals",
    ]
    controlled_uris, controlled_codes = discover_controlled_materials(individuals_dirs)

    if args.verbose or controlled_uris:
        print(f"Controlled materials discovered: {len(controlled_uris)}")
        for uri, declared_in in sorted(controlled_uris.items()):
            code = controlled_codes.get(uri, "<no material code>")
            print(f"  {uri}  code={code}  declared in {declared_in}")

    if not controlled_uris:
        print("No export-controlled materials declared — boundary trivially clean.")
        return 0

    violations: list[str] = []
    violations += check_flags_in_open_tree(data_dir)
    violations += check_uri_references(data_dir, controlled_uris)
    violations += check_folder_names(data_dir, controlled_codes)

    if violations:
        print(f"\nEXPORT-CONTROL BOUNDARY VIOLATIONS ({len(violations)}):")
        for v in violations:
            print(f"  - {v}")
        print(
            "\nResolution: move the offending bundles/files under "
            f"{restricted_dir} and purge them from the syncable tree "
            "BEFORE the next commit/push (git history is permanent)."
        )
        return 1

    print(f"\nBoundary clean: {data_dir} contains no trace of controlled materials.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

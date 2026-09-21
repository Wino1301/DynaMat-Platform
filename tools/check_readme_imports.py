"""
Documentation import lint: every ``from dynamat... import ...`` in Markdown resolves.

Role
----
Module READMEs carry copy-paste import lines.  When a function is renamed
the README keeps the old name, and the first thing an outside reader does
with the package raises ``ImportError``.  That happened: the JC to
model-agnostic rename left ``fit_jc_parameters`` in fifteen places after
the function became ``fit_parameters``.

This lint finds every ``from dynamat<...> import a, b`` statement in the
tracked Markdown files, imports the module for real, and checks each name
is an attribute of it or a submodule.  It exits non-zero when any name is
missing, so CI fails on documentation drift the same way it fails on a
broken test.

Scope and limits
----------------
- Only ``from dynamat... import ...`` statements are checked.  Bare
  ``import dynamat.x`` lines and call-form names in prose
  (``fit_parameters(...)``) are not: a name-only check cannot tell a
  project symbol from a NumPy or Qt one, and the false positives would
  make the lint useless as a gate.
- Modules are imported for real, so the environment needs the package's
  dependencies (the CI test job has them).  Qt is forced offscreen and
  hub sync is vetoed before anything is imported.
- Only files tracked by git are read; untracked drafts are ignored.

Usage
-----
::

    python tools/check_readme_imports.py            # lint, exit 1 on drift
    python tools/check_readme_imports.py --verbose  # also list every file checked

Related Modules
---------------
- ``tools/kg/extractors/sparql_binding.py`` — the sibling CI lint
- ``docs/DOCUMENTATION_STANDARDS.md`` — the README schema whose Usage
  sections this keeps honest
"""
from __future__ import annotations

import argparse
import importlib
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[1]

# ``from dynamat.x import a, b`` or the parenthesised multi-line form.
_IMPORT_RE = re.compile(
    r"^[ \t>]*from\s+(dynamat[\w.]*)\s+import\s+(\([^)]*\)|[^\n]+)", re.M,
)


def tracked_markdown(root: Path) -> list[Path]:
    """
    Markdown files tracked by git under *root*.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    list of Path
        Absolute paths, in git's order.
    """
    out = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout
    return [root / line for line in out.splitlines() if line]


def _imported_names(clause: str) -> list[str]:
    """Names out of an import clause, dropping comments, aliases and ``...``."""
    clause = re.sub(r"#[^\n]*", "", clause).strip().strip("()")
    names = []
    for part in clause.replace("\n", " ").split(","):
        name = part.strip().split(" as ")[0].strip()
        if name.isidentifier():
            names.append(name)
    return names


def check_file(path: Path, modules: dict[str, ModuleType | Exception]) -> tuple[int, list[str]]:
    """
    Resolve every ``from dynamat... import`` statement in one Markdown file.

    Parameters
    ----------
    path : Path
        Markdown file to read.
    modules : dict
        Cache of module name to imported module, or to the exception its
        import raised.  Shared across files so each module loads once.

    Returns
    -------
    checked : int
        Number of imported names examined.
    problems : list of str
        One ``path:line  message`` entry per unresolvable module or name.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    rel = path.relative_to(_REPO_ROOT).as_posix()
    checked = 0
    problems: list[str] = []
    for match in _IMPORT_RE.finditer(text):
        module_name, clause = match.group(1), match.group(2)
        line = text.count("\n", 0, match.start()) + 1
        if module_name not in modules:
            try:
                modules[module_name] = importlib.import_module(module_name)
            except Exception as exc:  # any import-time failure is a finding
                modules[module_name] = exc
        module = modules[module_name]
        if isinstance(module, Exception):
            problems.append(
                f"{rel}:{line}  cannot import {module_name}: "
                f"{type(module).__name__}: {module}"
            )
            continue
        for name in _imported_names(clause):
            checked += 1
            if hasattr(module, name):
                continue
            try:
                importlib.import_module(f"{module_name}.{name}")
            except Exception:
                problems.append(f"{rel}:{line}  {module_name} has no '{name}'")
    return checked, problems


def main(argv: list[str] | None = None) -> int:
    """
    Run the lint over every tracked Markdown file.

    Returns
    -------
    int
        0 when every documented import resolves, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--verbose", action="store_true", help="list every file with imports")
    args = parser.parse_args(argv)

    # Before any dynamat import: no display, no git, no network.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("DYNAMAT_NO_SYNC", "1")
    src = str(_REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)

    modules: dict[str, ModuleType | Exception] = {}
    per_file: Counter[str] = Counter()
    problems: list[str] = []
    for path in tracked_markdown(_REPO_ROOT):
        checked, found = check_file(path, modules)
        if checked or found:
            per_file[path.relative_to(_REPO_ROOT).as_posix()] = checked
        problems += found

    if args.verbose:
        for rel, count in sorted(per_file.items()):
            print(f"  {count:>3}  {rel}")
    total = sum(per_file.values())
    print(
        f"Documented imports: {total} names in {len(per_file)} Markdown files, "
        f"{len(problems)} unresolved"
    )
    if not total:
        # An empty match means the pattern or the file listing broke; a
        # lint that checks nothing must not report success.
        print("No import statements found: the lint is not seeing the docs.")
        return 1
    for problem in problems:
        print(f"  {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

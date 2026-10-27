"""Every relative import under ``src/`` resolves to a module or package.

A relative import inside a function body runs only when that function
does, so one written with the wrong number of dots passes import of its
module and fails later on the user's click.  The SHPB test delete did
exactly this: ``specimen_selection_page.py`` sits one package deeper than
its ``from ....parsers import rdf_core`` assumed, and the delete raised
``ModuleNotFoundError: No module named 'dynamat.gui.widgets.parsers'``.

The check is static (AST + filesystem), so it imports nothing and covers
imports under ``if TYPE_CHECKING:`` as well.

Validates that:
- Every ``from .x import y`` in ``src/`` names an existing ``.py`` module
  or a package with ``__init__.py``.
- The walker sees the tree (a non-trivial number of relative imports),
  so a passing run is not a scan of nothing.
- The resolver flags a too-shallow import on a synthetic tree.
"""

from __future__ import annotations

import ast
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"

# Floor on relative imports seen in src/ (1016 on 2026-10-27), so a walker
# that silently scans nothing cannot pass.
_MIN_RELATIVE_IMPORTS = 500


def _unresolved_relative_imports(root: Path) -> tuple[list[str], int]:
    """Return ``(failures, n_checked)`` for every relative import under *root*.

    Parameters
    ----------
    root : Path
        Source root holding top-level packages (e.g. ``src/``).

    Returns
    -------
    tuple of (list of str, int)
        ``"path:line: .module"`` per import that resolves to no module
        or package, and the number of relative imports checked.
    """
    failures: list[str] = []
    n_checked = 0
    for path in sorted(root.rglob("*.py")):
        # The package a relative import is anchored at: the file's folder
        # (for __init__.py, that folder is the package itself).
        package = list(path.relative_to(root).parts[:-1])
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.ImportFrom) and node.level):
                continue
            n_checked += 1
            base = package[: len(package) - (node.level - 1)]
            target = root.joinpath(*base, *(node.module.split(".") if node.module else []))
            if not (target.with_suffix(".py").is_file() or (target / "__init__.py").is_file()):
                rel = path.relative_to(root).as_posix()
                failures.append(f"{rel}:{node.lineno}: {'.' * node.level}{node.module or ''}")
    return failures, n_checked


def test_every_relative_import_in_src_resolves() -> None:
    failures, n_checked = _unresolved_relative_imports(_SRC)
    assert n_checked >= _MIN_RELATIVE_IMPORTS, n_checked
    assert not failures, "unresolved relative imports:\n" + "\n".join(failures)


def test_resolver_flags_a_too_shallow_import(tmp_path: Path) -> None:
    # pkg/parsers/ exists; pkg/sub/deep/mod.py reaches for it one dot short.
    for pkg in ("pkg", "pkg/parsers", "pkg/sub", "pkg/sub/deep"):
        (tmp_path / pkg).mkdir(parents=True, exist_ok=True)
        (tmp_path / pkg / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg/sub/deep/mod.py").write_text(
        "def f():\n"
        "    from ..parsers import x\n"
        "    from ...parsers import y\n",
        encoding="utf-8",
    )

    failures, n_checked = _unresolved_relative_imports(tmp_path)

    assert n_checked == 2
    assert failures == ["pkg/sub/deep/mod.py:2: ..parsers"]

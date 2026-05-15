"""Survey which src/dynamat/ontology/ modules are covered by tests/.

Coverage signals (strongest -> weakest):
  IMPORT:  test file does `from dynamat.ontology.<path> import ...`
  SYMBOL:  test file references a top-level class/function name from the module
  NONE:    no detectable reference

Reads ontology source modules directly to extract their top-level public
symbol names, then greps tests/ for both `from dynamat.ontology...` imports
and bare symbol references.
"""
import ast
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ONTOLOGY_DIR = ROOT / "src" / "dynamat" / "ontology"
TESTS_DIR = ROOT / "tests"


def module_dotted(py_path: Path) -> str:
    """src/dynamat/ontology/query/domain_queries.py -> dynamat.ontology.query.domain_queries"""
    rel = py_path.relative_to(ROOT / "src").with_suffix("")
    return ".".join(rel.parts)


def public_symbols(py_path: Path) -> set[str]:
    """Top-level class/function defs that don't start with _."""
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return set()
    out = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                out.add(node.name)
    return out


def grep_tests(needle: str, *, fixed: bool = True, word: bool = False) -> list[str]:
    args = ["git", "grep", "-l"]
    if fixed:
        args.append("-F")
    if word:
        args.append("-w")
    args += [needle, "--", "tests/*.py"]
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8")
    if r.returncode > 1:
        return []
    return [ln.replace("\\", "/") for ln in r.stdout.splitlines() if ln]


def main():
    modules = sorted(
        p for p in ONTOLOGY_DIR.rglob("*.py")
        if p.name != "__init__.py"
        and "qudt/cache" not in p.as_posix()
        and "__pycache__" not in p.parts
    )

    results = []
    for mod_path in modules:
        dotted = module_dotted(mod_path)
        symbols = public_symbols(mod_path)

        # Import signal
        import_hits = grep_tests(f"from {dotted}")
        import_hits += [f for f in grep_tests(f"import {dotted}") if f not in import_hits]

        # Symbol signal — only if no import hit
        symbol_hits: dict[str, list[str]] = {}
        if not import_hits and symbols:
            for sym in symbols:
                files = grep_tests(sym, word=True)
                if files:
                    symbol_hits[sym] = files

        status = "IMPORT" if import_hits else ("SYMBOL" if symbol_hits else "NONE")
        results.append({
            "path": mod_path.relative_to(ROOT).as_posix(),
            "dotted": dotted,
            "status": status,
            "import_hits": import_hits,
            "symbol_hits": symbol_hits,
            "public_symbols": sorted(symbols),
        })

    # Report
    by_status = defaultdict(list)
    for r in results:
        by_status[r["status"]].append(r)

    print(f"Ontology modules surveyed: {len(results)}\n")
    print(f"  IMPORT covered: {len(by_status['IMPORT'])}")
    print(f"  SYMBOL covered: {len(by_status['SYMBOL'])}")
    print(f"  UNCOVERED:      {len(by_status['NONE'])}")
    print()

    print("=" * 78)
    print("IMPORT-covered modules (test file directly imports)")
    print("=" * 78)
    for r in sorted(by_status["IMPORT"], key=lambda x: x["path"]):
        files = ", ".join(f.split("/")[-1] for f in r["import_hits"])
        print(f"  [OK]  {r['path']:55s}  <- {files}")

    if by_status["SYMBOL"]:
        print()
        print("=" * 78)
        print("SYMBOL-only coverage (no import, but public name appears in tests)")
        print("=" * 78)
        for r in sorted(by_status["SYMBOL"], key=lambda x: x["path"]):
            print(f"  [~]   {r['path']}")
            for sym, files in r["symbol_hits"].items():
                fnames = ", ".join(f.split("/")[-1] for f in files[:3])
                print(f"          via {sym!r} in {fnames}")

    print()
    print("=" * 78)
    print("UNCOVERED modules")
    print("=" * 78)
    for r in sorted(by_status["NONE"], key=lambda x: x["path"]):
        n = len(r["public_symbols"])
        first = ", ".join(r["public_symbols"][:5])
        more = f", ... (+{n-5})" if n > 5 else ""
        print(f"  [X]   {r['path']}")
        print(f"          {n} public symbols: {first}{more}")


if __name__ == "__main__":
    main()

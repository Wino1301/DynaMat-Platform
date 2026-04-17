"""
Knowledge graph CLI.

Usage:
    python -m tools.kg.query.cli [command] [args]
"""

import json
import sys
import logging

from .facade import KGQuery

HELP = """
DynaMat Knowledge Graph — Query CLI
====================================

Commands:
  who-uses <uri>       Where is this URI used? (ontology def + code refs + doc mentions)
  what-is <uri>        Full view of a class/property (definition + properties + shapes)
  search <term>        Fuzzy search across all layers (code, ontology, docs)
  callers <symbol>     Who calls/references this code symbol? (SCIP cross-refs)
  properties <class>   List all properties for an ontology class
  summary              Layer stats and staleness check

URI formats:
  Prefixed:  dyn:Specimen, dyn:hasOriginalLength, qudt:QuantityValue
  Local:     Specimen, hasOriginalLength (auto-expanded to dyn: prefix)

Examples:
  who-uses dyn:hasOriginalLength     # 9 code refs + ontology def + SHACL shape
  what-is dyn:Specimen               # 61 properties, 23 shapes, 34 code refs
  search QuantityValue               # finds across ontology, code, and docs
  callers extract_numeric_value      # 34 SCIP references across 7 files
  properties dyn:SHPBCompression     # all properties with groups and units
  summary                            # node/edge counts per layer
"""


def _print_json(data):
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def main():
    logging.basicConfig(level=logging.WARNING)

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(HELP)
        sys.exit(0)

    command = sys.argv[1]
    arg = sys.argv[2] if len(sys.argv) >= 3 else None

    kg = KGQuery()

    if command == "who-uses" and arg:
        _print_json(kg.who_uses_uri(arg))

    elif command == "what-is" and arg:
        _print_json(kg.what_is(arg))

    elif command == "search" and arg:
        _print_json(kg.search(arg))

    elif command == "callers" and arg:
        _print_json(kg.callers(arg))

    elif command == "properties" and arg:
        _print_json(kg.properties(arg))

    elif command == "summary":
        _print_json(kg.summary())

    else:
        if arg is None and command not in ("summary",):
            print(f"Missing argument for '{command}'. Run with --help for usage.")
        else:
            print(f"Unknown command: '{command}'. Run with --help for usage.")
        sys.exit(1)


if __name__ == "__main__":
    main()

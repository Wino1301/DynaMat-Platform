"""
Knowledge graph CLI.

Usage:
    python -m tools.kg.query.cli who-uses dyn:hasOriginalLength
    python -m tools.kg.query.cli what-is dyn:Specimen
    python -m tools.kg.query.cli summary
"""

import json
import sys
import logging

from .facade import KGQuery


def main():
    logging.basicConfig(level=logging.WARNING)

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m tools.kg.query.cli who-uses <uri>")
        print("  python -m tools.kg.query.cli what-is <uri>")
        print("  python -m tools.kg.query.cli summary")
        sys.exit(1)

    command = sys.argv[1]
    kg = KGQuery()

    if command == "who-uses" and len(sys.argv) >= 3:
        result = kg.who_uses_uri(sys.argv[2])
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))

    elif command == "what-is" and len(sys.argv) >= 3:
        result = kg.what_is(sys.argv[2])
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))

    elif command == "summary":
        result = kg.summary()
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))

    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()

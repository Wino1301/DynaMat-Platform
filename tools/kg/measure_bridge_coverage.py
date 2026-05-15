"""Complementary measurement: ontology URIs the bridge has zero edges for,
but which DO appear in code (so the bridge should have caught them).
"""
import json
import subprocess
from collections import defaultdict


def main():
    bridge = json.load(open("tools/kg/out/bridge_edges.json", encoding="utf-8"))
    onto = json.load(open("tools/kg/out/ontology_graph.json", encoding="utf-8"))

    bridged_uris = {e["prefixed"] for e in bridge["edges"] if "prefixed" in e}

    # Collect candidate prefixed URIs from the ontology layer nodes.
    candidates = set()
    nodes = onto["nodes"] if isinstance(onto, dict) and "nodes" in onto else onto
    for node in nodes:
        for k in ("prefixed", "qname", "short_uri"):
            v = node.get(k) if isinstance(node, dict) else None
            if v and ":" in v and not v.startswith("http"):
                candidates.add(v)
                break

    print(f"Ontology candidate URIs (prefixed form): {len(candidates)}")
    print(f"Bridge URIs:                              {len(bridged_uris)}")
    print(f"Bridge subset of ontology:                {len(bridged_uris & candidates)}")
    print()

    not_in_bridge = candidates - bridged_uris
    print(f"In ontology, NOT in bridge: {len(not_in_bridge)}")

    # Of those, how many actually appear in code (so bridge missed them)?
    def grep_files(uri):
        r = subprocess.run(
            ["git", "grep", "-l", "-w", "-F", uri, "--", "src/*.py"],
            capture_output=True, text=True, encoding="utf-8",
        )
        if r.returncode > 1:
            return set()
        return {ln for ln in r.stdout.splitlines() if ln}

    missed_with_grep_hits = []
    for uri in sorted(not_in_bridge):
        g = grep_files(uri)
        if g:
            missed_with_grep_hits.append((uri, len(g)))

    print(f"Of those, found in code by grep: {len(missed_with_grep_hits)}")
    print()
    if missed_with_grep_hits:
        print("=== Ontology URIs in code that bridge missed ===")
        for uri, n in sorted(missed_with_grep_hits, key=lambda x: -x[1]):
            print(f"  {n:3d} files  {uri}")


if __name__ == "__main__":
    main()

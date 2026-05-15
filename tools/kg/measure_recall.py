"""Measure bridge recall vs git grep ground truth.

For each distinct prefixed URI in bridge_edges.json, compare the set of
source files claimed by the bridge against the set of .py files where
git grep finds the same prefixed string. Recall = |B ∩ G| / |G|.
"""
import json
import subprocess
from collections import defaultdict


def main():
    d = json.load(open("tools/kg/out/bridge_edges.json", encoding="utf-8"))

    bridge = defaultdict(set)
    for e in d["edges"]:
        if "prefixed" not in e:
            continue
        sf = e["source_file"].replace("\\", "/")
        bridge[e["prefixed"]].add(sf)

    def grep_files(uri):
        r = subprocess.run(
            ["git", "grep", "-l", "-w", "-F", uri, "--", "src/*.py"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if r.returncode > 1:
            return set()
        return {ln.replace("\\", "/") for ln in r.stdout.splitlines() if ln}

    total_grep = 0
    total_intersect = 0
    total_bridge_only = 0
    per_prefix = defaultdict(lambda: {"grep": 0, "intersect": 0, "bridge_only": 0})

    uris = sorted(bridge.keys())
    print(f"Measuring {len(uris)} distinct prefixed URIs against git grep...")

    for uri in uris:
        g = grep_files(uri)
        b = bridge[uri]
        inter = b & g
        bonly = b - g
        total_grep += len(g)
        total_intersect += len(inter)
        total_bridge_only += len(bonly)
        p = uri.split(":", 1)[0]
        per_prefix[p]["grep"] += len(g)
        per_prefix[p]["intersect"] += len(inter)
        per_prefix[p]["bridge_only"] += len(bonly)

    print()
    print("Aggregate (file-URI pairs):")
    print(f"  Grep ground truth:    {total_grep}")
    print(f"  Bridge n Grep:        {total_intersect}")
    print(f"  Bridge only (extra):  {total_bridge_only}")
    pct = 100 * total_intersect / total_grep if total_grep else 0
    print(f"  RECALL = {total_intersect}/{total_grep} = {pct:.1f}%")
    print()
    print("Per-prefix:")
    for p, s in sorted(per_prefix.items()):
        r = 100 * s["intersect"] / s["grep"] if s["grep"] else 0
        print(
            f"  {p:6s}  recall {r:5.1f}%  "
            f"({s['intersect']}/{s['grep']} pairs, +{s['bridge_only']} bridge-only)"
        )


if __name__ == "__main__":
    main()

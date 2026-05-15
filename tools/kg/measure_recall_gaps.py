"""Drill into recall gaps: which (uri, file) pairs does Grep find but bridge miss?"""
import json
import subprocess
from collections import Counter, defaultdict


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
            ["git", "grep", "-l", "-F", uri, "--", "src/*.py"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if r.returncode > 1:
            return set()
        return {ln.replace("\\", "/") for ln in r.stdout.splitlines() if ln}

    grep_only = []  # (uri, file)
    bridge_only = []
    for uri, b in bridge.items():
        g = grep_files(uri)
        for f in g - b:
            grep_only.append((uri, f))
        for f in b - g:
            bridge_only.append((uri, f))

    # Also handle URIs in grep that the bridge missed entirely (no bridge entry)
    # — already covered above since we iterate bridge URIs only. But there may be
    # URIs in grep that have NO bridge edges at all. We'd need a full URI list to
    # check that — out of scope for this gap analysis (bridge's universe is its own keys).

    print(f"Grep-only pairs (bridge missed): {len(grep_only)}")
    print(f"Bridge-only pairs (no grep hit): {len(bridge_only)}")
    print()

    print("=== Top files with missed references ===")
    by_file = Counter(f for _, f in grep_only)
    for f, n in by_file.most_common(15):
        print(f"  {n:3d}  {f}")
    print()

    print("=== Top URIs missed ===")
    by_uri = Counter(u for u, _ in grep_only)
    for u, n in by_uri.most_common(15):
        print(f"  {n:3d}  {u}")
    print()

    print("=== Bridge-only entries (claimed but grep can't find) ===")
    for u, f in bridge_only:
        print(f"  {u} <- {f}")


if __name__ == "__main__":
    main()

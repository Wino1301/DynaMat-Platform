# Data-repo history was rewritten — reset your clone before pulling

**Applies to:** any existing clone of the Gitea **data** repo
(`dynamat-data`) created **before 2026-06-15**.
**Does not apply to:** a clone made *after* that date (you already have the
clean history), or the code repo (`DynaMat-Platform`, untouched).

## What happened

On 2026-06-15 the data repo's history was rewritten with `git filter-repo`
and force-pushed to the hub. SHPB simulation runs had been committing
LS-DYNA solver binaries (`d3plot*`, `d3dump*`, `binout`, `d3hsp`, `messag`,
`nodout`, `nodfor`, `status.out`, run scripts) into plain git — ~200 MB per
run, ~880 MB total. One blob (`d3plot01`, 113 MB) exceeded the hub's 100 MB
limit, which stalled pushes ("no merging with the hub").

The rewrite stripped those binaries from **every commit**. The hub `main`
moved `98059bc` → `f2680ed`, the repo shrank ~945 MB → ~69 MB, and every
commit SHA changed. The SimRun `*.ttl` metadata and the
`processed/*_stress_strain.csv` artifact were **kept**; LFS objects (raw
signals, checkpoints) were untouched. Going forward the solver binaries are
excluded by the data-repo `.gitignore`.

## Why you cannot just `git pull` — and why the app will NOT fix it for you

This is the important part, and it is counterintuitive: **doing nothing but
opening the app makes things worse, even if you have not touched the clone
since the rewrite.**

The rewrite kept early history but changed the SHA of every commit after the
point the first SimRun binary was added. Your clone still has the *original*
binary-bearing commits (verified for the 2026-06-15 rewrite: **7 commits
that re-add ~554 MB across 42 files**). To git, those commits are simply "not
in the new upstream," so they are eligible to be replayed.

On launch the in-app SyncManager does `pull --ff-only`; that fails on the
divergence, so it auto-reconciles with `pull --rebase`. The rebase replays
those 7 original commits onto the clean tip. Re-adding a stripped binary is a
*non-overlapping* change, so the rebase **succeeds silently, puts the
binaries back, and pushes them to the hub** — undoing the cleanup for
everyone. It does not matter whether you made any new commits: the old binary
commits alone are enough to trigger this.

> **Do not open the DynaMat app on the old clone until you have reset it.**
> Its launch auto-reconcile is exactly the dangerous `pull --rebase` path.
> The only safe path is the hard reset below, which *discards* your local
> history and adopts the hub's clean history outright (never replays it).

## Reset procedure

1. **Salvage un-pushed work first** (a reset discards local divergence):
   ```
   cd <your-data-clone>
   git status                       # note uncommitted edits
   git log origin/main..main        # un-pushed local commits (old refs)
   ```
   Copy out any new/edited specimen folders (e.g. `specimens/DYNML-...`) to a
   temp location. If both commands are empty, skip to step 2.

2. **Reset to the clean history** — re-clone fresh (cleanest), or in place:
   ```
   git fetch origin
   git reset --hard origin/main
   git lfs pull
   ```

3. **Re-apply** the salvaged folders on top of the clean tree, commit, and
   push — or just re-save them through the app, which pushes on save.

After step 2 the old solver-binary files remain on disk as **untracked**
(now matched by `.gitignore`), so they will not be re-committed.

## Verify

```
git count-objects -vH | grep size-pack     # ~69 MiB, not hundreds of MB
git rev-list --objects --all | grep -E '/(d3plot|d3dump|binout)$'   # blank
```

See `src/dynamat/sync/README.md` for how SimRun bundles now sync (`.ttl` +
processed CSV only).

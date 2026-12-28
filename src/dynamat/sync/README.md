# dynamat.sync

In-app git synchronization for the syncable user-data tree (Gitea hub).

## Role in the Platform

<!-- TODO: verify intent — drafted from module docstrings + the prior README. -->
Keeps the local `dynamat-data` working copy in step with the Gitea hub
**without exposing git to the user** (roadmap Track 0): pull on launch,
commit + push on save/delete, and automatic rebase-reconcile of clean
divergence. The core (`SyncManager`) is Qt-free and fail-soft so it stays
unit-testable against throwaway repos; the GUI layer (`gui/sync_ui.py`,
`MainWindow`) consumes its structured reports and owns the push triggers.
The `reconcile` half handles same-ID specimen-bundle collisions
(dedupe / union / rename) that arise when two machines independently claim
an ID. Operates strictly within `Config.USER_DATA_DIR`; the
export-controlled tree is a sibling outside that boundary and is invisible
to every git command here.

## Ontology Terms Used

None operationally. `reconcile` rewrites a specimen's **identity token**
(the `DYNML_{code}_{seq}` URI local-name and its `-` spelling) across
data-tree TTL files as text/RDF generically — it does not read or depend on
any `dyn:` T-Box class or property.

## Public API

Classes:
- `SyncManager` — Qt-free git-orchestration core (pull / commit / push / reconcile / sync_out / status)
- `SyncStatus` — local posture snapshot (git+lfs present, is-repo, has-remote, branch, ahead/behind)
- `SyncReport` — structured action result (`ok`, `message`, `new_specimens`, `contributors`, `committed`, `pushed`, `conflict`, `detail`)
- `BundleComparison` — file-level comparison of two same-ID specimen bundles
- `Verdict` — enum classifying a `BundleComparison` (DEDUPE / UNION / CONFLICT)

Functions:
- `classify(local_dir, incoming_dir) -> BundleComparison` — verdict two same-ID bundles
- `union_into(local_dir, incoming_dir) -> list[str]` — copy incoming-only files into the local bundle
- `rename_specimen(bundle_dir, old_id, new_id) -> Path` — rewrite a bundle's identity token (file text + names on disk)
- `rewrite_referrers(old_id, new_id, search_roots, *, skip_dir=None, files=None)` — rewrite a renamed token in TTLs outside its bundle
- `find_referrers(old_id, search_roots, *, skip_dir=None) -> list[Path]` — the TTLs that name an ID (what `rewrite_referrers` would rewrite); a root may be a file, checked itself
- `referrer_roots(data_root=None) -> tuple[Path, ...]` — every root a record may name a specimen, test or run from: specimens, calibration, batches and the catalog (`individuals/`), open and restricted
- `next_specimen_sequence(material_code, roots=None) -> int` — the specimen-ID allocator: `max(N) + 1` over the `DYNML-{code}-{N}` folders of both specimen roots
- `next_free_specimen_id(material_code, roots=None) -> str` / `format_specimen_id(material_code, sequence) -> str` — the composed `DYNML-{code}-{NNNN}`
- `claim_specimen_id(sync_manager, specimen_id, folder) -> (status, report)` — push a new bundle as its ID claim; `claim_status(report)` maps a push report to `confirmed` / `contested` / `provisional` (`local` when sync is off or the folder is outside the synced tree, `in_synced_tree`)
- `renumber_specimen(folder, old_id, new_id) -> Path` — the contested-ID renumber: `rename_specimen` + `rewrite_referrers` over `referrer_roots()`, then the bundle and the rewritten records are read again and any still naming the old ID is logged as an error; `material_code_of(specimen_id)` reads the code back

## Usage

```python
from dynamat.sync import SyncManager

mgr = SyncManager()                       # repo_dir defaults to Config.USER_DATA_DIR
status = mgr.status()                     # local posture, no network
report = mgr.pull()                       # ff-only pull + "N new specimens from X"
report = mgr.sync_out("save: DYNML-...")  # commit touched bundles, rebase if the hub moved, push
if report.conflict:                       # overlapping edit — needs human reconcile
    mgr.reconcile()
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.config.Config` — repository-root + export-control boundary
  - `rdflib` — TTL rewrite in `reconcile`
  - the system `git` (+ `git-lfs`) binary, shelled out to (never a library)
- **Downstream** (what imports this module):
  - `dynamat.gui.sync_ui` — Qt adapter (`SyncReport`, `SyncStatus`): status indicator + threaded runners
  - `dynamat.gui.main_window` — lifecycle wiring (`SyncManager`, `SyncReport`): the three push triggers
  - `dynamat.ontology.rules.generation_engine` — `next_specimen_sequence` fills the `{sequence}` of the specimen-ID template (`gui:specimen_c001`)
  - `dynamat.gui.widgets.forms.specimen_form` — the ID claim after a save (`in_synced_tree`, `claim_status`, async push through `sync_ui`) and the contested-ID renumber (`next_free_specimen_id`, `renumber_specimen`)
  - `dynamat.services.specimens` — the headless save's allocation, synchronous claim (`claim_specimen_id`) and `renumber=True` path

## Notes / Gotchas

- **Qt-free + fail-soft.** No PyQt import. Every method returns a `SyncReport`; a missing `git`, an unreachable hub, or a rejected fast-forward becomes `ok=False`, never an exception. An offline hub must not interrupt lab work — "saved locally" is a normal outcome.
- **Divergence is reconciled by rebase, never merge.** A diverged `pull --ff-only` returns `conflict=True`; `reconcile()` replays local commits onto the hub tip (`fetch` + `rebase`) and republishes. Clean non-overlapping divergence resolves with no human involvement; only an **overlapping edit** (same file both sides) aborts (working tree left clean) and returns `conflict=True`. Detection keys on git's divergence *message* (`"not possible to fast-forward"`), never a loose token a repo path could contain.
- **Uncommitted changes do not hold a push back (2026-12-15).** `push()` fetches and rebases only when the hub holds commits the clone lacks; `git rebase` refuses a working tree with uncommitted changes, so one stray edit used to keep every later save local, reported as an unreachable hub. With hub work to integrate *and* uncommitted changes the report says so (`ok=False, conflict=False`); the exit commit plus the next launch's reconcile then publish it. No autostash: a stash that does not re-apply leaves conflict markers in the data files.
- **`commit(paths=...)` takes deleted paths.** The removal is staged; a deleted path git never tracked (an ignored `processed/` file) is skipped, because one unmatched pathspec makes `git add` refuse all of them.  A path outside the repository (a kept analysis of a specimen in the restricted tree) is skipped for the same reason.
- **Credential/TLS-agnostic.** The self-signed hub cert and the push token live in the machine's ambient git config (set up once per `tools/gitea/README.md`); this module shells out to `git` and inherits them. **It never handles secrets.**
- **Export-controlled data** (`Config.RESTRICTED_DATA_DIR`) is a sibling *outside* `USER_DATA_DIR` and is structurally invisible to every git command here — the sync boundary is the filesystem boundary.
- **New-specimen detection** keys off the `specimens/<ID>/<ID>_specimen.ttl` filename convention, not an ontology query.
- **A push commits only the paths it is given**, so whoever pushes a run adds the copies of the test versions it read: `[run_folder, *kept_analyses.kept_copies(run_folder)]`.
- **Push triggers live in the GUI, not here** (`MainWindow` / `sync_ui.py`): pull-on-launch (+ retry stranded pushes / auto-reconcile), push-on-save (synchronous forms + async generator success slots + SimRun bundles + completed calibrations), and push-on-delete (every delete surface, with the specimen TTL whose link it dropped). Exit only commits what is left; the next launch publishes it.
- **Opt-in, off by default.** A fresh install never syncs its data tree (the launch-time update of the *code* checkout is separate: `dynamat.updater`), and the toolbar shows no hub read-out. Turn sync on per machine with `dynamat --set-sync on` (writes `"sync_enabled": true` to the machine-local `paths.json`, read into `Config.SYNC_ENABLED` at import) or per session with `dynamat --sync`; `--no-sync` overrides a machine-level opt-in for one session, and a non-empty `DYNAMAT_NO_SYNC` environment variable (test suite, CI) vetoes every opt-in. When sync is off but the data tree is a git clone with a remote and nobody recorded a choice, launch logs a one-line notice pointing at `--set-sync`; `--set-sync off` silences it.
- **One specimen-ID allocator (2026-10-13).** `specimen_ids.next_specimen_sequence` is the only next-ID computation: the form's generated ID (through `GenerationEngine`) and its contested-ID renumber both call it; the renumber used to carry its own copy, which matched whole folder names only (`^DYNML-{code}-(\d+)$`), so a renamed-aside `DYNML-X-0007-old` folder did not count and its number could be proposed again. Matching is start-anchored and case-insensitive; a missing root counts as empty, any other `OSError` propagates. The ID is local until the hub accepts the push. The claim mapping (accepted push = `confirmed`, rebase conflict = `contested`, anything else = `provisional`, sync off or restricted tree = `local`) and the renumber path live here too, so the form (async, badge on the ID widget, renumber on the user's yes) and the headless save service (synchronous, renumber only with `renumber=True`, at most 3 rounds) cannot drift. The allocator is not sync-gated.
- **`reconcile` is not sync-gated.** `rename_specimen` / `rename_calibration_run` / `rewrite_referrers` are the platform's rename engine (specimen-ID change, calibration-run renumber) and run with sync off.
- **A rename changes the ID and nothing else (2026-12-28).** The engine replaces the token in each TTL's text, so a file keeps its line ends, layout and every number as written; it used to parse and re-serialise, which wrote each double back at rdflib's 7 significant digits (the exact `dyn:hasPulseSpeed` a test stores was clipped by every specimen rename) and rewrote whole files. The new text is parsed and must hold the same triples as the old graph rewritten term by term, else the file is refused unchanged (`ValueError`). On a real specimen (DYNML-SS316-0040: 17 bundle TTLs, 89 records naming it) no file differed from its old bytes beyond the ID.
- **The catalog names tests too (2026-12-28).** A consensus value (bar wave speed, material and pulse-shaper values) names the tests it was computed from, and the renames did not search `individuals/`: renumbering a specimen left those links on the old ID. Every caller now takes its roots from `referrer_roots()`; the run renumber and the export's contested re-claim, which searched the calibration roots only, included.

## See Also

- `tools/gitea/README.md` — workstation clone + setup guide
- `src/dynamat/config.py` — data-tree root + export-control relocation
- `tests/sync/test_manager.py` — pull/commit/push/sync_out + conflict path against a real bare hub
- `tests/sync/test_specimen_ids.py` — the allocator over temporary specimen roots

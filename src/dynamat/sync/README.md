# dynamat.sync

In-app git synchronization for the syncable user-data tree. Keeps the
local `dynamat-data` working copy in step with the Gitea hub — pull on
launch, commit + push on save/exit — **without exposing git to the
user** (roadmap Track 0, "SyncManager (in-app)").

## Public API

```python
from dynamat.sync import SyncManager, SyncStatus, SyncReport

mgr = SyncManager()                      # repo_dir defaults to Config.USER_DATA_DIR
status = mgr.status()                    # local posture (no network)
report = mgr.pull()                      # ff-only pull + "N new specimens from X"
report = mgr.sync_out("save: DYNML-...") # commit touched bundles, pull --rebase, push
```

| Symbol | Purpose |
|--------|---------|
| `SyncManager` | git-orchestration core (pull / commit / push / reconcile / sync_out / status) |
| `SyncStatus` | local snapshot: git+lfs present, is-repo, has-remote, branch, ahead/behind |
| `SyncReport` | result of an action: `ok`, `message`, `new_specimens`, `contributors`, `committed`, `pushed`, `conflict`, `detail` |

## Design contract

- **Qt-free.** No PyQt import; the GUI layer consumes these reports. This
  keeps the core unit-testable against throwaway repos and lets the
  later ID-confirmation / reconciliation features reuse it.
- **Fail-soft.** Every method returns a structured report; a missing
  `git` binary, an unreachable hub, or a rejected fast-forward becomes
  `ok=False` (never an exception). An offline hub must not interrupt lab
  work — "changes are saved locally" is a normal outcome.
- **Divergence is reconciled by rebase, never by merge.** A diverged
  `pull --ff-only` returns `conflict=True`; `reconcile()` then replays the
  local commits onto the hub tip (`pull --rebase`) and republishes them.
  Clean, non-overlapping divergence — the common multi-user case — is
  resolved with no human involvement, so a fork does not stall everyone's
  pushes. Only an **overlapping edit** (the same file changed both sides)
  aborts the rebase (working tree left clean) and returns `conflict=True`
  for the human-judged path. Detection of the fork keys on git's
  divergence *message* (`"not possible to fast-forward"`), never a loose
  token that a repo path could accidentally contain.
- **Credential/TLS-agnostic.** The self-signed hub cert and the push
  token live in the machine's ambient git config (set up once per
  `tools/gitea/PERSONAL-MACHINE-PUSH.md`); this module shells out to
  `git` and inherits them. It never handles secrets.

## Boundaries

- **Repository root** is `Config.USER_DATA_DIR` — the syncable data tree.
- **Export-controlled data** (`Config.RESTRICTED_DATA_DIR`) is a sibling
  *outside* this tree and is structurally invisible to every git command
  here; the sync boundary is the filesystem boundary. See
  `dynamat/config.py`.
- **New-specimen detection** keys off the
  `specimens/<ID>/<ID>_specimen.ttl` filename convention, not an
  ontology query.

## Not in this module (downstream consumers)

- GUI lifecycle wiring lives in `dynamat/gui/sync_ui.py` (the Qt adapter:
  status indicator + threaded runners) and `MainWindow`. Gated by
  `Config.SYNC_ENABLED` / `DYNAMAT_NO_SYNC` / `--no-sync`. Three push
  triggers, so a commit never sits stranded waiting for a clean exit:
  - **pull-on-launch**, in the background. If the pull succeeds but the
    branch is still `ahead > 0` (an earlier push that failed soft against
    an unreachable hub), `MainWindow._on_launch_synced` retries `push()`
    immediately — the catch-all for stranded commits regardless of origin
    (in-app save, exit sync, or a manual `git commit`). If instead the
    pull comes back `conflict=True` (the hub moved and so did we), it
    calls `reconcile()` to rebase-and-republish automatically.
  - **push-on-save**, via `MainWindow.push_data_change(message, paths)`,
    reached through the shared `sync_ui.push_saved_paths(window, msg,
    paths)` forwarder. Forms call it right after a successful save/delete
    so the change goes up without waiting for exit; paths outside the
    synced tree (restricted bundles) are dropped. Wired across all the
    data-tree writes:
    - **synchronous saves** — catalog editor (`individual_manager`), the
      specimen form (new-ID claim *and* edit-save), the lattice **design**
      form, and the SHPB **test export**.
    - **async background-worker generators** — pushed from their
      worker-success slot, never on a failed/cancelled run: lattice
      **model/batch generation** (`manufacturing_form_widget`,
      `specimen_fea_model_widget`, in `_on_success_save` /
      `_on_save_succeeded`).
    - **SHPB FEA simulation runs** — `fea_batch_runner_widget._on_finished`
      pushes each `specimens/<ID>/<ID>_SimRun_NNN/` folder whose run wrote
      a bundle TTL (Planned + Completed). Only the SimRun `*.ttl` (FAIR
      metadata) and the `processed/*_stress_strain.csv` artifact reach the
      hub; the bulky, regenerable LS-DYNA solver binaries in that folder
      (`d3plot*`, `d3dump*`, `binout`, `messag`, `nodout`, … and the `*.k`
      deck/mesh) are excluded by the data-repo `.gitignore`, so a push is a
      small metadata+curve write, never a multi-hundred-MB blob.
    - **JC-PINN calibration** — pushed only after the Export page's
      `_on_validation_done` runs `finalize_calibration_export` to completion
      (SHACL passed, run written to the data tree). A run still training,
      cancelled, merely staged, or SHACL-blocked aborts at an earlier
      `return` and is never pushed — an incomplete calibration never
      reaches the hub.
  - **blocking push-on-exit** (`_sync_on_exit`), the final flush.
- Opportunistic specimen-ID confirmation (push-as-atomic-counter) and the
  sync-time collision reconciliation dialog — build on `pull` /
  `sync_out`.
- `individuals/` shared-write conflict handling — the one shared-write
  area flagged in the roadmap; surfaces as a readable dialog at the GUI
  layer.

## Tests

`tests/sync/test_manager.py` — exercises pull/commit/push/sync_out and the
conflict path against a real bare "hub" plus working clones (skips when
`git` is absent).

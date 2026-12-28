# dynamat

The DynaMat Platform package — ontology-driven dynamic-materials testing data management.

## Role in the Platform

The umbrella Python package. For the platform vision, architecture, and module
map, see the repository-root `README.md` — this file documents
only the package-level surface that lives directly under `src/dynamat/`:
the central configuration (`config`), the git commit of the running code
(`code_version`), the rename / replace / move that waits for a file another
program holds open (`file_moves`), the entry point (`__main__`), the
launch-time code update (`updater`) and the command line (`cli`). Everything else is a subpackage with its own README (ontology,
gui, mechanical, models, services, sync, analysis, lattice_generation, …). `Config` is
the single source of truth for filesystem locations and runtime toggles that
every subpackage reads; `__main__` is the `python -m dynamat` entry point, which
updates the checkout on a GUI launch and hands over to `cli`, which bootstraps logging, ensures the user-data tree exists, and dispatches to the
GUI or the non-GUI side commands.

## Ontology Terms Used

- `dyn:hasAppVersion` — holds `Config.VERSION` on every saved record
- `dyn:hasAppCommit` / `dyn:hasUncommittedChanges` — hold `Config.CODE` on every computational run (written by `dynamat.ontology.provenance.add_code_stamps`)

`config` defines *where* ontology and data files live on disk;
the ontology vocabulary itself is owned by the `dynamat.ontology` subpackage.

## Public API

The package `__init__.py` exports only:
- `__version__` — the release number (`0.1.0`)

The substantive package-level surface (imported directly from `dynamat.config`
and `dynamat.file_moves`, and invoked as `python -m dynamat`):

`dynamat.config`:
- `Config` — class-level config read without instantiation (paths, caches, toggles); `config` is a pre-built instance
- `Config.VERSION` — the release number (`0.1.0`), kept by hand
- `Config.CODE` — the git commit of the running code and whether `src/dynamat` has uncommitted edits (`dynamat.code_version.CodeState`, read by `read_code_state`), `None` outside a git checkout
- `Config.specimen_roots()` / `calibration_roots()` / `individuals_roots()` / `lattice_designs_roots()` / `batches_roots()` — `(syncable, restricted)` root pairs
- `Config.resolve_specimen_dir(id)` / `resolve_batch_dir(id)` — locate a bundle across both trees
- `Config.set_path_overrides(...)` — write the machine-local `paths.json` relocation pointer
- `Config.lsdyna_exe()` / `sim_ncpu()` / `sim_memory_gb()` / `set_solver_settings(...)` — machine-local LS-DYNA solver settings
- `Config.sync_setting()` / `set_sync_enabled(...)` / `hub_remote_configured()` — machine-local hub-sync opt-in (off by default)
- `Config.auto_update_setting()` / `set_auto_update(...)` — machine-local code-update choice (on by default)
- `Config.ensure_directories()` — create the user-data tree on first launch

`dynamat.file_moves` (every writer that renames, replaces or moves a file it wrote):
- `rename_when_free(source, target)` — `Path.rename`; never replaces an existing target on Windows, and gives up at once when the target appears during a wait
- `replace_when_free(source, target)` — `os.replace`, the atomic swap of a temporary sibling into place
- `move_when_free(source, target)` — `shutil.move`, also to another drive

CLI (`python -m dynamat`):
- launch the GUI (default), `--nogui`, `--debug`
- `--set-sync on|off|default` (persist the hub-sync opt-in), `--sync` / `--no-sync` (one session)
- `--set-update on|off|default` (persist whether GUI launches update the code), `--no-update` (one launch)
- `--check-ontology` (the ontology loads and the `dyn:Specimen` form resolves; no record is checked), `--validate [PATH ...]` (the SHACL shapes over the data tree or the given files / folders, results per file, exit 1 on a violation; see `dynamat.ontology.tree_validation`), `--info` (system diagnostics)
- `--show-paths`, `--set-data-dir`, `--set-restricted-dir` (data-tree relocation)
- `--set-lsdyna-exe`, `--set-sim-ncpu`, `--set-sim-memory` (solver settings)
- `--reprocess` (headless SHPB reprocessor — pending enabler)
- `specimen create|update --from FILE --user URI [--apply] [--renumber]`, `specimen export ID` (headless specimen entry under the form's rules, dry run by default; `dynamat.services.cli`, see `services/README.md`)
- `catalog create|update --from FILE --user URI [--class CLASS] [--apply]`, `catalog export URI`, `catalog fields [CLASS]` (headless catalog entry under the catalog editor's rules, dry run by default; `dynamat.services.catalog_cli`)

## Usage

```python
from dynamat.config import Config, config

syncable, restricted = config.specimen_roots()   # both data-tree roots
bundle = config.resolve_specimen_dir("DYNML-A356-00001")
exe = Config.lsdyna_exe()                          # None until --set-lsdyna-exe
```

```bash
python -m dynamat --show-paths                     # print resolved data/ontology paths
python -m dynamat --set-data-dir "E:\dynamat-data" # relocate the data tree
python -m dynamat --check-ontology                 # confirm the ontology loads
python -m dynamat --validate                       # SHACL-validate the whole data tree
```

## Dependencies

- **Upstream**: `platformdirs` (OS-appropriate user-data location); the standard library.
- **Downstream**: effectively every subpackage reads `Config` for paths/toggles; every writer that renames, replaces or moves a file goes through `file_moves`. `cli` imports `dynamat.gui.app` (GUI bootstrap) and the ontology validator lazily so the non-GUI commands don't require PyQt6.

## Notes / Gotchas

- **Config is read at class level — no instantiation.** Attributes like `Config.USER_DATA_DIR` are resolved once at import; the pre-built `config` instance exists only for the few instance methods (`specimen_roots`, `resolve_*`).
- **The commit keeps itself; the release number does not.** `Config.CODE` is read from git once, at import (one `git status` call, about 0.1 s). Every computational run (calibration, ensemble, bounds derivation, simulation, model generation) records it once, when it is computed (`dyn:hasAppCommit`, all 40 characters; `dyn:hasUncommittedChanges true` only for uncommitted edits); a rewrite of a stored run keeps what it recorded, absence included. Every record also carries the release number (`dyn:hasAppVersion`). The status bar and `--info` show both. Without git, or when git cannot answer (logged), no commit is recorded. Runs saved before 2026-12-17 record none.
- **The default data folder does not follow the release.** It is `.../dynamat/0.1.0/data` for every release (`_DATA_FOLDER` in `config.py`): a name that followed the release would open an empty data folder at the next one.
- **Data paths relocate via a machine-local pointer.** `paths.json` (in the OS config dir, never in the data tree or repo) overrides `USER_DATA_DIR` / `RESTRICTED_DATA_DIR`. The relocation travels with the machine, not the project — see `config.py`'s "Relocation" section.
- **Export-controlled tree is a sibling, never nested.** `RESTRICTED_DATA_DIR` defaults to the internal disk even when the data tree is relocated, and the app refuses to start if the two trees overlap.
- **Solver settings are machine-local too.** `lsdyna_exe` / `sim_ncpu` / `sim_memory_gb` live in the same pointer file — they configure *this* machine's LS-DYNA, never the shared data.
- **Pushing to `main` publishes to every user.** A GUI launch from a clone on `main` fast-forwards to `origin/main` before the app is imported (`updater.update_checkout`). Never force-push `main`: every clone would count as diverged and stop updating.
- **The updater only fast-forwards.** Local commits, edits to incoming files, another branch, a package the environment lacks (requirements newly added to `pyproject.toml`), or another running session leave the checkout as it was; the reason is shown in the status bar, plus a message box when the user has to act. Side commands (`specimen`, `shpb`, `--info`, ...) never update.
- **`__main__` and `updater` import nothing else of the platform at module level.** That lets the next launch repair an update that broke the app. The launch that installs an update runs the old `__main__` against the new `dynamat.cli.main` and `dynamat.updater.launch_notice`, so keep those two names.
- **A save waits up to 5 s for a file another program has open.** Windows refuses a rename, replace or move while a virus scanner, a backup, an editor, git or a viewer has the file (or a file in the folder) open, usually for a fraction of a second. `file_moves` tries again every 0.1 s for up to 5 s (`_PATIENCE` / `_PAUSE`), then raises the refusal as it came, so each caller handles it as before. Only `PermissionError` is retried. A rename, and a folder move, give up at once when the target exists after a refusal. Measured on the kept analyses of 22 tests: 4 copies of 440 were lost without the wait, none with it. The module imports nothing else of the platform, so any subpackage can use it without a cycle.
- **Sessions are marked by an OS lock** on `logs/session-<pid>.lock`, so the code is not replaced under a running campaign. Notebooks and scripts that import `dynamat` directly are not marked.

## See Also

- repository-root `README.md` — platform vision + module map
- `src/dynamat/sync/README.md` — consumes `Config.USER_DATA_DIR` as the sync boundary
- `tools/gitea/README.md` — second-workstation data-tree relocation walkthrough

# Gitea data sync — start here (remote workstation)

This is the entry point for setting up a **second workstation** to work with
the DynaMat data via the Gitea-hosted **data repository**. If you are an agent
landing on a freshly-cloned code checkout on a new machine, read this first.

> **Placeholders.** This guide uses `<HUB-HOST>` / `<YOUR-USER>` / `<HUB-IP>` /
> `<HUB-CERT-PATH>` etc. for the hub's environment-specific identifiers. This
> lab's actual values are in `tools/gitea/DEPLOYMENT.local.md`, which is
> **gitignored** (it never enters the repo). Get that file from the hub admin
> and substitute its values when running the commands below.

> **Setting up the hub itself?** This file is the *client* side. To provision
> the server on the permanent Linux machine — static IP, Gitea install, TLS,
> backups, and the cutover from the old Windows hub — follow
> [`LINUX-HUB-MIGRATION.md`](LINUX-HUB-MIGRATION.md).

## Mental model: two repositories

| Repo | Lives where | Holds | Synced via |
|------|-------------|-------|------------|
| **Code** | this checkout (`D:\DynaMat-Platform` or equivalent) | the `dynamat` package, ontology, tools | the code Git remote |
| **Data** | a separate clone (e.g. `E:\dynamat-data`) | specimens, calibration, individuals, designs, batches | **Gitea** |

The app does NOT store data inside the code checkout. By default it uses an
OS per-user location (`platformdirs`); on a workstation that syncs data you
point it at the **cloned data repo** instead. See `src/dynamat/config.py`.

## Setup steps

1. **Install Git LFS** (the data repo stores raw signals + checkpoints in LFS):
   ```
   git lfs install
   ```

2. **Trust the hub's self-signed cert** (scoped to the hub URL only). Get
   `dynamat-hub-cert.pem` from the hub admin, verify its SHA256, then:
   ```
   git config --global http."https://<HUB-HOST>:3000/".sslCAInfo "C:/path/to/dynamat-hub-cert.pem"
   ```
   > **Always use the hostname `<HUB-HOST>`, never the IP.** The hub IP is
   > DHCP-leased (changes), and the cert is valid for the **hostname** — so a
   > strict-TLS client (Windows schannel) accepts `https://<HUB-HOST>:3000`
   > but rejects the bare IP with *"connection hostname did not match
   > certificate name"*. Campus DNS / VPN resolves the short name to the
   > current lease, so the hostname is both cert-correct and durable.
   >
   > **SHA256 note:** the runbook value is the hash of the `.pem` **file**; a
   > browser shows the **DER** fingerprint (a different hash of the same cert).
   > Verify the `.pem` with `Get-FileHash`, not against a browser fingerprint.

3. **Get a read token and wire silent auth.** In the hub UI (Settings →
   Applications → Generate New Token), scope `read:repository`, and **leave
   "Public only" UNCHECKED** — a public-only token cannot see or pull a private
   repo. Save it to a file, then configure a credential helper so git never
   prompts (Git Credential Manager otherwise pops a browser dialog that hangs
   the app's background sync):
   ```
   git config --global credential."https://<HUB-HOST>:3000".helper ""
   git config --global --add credential."https://<HUB-HOST>:3000".helper \
     '!f() { echo username=YOURUSER; printf "password=%s\n" "$(tr -d " \r\n" < /c/path/to/your-token.txt)"; }; f'
   ```
   Replace `YOURUSER` and the token path. Verify: `git ls-remote
   https://<HUB-HOST>:3000/<YOUR-USER>/dynamat-data.git` prints refs with no
   prompt.

4. **Clone the data repo** from Gitea to a path of your choice (internal disk
   or external device), then pull LFS objects:
   ```
   git clone https://<HUB-HOST>:3000/<YOUR-USER>/dynamat-data.git E:\dynamat-data
   cd E:\dynamat-data && git lfs pull
   ```
   The clone root IS the data tree: it contains `specimens/`, `calibration/`,
   `individuals/`, `lattice_designs/`, `batches/`, `shpb_elastic/`. The app's
   SyncManager enables fast `git status` (fsmonitor + untracked cache) on first
   launch, so the ignored multi-GB `processed/` tree never slows it down.

5. **Point the app at the clone** (writes a machine-local pointer file in the
   OS config dir — never committed, travels with the machine not the project):
   ```
   python -m dynamat --set-data-dir "E:\dynamat-data"
   python -m dynamat --show-paths          # verify
   ```
   Restart the app for it to take effect. `"default"` reverts to the
   platformdirs location. Full mechanism: `src/dynamat/config.py` module
   docstring, "Relocation" section.

6. **Export-controlled data stays LOCAL.** The restricted tree
   (`data_restricted/`) is never part of the Gitea repo and must never be
   added to one. It has its own independent override (`--set-restricted-dir`)
   and defaults to the internal disk even when the data tree is relocated.
   The app refuses to start if the two trees overlap. Do not place
   `restricted_dir` inside the cloned data repo.

7. **Regenerate processed data.** A fresh clone intentionally lacks
   `processed/` signal data, generated FEA geometry (`*.k`, `*.npz`), and
   other regenerable artifacts (see `data-repo/.gitignore.template`). The
   test TTLs reference processed files that do not exist yet. Regenerate them
   from `raw/ + TTL`.

   **CRITICAL** — regeneration must APPLY the stored alignment shift values
   from each test TTL (`AlignmentParams.hasTransmittedShiftValue` /
   `hasReflectedShiftValue`), NEVER re-run the alignment search. That search
   (`scipy.optimize.differential_evolution` in
   `src/dynamat/mechanical/shpb/core/pulse_alignment.py`) is unseeded and
   stochastic — re-running it drifts and breaks reproducibility of all
   derived metric triplets. See `data-repo/README.md` for the full contract.
   (A headless reprocessor for this is a pending enabler; until it ships,
   regeneration is via the SHPB wizard's reload-existing-test path.)

## Where things are

- **Git templates + sync policy** (what is tracked / LFS'd / ignored, and the
  reprocessor reproducibility contract): `data-repo/README.md`
- **`.gitignore` / `.gitattributes` for the data repo**:
  `data-repo/.gitignore.template`, `data-repo/.gitattributes.template`
  (rename `.template` off when copying into the data-tree root)
- **Path / relocation config + CLI**: `src/dynamat/config.py`,
  `src/dynamat/__main__.py` (`--set-data-dir`, `--set-restricted-dir`,
  `--show-paths`, `--no-sync`)
- **In-app sync**: `src/dynamat/sync/` (`SyncManager` — pull on launch, push
  on exit, hub indicator); Qt adapter in `src/dynamat/gui/sync_ui.py`

## In-app sync (what exists today)

Once a clone is set up (steps above), the app keeps it in step automatically:
on launch it pulls from the hub (`git pull --ff-only`) and shows a toolbar
indicator (`Hub: up to date` / `offline` / `reconcile needed`). It pushes on
three triggers so commits don't stall: (1) **on launch**, if the pull
succeeds but the branch is still ahead — i.e. an earlier push failed against
an unreachable hub — it retries that push immediately; (2) **on save**, every data-tree write
pushes the touched bundle as soon as it is validated and persisted — the
catalog editor, specimen form, lattice design form, and SHPB test export
(synchronous), the lattice model/batch generators (on worker success), and
JC-PINN calibration (only after a run finishes training and its Export passes
SHACL — an incomplete or cancelled run is never pushed); (3) **on exit**, a
final flush commits touched bundles and pushes.
When local and hub history have **diverged** (both sides committed), launch
auto-reconciles by *rebasing* local commits onto the hub and republishing —
so a fork doesn't stall pushes. Divergence is never auto-*merged*: only an
overlapping edit (same file both sides) aborts and surfaces as a conflict for
human reconciliation. See `src/dynamat/sync/README.md`.

> **Sync times out over VPN?** If launch/exit sync hangs and the hub indicator
> sticks despite the hub being reachable (it pings, the web UI loads), this is a
> **hub-side** fix, not a client one — the hub needs its adapter MTU lowered to
> 1300 so its packets fit the VPN tunnel. See the "Hub network" section in
> `tools/gitea/PERSONAL-MACHINE-PUSH.md` (Windows hub) or Phase 1 of
> `tools/gitea/LINUX-HUB-MIGRATION.md` (Linux hub). No per-client configuration
> is needed.
>
> **Hub unreachable entirely** (times out, does not even handshake)? Check what
> the hostname resolves to before assuming the service is down — the hub has
> twice been healthy while a DHCP lease moved it to an address clients could not
> route to. The Linux hub is on a static IP specifically to end this.

## Not yet built (do not assume these exist)

- **Automated init** — `dynamat --init-data-repo` (template drop + `git init` +
  first push). Seed manually via `PERSONAL-MACHINE-PUSH.md` for now.
- **ID reconcile / 3-role PROV** — the suggest/confirm/reconcile *specimen-ID*
  flow and provenance roles build on `SyncManager` but are not implemented yet.
  (Distinct from *git-history* divergence reconcile, which `reconcile()` now
  handles automatically — see "In-app sync" above.)
- **Headless SHPB reprocessor** — `dynamat --reprocess <specimen>` and a
  public `PulseAligner.apply_shifts(...)`. Pending enabler.

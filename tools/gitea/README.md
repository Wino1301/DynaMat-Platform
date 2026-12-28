# Connecting a workstation to the DynaMat data hub

Setup guide for a **workstation that will read and write the shared DynaMat
data**. If you are an agent landing on a fresh checkout of this code repo on a
new machine, read this first and work top to bottom.

The hub is a self-hosted **Gitea** server holding the `dynamat-data`
repository. It is reachable **only from the campus network or VPN**, over
HTTPS with a **self-signed certificate**.

---

## Mental model: two repositories

| Repo | Lives where | Holds | Synced via |
|------|-------------|-------|------------|
| **Code** | this checkout | the `dynamat` package, ontology, tools | the code git remote (GitHub) |
| **Data** | a **separate** clone (e.g. `E:\dynamat-data`) | specimens, calibration, individuals, designs, batches | **the hub** |

The app does **not** store data inside the code checkout. By default it uses an
OS per-user location (`platformdirs`); on a workstation that syncs data you
point it at the cloned data repo instead (Step 6).

---

## Step 0 — Request access from the hub admin ⚠️ do this first

**None of the following can be self-served.** You cannot create your own
account, mint your own token, or obtain the certificate from the hub without
already trusting it. Ask the admin for all four in one go — then continue
while you wait, since Step 1 needs none of them.

| # | What to request | Why you cannot do it yourself |
|---|---|---|
| 1 | **A hub account** — username | Registration is disabled on the hub; the admin creates accounts |
| 2 | **An access token** — scope `read:repository`, or `write:repository` if this machine will save data | Issued from your account by the admin, or by you after first login |
| 3 | **The hub certificate** `dynamat-hub-cert.pem` **and its SHA256** | Self-signed; you must trust it before any git operation works |
| 4 | **The hub URL** — hostname and port | Needed for every command below |

A message you can send as-is:

> Hi — I'm setting up a new workstation for the DynaMat data repo. Could you
> please provide:
> 1. A Gitea account (username), and confirmation of the hub hostname + port
> 2. An access token scoped `read:repository` (or `write:repository` if I'll be
>    saving data), with **"Public only" left UNCHECKED**
> 3. The hub certificate `dynamat-hub-cert.pem` **and its SHA256**, so I can
>    verify the file after transfer
>
> Thanks!

> ⚠️ **"Public only" must be UNCHECKED on the token.** `dynamat-data` is a
> **private** repo. A public-only token — even with `write:repository` — is
> rejected with **403 Forbidden** on push and reports the repo as **404** via
> the API, which looks like the repo does not exist.

**Certificate transfer.** Copy the `.pem` **file**; do not paste its contents
into a new file. It is base64 text, so pasting looks harmless but picks up
CRLF line endings or loses the trailing newline, and the SHA256 then will not
match. Any transport is fine (`scp`, USB, email attachment) — the certificate
is public by design, containing only the public key. What matters is verifying
the hash afterwards:

```
Get-FileHash .\dynamat-hub-cert.pem -Algorithm SHA256      # Windows
sha256sum dynamat-hub-cert.pem                             # Linux/macOS
```

> **The hash is of the `.pem` file.** A browser (or `openssl x509
> -fingerprint`) shows the **DER** fingerprint — a different hash of the same
> certificate. The two will never match; do not compare them.

---

## Placeholders used below

Substitute the values the admin gave you. They are environment-specific and
are deliberately **not** committed to this repo.

| Placeholder | Meaning |
|---|---|
| `<HUB-HOST>` | hub hostname (**always the name, never the IP** — see Step 2) |
| `<HUB-PORT>` | hub port |
| `<YOUR-USER>` | your hub username |
| `<CERT-PATH>` | where you saved `dynamat-hub-cert.pem` on this machine |
| `<TOKEN-FILE>` | a local file containing **only** your token |

---

## Step 1 — Prerequisites

```
git --version
git lfs install          # required: raw signals + checkpoints are LFS-tracked
```

Without `git-lfs`, LFS files check out as ~130-byte pointer text instead of
real content.

---

## Step 2 — Trust the hub certificate

Scoped to the hub URL only — this does **not** weaken TLS anywhere else:

```
git config --global http."https://<HUB-HOST>:<HUB-PORT>/".sslCAInfo "<CERT-PATH>"
```

> **On Windows that line alone is usually not enough.** Git for Windows
> defaults to the **schannel** TLS backend, which validates against the Windows
> certificate store and *ignores* the PEM named by `sslCAInfo`. Every git
> command against the hub then fails with `schannel: SEC_E_UNTRUSTED_ROOT
> (0x80090325) - The certificate chain was issued by an authority that is not
> trusted`, even though the file is in place and its hash verifies. Grant
> schannel permission to use it, on the same URL scope:
>
> ```
> git config --global http."https://<HUB-HOST>:<HUB-PORT>/".schannelUseSSLCAInfo true
> ```
>
> Check which backend you are on with `git config --get http.sslBackend`.
> Prefer the scoped setting above over `http.sslBackend=openssl`, which is
> global and changes TLS behaviour for every remote you talk to.

> **Never use `http.sslVerify=false`.** It is global and disables certificate
> checking for every host you talk to.

> **Always address the hub by `<HUB-HOST>`, never by IP.** The certificate is
> validated against its subject-alternative names, and a strict-TLS client
> (notably Windows schannel) rejects a bare IP with *"connection hostname did
> not match certificate name"*.

---

## Step 3 — Store the token and wire silent authentication

Save the token to `<TOKEN-FILE>` — the file should contain the token and
nothing else. Then:

```
git config --global credential."https://<HUB-HOST>:<HUB-PORT>".helper ""
git config --global --add credential."https://<HUB-HOST>:<HUB-PORT>".helper \
  '!f() { echo username=<YOUR-USER>; printf "password=%s\n" "$(tr -d " \r\n" < <TOKEN-FILE>)"; }; f'
```

The empty first value resets the helper list for this host; the second line
adds a helper that prints the token. To rotate the token later, just overwrite
`<TOKEN-FILE>`.

> **Why a custom helper rather than the default.** Git for Windows defaults to
> Git Credential Manager, which (a) pops a browser/OAuth prompt when nothing is
> cached — silently *hanging* the app's background sync — and (b) does not
> honour `sslCAInfo`, so it fails the self-signed certificate with *"could not
> establish trust relationship for the SSL/TLS secure channel"*. The
> host-scoped helper above avoids both.
>
> The token sits in one plaintext file rather than being baked into a remote
> URL or `~/.git-credentials`. That is acceptable for a scoped token on a
> single-user workstation — ask the admin to revoke it if it leaks.

**Path syntax on Windows:** `sslCAInfo` wants `C:/path/to/cert.pem`, while the
helper body runs under Git Bash and wants `/c/path/to/token.txt`.

---

## Step 4 — Verify authentication before going further

```
git ls-remote https://<HUB-HOST>:<HUB-PORT>/<YOUR-USER>/dynamat-data.git
```

This must print refs **with no prompt**. A credential prompt means the helper
is not matching the URL; a TLS error means `sslCAInfo` is not. Fix it here —
every later step depends on it.

---

## Step 5 — Clone the data repo (this URL is the sync remote)

```
git clone https://<HUB-HOST>:<HUB-PORT>/<YOUR-USER>/dynamat-data.git E:\dynamat-data
cd E:\dynamat-data
git lfs pull
```

`git lfs pull` is not optional on a fresh clone — without it, raw signals and
checkpoints remain pointer text.

The clone root **is** the data tree: it contains `specimens/`, `calibration/`,
`individuals/`, `lattice_designs/`, `batches/`, `shpb_elastic/`. Its `origin`
remote is what the app pushes to and pulls from; you never configure a sync URL
separately.

---

## Step 6 — Point the app at the clone (the in-app data folder)

```
python -m dynamat --set-data-dir "E:\dynamat-data"
python -m dynamat --set-sync on                      # in-app sync is opt-in
python -m dynamat --show-paths                       # verify
```

In-app sync (pull on launch, push on save and exit) is **off by default**, so
`--set-sync on` is required once per workstation. Without it the app still
works against the clone but nothing is pulled or pushed; launch logs a one-line
notice saying so until the machine records a choice (`--set-sync off` records a
deliberate opt-out). `--sync` / `--no-sync` override the setting for a single
session.

Both commands write a machine-local pointer file in the OS config directory. It is
never committed and travels with the machine, not the project. **Restart the
app** for it to take effect. Passing `"default"` reverts to the platformdirs
location. Mechanism: the `src/dynamat/config.py` module docstring,
"Relocation".

---

## Step 7 — Regenerate processed data

A fresh clone intentionally lacks `processed/` signal data, simulation decks
(`*.k` outside a model-generation bundle), and other regenerable artifacts — see
`data-repo/.gitignore.template`; a bundle's mesh (`<owner>_Model_NNN.k`) comes
with it, through Git LFS, but not its voxel grid (`<owner>_Model_NNN.npz`):
only the model view's cross sections read it, and it can be regenerated from
the design. Test TTLs will reference processed files that
do not exist yet; regenerate them from `raw/` + TTL. The versions saved runs read
(`specimens/<ID>/analyses/`) do come with the clone, through Git LFS: they cannot
be rebuilt once a test is analysed again.

Regenerate them headlessly. `--regenerate` takes exactly one of three
selection modes:

```
python -m dynamat --regenerate --missing            # only what is absent  <-- fresh clone
python -m dynamat --regenerate --missing --apply    # write it
python -m dynamat --regenerate --all                # dry run over every specimen
python -m dynamat --regenerate --single-runs DYNML-SS316-0040 DYNML-SS316-0033
```

`--missing` is the fresh-clone mode and the one you almost always want: it
targets only specimens with no `processed/` output, so it neither re-derives
work already on disk nor re-opens the gate on archives nobody asked to touch.
`--all` re-runs the whole tree, which is a re-validation sweep, not a setup
step.

Dry run by default. Where a `processed/` file already exists it is **compared,
not overwritten** — every shared column, normalised by the reference's peak,
refusing the write past a 1e-4 error. The write is refused just as firmly when
the comparison *could not run* (unreadable reference, differing row count):
"could not compare" is not clearance to write. Pass `--force` only when you
know the *existing* file is the stale side (e.g. it predates a deliberate
analysis change).

> **CRITICAL.** Regeneration must **apply the stored alignment shift values**
> from each test TTL (the test's `dyn:hasTransmittedShift` /
> `dyn:hasReflectedShift`; on records written before 2026-10-16
> `AlignmentParams.hasTransmittedShiftValue` / `hasReflectedShiftValue`)
> and must **never re-run the alignment search**.
> That search (`scipy.optimize.differential_evolution` in
> `src/dynamat/mechanical/shpb/core/pulse_alignment.py`) is unseeded and
> stochastic — re-running it drifts and breaks reproducibility of every derived
> metric triplet. Full contract: `data-repo/README.md`.
>
> `--regenerate` honours this by construction: it calls
> `PulseAligner.apply_shifts(...)`, never `align(...)`, and refuses a test
> whose TTL carries no stored shift rather than re-deriving one.
>
> The bar wave speed is the record's too (`dyn:hasPulseSpeed`, 2026-12-15),
> not the catalog's, which moves as the consensus gathers tests. A record
> without one uses the catalog value, and the run says so. Where the record
> holds the files' checksums, the run also says whether the raw CSV is the one
> that was analysed and whether the regenerated CSV is the exported one; on a
> fresh clone, with no archive to compare against, that is the only check.

> **Validation status.** Verified against the 35 specimens re-exported
> 2026-07-29..31 (SS316 x24, A356 x11): **35/35 reproduce their archives**,
> worst-column error 2.9e-05, most below 1e-08.
>
> The rest of the tree is **not** cleared. Those archives predate the current
> analysis and carry two known defects, both to be settled by re-export rather
> than by regeneration:
>
> - **Sampling-interval literals.** `dyn:hasSamplingInterval` is persisted at
>   ~2 significant figures, so a true 1.25e-05 ms spacing stores as `0.013` μs
>   and biases every *time-integrated* column (strain, displacement, absorbed
>   energy, adiabatic temperature rise) by ~4%. Stress and strain *rate* do not
>   integrate over `dt` and are unaffected, which is why it hides. A further
>   21 specimens carry a pre-migration literal in the wrong unit (~1000x);
>   `--regenerate` overrides those from the raw column automatically.
> - **Hyphenated `dyn:hasTestID`.** 16 specimens store the id with hyphens
>   while `export_page` writes `processed/` with underscores. Handled now, but
>   it means their archives were never gate-compared before.
>
> Prefer the SHPB wizard's reload-existing-test path for anything outside the
> validated cohort until those are re-exported.

**Not to be confused with `--reprocess`**, which does the opposite: it *reads*
`processed/` and rewrites per-series `qudt:relativeStandardUncertainty`
literals onto the TTL. It cannot run on a fresh clone, because its input is
exactly what is missing.

---

## Export-controlled data stays local ⚠️

The restricted tree (`data_restricted/`) is **never** part of the hub
repository and must never be added to one. It has an independent override
(`--set-restricted-dir`) and defaults to the internal disk even when the data
tree is relocated. The app refuses to start if the two trees overlap.

**Do not place the restricted directory inside the cloned data repo.**

---

## How sync behaves once set up

The **code** checkout updates itself first: a GUI launch fast-forwards it to the
published `main` before the data pull, so new data does not meet old code (see
"Updates" in the repository-root `README.md`).

On launch the app pulls (`git pull --ff-only`) and shows a toolbar indicator
(`Hub: up to date` / `offline` / `reconcile needed`). It pushes on three
triggers: **on launch**, if an earlier push failed against an unreachable hub;
**on save**, as each data-tree write is validated and persisted; and **on
delete**, for anything deleted in the app. Closing the app commits whatever is
left without pushing; the next launch publishes it.

When local and hub history have **diverged**, launch auto-reconciles by
*rebasing* local commits onto the hub and republishing. Divergence is never
auto-*merged* — only an overlapping edit (same file both sides) aborts and
surfaces as a conflict for a human. Details: `src/dynamat/sync/README.md`.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Credential prompt on any git command | The helper is not matching. Check the host and port in the `credential.` key exactly match the URL. |
| *"could not establish trust relationship"* / certificate error | `sslCAInfo` not set for this host, or Git Credential Manager is intercepting. Re-check Steps 2–3. |
| `schannel: SEC_E_UNTRUSTED_ROOT (0x80090325)` on Windows, with a correct cert | Git for Windows is on the schannel backend, which ignores `sslCAInfo`. Set `http.<url>.schannelUseSSLCAInfo true` — see Step 2. |
| *"connection hostname did not match certificate name"* | You used the IP. Always use `<HUB-HOST>`. |
| **403** on push, or repo appears as **404** via the API | The token was created with **"Public only" checked**. Ask the admin for a replacement. |
| LFS files contain `version https://git-lfs.github.com/...` | `git lfs pull` was not run, or `git-lfs` is not installed. |
| Sync hangs on VPN; TLS handshake takes ~10 s | **Hub-side fix, not yours** — the hub's adapter MTU must be lowered (1300) so its packets fit the VPN tunnel. Report it to the admin; no per-client configuration exists for this. |
| Hub unreachable — times out, never handshakes | Check what `<HUB-HOST>` resolves to **before** assuming the service is down. The hub has been healthy while an address change left clients unable to route to it. |
| `git status` is slow in the data tree | `git config core.fsmonitor true` and `git config core.untrackedCache true`. The app sets these on launch, each only where the drive supports it. |
| New tests are missing from `git status` and never sync (data tree on an exFAT drive) | `core.untrackedCache` is on, and exFAT folders keep their time when a file is added. `git config core.untrackedCache false`; the app does this on launch. |

---

## Where things are

- **Sync policy** (what is tracked / LFS'd / ignored, and the reprocessor
  reproducibility contract): `data-repo/README.md`
- **Data-repo `.gitignore` / `.gitattributes`**: `data-repo/.gitignore.template`,
  `data-repo/.gitattributes.template` (drop the `.template` suffix on copy)
- **Path / relocation config + CLI**: `src/dynamat/config.py`,
  `src/dynamat/cli.py` (`--set-data-dir`, `--set-restricted-dir`,
  `--show-paths`, `--set-sync`, `--sync`, `--no-sync`)
- **In-app sync**: `src/dynamat/sync/` (`SyncManager`); Qt adapter in
  `src/dynamat/gui/sync_ui.py`

## Not yet built (do not assume these exist)

- **Automated init** — `dynamat --init-data-repo` (template drop + `git init` +
  first push).
- **ID reconcile / 3-role PROV** — the suggest/confirm/reconcile *specimen-ID*
  flow builds on `SyncManager` but is not implemented. (Distinct from
  *git-history* divergence reconcile, which `reconcile()` handles today.)

> **These two now exist** and were previously listed here as missing:
> `dynamat --reprocess` (`mechanical/shpb/reprocess.py`) and the public
> `PulseAligner.apply_shifts(...)`. See Step 7.

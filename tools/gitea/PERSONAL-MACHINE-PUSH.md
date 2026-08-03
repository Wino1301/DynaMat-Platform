# Personal-machine push — seed the Gitea hub with your data

This is the **first-push runbook** for the machine that **holds the canonical
DynaMat data** (the "personal machine"). It turns that machine's syncable data
tree into a git repository and pushes it up to the **`dynamat-data`** repo on
the Gitea **hub**.

Read `tools/gitea/README.md` first for the two-repository mental model (code vs
data). This file is the *server-seeding* counterpart to that *client/clone*
guide: here you are the source of truth pushing **up**, not a fresh workstation
pulling **down**.

> Direction of this runbook: **personal machine → hub.**
> For a *second* workstation pulling a fresh copy *down* from the hub, follow
> `tools/gitea/README.md` (clone + `git lfs pull` + `--set-data-dir`) instead.

## The hub (target) — environment-specific facts

These describe the hub as provisioned on 2026-06-10 (Windows workstation)
and **migrated to a Linux server on 2026-08-03** — hub-side commands in this
file are shown for both where they differ. The `<PLACEHOLDER>`
values are this lab's actual host / user / IP / paths; they live **only** in
the gitignored `tools/gitea/DEPLOYMENT.local.md`, not in this committed file.
Substitute from there when running the commands. Adjust if the hub moves —
and when it does, follow "Hub migration — re-point an existing clone" below.

| Item | Value |
|------|-------|
| Clone URL | `https://<HUB-HOST>:<HUB-PORT>/<YOUR-USER>/dynamat-data.git` |
| Web UI | `https://<HUB-HOST>:<HUB-PORT>/` |
| Hostname | `<HUB-HOST>` (resolves on campus DNS / VPN to the current lease) |
| Current IP | `<HUB-IP>` — **DHCP-leased, can change; do NOT hard-code it** |
| Transport | HTTPS with a **self-signed** certificate (must be trusted once) |
| Cert file (on hub) | `<HUB-CERT-PATH>` |
| Cert PEM SHA256 | `<CERT-SHA256>` |
| Reachability | UTEP campus network or VPN only (firewall: Domain profile) |

> **Always address the hub by its hostname `<HUB-HOST>`, not the IP.** The
> IP is DHCP-leased (not durable), and the cert is valid for the **hostname**,
> so strict-TLS clients (Windows schannel) accept `https://<HUB-HOST>:3000`
> but reject the bare IP. Campus DNS resolves the short name (via the
> `utep.edu` search suffix) to whatever the current lease is.
>
> **SHA256 note.** The value above is the hash of the **`.pem` file** (base64
> text). A browser / `openssl x509 -fingerprint` shows the **DER** fingerprint,
> which is a *different* hash of the *same* cert — encoding differs, so the two
> numbers will not match. Verify the `.pem` with `Get-FileHash` against the
> value above; don't compare it to a browser fingerprint.

## Hub network — lower the MTU for VPN clients ⚠️ one-time hub config

Set the **hub's** campus-facing adapter MTU to **1300** (persistent). This is a
one-time server-side change that every client benefits from; **no client or
per-user configuration is needed**, and there is nothing to ship in the code
repo for it.

On a **Linux hub** (current deployment):

```bash
# 1. find the adapter that carries client traffic
ip -4 addr show

# 2. lower its MTU (immediate; persist via the distro's network config —
#    netplan / NetworkManager connection profile / systemd-networkd)
sudo ip link set dev <IFACE> mtu 1300
```

On a **Windows hub** (the pre-2026-08 deployment):

```powershell
# On the HUB, in an Administrator PowerShell:
# 1. find the adapter that carries client traffic
Get-NetIPInterface -AddressFamily IPv4 | Sort-Object InterfaceMetric |
  Select InterfaceAlias,InterfaceIndex,NlMtu,InterfaceMetric

# 2. lower its MTU persistently (use that adapter's InterfaceIndex)
netsh interface ipv4 set subinterface <INDEX> mtu=1300 store=persistent
```

**Why.** Clients reaching the hub over the UTEP VPN traverse a tunnel whose
usable MTU is below the standard 1500 (encapsulation overhead). The VPN path
silently drops oversized packets *and* the ICMP "fragmentation-needed" signal
that would let TCP shrink them — a **PMTU black hole**. The symptom is a hub
that pings fine and accepts the TCP connection in ~40 ms, but whose **TLS
handshake stalls ~10 s** (the large server Certificate packet is the first
oversized send). A `git pull`/LFS fetch does several such round-trips and blows
past the app's 90 s sync timeout, so launch/exit sync appears to "hang".

A sender caps its segments at `min(peer-advertised MSS, its own MTU − 40)`, so
lowering the **hub's** MTU forces the hub to send ≤1260-byte segments to *all*
clients — small enough to clear the tunnel. Confirm from any client (no admin):

```
curl -sS -k -o /dev/null -w "TLS=%{time_appconnect}s\n" https://<HUB-HOST>:3000/
# fixed: TLS drops from ~10 s to ~0.15 s
```

> **Caveats.** `store=persistent` survives reboot but **not** an adapter
> replacement or a fresh hub install — reapply then. If the hub itself sits
> behind the VPN/NAT rather than on plain campus Ethernet, lower its *VPN*
> adapter instead (the `Get-NetIPInterface` list shows which adapter carries
> client traffic). The proper campus-wide fix is MSS clamping / unblocking ICMP
> frag-needed on the VPN concentrator (IT) — the hub-MTU change is the version
> you can apply yourself without a ticket.

## Before you start — carry two things to the personal machine

1. **The hub certificate** `<HUB-CERT-PATH>` (USB or secure copy).
   After copying, verify its SHA256 matches the table above:
   ```
   Get-FileHash .\dynamat-hub-cert.pem -Algorithm SHA256
   ```
2. **A push token.** In the hub web UI: **Settings → Applications → Generate
   New Token**, scope **`write:repository`**. **Leave "Public only" UNCHECKED** —
   `dynamat-data` is a **private** repo, and a public-only token (even with
   `write:repository`) is rejected with **403 Forbidden** on push and sees the
   repo as **404** via the API. Save the token to a file (`<TOKEN-FILE>`,
   e.g. a local `dynamat-token.txt`); Step 1 wires a credential helper that
   reads it from there, so you are **never prompted**. Username stays
   `<YOUR-USER>`.

## Step 1 — Install Git LFS, trust the cert, and store the token (silent auth)

All three are scoped to the **hostname** URL `https://<HUB-HOST>:3000`.

```
git lfs install

# Trust the self-signed cert for the hub host only (does NOT weaken TLS
# anywhere else; never use http.sslVerify=false — that is global).
git config --global http."https://<HUB-HOST>:3000/".sslCAInfo "C:/path/to/dynamat-hub-cert.pem"

# Silent credential helper: read the token from a file, bypass GCM.
# Reset the helper list for this host (empty value) so Git Credential
# Manager is skipped, then add a one-line helper that prints the token.
# Adjust the token path to wherever you keep it.
git config --global credential."https://<HUB-HOST>:3000".helper ""
git config --global --add credential."https://<HUB-HOST>:3000".helper \
  '!f() { echo username=<YOUR-USER>; printf "password=%s\n" "$(tr -d " \r\n" < <TOKEN-FILE>)"; }; f'
```

After this, **every** `git pull`/`git push` to the hub authenticates with no
prompt. To rotate the token, just overwrite the token file.

> **Why the helper, not GCM.** Git for Windows defaults to Git Credential
> Manager — a separate .NET process that (a) pops a **browser/OAuth prompt**
> on every operation when nothing is cached (which silently *hangs* the app's
> background sync), and (b) does **not** honour `sslCAInfo`, failing the
> self-signed cert with *"could not establish trust relationship for the
> SSL/TLS secure channel"*. The host-scoped helper above sidesteps both.
>
> The helper keeps the token in **one file** rather than baking it into a
> remote URL or `~/.git-credentials`. The token file is plaintext — fine for a
> scoped `write:repository` token on a single-user workstation; revoke/rotate
> it in the hub UI if it leaks.

## Step 2 — Find the data tree root  ⚠️ critical safety step

```
python -m dynamat --show-paths
# (if dynamat is not pip-installed, run from the repo root with: PYTHONPATH=src python -m dynamat --show-paths)
```

Use the path printed for **"Data tree (syncable)"** as the git repo root.

**Never** initialize the repo at that path's *parent*: the parent also holds
`data_restricted/` (the export-controlled tree), which must **never** enter any
git repo or reach the hub. Initializing git *inside* the syncable `data/` tree
keeps the restricted tree outside the repository boundary — the same boundary
the app enforces (`src/dynamat/config.py`, export-control note).

## Step 3 — Lay down the git templates

Copy the canonical templates from this code repo into the **data-tree root**,
renaming the `.template` suffix off:

| From (code repo) | To (data-tree root) |
|------------------|---------------------|
| `tools/gitea/data-repo/.gitignore.template` | `.gitignore` |
| `tools/gitea/data-repo/.gitattributes.template` | `.gitattributes` |

These encode the sync policy (see `tools/gitea/data-repo/README.md`):
- **plain git:** `*.ttl`, `*.json`, calibration CSV logs/surfaces, and the SHPB
  SimRun `*_stress_strain.csv` run artifact
- **Git LFS:** raw signals (`**/raw/**`), checkpoints (`*.pt`)
- **ignored (regenerable):** specimen/elastic `processed/`
  (`/specimens/*/processed/`, `/shpb_elastic/*/processed/` — anchored so the
  deeper SimRun `processed/` is NOT caught), FEA geometry (`*.k`, `*.npz`),
  LS-DYNA solver result files, `lspost.*`

## Step 4 — Initialize, commit, and push

Run these **inside the syncable data tree** from Step 2:

```
git init
git lfs install
git branch -M main
git add .
git commit -m "Initial DynaMat data import"
git remote add origin https://<HUB-HOST>:3000/<YOUR-USER>/dynamat-data.git
git push -u origin main

# Make `git status` fast: without this, git re-scans the multi-GB ignored
# processed/ tree on every status (~11 s); with it, ~30 ms.  (The app's
# SyncManager also sets these on launch, but set them now for the seeding.)
git config core.fsmonitor true
git config core.untrackedCache true
```

With Step 1's helper in place the push is **silent** (no prompt). It sends
**metadata via plain git** and **raw signals + checkpoints via LFS**; the
regenerable derived data is excluded by `.gitignore`, so you are not pushing
the multi-GB `processed/` tree.

## Verify

- Open the hub web UI → the `dynamat-data` repo should show the `*.ttl`/`*.json`
  tree and a populated commit.
- LFS-tracked files should display as **"Stored with Git LFS"** in the file view.
- Sanity-check that **no** `data_restricted` content and **no** `processed/`,
  `*.k`, or `*.npz` files appear.

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `SSL certificate problem: self signed certificate` | Cert not trusted — re-check the `sslCAInfo` path in Step 1 and that the file copied intact (SHA256). |
| `fatal: unable to access ... Could not resolve host` / timeout | Not on UTEP network/VPN, or the hub service is down. Hub must be on the UTEP network; the firewall rule is Domain-profile only. |
| Auth fails repeatedly | Use the **token** as the password, not your account password; ensure its scope includes `write:repository`. |
| `remote: Forbidden` / `403` on push (but TLS is fine) | Token has **"Public only"** set. Regenerate it with Public-only **unchecked** — a public-only token cannot write a private repo. Confirm via API: `GET /api/v1/repos/<YOUR-USER>/dynamat-data` returns **404** for a public-only token, **200** once fixed. |
| `could not establish trust relationship for the SSL/TLS secure channel` | Git Credential Manager (.NET) is intercepting and ignores `sslCAInfo`. Configure the host-scoped helper in Step 1 (it resets the helper list, skipping GCM). |
| A **browser / OAuth pop-up** appears on pull/push, or the app's hub indicator hangs on "checking…" | No credential is stored, so GCM prompts and the background sync blocks on it. Configure the Step 1 credential helper; verify silent auth with `git ls-remote origin` (should print refs, no prompt). |
| `git status` / app exit is slow (~10 s+) | git is re-scanning the ignored `processed/` tree. Run `git config core.fsmonitor true` and `git config core.untrackedCache true` in the data tree (needs git ≥ 2.37). |
| `connection hostname did not match certificate name` | You used the **IP** instead of the hostname. Use `https://<HUB-HOST>:3000/...` — the cert is valid for the hostname, not the DHCP IP. |
| Push is huge / slow | Confirm `.gitattributes` is present **before** `git add` so raw signals go to LFS, and `.gitignore` is excluding `processed/`. If you committed before adding them, re-do `git add` after fixing, or reset the initial commit. |
| `LFS: Client error` on push | The hub has `LFS_START_SERVER = true`; confirm `git lfs install` ran on this machine and the remote URL is HTTPS (not SSH). |
| Sync **times out over VPN** but the hub pings fine and the web UI eventually loads; TLS handshake takes ~10 s | PMTU black hole on the VPN path — the hub is sending packets too large for the tunnel. Lower the **hub's** adapter MTU to 1300 (see "Hub network — lower the MTU for VPN clients" above). No client change needed. |
| Fresh clone **404s on `git lfs pull`** (objects missing server-side) after a hub migration | The canonical machine's post-migration push skipped historical LFS objects (stale `origin/*` tracking refs). Run `git lfs push --all origin main` from the canonical machine — see "Hub migration" below. |

## After seeding — ongoing sync is automatic

Once the hub is seeded, the in-app **SyncManager** (`dynamat.sync`) handles the
day-to-day: it pulls from the hub on launch and pushes your changes on exit,
shows a hub-status indicator in the toolbar, and configures fast `git status`
itself. You do not run git by hand again on this machine. Disable it for a
session with `dynamat --no-sync` if you want to work fully offline.

This runbook remains the **one-time seeding** path (turning the canonical tree
into the repo and pushing it up). A `dynamat --init-data-repo` that automates
Steps 2–4 (template drop + init + first push) is still not built.

## Hub migration — re-point an existing clone at a new hub

When the hub moves to a new machine (new hostname + rotated self-signed
cert), each existing clone re-points rather than re-seeding. Done for the
2026-08-03 Windows → Linux migration; the steps generalize:

1. **Verify + trust the new cert.** Hash the new `.pem` with `Get-FileHash`
   against the `<CERT-SHA256>` the hub admin provides, then set the
   host-scoped `sslCAInfo` for the **new** host URL (Step 1 syntax). The old
   host's config entries are harmless; remove them at leisure.
2. **Re-wire silent auth** for the new host scope (Step 1 syntax — empty
   helper to skip GCM, then the token-file helper). A token generated on the
   new hub goes in the same token file.
3. **Smoke-test:** `git ls-remote https://<HUB-HOST>:3000/<YOUR-USER>/dynamat-data.git`
   must print refs (or nothing, for an empty just-created repo) with **no
   prompt and no TLS error**.
4. **Re-point and push:**
   ```
   git remote set-url origin https://<HUB-HOST>:3000/<YOUR-USER>/dynamat-data.git
   git push -u origin main
   ```
5. **Push ALL LFS objects — the plain push above is not enough.** ⚠️ After
   `remote set-url`, the stale `origin/*` remote-tracking refs make git-lfs
   think the old history is already on the (actually empty) new hub, so the
   push uploads only objects referenced by commits *ahead of* the old
   tracking ref. In the 2026-08-03 migration this silently sent 6 of 204
   objects; a fresh clone would then 404 on `git lfs pull`. Backfill and
   verify:
   ```
   git lfs push --all origin main
   # verify: re-run it — must complete instantly with 0 B transferred,
   # reporting the full object count (all objects already on the server)
   git lfs push --all origin main
   ```
6. **Update `DEPLOYMENT.local.md`** on each machine with the new
   host / IP / cert hash / hub paths.

Other clones (second workstations) repeat steps 1–4 and 6 only — they pull,
not push, and LFS fetch works ref-by-ref.

## Remediation — untrack `processed/` signal CSVs that slipped into the repo

> **Policy: processed signal data is _regenerated, not shared._** The
> `processed/` tree is fully reproducible from `raw/ + the test TTL`, so it is
> `.gitignore`d (`/specimens/*/processed/`, `/shpb_elastic/*/processed/`). The
> **only** processed artifact that ships is the SHPB **SimRun**
> `*_stress_strain.csv` under `specimens/<ID>/<ID>_SimRun_NNN/processed/` — the
> `.gitignore` deliberately does NOT match that deeper path. Do not LFS-route
> processed CSVs: a `.gitattributes` rule never fires on an ignored path, and
> keeping them at all contradicts the regenerate-don't-share policy.

**What happened.** 15 specimen-level processed CSVs
(`specimens/DYNML-AL6061T6-00NN/processed/*_SHPBTest_processed.csv`, ~13 MB
each) were committed in `f18e97e` in a way that bypassed the ignore (force-add
or a clone state that predated the rule). `.gitignore` does **not** retroactively
untrack already-tracked files, so they keep syncing until explicitly removed.

**Fix — run on the canonical (personal) machine, inside the data tree:**

```bash
# 0. get everyone's latest, including the offending commit
git pull

# 1. list tracked files that .gitignore says should be ignored
#    (expect ONLY the 15 specimens/*/processed/*_SHPBTest_processed.csv)
git ls-files -ci --exclude-standard

# 2. untrack them — keeps the files on YOUR disk, drops them from the repo
git ls-files -ci --exclude-standard -z | xargs -0 git rm --cached --

# 3. sanity check: the SimRun *_stress_strain.csv files must NOT be staged
git status --short | grep processed   # only *_SHPBTest_processed.csv should appear

# 4. commit + push
git commit -m "fix(sync): stop tracking specimen-level processed signal CSVs (regenerable)"
git push
```

Use `git ls-files -ci --exclude-standard` rather than a hand-typed glob: git
pathspec wildcards match across `/`, so a literal `specimens/*/processed` would
also sweep up the SimRun `*_stress_strain.csv` you must keep. Driving the
removal from `.gitignore` itself is exact and self-correcting.

**Then on every other clone (Edgar's, etc.):** `git pull`. ⚠️ The pull
**deletes** those CSVs from the working tree (they were tracked, now removed).
They are regenerable, so this is fine — but if a clone holds local processed
data it wants to keep, copy `specimens/*/processed/` aside before pulling.

**History note (optional, not required for the policy fix).** `git rm --cached`
stops *future* sync, but the ~200 MB of blobs remain in pack history until they
age out of the rolling hub backups, or until a `git reflog expire
--expire=now --expire-unreachable=now --all && git gc --prune=now` on the hub
bare repo (`<HUB-BARE-REPO-PATH>`) — the
same procedure used for the LS-DYNA binary purge on 2026-06-15.

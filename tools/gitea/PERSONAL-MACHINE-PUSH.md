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

These describe the hub as provisioned on 2026-06-10. Adjust if the hub moves.

| Item | Value |
|------|-------|
| Clone URL | `https://129.108.17.51:3000/ecazares3/dynamat-data.git` |
| Web UI | `https://129.108.17.51:3000/` |
| Transport | HTTPS with a **self-signed** certificate (must be trusted once) |
| Cert file (on hub) | `D:\gitea\dynamat-hub-cert.pem` |
| Cert SHA256 | `E6C90FBFD8AA30F677CA7F523734A92F603654D5E7981DFB474870D204C18410` |
| Reachability | UTEP campus network or VPN only (firewall: Domain profile) |

## Before you start — carry two things to the personal machine

1. **The hub certificate** `D:\gitea\dynamat-hub-cert.pem` (USB or secure copy).
   After copying, verify its SHA256 matches the table above:
   ```
   Get-FileHash .\dynamat-hub-cert.pem -Algorithm SHA256
   ```
2. **A push token.** In the hub web UI: **Settings → Applications → Generate
   New Token**, scope **`write:repository`**. **Leave "Public only" UNCHECKED** —
   `dynamat-data` is a **private** repo, and a public-only token (even with
   `write:repository`) is rejected with **403 Forbidden** on push and sees the
   repo as **404** via the API. Copy the token once — you paste it as the
   **password** when Git prompts (safer than your account password; the Git
   credential helper will remember it). Username stays `ecazares3`.

## Step 1 — Install Git LFS and trust the cert (scoped to this host)

```
git lfs install
git config --global http."https://129.108.17.51:3000/".sslCAInfo "C:/path/to/dynamat-hub-cert.pem"
```

The `sslCAInfo` is scoped to **this URL only**, so it does not weaken TLS
verification for any other site. Do **not** use `http.sslVerify=false` — that
disables MITM protection globally.

> **Cert SAN caveat.** The hub cert (as provisioned 2026-06-10) lists the
> hostnames `ENGM203-184290` and `localhost` in its SAN, **not** the IP
> `129.108.17.51`. Git's own push transport tolerates the mismatch, but
> **strict-TLS clients reject it** — Windows `curl`/schannel and `git clone`
> from a fresh workstation fail with *"connection hostname did not match
> certificate name"*. If you hit that, either connect via the cert hostname
> with a `--resolve`/hosts mapping to the IP, or (better, long-term) regenerate
> the hub cert with `IP:129.108.17.51` added to the SAN. This does not block
> the *push* from this machine; it bites *cloners* (see `README.md`).
>
> **Credential Manager caveat.** Git for Windows defaults to Git Credential
> Manager (GCM), a separate .NET process that does **not** honour `sslCAInfo`
> and fails the self-signed cert with *"could not establish trust relationship
> for the SSL/TLS secure channel"*. To bypass GCM for a single push and supply
> the token inline (clearing the helper list with a leading empty value):
> ```
> TOKEN=$(cat /path/to/token.txt)
> git -c credential.helper= \
>     -c credential.helper="!f() { echo username=ecazares3; echo password=$TOKEN; }; f" \
>     push -u origin main
> ```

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
- **plain git:** `*.ttl`, `*.json`, calibration CSV logs/surfaces
- **Git LFS:** raw signals (`**/raw/**`), checkpoints (`*.pt`)
- **ignored (regenerable):** `processed/`, FEA geometry (`*.k`, `*.npz`), `lspost.*`

## Step 4 — Initialize, commit, and push

Run these **inside the syncable data tree** from Step 2:

```
git init
git lfs install
git branch -M main
git add .
git commit -m "Initial DynaMat data import"
git remote add origin https://129.108.17.51:3000/ecazares3/dynamat-data.git
git push -u origin main
```

When prompted: username `ecazares3`, password = the **token** from the prep
step. The push sends **metadata via plain git** and **raw signals +
checkpoints via LFS**; the regenerable derived data is excluded by
`.gitignore`, so you are not pushing the multi-GB `processed/` tree.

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
| `remote: Forbidden` / `403` on push (but TLS is fine) | Token has **"Public only"** set. Regenerate it with Public-only **unchecked** — a public-only token cannot write a private repo. Confirm via API: `GET /api/v1/repos/ecazares3/dynamat-data` returns **404** for a public-only token, **200** once fixed. |
| `could not establish trust relationship for the SSL/TLS secure channel` | Git Credential Manager (.NET) is intercepting and ignores `sslCAInfo`. Bypass it with the inline-helper one-liner in Step 1's "Credential Manager caveat". |
| Push is huge / slow | Confirm `.gitattributes` is present **before** `git add` so raw signals go to LFS, and `.gitignore` is excluding `processed/`. If you committed before adding them, re-do `git add` after fixing, or reset the initial commit. |
| `LFS: Client error` on push | The hub has `LFS_START_SERVER = true`; confirm `git lfs install` ran on this machine and the remote URL is HTTPS (not SSH). |

## Not automated yet

There is no `SyncManager` / `dynamat --init-data-repo` yet (see
`tools/gitea/README.md`, "Not yet built"). This manual runbook is the interim
path. Once that enabler ships, it will replace Steps 2–4.

# Gitea data sync — start here (remote workstation)

This is the entry point for setting up a **second workstation** to work with
the DynaMat data via the Gitea-hosted **data repository**. If you are an agent
landing on a freshly-cloned code checkout on a new machine, read this first.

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
   git config --global http."https://<hub-host>:3000/".sslCAInfo "C:/path/to/dynamat-hub-cert.pem"
   ```
   > **Cert SAN caveat.** The hub cert (provisioned 2026-06-10) covers the
   > hostnames `ENGM203-184290` and `localhost`, **not** the IP
   > `129.108.17.51`. Cloning by IP with a strict-TLS client (Windows
   > `git`/`curl` via schannel) fails with *"connection hostname did not match
   > certificate name"*. Until the hub cert is reissued with
   > `IP:129.108.17.51` in its SAN, clone via the cert **hostname** and map it
   > to the IP — add a hosts entry (`129.108.17.51  ENGM203-184290`) and use
   > `https://ENGM203-184290:3000/...` as the clone URL.

3. **Get a read token** from the hub (Settings → Applications → Generate New
   Token, scope `read:repository`). Because `dynamat-data` is **private**,
   leave **"Public only" UNCHECKED** — a public-only token cannot see or pull a
   private repo. Username `ecazares3` (or your hub account), password = token.

4. **Clone the data repo** from Gitea to a path of your choice (internal disk
   or external device), then pull LFS objects:
   ```
   git clone https://ENGM203-184290:3000/ecazares3/dynamat-data.git E:\dynamat-data
   cd E:\dynamat-data && git lfs pull
   ```
   The clone root IS the data tree: it contains `specimens/`, `calibration/`,
   `individuals/`, `lattice_designs/`, `batches/`, `shpb_elastic/`.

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
  `--show-paths`)

## Not yet built (do not assume these exist)

- **SyncManager** — automated init / ID reconcile / 3-role PROV. Until it
  lands, init the data repo manually with the templates here and sync with
  plain `git` + `git lfs`.
- **Headless SHPB reprocessor** — `dynamat --reprocess <specimen>` and a
  public `PulseAligner.apply_shifts(...)`. Pending enabler.

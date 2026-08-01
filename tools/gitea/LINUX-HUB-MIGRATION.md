# Migrating the DynaMat Gitea hub to the permanent Linux machine

**Direction: Windows workstation hub → permanent Linux hub. Fresh install, no
server data carried over.**

This is a self-contained runbook. If you are a Claude Code agent that just
landed on the Linux machine with a fresh checkout of this code repo, you can
execute it end to end without the Windows machine being reachable.

> **Placeholders.** These are environment-specific and are **never committed** —
> the real values belong in `tools/gitea/DEPLOYMENT.local.md` (gitignored via
> `*.local.md`). Phase 7 tells you to write that file once they are known.
>
> | Placeholder | Meaning |
> |---|---|
> | `<FQDN>` | permanent DNS name of the **new** Linux hub |
> | `<STATIC-IP>` / `<PREFIX>` / `<GATEWAY>` / `<DNS1>`,`<DNS2>` | the approved static address and its network settings |
> | `<IFACE>` | the client-facing network interface on the Linux box |
> | `<YOUR-USER>` / `<EMAIL>` | the hub admin account |
> | `<OLD-HUB-HOST>` | FQDN of the **old** Windows hub being retired |
> | `<OLD-HUB-DIR>` / `<OLD-HUB-BACKUP-DIR>` | its install and backup directories |
>
> Phase 0 discovers most of the new-hub values on the machine itself
> (`hostname -f`, `ip -4 addr show`, `cat /etc/os-release`), so nothing has to
> be carried over from the old hub.

---

## Why we are moving, and what is actually broken

The Windows hub (`<OLD-HUB-HOST>`, Gitea 1.26.2 on `<OLD-HUB-DIR>`) is **healthy
as a service** — as of 2026-08-01 it answers `https://localhost:3000/api/healthz`
with `http=200` in 27 ms, the service is Running/Automatic, and its data is
intact (90 MB of bare repos, 868 MB of LFS objects).

**Sync is broken purely at the network layer.** The box's DHCP lease moved it
off the campus-routable subnet entirely and onto an **RFC1918 private address**.
Campus DNS followed it (the FQDN now resolves to that private address), so
clients resolve the name fine and then fail to route to it: private space is not
reachable from where the clients sit. This is the same IP-drift failure that hit
on 2026-06-25, one segment worse — last time the box merely moved within campus
space; this time it left it entirely.

That is the whole justification for the move: **the fix is not a Gitea fix, it
is an addressing fix.** The static IP has been requested and approved, so the
new hub ends this failure class rather than papering over it.

Two consequences worth carrying forward:

- The old hub's cert has no SAN for that new address, so even a routable client
  would fail TLS. A **static IP + permanent DNS record makes the cert SANs
  stable for the first time**; reissue-on-drift goes away.
- The Windows hub's Ethernet MTU is already lowered to **1300** (confirmed:
  `NlMtu 1300` on the `Ethernet` adapter). That fix was for VPN clients hitting
  a PMTU black hole and it **must be reapplied on the Linux box** — it does not
  travel with the data.

### Decisions already taken (do not re-litigate)

| Decision | Choice |
|---|---|
| Install method | Native binary + systemd (mirrors the current setup; direct filesystem access to bare repos for `gc`/backup work) |
| Server data | **Fresh** — new install, new admin, empty `dynamat-data`; re-seeded by one clean push from the canonical personal machine |
| Addressing | **Static IP** (requested and approved) + permanent DNS name |
| Transport | HTTPS + token, self-signed cert — unchanged, so the existing client contract and `SyncManager` keep working |

Because the server data is fresh, this migration **copies nothing** from the old
hub. It stays running and untouched as the rollback until the new one is
verified.

---

## Phase 0 — Gather facts (do this first, record the answers)

```bash
# distro + version
cat /etc/os-release

# is this box already carrying the approved static address?
ip -4 addr show
ip route show default

# does the permanent DNS name resolve, and to the right place?
getent hosts <FQDN>

# which network stack manages interfaces? (decides Phase 1's syntax)
command -v nmcli && nmcli -t -f NAME,DEVICE,TYPE connection show
ls /etc/netplan/ 2>/dev/null

# firewall + SELinux posture
command -v firewall-cmd && firewall-cmd --state
command -v ufw && ufw status
command -v getenforce && getenforce

# prerequisites and disk
git --version; command -v git-lfs; curl --version | head -1
df -h /var
```

**Disk check.** Budget for the data tree plus headroom: the current hub is
~90 MB of repos + ~868 MB of LFS. With 14 nightly archives (LFS excluded, so
each is small — the Windows equivalent was ~4 MB) plan on **≥ 10 GB free on
`/var`** and be comfortable at 20 GB. If `/var` is tight, pass
`--data-root /srv/gitea` to the installer and adjust the unit accordingly.

---

## Phase 1 — Network: make the addressing permanent

This phase is the actual point of the migration. Do it **before** installing
Gitea, so the certificate is issued against the final address.

### 1a. Set the static IP

**NetworkManager** (Rocky/RHEL/Fedora, Ubuntu desktop):

```bash
CON="$(nmcli -t -f NAME,DEVICE connection show --active | head -1 | cut -d: -f1)"
sudo nmcli connection modify "$CON" \
  ipv4.method manual \
  ipv4.addresses <STATIC-IP>/<PREFIX> \
  ipv4.gateway <GATEWAY> \
  ipv4.dns "<DNS1>,<DNS2>" \
  ipv4.dns-search utep.edu \
  802-3-ethernet.mtu 1300
sudo nmcli connection up "$CON"
```

**netplan** (Ubuntu Server) — edit `/etc/netplan/*.yaml`:

```yaml
network:
  version: 2
  ethernets:
    <IFACE>:
      dhcp4: no
      addresses: [<STATIC-IP>/<PREFIX>]
      mtu: 1300
      routes:
        - to: default
          via: <GATEWAY>
      nameservers:
        addresses: [<DNS1>, <DNS2>]
        search: [utep.edu]
```

```bash
sudo netplan try      # auto-reverts in 120 s if you lose the connection
sudo netplan apply
```

> ⚠️ **You are changing the addressing of the machine you are connected to.**
> If you are on SSH, use `netplan try` (auto-revert) or run the `nmcli` change
> from a local console / `tmux` session. Losing the link mid-command with
> `nmcli` and no console is how this turns into a physical-access problem.

### 1b. Verify the MTU actually took

The MTU=1300 setting above is **not cosmetic** — it is the fix for VPN clients
whose TLS handshake otherwise stalls ~10 s and blows past the app's 90 s sync
timeout (full rationale in `PERSONAL-MACHINE-PUSH.md`, "Hub network").

```bash
ip link show <IFACE> | grep -o 'mtu [0-9]*'      # expect: mtu 1300
```

It must **survive a reboot** — both methods above are persistent, unlike a bare
`ip link set mtu`. Re-verify after the Phase 6 reboot test.

### 1c. Confirm DNS and reachability

```bash
getent hosts <FQDN>          # must return <STATIC-IP>
hostnamectl set-hostname <FQDN>
```

If the DNS A-record is not in place yet, chase it now — the whole design
depends on clients addressing the hub **by name**, never by IP.

### 1d. Time sync

A skewed clock breaks TLS validation and token expiry in confusing ways:

```bash
timedatectl set-ntp true && timedatectl status
```

### 1e. Do not let the box sleep

The Windows hub slept after 5 min idle, which cost it a backup run. A server
should not:

```bash
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
```

---

## Phase 2 — Install Gitea

Everything is scripted. From the code checkout on the Linux box:

```bash
cd tools/gitea/linux
chmod +x install-hub.sh install-backup.sh backup.sh
sudo ./install-hub.sh --fqdn <FQDN> --ip <STATIC-IP> --version 1.26.2
```

> **Line endings.** These scripts are marked `text eol=lf` in `.gitattributes`,
> so a fresh clone gets LF. If you copied them across by hand and bash reports
> `bad interpreter: /bin/bash^M`, run `sed -i 's/\r$//' *.sh`.

The script creates the `git` system user, lays out `/var/lib/gitea`, downloads
the binary and **verifies it (SHA256 always, GPG when a keyserver is
reachable)**, writes `/etc/gitea/app.ini` from the template with **freshly
generated secrets**, issues a 10-year self-signed cert with SANs for
`<FQDN>`, the short hostname, `<STATIC-IP>`, and localhost, installs and enables
the systemd unit, opens the port in firewalld/ufw, relabels for SELinux, then
starts and health-checks the service.

**Never copy `SECRET_KEY` / `INTERNAL_TOKEN` / JWT secrets from the old hub.**
Fresh install, fresh secrets — old tokens are being retired anyway.

Version note: pin `--version` to at least the 1.26.2 currently in production.
Check <https://dl.gitea.com/gitea/> for a newer 1.26.x patch release and prefer
it; do not jump a major version during a migration.

---

## Phase 3 — Admin user and the empty repo

```bash
sudo -u git /usr/local/bin/gitea admin user create \
  --admin --username <YOUR-USER> --email <EMAIL> \
  --random-password --must-change-password \
  --config /etc/gitea/app.ini
```

Record the generated password, then log in at `https://<FQDN>:3000/` and change
it immediately. Enable 2FA while you are in there.

Create the repo **in the web UI** (fewer secrets on disk than the CLI-token
route the Windows hub used, whose bootstrap token then had to be revoked):

- Name: **`dynamat-data`**
- Visibility: **Private**
- Do **not** initialize with README/`.gitignore`/license — the first push from
  the personal machine must land on an empty repo.

Then generate the **push token** for the personal machine:
Settings → Applications → Generate New Token, scope **`write:repository`**,
and leave **"Public only" UNCHECKED** (a public-only token 403s on push to a
private repo and sees it as 404 via the API — this bit us before).

---

## Phase 4 — Backups

```bash
cd tools/gitea/linux
sudo ./install-backup.sh

# prove it works now, rather than discovering it at 02:00
sudo systemctl start gitea-backup.service
sudo journalctl -u gitea-backup.service -n 40 --no-pager
ls -lh /var/backups/gitea
```

The timer runs daily at 02:00 with `Persistent=true` (catches up after downtime,
matching the Windows task's behaviour) and `WakeSystem=true`.

Differences from the Windows backup, all deliberate:

- **The TLS keypair is now included.** On Windows it was excluded, which meant a
  DR restore forced every client to re-trust a new cert. With a stable
  hostname/IP there is no reason to accept that cost.
- **LFS objects are still excluded** (`INCLUDE_LFS=0`) — the store is replicated
  on every client clone and a restore re-pushes it with
  `git lfs push --all origin`. Flip it with
  `sudo systemctl edit gitea-backup.service` if you would rather have it.
- **`TimeoutStopSec=30`** caps the graceful-shutdown stall that made the Windows
  backup window unpredictable.

Once the hub holds real data, do a **restore drill** into a scratch instance on
a spare port, exactly as was validated on the Windows hub — an untested backup
is not a backup.

---

## Phase 5 — Client cutover

### 5a. Export the certificate to clients

```bash
sudo cp /var/lib/gitea/data/https/cert.pem /tmp/dynamat-hub-cert.pem
sudo chmod 644 /tmp/dynamat-hub-cert.pem
sha256sum /tmp/dynamat-hub-cert.pem     # record this in DEPLOYMENT.local.md
```

Carry that file to each client. Note the SHA256 is of the **`.pem` file**, not
the DER fingerprint a browser shows — the two never match.

### 5b. Personal machine — seed the new hub with one clean commit

This is the "fresh main commit" path. Full detail is in
`PERSONAL-MACHINE-PUSH.md`; the only changes are the new host and a re-init.

```bash
# in the syncable data tree (confirm with: python -m dynamat --show-paths)

# 1. Retire the old history rather than deleting it — this is your undo.
mv .git .git.old-hub

# 2. Re-init. Templates MUST be in place before the first `git add`, or raw
#    signals miss LFS and processed/ gets committed.
git init && git lfs install && git branch -M main
#    (.gitignore / .gitattributes come from tools/gitea/data-repo/*.template)
git add .
git status --short | head -50          # sanity-check BEFORE committing
git commit -m "Initial DynaMat data import (Linux hub)"

git remote add origin https://<FQDN>:3000/<YOUR-USER>/dynamat-data.git
git config core.fsmonitor true
git config core.untrackedCache true
git push -u origin main
```

⚠️ **Before `git commit`, verify the staged set contains no**
`data_restricted/` content, no `specimens/*/processed/`, no `*.k`, no `*.npz`.
The export-controlled tree must never reach the hub. A re-init is exactly when
a stale `.gitignore` slips through, so check rather than assume.

Also re-point the credential helper and cert trust at the new host — the old
`git config --global` entries are scoped to the **old** hostname and will not
apply (see `PERSONAL-MACHINE-PUSH.md` Step 1 for the exact commands, with
`<HUB-HOST>` = `<FQDN>`).

Keep `.git.old-hub` until Phase 6 passes.

### 5c. Other workstations — re-clone, do not re-point

Existing clones carry the old hub's history. Since the new hub starts from a
different root commit, `git remote set-url` would leave them unable to
fast-forward. **Clone fresh** per `tools/gitea/README.md`, then
`--set-data-dir` at the new clone.

---

## Phase 6 — Verification (all of it, before decommissioning anything)

```bash
# on the hub
systemctl is-enabled gitea && systemctl is-active gitea
curl -sS -k -o /dev/null -w 'http=%{http_code} tls=%{time_appconnect}s\n' \
     https://localhost:3000/api/healthz

# reboot test — the whole point is that this survives unattended restarts
sudo reboot
# after it comes back:
systemctl is-active gitea
ip link show <IFACE> | grep -o 'mtu [0-9]*'    # still 1300?
ip -4 addr show | grep <STATIC-IP>             # still the static address?
systemctl list-timers gitea-backup.timer
```

From a **client on the VPN** (the path that was actually failing):

```bash
curl -sS -k -o /dev/null -w 'TLS=%{time_appconnect}s\n' https://<FQDN>:3000/
# must be ~0.15 s, NOT ~10 s. A 10 s handshake means the MTU fix did not take.

git ls-remote https://<FQDN>:3000/<YOUR-USER>/dynamat-data.git   # refs, no prompt
```

Then the end-to-end proof: **clone fresh into a scratch path, `git lfs pull`,
and confirm the tree matches** — metadata present, LFS files showing as real
content rather than pointers, and no `processed/`, `*.k`, `*.npz`, or
`data_restricted/`. Finally launch the app against a clone and confirm the hub
indicator reads `Hub: up to date`.

---

## Phase 7 — Record the real values, then decommission the Windows hub

Write `tools/gitea/DEPLOYMENT.local.md` (gitignored — it never enters the repo)
with: FQDN, static IP, port, cert path on hub, cert PEM SHA256, admin username,
data root, backup dir. Every other doc in `tools/gitea/` points at that file for
the concrete values.

**Only after Phase 6 passes completely**, wind the Windows hub down — in this
order, and not faster:

1. Stop and disable the service (needs an **elevated** PowerShell; a non-admin
   session gets `Access denied (System error 5)`):
   ```powershell
   Stop-Service gitea
   Set-Service gitea -StartupType Disabled
   ```
2. Disable the backup task: `Disable-ScheduledTask -TaskName 'DynaMat Gitea Backup'`
3. Remove the inbound rule: `Remove-NetFirewallRule -DisplayName 'Gitea DynaMat Hub (HTTPS 3000)'`
4. **Keep `<OLD-HUB-DIR>` and `<OLD-HUB-BACKUP-DIR>` for at least 30 days.** They
   are the only remaining copy of the old server-side history. Do not delete
   them until the new hub has taken real traffic and produced its own verified
   backups.
5. Remove the stale client config pointing at the old host (on every client):
   ```bash
   git config --global --unset-all http."https://<OLD-HUB-HOST>:3000/".sslCAInfo
   git config --global --unset-all credential."https://<OLD-HUB-HOST>:3000".helper
   ```

**Rollback at any point before step 4:** the Windows hub is untouched and still
holds the full history — restart its service and re-point clients. That is why
nothing gets deleted until the new hub has proven itself.

---

## Troubleshooting (Linux-specific)

| Symptom | Cause / fix |
|---|---|
| `gitea` fails to start, `journalctl -u gitea` shows permission denied | Ownership drift. `sudo chown -R git:git /var/lib/gitea && sudo chmod 750 /var/lib/gitea`; `/etc/gitea/app.ini` must be `root:git 0640`. |
| Starts, but serves 500s on any write | SELinux. `sudo ausearch -m AVC -ts recent`; `sudo restorecon -R /var/lib/gitea /etc/gitea`. |
| `bind: permission denied` on the port | Only for ports <1024 — add `AmbientCapabilities=CAP_NET_BIND_SERVICE` to the unit. Port 3000 should never hit this. |
| Reachable locally, not from clients | Firewall (`firewall-cmd --list-ports` / `ufw status`) or the address is not routable from the client's segment — the exact failure that caused this migration. Check `ip -4 addr` against the approved static IP. |
| TLS handshake ~10 s from VPN clients | MTU fix missing or lost. `ip link show <IFACE>` → set 1300 persistently (Phase 1a). |
| `connection hostname did not match certificate name` | A client used the IP. Always address the hub by `<FQDN>`. |
| Config write fails with read-only filesystem | `ProtectSystem=full` in the unit makes `/etc` read-only. Relax to `ProtectSystem=true` if an admin action genuinely needs to rewrite `app.ini`. |
| Backup left the hub down | `backup.sh` has an EXIT trap that restarts gitea, and logs `INTERVENE` if that fails. Check `/var/backups/gitea/backup.log` and `systemctl status gitea`. |
| Repo grows unexpectedly (committed binaries) | Same purge as 2026-06-15, in the bare repo `/var/lib/gitea/data/gitea-repositories/<YOUR-USER>/dynamat-data.git`: `git reflog expire --expire=now --expire-unreachable=now --all && git gc --prune=now`. Find hidden blobs with `git fsck --unreachable --no-reflogs` (`rev-list --objects --all` only shows *reachable* ones). |

## Optional: git over SSH

Linux makes git-over-SSH trivial, and it would remove the self-signed-cert
trust dance and the token-file credential helper entirely. It is **off** here
(`DISABLE_SSH = true`) because the client contract — `SyncManager`, the
credential helper, and every doc in `tools/gitea/` — is built on HTTPS + token,
and swapping transports mid-migration would mean changing both sides at once.

Worth revisiting as a follow-up once the new hub is stable. It would need: keys
enrolled per user, `DISABLE_SSH = false`, port 22 reachable from clients, and a
rewrite of the client setup docs.

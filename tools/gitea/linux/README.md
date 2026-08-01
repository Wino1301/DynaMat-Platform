# Linux hub provisioning files

Everything needed to stand up the DynaMat Gitea hub on Linux (native binary +
systemd). **Start with the runbook, not these files:**
[`../LINUX-HUB-MIGRATION.md`](../LINUX-HUB-MIGRATION.md).

| File | What it is |
|------|------------|
| `install-hub.sh` | Provisions the hub: `git` user, `/var/lib/gitea` layout, verified binary download, `app.ini` with fresh secrets, self-signed cert, systemd unit, firewall, SELinux relabel. Run as root with `--fqdn` and `--ip`. |
| `app.ini.template` | Gitea config with `__PLACEHOLDER__` tokens filled in by `install-hub.sh`. Linux paths; HTTPS + LFS on; registration disabled; SSH off. |
| `gitea.service` | systemd unit. `Type=simple`, `TimeoutStopSec=30`, moderate hardening (`ProtectHome` deliberately unset — git needs a writable `/home/git`). |
| `install-backup.sh` | Installs the backup script and enables the nightly timer. |
| `backup.sh` | Stop → file-copy DB + config + bare repos + TLS keypair → start → `tar.gz` → prune to `KEEP`. LFS excluded by default. EXIT trap guarantees the service comes back up. |
| `gitea-backup.service` / `.timer` | Daily 02:00, `Persistent=true` (catches up after downtime), `WakeSystem=true`. Tune via `systemctl edit gitea-backup.service`. |

These scripts contain **no environment-specific values and no secrets** — hosts
and IPs are arguments, secrets are generated on the machine. The lab's real
values live in the gitignored `tools/gitea/DEPLOYMENT.local.md`.

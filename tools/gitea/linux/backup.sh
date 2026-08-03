#!/usr/bin/env bash
#
# backup.sh — nightly backup of the DynaMat Gitea hub (Linux).
#
# Method: stop the service, file-copy the DB + config + bare repos to a stage,
# restart the service, then tar.gz the stage. Same proven shape as the Windows
# hub's backup.ps1 (`gitea dump` is avoided: it self-locks on some platforms and
# gives no advantage over a cold file copy here).
#
# LFS objects are EXCLUDED by default — the store is large and is replicated on
# every client clone; a restore re-pushes it with `git lfs push --all origin`
# from a full clone. Set INCLUDE_LFS=1 to fold it in.
#
# Run as root (the systemd timer does). Configuration via environment:
#   DATA_ROOT   default /var/lib/gitea
#   BACKUP_DIR  default /var/backups/gitea
#   KEEP        default 14
#   INCLUDE_LFS default 0

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/var/lib/gitea}"
BACKUP_DIR="${BACKUP_DIR:-/var/backups/gitea}"
KEEP="${KEEP:-14}"
INCLUDE_LFS="${INCLUDE_LFS:-0}"
PORT="${PORT:-3000}"

STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$BACKUP_DIR/backup.log"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/gitea-backup.XXXXXX")"
ARCHIVE="$BACKUP_DIR/gitea-backup-$STAMP.tar.gz"

mkdir -p "$BACKUP_DIR"
log() { printf '%s  %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG"; }

STOPPED=0
cleanup() {
  rc=$?
  # Never leave the hub down because the backup died mid-way.
  if [ "$STOPPED" -eq 1 ] && ! systemctl is-active --quiet gitea; then
    log "cleanup: restarting gitea"
    systemctl start gitea || log "cleanup: FAILED to restart gitea — INTERVENE"
  fi
  rm -rf "$STAGE"
  [ $rc -ne 0 ] && log "backup FAILED (exit $rc)"
  exit $rc
}
trap cleanup EXIT

log "=== backup start ($STAMP) ==="

log "stopping gitea"
systemctl stop gitea
STOPPED=1

log "copying database + config + repositories"
cp -a "$DATA_ROOT/data/gitea.db" "$STAGE/" 2>/dev/null || log "  warn: gitea.db missing"
for ext in wal shm; do
  [ -f "$DATA_ROOT/data/gitea.db-$ext" ] && cp -a "$DATA_ROOT/data/gitea.db-$ext" "$STAGE/"
done
mkdir -p "$STAGE/etc"
cp -a /etc/gitea/app.ini "$STAGE/etc/"
[ -d "$DATA_ROOT/custom" ] && cp -a "$DATA_ROOT/custom" "$STAGE/"
# Gitea creates the repository root lazily, on first repo creation, so it is
# legitimately absent on a freshly provisioned hub. Warn rather than abort:
# aborting leaves a new hub with no backup history at all until someone
# notices the timer has been failing.
if [ -d "$DATA_ROOT/data/gitea-repositories" ]; then
  cp -a "$DATA_ROOT/data/gitea-repositories" "$STAGE/"
else
  log "  warn: gitea-repositories missing (no repos created yet?)"
fi
# The TLS keypair is small and painful to lose (every client re-trusts a new
# one), so unlike the Windows hub this backup DOES include it.
[ -d "$DATA_ROOT/data/https" ] && cp -a "$DATA_ROOT/data/https" "$STAGE/"

if [ "$INCLUDE_LFS" = "1" ] && [ -d "$DATA_ROOT/data/lfs" ]; then
  log "copying LFS object store (INCLUDE_LFS=1)"
  cp -a "$DATA_ROOT/data/lfs" "$STAGE/"
else
  log "skipping LFS object store (replicated on clients)"
fi

log "starting gitea"
systemctl start gitea
STOPPED=0

log "archiving to $ARCHIVE"
tar -czf "$ARCHIVE" -C "$STAGE" .
chmod 0600 "$ARCHIVE"
SIZE="$(du -h "$ARCHIVE" | cut -f1)"
log "archive written ($SIZE)"

log "pruning to the newest $KEEP archives"
ls -1t "$BACKUP_DIR"/gitea-backup-*.tar.gz 2>/dev/null \
  | tail -n +$((KEEP + 1)) \
  | while read -r old; do log "  removing $(basename "$old")"; rm -f "$old"; done

# Report the hub is actually back up, rather than assuming it.
#
# Poll rather than probing once: the unit is Type=simple, so `systemctl start`
# returns as soon as the process is forked, seconds before Gitea binds the
# port. A single probe races that startup and reports a false failure -- and it
# loses the race precisely when the archive step is fast, i.e. on a hub with
# little data. A backup that cries wolf every night trains you to ignore it.
HEALTH_OK=0
for _ in $(seq 1 30); do
  if curl -sS -k -o /dev/null --max-time 5 "https://localhost:$PORT/api/healthz" 2>/dev/null; then
    HEALTH_OK=1
    break
  fi
  sleep 1
done
if [ "$HEALTH_OK" -eq 1 ]; then
  log "post-backup healthz OK"
else
  log "post-backup healthz FAILED after 30s — check 'systemctl status gitea'"
fi

log "=== backup done ==="

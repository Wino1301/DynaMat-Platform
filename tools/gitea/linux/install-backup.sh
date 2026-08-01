#!/usr/bin/env bash
#
# install-backup.sh — install the nightly backup script + systemd timer.
# Run as root, from this directory. Safe to re-run.

set -euo pipefail

die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }

[ "$(id -u)" -eq 0 ] || die "must run as root (sudo $0)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for f in backup.sh gitea-backup.service gitea-backup.timer; do
  [ -f "$SCRIPT_DIR/$f" ] || die "$f not found next to this script"
done

BACKUP_DIR="${BACKUP_DIR:-/var/backups/gitea}"

info "Installing /usr/local/sbin/gitea-backup.sh"
install -m 0750 -o root -g root "$SCRIPT_DIR/backup.sh" /usr/local/sbin/gitea-backup.sh

info "Creating $BACKUP_DIR"
mkdir -p "$BACKUP_DIR"
chown root:root "$BACKUP_DIR"
chmod 0700 "$BACKUP_DIR"

info "Installing systemd units"
install -m 0644 "$SCRIPT_DIR/gitea-backup.service" /etc/systemd/system/
install -m 0644 "$SCRIPT_DIR/gitea-backup.timer"   /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now gitea-backup.timer

info "Timer installed:"
systemctl list-timers gitea-backup.timer --no-pager || true

cat <<EOF

Run one now to prove it works (this briefly stops the hub):
  sudo systemctl start gitea-backup.service
  sudo journalctl -u gitea-backup.service -n 40 --no-pager
  ls -lh $BACKUP_DIR

Tune without editing the shipped units:
  sudo systemctl edit gitea-backup.service     # e.g. KEEP=30, INCLUDE_LFS=1
EOF

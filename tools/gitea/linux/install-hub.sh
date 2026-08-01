#!/usr/bin/env bash
#
# install-hub.sh — provision the DynaMat Gitea hub on a Linux machine.
#
# Native binary + systemd, fresh install (no data carried over from the old
# Windows hub). Idempotent enough to re-run: it refuses to clobber an existing
# /etc/gitea/app.ini or an existing database unless --force is given.
#
# Usage (as root) — the example address is RFC 5737 documentation space;
# substitute the hub's real FQDN and approved static IP:
#   ./install-hub.sh --fqdn hub.example.edu --ip 192.0.2.10 \
#                    [--short-host hub] [--version 1.26.2] \
#                    [--port 3000] [--data-root /var/lib/gitea] [--force]
#
# What it does NOT do (deliberately, they are judgement calls — see
# LINUX-HUB-MIGRATION.md): set the static IP, set the adapter MTU, create the
# admin user, create the repo, install the backup timer.

set -euo pipefail

FQDN=""
IP=""
SHORT_HOST=""
VERSION="1.26.2"
PORT="3000"
DATA_ROOT="/var/lib/gitea"
FORCE=0

# Gitea release signing key. Confirm this fingerprint against
# https://docs.gitea.com/administration/signing before trusting it.
GITEA_GPG_FPR="7C9E68152594688862D62AF62D9AE806EC1592E2"

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[!]\033[0m %s\n' "$*" >&2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --fqdn)       FQDN="$2"; shift 2 ;;
    --ip)         IP="$2"; shift 2 ;;
    --short-host) SHORT_HOST="$2"; shift 2 ;;
    --version)    VERSION="$2"; shift 2 ;;
    --port)       PORT="$2"; shift 2 ;;
    --data-root)  DATA_ROOT="$2"; shift 2 ;;
    --force)      FORCE=1; shift ;;
    # Print the header comment block — up to the first blank line, so this
    # stays correct as the header grows.
    -h|--help)    sed -n '2,/^$/p' "$0"; exit 0 ;;
    *)            die "unknown argument: $1" ;;
  esac
done

[ "$(id -u)" -eq 0 ] || die "must run as root (sudo $0 ...)"
[ -n "$FQDN" ] || die "--fqdn is required (permanent DNS name of the hub)"
[ -n "$IP" ]   || die "--ip is required (the approved static IP)"
[ -n "$SHORT_HOST" ] || SHORT_HOST="${FQDN%%.*}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$SCRIPT_DIR/app.ini.template" ] || die "app.ini.template not found next to this script"
[ -f "$SCRIPT_DIR/gitea.service" ]    || die "gitea.service not found next to this script"

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64)  GARCH="amd64" ;;
  aarch64|arm64) GARCH="arm64" ;;
  *) die "unsupported architecture: $ARCH" ;;
esac

info "Target: Gitea $VERSION ($GARCH) as https://$FQDN:$PORT/  [static IP $IP]"

# --- 0. sanity: is this really the static IP we were told about? -------------
if ! ip -4 addr show | grep -qw "$IP"; then
  warn "IP $IP is not currently configured on any interface."
  warn "Configure the static address FIRST (see LINUX-HUB-MIGRATION.md Phase 1)."
  warn "Continuing anyway — the cert will still carry $IP as a SAN."
fi
RESOLVED="$(getent hosts "$FQDN" | awk '{print $1}' | head -n1 || true)"
if [ -z "$RESOLVED" ]; then
  warn "$FQDN does not resolve yet (DNS record may still be propagating)."
elif [ "$RESOLVED" != "$IP" ]; then
  warn "$FQDN resolves to $RESOLVED, not the expected $IP."
fi

# --- 1. prerequisites --------------------------------------------------------
info "Checking prerequisites"
command -v git >/dev/null 2>&1 || die "git is not installed (install git first)"
GIT_VER="$(git --version | awk '{print $3}')"
info "  git $GIT_VER"
if ! command -v git-lfs >/dev/null 2>&1; then
  warn "git-lfs is not installed on the hub."
  warn "  Gitea's internal LFS server does NOT require the git-lfs binary, so"
  warn "  this is not fatal — but install it if you want to run LFS commands"
  warn "  directly against the bare repos."
fi
command -v curl >/dev/null 2>&1 || die "curl is not installed"

# --- 2. git system user ------------------------------------------------------
if id git >/dev/null 2>&1; then
  info "User 'git' already exists — reusing"
else
  info "Creating system user 'git'"
  useradd --system --shell /bin/bash --comment 'Git Version Control' \
          --create-home --home-dir /home/git git
fi

# --- 3. directory layout -----------------------------------------------------
info "Creating directory layout under $DATA_ROOT"
mkdir -p "$DATA_ROOT"/{custom,data,log} "$DATA_ROOT"/data/https
chown -R git:git "$DATA_ROOT"
# Capital X: traverse bits on directories only, no spurious +x on data files.
chmod -R u=rwX,g=rX,o= "$DATA_ROOT"
mkdir -p /etc/gitea
chown root:git /etc/gitea
chmod 770 /etc/gitea          # tightened to 750 at the end of this script

# --- 4. download + verify the binary ----------------------------------------
BASE="https://dl.gitea.com/gitea/${VERSION}"
BIN="gitea-${VERSION}-linux-${GARCH}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

info "Downloading $BIN"
curl -fsSL "$BASE/$BIN"         -o "$TMP/gitea"
curl -fsSL "$BASE/$BIN.sha256"  -o "$TMP/gitea.sha256"

info "Verifying SHA256"
( cd "$TMP" && sed "s|$BIN|gitea|" gitea.sha256 | sha256sum -c - ) \
  || die "SHA256 mismatch — do not install this binary"

if command -v gpg >/dev/null 2>&1; then
  info "Verifying GPG signature"
  if curl -fsSL "$BASE/$BIN.asc" -o "$TMP/gitea.asc"; then
    export GNUPGHOME="$TMP/gnupg"; mkdir -p "$GNUPGHOME"; chmod 700 "$GNUPGHOME"
    if gpg --batch --keyserver keys.openpgp.org --recv-keys "$GITEA_GPG_FPR" 2>/dev/null; then
      gpg --batch --verify "$TMP/gitea.asc" "$TMP/gitea" \
        || die "GPG signature verification FAILED — do not install this binary"
      info "  signature OK (key $GITEA_GPG_FPR)"
    else
      warn "Could not fetch the Gitea signing key (no keyserver access?)."
      warn "  SHA256 passed; GPG verification SKIPPED."
    fi
  else
    warn "No .asc signature published for this build; SHA256 only."
  fi
else
  warn "gpg not installed — verified by SHA256 only."
fi

# A running gitea holds the binary open — installing over it gives "Text file
# busy". Only matters on a --force re-run, but it is a confusing failure.
if systemctl list-unit-files gitea.service >/dev/null 2>&1 \
   && systemctl is-active --quiet gitea; then
  info "Stopping the running gitea service before replacing the binary"
  systemctl stop gitea
fi

install -m 0755 -o root -g root "$TMP/gitea" /usr/local/bin/gitea
info "Installed $(/usr/local/bin/gitea --version)"

# --- 5. config ---------------------------------------------------------------
if [ -f /etc/gitea/app.ini ] && [ "$FORCE" -eq 0 ]; then
  die "/etc/gitea/app.ini already exists. Re-run with --force to overwrite (this
     regenerates SECRET_KEY and will invalidate existing sessions/tokens)."
fi
if [ -f "$DATA_ROOT/data/gitea.db" ] && [ "$FORCE" -eq 0 ]; then
  die "$DATA_ROOT/data/gitea.db already exists — this script provisions a FRESH
     hub. Move the database aside first, or re-run with --force."
fi

info "Generating fresh secrets"
SECRET_KEY="$(/usr/local/bin/gitea generate secret SECRET_KEY)"
INTERNAL_TOKEN="$(/usr/local/bin/gitea generate secret INTERNAL_TOKEN)"
JWT_SECRET="$(/usr/local/bin/gitea generate secret JWT_SECRET)"
LFS_JWT_SECRET="$(/usr/local/bin/gitea generate secret LFS_JWT_SECRET)"

info "Writing /etc/gitea/app.ini"
umask 077
sed -e "s|__FQDN__|$FQDN|g" \
    -e "s|__PORT__|$PORT|g" \
    -e "s|__DATA_ROOT__|$DATA_ROOT|g" \
    -e "s|__SECRET_KEY__|$SECRET_KEY|g" \
    -e "s|__INTERNAL_TOKEN__|$INTERNAL_TOKEN|g" \
    -e "s|__JWT_SECRET__|$JWT_SECRET|g" \
    -e "s|__LFS_JWT_SECRET__|$LFS_JWT_SECRET|g" \
    "$SCRIPT_DIR/app.ini.template" > /etc/gitea/app.ini
umask 022
chown root:git /etc/gitea/app.ini
chmod 0640 /etc/gitea/app.ini

# --- 6. TLS certificate ------------------------------------------------------
CERT="$DATA_ROOT/data/https/cert.pem"
KEY="$DATA_ROOT/data/https/key.pem"
if [ -f "$CERT" ] && [ "$FORCE" -eq 0 ]; then
  info "Certificate already present — keeping it"
else
  info "Issuing a 10-year self-signed certificate"
  SANS="$FQDN,$SHORT_HOST,localhost,$IP,127.0.0.1"
  ( cd "$DATA_ROOT/data/https" \
    && /usr/local/bin/gitea cert --host "$SANS" --duration 87600h \
         --out "$CERT" --keyout "$KEY" )
  info "  SANs: $SANS"
fi
chown git:git "$CERT" "$KEY"
chmod 0640 "$CERT"
chmod 0600 "$KEY"

# --- 7. systemd unit ---------------------------------------------------------
info "Installing systemd unit"
sed -e "s|/var/lib/gitea|$DATA_ROOT|g" "$SCRIPT_DIR/gitea.service" \
    > /etc/systemd/system/gitea.service
chmod 0644 /etc/systemd/system/gitea.service
systemctl daemon-reload
systemctl enable gitea

# --- 8. firewall -------------------------------------------------------------
if command -v firewall-cmd >/dev/null 2>&1 && firewall-cmd --state >/dev/null 2>&1; then
  info "Opening $PORT/tcp in firewalld"
  firewall-cmd --permanent --add-port="$PORT/tcp" >/dev/null
  firewall-cmd --reload >/dev/null
elif command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
  info "Opening $PORT/tcp in ufw"
  ufw allow "$PORT/tcp" >/dev/null
else
  warn "No active firewalld/ufw detected — open $PORT/tcp yourself if a"
  warn "  firewall is in play (see LINUX-HUB-MIGRATION.md Phase 1)."
fi

# --- 9. SELinux --------------------------------------------------------------
if command -v getenforce >/dev/null 2>&1 && [ "$(getenforce)" = "Enforcing" ]; then
  info "SELinux is Enforcing — relabelling $DATA_ROOT"
  command -v restorecon >/dev/null 2>&1 && restorecon -R "$DATA_ROOT" /etc/gitea || true
  warn "If Gitea fails to start or serve, check: ausearch -m AVC -ts recent"
fi

chmod 750 /etc/gitea

# --- 10. start ---------------------------------------------------------------
info "Starting gitea"
systemctl restart gitea
sleep 3
if systemctl is-active --quiet gitea; then
  info "Service is active"
else
  systemctl status gitea --no-pager || true
  die "gitea failed to start — see 'journalctl -u gitea -n 50'"
fi

info "Health check"
curl -sS -k -o /dev/null -w '  local healthz: http=%{http_code} tls=%{time_appconnect}s\n' \
     "https://localhost:$PORT/api/healthz" || warn "healthz did not respond"

cat <<EOF

Done. Next steps (NOT automated — see LINUX-HUB-MIGRATION.md):
  1. Create the admin user:
       sudo -u git /usr/local/bin/gitea admin user create --admin \\
         --username <USER> --email <EMAIL> --random-password \\
         --must-change-password --config /etc/gitea/app.ini
  2. Log in at https://$FQDN:$PORT/ and create the private repo 'dynamat-data'.
  3. Install backups:  sudo $SCRIPT_DIR/install-backup.sh
  4. Export the cert for clients:  $CERT
  5. Set the adapter MTU to 1300 for VPN clients (Phase 1).
EOF

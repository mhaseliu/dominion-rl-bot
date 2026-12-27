#!/usr/bin/env bash
set -euo pipefail

# Installs and starts the isolated Dominion 2-player web service + dedicated Tailscale Funnel node on gb10.
# Does not touch journal-suggester or the host's main tailscaled instance.

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run with sudo: sudo $0 [--reset-funnel] [REPO_DIR]" >&2
  exit 1
fi

RESET_FUNNEL=0
if [[ "${1:-}" == "--reset-funnel" ]]; then
  RESET_FUNNEL=1
  shift
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${1:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
BIN_SRC="${REPO_DIR}/target/release/dominion"
WEIGHTS_SRC="${REPO_DIR}/runs/gb10_base2e_3m_20m_seed2/rl_bot_20m.bin"
APP_DIR="/opt/dominion-rl"
FUNNEL_SOCK="/run/dominion-funnel/tailscaled.sock"
FUNNEL_HOSTNAME="${DOMINION_FUNNEL_HOSTNAME:-dominion}"

if [[ ! -x "${BIN_SRC}" ]]; then
  echo "ERROR: Release binary not found at ${BIN_SRC}. Run 'cargo build --release' first." >&2
  exit 1
fi
if [[ ! -f "${WEIGHTS_SRC}" ]]; then
  echo "ERROR: Exported weights not found at ${WEIGHTS_SRC}. Run python/export_weights.py first." >&2
  exit 1
fi

echo "==> Creating unprivileged system users (if needed)..."
id -u dominion-web >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin dominion-web
id -u dominion-funnel >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin dominion-funnel

echo "==> Installing binary and weights into ${APP_DIR}..."
install -d -m 0755 -o root -g root "${APP_DIR}"
install -m 0755 -o root -g root "${BIN_SRC}" "${APP_DIR}/dominion.new"
mv -f "${APP_DIR}/dominion.new" "${APP_DIR}/dominion"
install -m 0644 -o root -g root "${WEIGHTS_SRC}" "${APP_DIR}/rl_bot_20m.bin.new"
mv -f "${APP_DIR}/rl_bot_20m.bin.new" "${APP_DIR}/rl_bot_20m.bin"

echo "==> Installing systemd unit files..."
install -m 0644 -o root -g root "${SCRIPT_DIR}/dominion-web.service" /etc/systemd/system/dominion-web.service
install -m 0644 -o root -g root "${SCRIPT_DIR}/dominion-funnel.service" /etc/systemd/system/dominion-funnel.service
systemctl daemon-reload
systemctl enable --now dominion-web.service
systemctl restart dominion-web.service
systemctl enable --now dominion-funnel.service

echo "==> Verifying local Dominion HTTP service on 127.0.0.1:7878..."
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:7878/api/catalog >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done
curl -fsS http://127.0.0.1:7878/api/catalog | python3 -c '
import json, sys
d = json.load(sys.stdin)
assert d.get("rl_available") is True, d
assert d.get("public_mode") is True, d
print("Local /api/catalog OK:", [b["id"] for b in d["bots"]], "rl_available=True public_mode=True")
'

echo "==> Waiting for dominion-funnel tailscaled socket..."
for _ in $(seq 1 30); do
  if [[ -S "${FUNNEL_SOCK}" ]]; then
    break
  fi
  sleep 0.2
done
if [[ ! -S "${FUNNEL_SOCK}" ]]; then
  echo "ERROR: ${FUNNEL_SOCK} did not appear. Check: journalctl -u dominion-funnel.service -n 30" >&2
  exit 1
fi

ts_funnel() {
  sudo -u dominion-funnel /usr/bin/tailscale --socket="${FUNNEL_SOCK}" "$@"
}

if [[ "${RESET_FUNNEL}" -eq 1 ]]; then
  echo "==> Resetting dedicated dominion-funnel Tailscale state..."
  ts_funnel logout >/dev/null 2>&1 || true
  systemctl stop dominion-funnel.service
  rm -rf /var/lib/dominion-funnel/*
  systemctl start dominion-funnel.service
  for _ in $(seq 1 30); do
    if [[ -S "${FUNNEL_SOCK}" ]]; then
      break
    fi
    sleep 0.2
  done
  if [[ ! -S "${FUNNEL_SOCK}" ]]; then
    echo "ERROR: ${FUNNEL_SOCK} did not reappear after reset." >&2
    exit 1
  fi
fi

if ! ts_funnel status >/dev/null 2>&1; then
  echo "==> Enrolling dedicated Tailscale Funnel node '${FUNNEL_HOSTNAME}' (open the URL below to approve)..."
  ts_funnel up --hostname="${FUNNEL_HOSTNAME}" --force-reauth
fi

echo "==> Configuring Tailscale Funnel -> http://127.0.0.1:7878 ..."
ts_funnel funnel --bg http://127.0.0.1:7878
echo ""
echo "=== Dominion Funnel Status ==="
ts_funnel funnel status
echo ""
echo "=== Service Health ==="
systemctl is-active dominion-web.service dominion-funnel.service journal-model.service journal-web-funnel.service journal-funnel.service

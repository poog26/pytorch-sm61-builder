#!/usr/bin/env bash
# Start a matching g++-13 distccd worker on a secondary Linux / WSL2 machine
# to offload PyTorch's ~2,500 host C++ compilation units over LAN or SSH tunnel.
#
# Usage:
#   sudo ./scripts/start-distcc-worker.sh [JOBS] [PORT]
#
# Then expose it to the build host (no firewall changes required):
#   ssh -N -c aes128-gcm@openssh.com -R 127.0.0.1:3632:127.0.0.1:3632 <build-host>
set -euo pipefail

JOBS="${1:-$(nproc)}"
PORT="${2:-3632}"

if ! command -v distccd >/dev/null 2>&1 || ! command -v g++-13 >/dev/null 2>&1; then
    echo "Installing distcc and gcc-13/g++-13..."
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq distcc gcc-13 g++-13
fi

pkill distccd 2>/dev/null || true
sleep 0.3

echo "Starting foreground distccd (g++-13) with ${JOBS} jobs on port ${PORT}..."
echo "Press Ctrl+C to stop. (Running attached prevents WSL2 from auto-suspending.)"
exec distccd --no-detach \
    --user nobody \
    --listen 0.0.0.0 \
    --port "$PORT" \
    --allow 127.0.0.1 \
    --allow ::1 \
    --allow 172.16.0.0/12 \
    --allow 192.168.0.0/16 \
    --allow 10.0.0.0/8 \
    --jobs "$JOBS" \
    --nice 10 \
    --log-file /tmp/distccd.log

#!/usr/bin/env bash
set -euo pipefail

mkdir -p /root/.ssh /var/run/sshd /workspace
chmod 700 /root/.ssh

# Export runtime environment (including RunPod env vars) so non-interactive SSH sessions inherit them
printenv | grep -E '^(RUNPOD_|BOLTZ_|CUDA_|NVIDIA_|PATH=|LD_LIBRARY_PATH=)' > /etc/environment || true

if [[ -n "${PUBLIC_KEY:-}" ]]; then
  printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
  sort -u /root/.ssh/authorized_keys -o /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
fi

ssh-keygen -A >/dev/null 2>&1 || true
exec /usr/sbin/sshd -D -e

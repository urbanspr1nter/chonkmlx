#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo
# Create a 2-node JACCL RDMA hostfile for two Macs (run on the head node).
# Requires en3 to have an IPv4 address on both machines (see README).
# Override defaults with MAC1_IP, MAC2_IP, MAC2_SSH, RDMA_DEV.
set -euo pipefail
OUT="${1:-/tmp/hostfile_jaccl.json}"
MAC1_IP="${MAC1_IP:-10.0.0.1}"
MAC2_IP="${MAC2_IP:-10.0.0.2}"
MAC2_SSH="${MAC2_SSH:-$MAC2_IP}"
RDMA_DEV="${RDMA_DEV:-rdma_en3}"
cat > "$OUT" <<JSON
{
  "backend": "jaccl",
  "envs": ["MLX_METAL_FAST_SYNCH=1"],
  "hosts": [
    {"ssh": "127.0.0.1", "ips": ["$MAC1_IP"], "rdma": [null, "$RDMA_DEV"]},
    {"ssh": "$MAC2_SSH", "ips": ["$MAC2_IP"], "rdma": ["$RDMA_DEV", null]}
  ]
}
JSON
echo "Wrote $OUT"

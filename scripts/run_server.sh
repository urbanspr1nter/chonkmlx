#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo
# Launch the ChonkMLX server (single-node by default, or TP2 via mlx.launch).
# Configuration can live in ~/.chonkmlx/server.env (see scripts/server.env.example).
set -euo pipefail

ROOT="${CHONKMLX_ROOT:-$HOME/.chonkmlx}"
ENVFILE="${CHONKMLX_ENV_FILE:-$ROOT/server.env}"
if [ -f "$ENVFILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENVFILE"
  set +a
fi
ROOT="${CHONKMLX_ROOT:-$ROOT}"
ENGINE="${CHONKMLX_ENGINE:-$ROOT/engine}"
VENV="${CHONKMLX_VENV:-$ROOT/venv}"
WEIGHTS="${CHONKMLX_WEIGHTS:-$ROOT/models/converted}"
PY="$VENV/bin/python"
ENTRY="$ENGINE/scripts/tp2_server_entry.py"

export CHONKMLX_ROOT="$ROOT"
export CHONKMLX_ENGINE="$ENGINE"
export CHONKMLX_VENV="$VENV"
export CHONKMLX_WEIGHTS="$WEIGHTS"

if [ ! -x "$PY" ]; then
  echo "run_server: missing python at $PY" >&2
  exit 1
fi
if [ ! -f "$ENTRY" ]; then
  echo "run_server: missing entry script at $ENTRY" >&2
  exit 1
fi

TP="${CHONKMLX_TP:-0}"
if [ "$TP" = "1" ] || [ "$TP" = "true" ] || [ "$TP" = "yes" ] || [ "$TP" = "on" ]; then
  HOSTFILE="${CHONKMLX_HOSTFILE:-$ROOT/hostfile_jaccl.json}"
  LAUNCHER="$VENV/bin/mlx.launch"
  if [ ! -f "$HOSTFILE" ]; then
    echo "run_server: TP2 requested but hostfile not found: $HOSTFILE" >&2
    exit 1
  fi
  if [ ! -x "$LAUNCHER" ]; then
    echo "run_server: TP2 requested but mlx.launch not found: $LAUNCHER" >&2
    exit 1
  fi
  # mlx.launch only forwards explicitly requested env vars to remote ranks.
  env_args=()
  for name in $(compgen -e | grep '^CHONKMLX_' || true); do
    env_args+=(--env "$name=${!name}")
  done
  exec "$LAUNCHER" --hostfile "$HOSTFILE" --python "$PY" --cwd "$ENGINE" \
    "${env_args[@]}" "$ENTRY"
else
  exec "$PY" "$ENTRY"
fi

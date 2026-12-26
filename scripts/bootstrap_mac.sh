#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo
# Install the engine and convert a Mistral-format NemoChonk HF checkpoint on a Mac.
# Usage: scripts/bootstrap_mac.sh /path/to/NemoChonk-Nano-95B-A7B-Preview
set -euo pipefail
MODEL_DIR="${1:?usage: $0 /path/to/hf-model-dir}"
ROOT="${CHONKMLX_ROOT:-$HOME/.chonkmlx}"
VENV="${CHONKMLX_VENV:-$ROOT/venv}"
WEIGHTS="${CHONKMLX_WEIGHTS:-$ROOT/models/converted}"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv python install 3.12
mkdir -p "$ROOT/models"
if [ ! -x "$VENV/bin/python" ]; then
  uv venv "$VENV" --python 3.12
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
uv pip install -e "$(cd "$(dirname "$0")/.." && pwd)"
if [ ! -f "$WEIGHTS/manifest.json" ]; then
  python -m chonkmlx.convert --hf-dir "$MODEL_DIR" --out-dir "$WEIGHTS"
fi
echo "Installed. Weights: $WEIGHTS"
echo "Try: $VENV/bin/python -m chonkmlx.cli --weights $WEIGHTS generate --chat --prompt 'Hello!'"

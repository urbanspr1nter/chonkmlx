#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo
# Install/start (or remove) a per-user macOS launchd service for ChonkMLX.
# Usage:
#   scripts/install_launchd.sh             # write plist + bootstrap/start
#   scripts/install_launchd.sh --no-start  # write plist + validate only
#   scripts/install_launchd.sh --uninstall # bootout + remove plist
# The service runs scripts/run_server.sh, which loads ~/.chonkmlx/server.env.
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ]; then
  echo "install_launchd: macOS only" >&2
  exit 1
fi

ACTION="${1:-start}"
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
ENVFILE="${CHONKMLX_ENV_FILE:-$ROOT/server.env}"
LABEL="${CHONKMLX_LABEL:-com.chonkmlx.server}"
PLIST_DIR="${CHONKMLX_PLIST_DIR:-$HOME/Library/LaunchAgents}"
PLIST="$PLIST_DIR/$LABEL.plist"
UID_VALUE="$(id -u)"

if [ "$ACTION" = "--uninstall" ]; then
  launchctl bootout "gui/$UID_VALUE/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Uninstalled $LABEL"
  exit 0
fi

mkdir -p "$PLIST_DIR" "$ROOT/logs"

# XML-escape values before embedding in the plist.
xml_escape() {
  local s="$1"
  s="${s//&/&amp;}"
  s="${s//</&lt;}"
  s="${s//>/&gt;}"
  printf '%s' "$s"
}

ROOT_X="$(xml_escape "$ROOT")"
ENGINE_X="$(xml_escape "$ENGINE")"
VENV_X="$(xml_escape "$VENV")"
ENVFILE_X="$(xml_escape "$ENVFILE")"
HOME_X="$(xml_escape "$HOME")"
LOG_X="$(xml_escape "$ROOT/logs/server.log")"
ERRLOG_X="$(xml_escape "$ROOT/logs/server.err.log")"
SCRIPT_X="$(xml_escape "$ENGINE/scripts/run_server.sh")"

cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$(xml_escape "$LABEL")</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$SCRIPT_X</string>
  </array>
  <key>WorkingDirectory</key><string>$ENGINE_X</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$LOG_X</string>
  <key>StandardErrorPath</key><string>$ERRLOG_X</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>CHONKMLX_ROOT</key><string>$ROOT_X</string>
    <key>CHONKMLX_ENGINE</key><string>$ENGINE_X</string>
    <key>CHONKMLX_VENV</key><string>$VENV_X</string>
    <key>CHONKMLX_ENV_FILE</key><string>$ENVFILE_X</string>
    <key>HOME</key><string>$HOME_X</string>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
</dict>
</plist>
EOF

plutil -lint "$PLIST" >/dev/null
if [ "$ACTION" = "--no-start" ]; then
  echo "Wrote and validated $PLIST (not started)"
  exit 0
fi

launchctl bootout "gui/$UID_VALUE/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$UID_VALUE" "$PLIST"
launchctl enable "gui/$UID_VALUE/$LABEL" 2>/dev/null || true
echo "Started $LABEL (logs: $ROOT/logs/server.log, $ROOT/logs/server.err.log)"
echo "Status: launchctl print gui/$UID_VALUE/$LABEL"

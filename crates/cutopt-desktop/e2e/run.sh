#!/bin/bash
# Runs app.test.js against the release build on a virtual display (Linux).
#
# Needs: Xvfb, webkit2gtk-driver, dbus, `cargo install tauri-driver --locked`,
# `npm install` in this folder, and `cargo build -p cutopt-desktop --release`.
set -u
cd "$(dirname "$0")"

APP="${CUTOPT_APP:-$(cd ../../.. && pwd)/target/release/cutopt-desktop}"
if [ ! -x "$APP" ]; then
  echo "App not built: $APP" >&2
  exit 1
fi

WORK="$(mktemp -d)"
# Software rendering, and a private data folder so saved settings start empty.
export WEBKIT_DISABLE_DMABUF_RENDERER=1 WEBKIT_DISABLE_COMPOSITING_MODE=1
export XDG_DATA_HOME="$WORK/data" CUTOPT_APP="$APP" CUTOPT_E2E_WORK="$WORK"

Xvfb :99 -screen 0 1440x960x24 >"$WORK/xvfb.log" 2>&1 &
XVFB=$!
export DISPLAY=:99
sleep 1
dbus-run-session -- "${TAURI_DRIVER:-$HOME/.cargo/bin/tauri-driver}" >"$WORK/driver.log" 2>&1 &
DRIVER=$!
sleep 2

node app.test.js
STATUS=$?

kill "$DRIVER" "$XVFB" 2>/dev/null
pkill -f WebKitWebDriver 2>/dev/null
rm -rf "$WORK"
exit $STATUS

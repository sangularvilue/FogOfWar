#!/usr/bin/env bash
# Fog of War Chess: macOS uninstaller.
#
#   ./installer/macos/uninstall.sh          # asks first
#   ./installer/macos/uninstall.sh --yes    # removes the app, venv and logs;
#                                           # keeps networks + preferences
#   ./installer/macos/uninstall.sh --yes --all   # removes those too
#
# Removes what install.sh created. Rust (~/.cargo, ~/.rustup) and Python are
# left alone: 'rustup self uninstall' removes Rust. The source checkout and
# its build directory (target/) stay as well.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source-path=SCRIPTDIR source=../common.sh
. "$HERE/../common.sh"

APP_NAME="Fog of War Chess"
PREFIX="$HOME/Library/Application Support/FogOfWarChess"
APP_DIR="$HOME/Applications"
LOG_DIR="$HOME/Library/Logs/FogOfWarChess"
ALL=0

usage() {
    cat <<USAGE
Usage: installer/macos/uninstall.sh [--yes] [--all] [--prefix DIR] [--app-dir DIR] [--dry-run]

  --yes, -y      do not ask (keeps your networks and preferences unless --all)
  --all          also delete the networks in <prefix>/models and your preferences
  --prefix DIR   the --prefix given to install.sh
  --app-dir DIR  the --app-dir given to install.sh
  --dry-run      only print what would be removed
USAGE
}

while [[ $# -gt 0 ]]; do
    case $1 in
        -y | --yes) FOG_YES=1 ;;
        --all) ALL=1 ;;
        --prefix) [[ $# -ge 2 ]] || die "--prefix needs a directory"; PREFIX=$2; shift ;;
        --prefix=*) PREFIX=${1#*=} ;;
        --app-dir) [[ $# -ge 2 ]] || die "--app-dir needs a directory"; APP_DIR=$2; shift ;;
        --app-dir=*) APP_DIR=${1#*=} ;;
        --dry-run) FOG_DRY_RUN=1 ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; die "unknown option: $1" ;;
    esac
    shift
done
case $PREFIX in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
case $APP_DIR in /*) ;; *) APP_DIR="$PWD/$APP_DIR" ;; esac
APP="$APP_DIR/$APP_NAME.app"
check_prefix "$PREFIX"

say "Uninstalling Fog of War Chess"
info "app:                    $APP"
info "Python environment:     $PREFIX/venv"
info "logs:                   $LOG_DIR"
if ! ask "Remove these?" y; then
    info "Nothing removed."
    exit 0
fi

# Quit a running copy first (it would keep files open).
if pgrep -f "$PREFIX/venv/bin/python -m fogchess.play" >/dev/null 2>&1; then
    info "Fog of War Chess is running; asking it to quit."
    run pkill -f "$PREFIX/venv/bin/python -m fogchess.play" || true
fi

remove "$APP" "$PREFIX/venv" "$LOG_DIR"
# The installer's and the updater's own files.
remove "$PREFIX/wheels" "$PREFIX/install.json" "$PREFIX/update-state.json" "$PREFIX/update.lock" "$PREFIX/restart.json"

n_models=0
if [[ -d $PREFIX/models ]]; then
    n_models=$(find "$PREFIX/models" -name '*.pt' 2>/dev/null | wc -l | tr -d ' ')
fi
if [[ $ALL == 1 ]] || { [[ $FOG_YES == 0 ]] && ask "Also delete your $n_models network(s) in $PREFIX/models and your preferences?" n; }; then
    remove "$PREFIX/models" "$PREFIX/prefs.json"
    remove_dir_if_empty "$PREFIX"
else
    info "Kept $PREFIX (networks and preferences); delete it by hand if you like."
fi
ok "Fog of War Chess is uninstalled."

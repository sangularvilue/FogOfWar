#!/usr/bin/env bash
# Fog of War Chess: removes what installer/linux/install.sh created.
#   ./installer/linux/uninstall.sh [--yes] [--all] [--prefix DIR] [--bin-dir DIR] [--dry-run]
# --all also deletes the networks and preferences (kept otherwise).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source-path=SCRIPTDIR source=../common.sh
. "$HERE/../common.sh"

DATA_HOME=${XDG_DATA_HOME:-$HOME/.local/share}
PREFIX="$DATA_HOME/fogofwarchess"
BIN_DIR="$HOME/.local/bin"
ALL=0

while [[ $# -gt 0 ]]; do
    case $1 in
        -y | --yes) FOG_YES=1 ;;
        --all) ALL=1 ;;
        --prefix) [[ $# -ge 2 ]] || die "--prefix needs a directory"; PREFIX=$2; shift ;;
        --prefix=*) PREFIX=${1#*=} ;;
        --bin-dir) [[ $# -ge 2 ]] || die "--bin-dir needs a directory"; BIN_DIR=$2; shift ;;
        --bin-dir=*) BIN_DIR=${1#*=} ;;
        --dry-run) FOG_DRY_RUN=1 ;;
        -h | --help) sed -n '2,4p' "$0"; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
    shift
done
case $PREFIX in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
case $BIN_DIR in /*) ;; *) BIN_DIR="$PWD/$BIN_DIR" ;; esac
check_prefix "$PREFIX"

say "Uninstalling Fog of War Chess"
info "$BIN_DIR/fogchess-play, the menu entry, $PREFIX/venv"
ask "Remove these?" y || { info "Nothing removed."; exit 0; }
remove "$BIN_DIR/fogchess-play" "$DATA_HOME/applications/fogchess-play.desktop" \
    "$PREFIX/venv" "$PREFIX/fogchess.png" "$PREFIX/logs" \
    "$PREFIX/wheels" "$PREFIX/install.json" "$PREFIX/update-state.json" "$PREFIX/update.lock" "$PREFIX/restart.json"
if [[ $ALL == 1 ]] || { [[ $FOG_YES == 0 ]] && ask "Also delete your networks ($PREFIX/models) and preferences?" n; }; then
    remove "$PREFIX/models" "$PREFIX/prefs.json"
    remove_dir_if_empty "$PREFIX"
else
    info "Kept $PREFIX (networks and preferences)."
fi
ok "Fog of War Chess is uninstalled."

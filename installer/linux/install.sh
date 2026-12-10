#!/usr/bin/env bash
# Fog of War Chess: Linux installer (the macOS one's twin; it shares
# installer/common.sh, which is how the shared steps get tested on Linux).
#
#   ./installer/linux/install.sh [--yes] [--no-nn] [--prefix DIR] ...
#
# 1. checks for a C toolchain, Rust (offers rustup) and Python >= 3.9;
# 2. creates a venv in ~/.local/share/fogofwarchess/venv with maturin, NumPy
#    and PyTorch (CPU build unless an NVIDIA GPU is present; skip: --no-nn);
# 3. builds the engine with maturin and tests the wheel, then installs it
#    (nothing in the venv is replaced before the new build works);
# 4. copies models/*/best.pt and runs/train/*/best.pt to ~/.local/share/fogofwarchess/models;
# 5. writes ~/.local/bin/fogchess-play (it restarts the app after an update)
#    and a desktop menu entry;
# 6. records the checkout, these options and the commit in <prefix>/install.json,
#    for the app's updater (python/fogchess/play/updater.py), which runs
#    `install.sh --update --no-pull --yes <those options>`.
# The GUI opens in your web browser (--webview tries a native window, which
# also needs GTK or Qt Python bindings). Safe to run again.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd "$HERE/../.." && pwd -P)
# shellcheck source-path=SCRIPTDIR source=../common.sh
. "$HERE/../common.sh"

DATA_HOME=${XDG_DATA_HOME:-$HOME/.local/share}
PREFIX="$DATA_HOME/fogofwarchess"
BIN_DIR="$HOME/.local/bin"
DESKTOP=1
WITH_NN=1
WEBVIEW=0
UPDATE=0
NO_PULL=0
FRESH=''
PYTHON_ARG=''
RESTART_CODE=75   # the app exits with this to be started again (fogchess.play.updater)

usage() {
    cat <<EOF
Usage: installer/linux/install.sh [options]

  --yes, -y        do not ask; accept every default
  --no-nn          skip PyTorch (no neural-network opponents)
  --webview        also install pywebview (native window; needs GTK or Qt bindings)
  --prefix DIR     venv, models and preferences (default: ~/.local/share/fogofwarchess)
  --bin-dir DIR    where the fogchess-play command goes (default: ~/.local/bin)
  --no-desktop     do not add a desktop menu entry
  --python PATH    use this Python (3.9 or newer)
  --update         git pull --ff-only first, then rebuild
  --no-pull        with --update: do not pull (used by the app's updater)
  --fresh          recreate the virtual environment
  --dry-run        print what would be done without changing anything
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -y | --yes) FOG_YES=1 ;;
            --no-nn) WITH_NN=0 ;;
            --webview) WEBVIEW=1 ;;
            --prefix) [[ $# -ge 2 ]] || die "--prefix needs a directory"; PREFIX=$2; shift ;;
            --prefix=*) PREFIX=${1#*=} ;;
            --bin-dir) [[ $# -ge 2 ]] || die "--bin-dir needs a directory"; BIN_DIR=$2; shift ;;
            --bin-dir=*) BIN_DIR=${1#*=} ;;
            --no-desktop) DESKTOP=0 ;;
            --python) [[ $# -ge 2 ]] || die "--python needs a path"; PYTHON_ARG=$2; shift ;;
            --python=*) PYTHON_ARG=${1#*=} ;;
            --update) UPDATE=1 ;;
            --no-pull) NO_PULL=1 ;;
            --fresh) FRESH=fresh ;;
            --dry-run) FOG_DRY_RUN=1 ;;
            -h | --help) usage; exit 0 ;;
            *) usage >&2; die "unknown option: $1" ;;
        esac
        shift
    done
    case $PREFIX in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
    case $BIN_DIR in /*) ;; *) BIN_DIR="$PWD/$BIN_DIR" ;; esac
    check_prefix "$PREFIX"
    VENV="$PREFIX/venv"
    MODELS="$PREFIX/models"
    # What the app's updater passes to this script again (see install.json).
    RECORD_ARGS=(--prefix "$PREFIX" --bin-dir "$BIN_DIR")
    [[ $WITH_NN == 1 ]] || RECORD_ARGS+=(--no-nn)
    [[ $WEBVIEW == 0 ]] || RECORD_ARGS+=(--webview)
    [[ $DESKTOP == 1 ]] || RECORD_ARGS+=(--no-desktop)
}

check_system() {
    [[ $(uname -s) == Linux ]] || die "This installer is for Linux; on a Mac use installer/macos/install.sh."
    ok "$(uname -s) $(uname -m)"
    # Rust links through the system C compiler.
    command -v cc >/dev/null 2>&1 || die "A C compiler is needed (Debian/Ubuntu: sudo apt install build-essential; Fedora: sudo dnf install gcc)."
}

pick_python() {
    say "Python"
    if [[ -n $PYTHON_ARG ]]; then
        find_python '' "$PYTHON_ARG" || die "$PYTHON_ARG cannot be used (see above)."
    elif ! find_python '' python3.13 python3.12 python3.11 python3.10 python3 python3.9; then
        die "No usable Python 3.9+ found (Debian/Ubuntu: sudo apt install python3 python3-venv)."
    fi
    ok "Python $PYTHON_VERSION: $PYTHON"
    [[ -z $PYTHON_ARG ]] || RECORD_ARGS+=(--python "$PYTHON")
}

# The rest of the packages; maturin and NumPy come first (ensure_build_deps).
install_deps() {
    say "Python packages"
    pip_install "$VENV" --quiet --upgrade pip || warn "Could not upgrade pip (offline?); going on with the one there is."
    if [[ $WEBVIEW == 1 ]] && ! venv_has "$VENV" webview; then
        pip_install "$VENV" --quiet "pywebview>=5" || warn "pywebview could not be installed; the browser will be used."
    fi
    if [[ $WITH_NN == 0 ]]; then
        info "PyTorch skipped (--no-nn): only the engines will be offered as opponents."
    elif venv_has "$VENV" torch; then
        ok "PyTorch $("$VENV/bin/python" -c 'import torch; print(torch.__version__)')"
    else
        local index=()
        # Without an NVIDIA GPU the CPU build is a fraction of the download.
        command -v nvidia-smi >/dev/null 2>&1 || index=(--index-url https://download.pytorch.org/whl/cpu)
        pip_install "$VENV" --quiet "torch>=2.1" ${index[@]+"${index[@]}"} \
            || warn "PyTorch could not be installed; neural-network opponents will be hidden."
    fi
}

write_launchers() {
    local cmd="$BIN_DIR/fogchess-play"
    say "Launchers"
    # Like the macOS launcher: runs the app in a loop that starts it again
    # when it exits with $RESTART_CODE, and is one { ...; exit; } block, so an
    # update may replace the file while it runs.
    {
        cat <<'EOF'
#!/usr/bin/env bash
# Written by installer/linux/install.sh; re-run it to regenerate.
# Runs the app and starts it again when it exits with code 75 (it installed
# an update). All of it is one { ...; exit; } block: bash reads the whole
# block before running it, so an update may replace this file meanwhile.
{
EOF
        printf 'export FOGCHESS_DATA_DIR=%q\n' "$PREFIX"
        printf 'export FOGCHESS_REPO=%q\n' "$REPO"
        printf 'PY=%q\n' "$VENV/bin/python"
        printf 'MODELS=%q\n' "$MODELS"
        printf 'RESTART_CODE=%q\n' "$RESTART_CODE"
        cat <<'EOF'
export FOGCHESS_LAUNCHER=1   # the app may exit with $RESTART_CODE to be restarted

# Ctrl-C or a kill of this launcher is passed on to the app.
child=''
# shellcheck disable=SC2329  # called by the traps
stop() {
    if [ -n "$child" ]; then
        kill -TERM "$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    exit "$1"
}
trap 'stop 129' HUP
trap 'stop 130' INT
trap 'stop 143' TERM

quick=0
while :; do
    started=$SECONDS
    "$PY" -m fogchess.play --models "$MODELS" ${1+"$@"} &
    child=$!
    wait "$child"
    rc=$?
    child=''
    [ "$rc" -eq "$RESTART_CODE" ] || exit "$rc"
    # Asked to restart within seconds of starting, three times in a row: give up.
    if [ $((SECONDS - started)) -lt 10 ]; then quick=$((quick + 1)); else quick=0; fi
    if [ "$quick" -ge 3 ]; then
        echo "fogchess-play: the app keeps asking to be restarted; giving up" >&2
        exit 1
    fi
    echo "fogchess-play: restarting (an update was installed)" >&2
done
exit
}
EOF
    } | write_file "$cmd" 755
    ok "$cmd"
    case ":$PATH:" in
        *":$BIN_DIR:"*) ;;
        *) info "note: $BIN_DIR is not on your PATH; add it, or run $cmd by its full path." ;;
    esac
    [[ $DESKTOP == 1 ]] || return 0
    local icon="$PREFIX/fogchess.png"
    if [[ $FOG_DRY_RUN == 1 ]]; then
        info "[dry-run] render $icon with make_icon.py"
    elif ! "$VENV/bin/python" "$REPO/installer/macos/make_icon.py" --png "$icon" --size 256; then
        warn "Could not render the icon (the menu entry works without it)."
    fi
    write_file "$DATA_HOME/applications/fogchess-play.desktop" 644 <<EOF
[Desktop Entry]
Type=Application
Name=Fog of War Chess
Comment=Play Fog of War chess against engines and neural networks
Exec="$cmd"
Icon=$icon
Terminal=false
Categories=Game;BoardGame;
EOF
    ok "$DATA_HOME/applications/fogchess-play.desktop"
}

main() {
    parse_args "$@"
    say "Fog of War Chess installer (Linux)"
    info "source:  $REPO"
    info "install: $PREFIX"
    [[ $FOG_DRY_RUN == 1 ]] && info "(dry run: nothing will be changed)"
    [[ -f $REPO/crates/fow-py/Cargo.toml ]] || die "$REPO does not look like the fogchess checkout."
    check_system
    take_update_lock "$PREFIX" "${PYTHON_ARG:-}"   # not while the app updates itself
    if [[ $UPDATE == 1 && $NO_PULL == 0 ]]; then git_update "$REPO"; fi
    ensure_rust
    pick_python
    ensure_venv "$PYTHON" "$VENV" "$FRESH"
    say "Build tools"
    ensure_build_deps "$VENV"
    build_wheel "$REPO" "$VENV"   # nothing installed is replaced before this works
    test_wheel "$VENV" "$WHEEL"
    install_deps
    install_wheel "$VENV" "$WHEEL" "$PREFIX/wheels"
    [[ $FOG_DRY_RUN == 1 ]] || rm -rf "$WHEEL_DIR"
    copy_models "$REPO" "$MODELS"
    write_launchers
    write_install_record "$PREFIX" "$VENV" "$REPO" linux "${RECORD_ARGS[@]}"
    say "Done. Start it with:  $BIN_DIR/fogchess-play   (or from your desktop's menu)"
    info "It installs new versions of the stable branch by itself (or: fogchess-play --update)."
    info "Remove it with installer/linux/uninstall.sh"
}

if [[ ${FOGCHESS_INSTALLER_LIB:-0} != 1 ]]; then
    main "$@"
fi

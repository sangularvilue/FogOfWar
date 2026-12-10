#!/usr/bin/env bash
# Fog of War Chess: Linux installer (the macOS one's twin; it shares
# installer/common.sh, which is how the shared steps get tested on Linux).
#
#   ./installer/linux/install.sh [--yes] [--no-nn] [--prefix DIR] ...
#
# 1. checks for a C toolchain, Rust (offers rustup) and Python >= 3.9;
# 2. creates a venv in ~/.local/share/fogofwarchess/venv with maturin, NumPy
#    and PyTorch (CPU build unless an NVIDIA GPU is present; skip: --no-nn);
# 3. builds the engine with maturin and installs the wheel;
# 4. copies models/*/best.pt and runs/train/*/best.pt to ~/.local/share/fogofwarchess/models;
# 5. writes ~/.local/bin/fogchess-play and a desktop menu entry.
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
FRESH=''
PYTHON_ARG=''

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
}

install_deps() {
    say "Python packages"
    pip_install "$VENV" --quiet --upgrade pip
    pip_install "$VENV" --quiet "maturin>=1.9.4,<2" "numpy>=1.21"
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
    write_file "$cmd" 755 <<EOF
#!/usr/bin/env bash
# Written by installer/linux/install.sh; re-run it to regenerate.
export FOGCHESS_DATA_DIR=$(printf '%q' "$PREFIX")
export FOGCHESS_REPO=$(printf '%q' "$REPO")
exec $(printf '%q' "$VENV/bin/python") -m fogchess.play --models $(printf '%q' "$MODELS") "\$@"
EOF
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
    [[ $UPDATE == 1 ]] && git_update "$REPO"
    ensure_rust
    pick_python
    ensure_venv "$PYTHON" "$VENV" "$FRESH"
    install_deps
    build_and_install "$REPO" "$VENV"
    copy_models "$REPO" "$MODELS"
    smoke_test "$VENV"
    write_launchers
    say "Done. Start it with:  $BIN_DIR/fogchess-play   (or from your desktop's menu)"
    info "Remove it with installer/linux/uninstall.sh"
}

if [[ ${FOGCHESS_INSTALLER_LIB:-0} != 1 ]]; then
    main "$@"
fi

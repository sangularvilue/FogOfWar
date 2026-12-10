#!/usr/bin/env bash
# Fog of War Chess: macOS installer.
#
#   ./installer/macos/install.sh            # interactive
#   ./installer/macos/install.sh --yes      # accept every default
#   ./installer/macos/install.sh --update   # pull, rebuild, refresh (also: update.sh)
#
# The app updates itself with `install.sh --update --no-pull --yes <the
# options recorded in <prefix>/install.json>` (python/fogchess/play/updater.py).
#
# What it does, step by step (each step is skipped when already done, so it
# is safe to run again):
#   1. checks macOS, the CPU (Apple silicon or Intel) and the Xcode Command
#      Line Tools (the C linker Rust needs);
#   2. finds Rust (offers to install it with rustup) and Python >= 3.9;
#   3. creates a virtual environment in
#      ~/Library/Application Support/FogOfWarChess/venv and installs maturin,
#      NumPy, pywebview (native window) and PyTorch (neural networks; skip
#      with --no-nn);
#   4. builds the engine with `maturin build --release` and tests the wheel,
#      then installs it (nothing in the venv is replaced before the new
#      build works, so a failed update leaves the old installation working);
#   5. copies the trained networks (models/*/best.pt, runs/train/*/best.pt) to .../models;
#   6. creates ~/Applications/Fog of War Chess.app, a tiny bundle whose
#      executable is a shell script that becomes (exec) the venv's Python;
#   7. records the checkout, these options and the commit in <prefix>/install.json.
#
# Nothing is installed outside those folders (plus ~/.cargo and ~/.rustup if
# you let it install Rust). installer/macos/uninstall.sh removes it all.
#
# Runs with macOS's own /bin/bash 3.2, so it avoids bash 4 features.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd "$HERE/../.." && pwd -P)
# shellcheck source-path=SCRIPTDIR source=../common.sh
. "$HERE/../common.sh"

APP_NAME="Fog of War Chess"
BUNDLE_ID="local.fogofwarchess.play"
MIN_MACOS="11.0"
EXECUTABLE="fogchess"

PREFIX="$HOME/Library/Application Support/FogOfWarChess"
APP_DIR="$HOME/Applications"
LOG_DIR="$HOME/Library/Logs/FogOfWarChess"
WITH_NN=1
UPDATE=0
NO_PULL=0
FRESH=''
PYTHON_ARG=''

usage() {
    cat <<EOF
Usage: installer/macos/install.sh [options]

Builds Fog of War Chess from this checkout and installs it as
"$APP_DIR/$APP_NAME.app".

Options:
  --yes, -y        do not ask; accept every default (installs Rust if missing)
  --no-nn          skip PyTorch (no neural-network opponents; saves ~1 GB)
  --prefix DIR     where the venv, models and preferences go
                   (default: ~/Library/Application Support/FogOfWarChess)
  --app-dir DIR    where to put the .app (default: ~/Applications)
  --python PATH    use this Python (3.9 or newer) for the venv
  --update         pull the latest changes first (git pull --ff-only), then
                   rebuild and refresh everything; same as update.sh
  --no-pull        with --update: do not pull (the app's updater uses this;
                   it has already brought the checkout up to date)
  --fresh          delete and recreate the virtual environment
  --dry-run        print what would be done without changing anything
  --help, -h       show this help
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -y | --yes) FOG_YES=1 ;;
            --no-nn) WITH_NN=0 ;;
            --prefix) [[ $# -ge 2 ]] || die "--prefix needs a directory"; PREFIX=$2; shift ;;
            --prefix=*) PREFIX=${1#*=} ;;
            --app-dir) [[ $# -ge 2 ]] || die "--app-dir needs a directory"; APP_DIR=$2; shift ;;
            --app-dir=*) APP_DIR=${1#*=} ;;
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
    # Absolute paths: the launcher script hard-codes them.
    case $PREFIX in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
    case $APP_DIR in /*) ;; *) APP_DIR="$PWD/$APP_DIR" ;; esac
    check_prefix "$PREFIX"
    VENV="$PREFIX/venv"
    MODELS="$PREFIX/models"
    APP="$APP_DIR/$APP_NAME.app"
    # What the app's updater passes to this script again (see install.json).
    RECORD_ARGS=(--prefix "$PREFIX" --app-dir "$APP_DIR")
    [[ $WITH_NN == 1 ]] || RECORD_ARGS+=(--no-nn)
}

# ------------------------------------------------------------- checks ----

# Sets ARCH to arm64 or x86_64.
check_macos() {
    if [[ $(uname -s) != Darwin ]]; then
        if [[ $FOG_DRY_RUN == 1 ]]; then
            warn "This is not macOS; continuing only because of --dry-run."
            ARCH=arm64
            return 0
        fi
        die "This installer is for macOS. On Linux use installer/linux/install.sh."
    fi
    local version
    version=$(sw_vers -productVersion 2>/dev/null || echo '?')
    ARCH=$(uname -m)
    # A Terminal running under Rosetta reports x86_64 on an Apple-silicon Mac;
    # everything built from it would be Intel code (and PyTorch has no recent
    # Intel macOS builds), so stop and explain.
    if [[ $(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0) == 1 ]]; then
        warn "This shell runs under Rosetta (as Intel x86_64) on an Apple-silicon Mac."
        info "Open Terminal without Rosetta (Finder > Applications > Utilities > Terminal >"
        info "Get Info > untick 'Open using Rosetta'), or run: arch -arm64 /bin/bash $0"
        ask "Continue with an Intel build anyway?" n || exit 1
    fi
    case $ARCH in
        arm64) ok "macOS $version on Apple silicon" ;;
        x86_64) ok "macOS $version on Intel"
                info "note: recent PyTorch releases have no Intel-Mac builds; --no-nn may be needed." ;;
        *) die "Unsupported CPU architecture: $ARCH" ;;
    esac
}

check_clt() {
    [[ $FOG_DRY_RUN == 1 && $(uname -s) != Darwin ]] && return 0
    # Rust links with Apple's linker; Python's /usr/bin/python3 is a stub
    # that also needs the Command Line Tools.
    if ! xcode-select -p >/dev/null 2>&1; then
        say "The Xcode Command Line Tools are not installed."
        info "Run this, click Install in the dialog, wait for it to finish,"
        info "then start this installer again:"
        info ""
        info "    xcode-select --install"
        info ""
        exit 1
    fi
    ok "Command Line Tools in $(xcode-select -p)"
}

pick_python() {
    say "Python"
    local want=$ARCH
    [[ $FOG_DRY_RUN == 1 && $(uname -s) != Darwin ]] && want=''
    if [[ -n $PYTHON_ARG ]]; then
        find_python "$want" "$PYTHON_ARG" || die "$PYTHON_ARG cannot be used (see above)."
    # Homebrew (Apple silicon, then Intel), python.org, whatever is on PATH,
    # then Apple's 3.9 from the Command Line Tools (fine, just older).
    elif ! find_python "$want" \
            /opt/homebrew/bin/python3 \
            /usr/local/bin/python3 \
            /Library/Frameworks/Python.framework/Versions/Current/bin/python3 \
            python3 \
            /usr/bin/python3; then
        die "No usable Python 3.9+ found. Install one with 'brew install python' or from
       https://www.python.org/downloads/macos/ and run this script again."
    fi
    ok "Python $PYTHON_VERSION: $PYTHON"
    [[ -z $PYTHON_ARG ]] || RECORD_ARGS+=(--python "$PYTHON")
    case $PYTHON_VERSION in
        3.9.*) info "note: Python 3.9 works, but newer PyTorch releases need 3.10+; 'brew install python' gives you one." ;;
    esac
}

# ------------------------------------------------------- dependencies ----

# The rest of the packages; maturin and NumPy come first (ensure_build_deps).
install_deps() {
    say "Python packages"
    pip_install "$VENV" --quiet --upgrade pip || warn "Could not upgrade pip (offline?); going on with the one there is."
    # Native window (WKWebView via PyObjC). Without it the GUI opens in the
    # default browser instead, so a failure here is not fatal.
    if venv_has "$VENV" webview; then
        ok "pywebview"
    elif ! pip_install "$VENV" --quiet "pywebview>=5"; then
        warn "pywebview could not be installed; the game will open in your web browser."
    fi
    if [[ $WITH_NN == 0 ]]; then
        info "PyTorch skipped (--no-nn): only the engines will be offered as opponents."
    elif venv_has "$VENV" torch; then
        ok "PyTorch $("$VENV/bin/python" -c 'import torch; print(torch.__version__)')"
    else
        info "Installing PyTorch (about 1 GB on disk; the networks run on the GPU via Metal/MPS)."
        if ! pip_install "$VENV" --quiet "torch>=2.1"; then
            warn "PyTorch could not be installed; neural-network opponents will be hidden."
            info "Try again later with: \"$VENV/bin/python\" -m pip install torch"
        fi
    fi
}

# -------------------------------------------------------- app bundle ----

# write_info_plist APP VERSION
write_info_plist() {
    local app=$1 version=$2
    write_file "$app/Contents/Info.plist" 644 <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleDisplayName</key>
	<string>$APP_NAME</string>
	<key>CFBundleExecutable</key>
	<string>$EXECUTABLE</string>
	<key>CFBundleIconFile</key>
	<string>AppIcon</string>
	<key>CFBundleIdentifier</key>
	<string>$BUNDLE_ID</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>$APP_NAME</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleShortVersionString</key>
	<string>$version</string>
	<key>CFBundleVersion</key>
	<string>$version</string>
	<key>LSApplicationCategoryType</key>
	<string>public.app-category.board-games</string>
	<key>LSMinimumSystemVersion</key>
	<string>$MIN_MACOS</string>
	<key>NSHighResolutionCapable</key>
	<true/>
	<key>NSSupportsAutomaticGraphicsSwitching</key>
	<true/>
</dict>
</plist>
EOF
}

# write_launcher APP: Contents/MacOS/fogchess, the bundle's executable. It
# replaces itself (exec) with the venv's Python running the GUI, so the app's
# process is the game itself (one Dock icon; quitting the window ends it).
# After an update the app restarts by executing itself again in the same
# process (fogchess.play.app). An update rewrites this file while the app
# runs: write_file puts a new file in its place (mv), and the script is one
# { ...; exit; } block in any case.
write_launcher() {
    local app=$1
    {
        cat <<EOF
#!/bin/bash
# Launcher for "$APP_NAME", written by installer/macos/install.sh.
# Re-run the installer to regenerate it; edits here are overwritten.
#
# Becomes (exec) the venv's Python running the app. After an update the app
# restarts by executing itself again, in this same process.
{
set -u
EOF
        printf 'PREFIX=%q\n' "$PREFIX"
        printf 'REPO=%q\n' "$REPO"
        printf 'APP_NAME=%q\n' "$APP_NAME"
        cat <<'EOF'
LOG_DIR="$HOME/Library/Logs/FogOfWarChess"
HERE=$(cd "$(dirname "$0")" && pwd -P)
ICON="$HERE/../Resources/AppIcon.icns"
PY="$PREFIX/venv/bin/python"

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/fogchess-play.log"
[ -f "$LOG" ] && mv -f "$LOG" "$LOG.1"   # keep the previous run's log

if [ ! -x "$PY" ]; then
    /usr/bin/osascript -e "display alert \"$APP_NAME\" message \"Its Python environment is missing. Run installer/macos/install.sh again.\"" >/dev/null 2>&1
    exit 1
fi

export FOGCHESS_DATA_DIR="$PREFIX"   # models, preferences, install.json
export FOGCHESS_REPO="$REPO"         # the checkout: runs/train/*/best.pt, updates
export PYTORCH_ENABLE_MPS_FALLBACK=1 # ops missing on Metal fall back to the CPU
cd "$HOME" || exit 1

# Older macOS versions pass a -psn_... argument to apps; drop it. Anything
# else is passed on, e.g. open -a "Fog of War Chess" --args --browser
args=()
for a in "$@"; do
    case $a in -psn_*) ;; *) args+=("$a") ;; esac
done

exec "$PY" -m fogchess.play --models "$PREFIX/models" --app-icon "$ICON" ${args[@]+"${args[@]}"} >>"$LOG" 2>&1
exit
}
EOF
    } | write_file "$app/Contents/MacOS/$EXECUTABLE" 755
}

# make_icon APP: renders the icon with make_icon.py, scales it with sips and
# packs it with iconutil. Returns 1 on any failure (the caller only warns:
# the app works without an icon).
make_icon() {
    local app=$1 tmp size scale px name
    [[ $FOG_DRY_RUN == 1 ]] && { info "[dry-run] render AppIcon.icns with make_icon.py + sips + iconutil"; return 0; }
    command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1 || return 1
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/fogchess-icon.XXXXXX") || return 1
    mkdir -p "$tmp/AppIcon.iconset" || return 1
    "$VENV/bin/python" "$HERE/make_icon.py" --png "$tmp/icon_1024.png" --size 1024 || { rm -rf "$tmp"; return 1; }
    for size in 16 32 128 256 512; do
        for scale in 1 2; do
            px=$((size * scale))
            name="icon_${size}x${size}"
            [[ $scale == 2 ]] && name="${name}@2x"
            sips -z "$px" "$px" "$tmp/icon_1024.png" --out "$tmp/AppIcon.iconset/$name.png" >/dev/null 2>&1 \
                || { rm -rf "$tmp"; return 1; }
        done
    done
    iconutil -c icns "$tmp/AppIcon.iconset" -o "$app/Contents/Resources/AppIcon.icns" || { rm -rf "$tmp"; return 1; }
    rm -rf "$tmp"
}

# make_app_bundle APP VERSION
make_app_bundle() {
    local app=$1 version=$2
    say "Creating $app"
    run mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
    write_info_plist "$app" "$version"
    write_launcher "$app"
    if ! make_icon "$app"; then
        warn "Could not make the app icon (the app works without it)."
    fi
    [[ $FOG_DRY_RUN == 1 ]] && return 0
    # Tell Finder/Launchpad/Spotlight about the (new) bundle and icon.
    touch "$app"
    local lsregister=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
    [[ -x $lsregister ]] && "$lsregister" -f "$app" >/dev/null 2>&1 || true
    ok "$app"
}

# --------------------------------------------------------------- main ----

main() {
    parse_args "$@"
    say "Fog of War Chess installer"
    info "source:  $REPO"
    info "install: $PREFIX"
    info "app:     $APP"
    [[ $FOG_DRY_RUN == 1 ]] && info "(dry run: nothing will be changed)"
    [[ -f $REPO/crates/fow-py/Cargo.toml ]] || die "$REPO does not look like the fogchess checkout."

    check_macos
    check_clt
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
    make_app_bundle "$APP" "$(installed_version "$VENV")"
    run mkdir -p "$LOG_DIR"
    write_install_record "$PREFIX" "$VENV" "$REPO" macos "${RECORD_ARGS[@]}"

    local run_cmd
    run_cmd=$(printf '%q' "$VENV/bin/fogchess-play")
    if [[ $PREFIX != "$HOME/Library/Application Support/FogOfWarChess" ]]; then
        run_cmd="FOGCHESS_DATA_DIR=$(printf '%q' "$PREFIX") $run_cmd"
    fi
    say "Done."
    cat <<EOF

    Start it from Launchpad or Finder ($APP), or with:

        open "$APP"

    Or from a terminal (Ctrl-C stops it; --browser uses your web browser):

        $run_cmd

    Logs:      $LOG_DIR/fogchess-play.log  (updates: update.log)
    Networks:  $MODELS  (put more .pt files here, one folder each)
    Updates:   the app installs new versions of the stable branch by itself
               (Updates panel; or: $run_cmd --update)
    Remove:    installer/macos/uninstall.sh

EOF
}

# Library mode, for the tests: FOGCHESS_INSTALLER_LIB=1 . install.sh only
# defines the functions.
if [[ ${FOGCHESS_INSTALLER_LIB:-0} != 1 ]]; then
    main "$@"
fi

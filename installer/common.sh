# shellcheck shell=bash
# Helpers shared by installer/macos/*.sh and installer/linux/*.sh.
#
# Sourced, never run. Written for bash 3.2 (macOS's /bin/bash): no
# associative arrays, no ${var,,}, no mapfile, and empty arrays are expanded
# as ${a[@]+"${a[@]}"} because `set -u` rejects "${a[@]}" there.
#
# Globals the callers set: FOG_YES (1 = answer every question with its
# default "yes"), FOG_DRY_RUN (1 = only print what would change).

FOG_YES=${FOG_YES:-0}
FOG_DRY_RUN=${FOG_DRY_RUN:-0}

if [[ -t 1 && -z ${NO_COLOR:-} ]]; then
    C_BOLD=$'\033[1m' C_DIM=$'\033[2m' C_RED=$'\033[31m' C_GREEN=$'\033[32m'
    C_YELLOW=$'\033[33m' C_BLUE=$'\033[34m' C_OFF=$'\033[0m'
else
    C_BOLD='' C_DIM='' C_RED='' C_GREEN='' C_YELLOW='' C_BLUE='' C_OFF=''
fi

say()  { printf '%s==>%s %s%s%s\n' "$C_BLUE" "$C_OFF" "$C_BOLD" "$*" "$C_OFF"; }
info() { printf '    %s\n' "$*"; }
ok()   { printf '%s ok%s %s\n' "$C_GREEN" "$C_OFF" "$*"; }
warn() { printf '%s!! %s%s\n' "$C_YELLOW" "$*" "$C_OFF" >&2; }
die()  { printf '%serror:%s %s\n' "$C_RED" "$C_OFF" "$*" >&2; exit 1; }

# ask "Question?" [y|n]: returns 0 for yes. --yes and a missing terminal
# (e.g. piped input) take the default.
ask() {
    local question=$1 default=${2:-y} hint reply
    if [[ $default == y ]]; then hint='[Y/n]'; else hint='[y/N]'; fi
    if [[ $FOG_YES == 1 ]]; then
        info "$question $hint ${default} (--yes)"
        [[ $default == y ]]
        return
    fi
    if [[ ! -t 0 ]]; then
        info "$question $hint ${default} (no terminal to ask)"
        [[ $default == y ]]
        return
    fi
    read -r -p "    $question $hint " reply || reply=''
    reply=${reply:-$default}
    case $reply in
        [Yy]*) return 0 ;;
        *) return 1 ;;
    esac
}

# Prints a command the way you could paste it into a shell.
quote_cmd() {
    local out='' arg
    for arg in "$@"; do out+="$(printf '%q' "$arg") "; done
    printf '%s' "${out% }"
}

# run CMD...: runs it, or only prints it with --dry-run.
run() {
    if [[ $FOG_DRY_RUN == 1 ]]; then
        printf '    %s[dry-run]%s %s\n' "$C_DIM" "$C_OFF" "$(quote_cmd "$@")"
        return 0
    fi
    printf '    %s$ %s%s\n' "$C_DIM" "$(quote_cmd "$@")" "$C_OFF"
    "$@"
}

# run_in DIR CMD...: like run, in DIR.
run_in() {
    local dir=$1
    shift
    if [[ $FOG_DRY_RUN == 1 ]]; then
        printf '    %s[dry-run]%s (cd %s && %s)\n' "$C_DIM" "$C_OFF" "$(printf '%q' "$dir")" "$(quote_cmd "$@")"
        return 0
    fi
    printf '    %s$ (cd %s && %s)%s\n' "$C_DIM" "$(printf '%q' "$dir")" "$(quote_cmd "$@")" "$C_OFF"
    (cd "$dir" && "$@")
}

# write_file PATH MODE: writes stdin to PATH (atomically, via a temp file).
write_file() {
    local path=$1 mode=$2 tmp
    if [[ $FOG_DRY_RUN == 1 ]]; then
        printf '    %s[dry-run]%s write %s\n' "$C_DIM" "$C_OFF" "$path"
        cat >/dev/null
        return 0
    fi
    mkdir -p "$(dirname "$path")"
    tmp="$path.tmp.$$"
    cat >"$tmp"
    chmod "$mode" "$tmp"
    mv -f "$tmp" "$path"
}

# ---------------------------------------------------------------- Python ----

# python_check PY [ARCH]: prints "VERSION MACHINE" and returns 0 when PY is a
# CPython >= 3.9 with venv + ensurepip (Debian splits those out) and, if
# ARCH is given, built for ARCH. Prints the reason and returns 1 otherwise.
python_check() {
    local py=$1 want_arch=${2:-} out version machine rc=0
    if [[ $py != */* ]]; then
        py=$(command -v "$py" 2>/dev/null) || { echo "not found"; return 1; }
    fi
    [[ -x $py ]] || { echo "not found"; return 1; }
    out=$("$py" -c 'import sys, platform
print("%d.%d.%d %s" % (sys.version_info[:3] + (platform.machine(),)))
if sys.version_info < (3, 9): sys.exit(3)
import venv, ensurepip' 2>/dev/null) || rc=$?
    case $rc in
        0) ;;
        3) echo "Python ${out% *} is too old (need 3.9 or newer)"; return 1 ;;
        *) echo "cannot create virtual environments (no venv/ensurepip module)"; return 1 ;;
    esac
    version=${out% *}
    machine=${out#* }
    if [[ -n $want_arch && $machine != "$want_arch" ]]; then
        echo "Python $version is built for $machine, not $want_arch"
        return 1
    fi
    echo "$version $machine"
}

# find_python ARCH CANDIDATE...: sets PYTHON (and PYTHON_VERSION) to the
# first usable candidate, explaining why the others were skipped.
find_python() {
    local want_arch=$1 cand path why seen=' '
    shift
    for cand in "$@"; do
        [[ -n $cand ]] || continue
        path=$cand
        if [[ $cand != */* ]]; then path=$(command -v "$cand" 2>/dev/null) || continue; fi
        [[ -x $path ]] || continue
        case $seen in *" $path "*) continue ;; esac
        seen+="$path "
        if why=$(python_check "$path" "$want_arch"); then
            # shellcheck disable=SC2034  # read by the callers
            PYTHON=$path PYTHON_VERSION=${why% *}
            return 0
        fi
        info "skipping $path: $why"
    done
    return 1
}

# ensure_venv PYTHON VENV [fresh]: creates the virtual environment unless a
# working one is there (a Homebrew Python upgrade can break an old one; it is
# then recreated). "fresh" deletes it first.
ensure_venv() {
    local py=$1 venv=$2 fresh=${3:-}
    if [[ $fresh == fresh && -e $venv ]]; then
        say "Removing the old virtual environment (--fresh)"
        run rm -rf "$venv"
    elif [[ -e $venv ]]; then
        if "$venv/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 9))' >/dev/null 2>&1; then
            ok "virtual environment $venv ($("$venv/bin/python" -c 'import platform; print(platform.python_version())'))"
            return 0
        fi
        warn "The virtual environment in $venv is broken (was its Python upgraded or removed?); recreating it."
        run rm -rf "$venv"
    fi
    say "Creating a virtual environment in $venv"
    run mkdir -p "$(dirname "$venv")"
    run "$py" -m venv "$venv"
}

# pip_install VENV ARGS...: pip install into the venv.
pip_install() {
    local venv=$1
    shift
    run "$venv/bin/python" -m pip install --disable-pip-version-check "$@"
}

# venv_has VENV MODULE: true when the module imports in the venv.
venv_has() {
    [[ -x $1/bin/python ]] && "$1/bin/python" -c "import $2" >/dev/null 2>&1
}

# ------------------------------------------------------------------ Rust ----

# ensure_rust: puts cargo on PATH; offers to install it with rustup.
ensure_rust() {
    # rustup installs into ~/.cargo and edits the shell profile, which this
    # (non-login) shell has not read: source its env file directly.
    if [[ -f $HOME/.cargo/env ]]; then
        # shellcheck source=/dev/null
        . "$HOME/.cargo/env"
    fi
    if command -v cargo >/dev/null 2>&1; then
        ok "$(cargo --version)"
        return 0
    fi
    say "Rust is needed to build the engine (it is not installed)."
    info "The official installer (https://rustup.rs) puts it in ~/.cargo and ~/.rustup;"
    info "'rustup self uninstall' removes it again."
    if ! ask "Install Rust now?" y; then
        die "Install Rust from https://rustup.rs and run this script again."
    fi
    command -v curl >/dev/null 2>&1 || die "curl is needed to download rustup."
    if [[ $FOG_DRY_RUN == 1 ]]; then
        run sh -c "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"
        return 0
    fi
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal \
        || die "The Rust installation failed (see above)."
    # shellcheck source=/dev/null
    . "$HOME/.cargo/env"
    command -v cargo >/dev/null 2>&1 || die "cargo is still not on PATH after installing Rust."
    ok "$(cargo --version)"
}

# --------------------------------------------------------------- fogchess ----

# An update must never leave a broken installation behind, so the order is:
#   ensure_build_deps  maturin + NumPy, only installed when missing;
#   build_wheel        build the new wheel into a temp dir (nothing replaced);
#   test_wheel         import the new wheel from an unpacked copy, before it is
#                      installed (catches a build that does not load);
#   install_wheel      only then replace the installed package; if the
#                      installed copy then fails its check, go back to the
#                      previous wheel (kept in <prefix>/wheels).

# ensure_build_deps VENV: maturin (build tool) and NumPy (the package's only
# runtime dependency, needed by test_wheel). pip leaves them alone when a
# suitable version is installed.
ensure_build_deps() {
    pip_install "$1" --quiet "maturin>=1.9.4,<2" "numpy>=1.21"
}

# build_wheel REPO VENV: builds the fogchess wheel (Rust engine + Python
# package) with maturin into a new temp dir. Sets WHEEL (its path) and
# WHEEL_DIR (remove it when done).
build_wheel() {
    local repo=$1 venv=$2 w
    say "Building the engine (cargo, release mode; the first build takes a few minutes)"
    if [[ $FOG_DRY_RUN == 1 ]]; then
        WHEEL_DIR='<temp dir>' WHEEL='<temp dir>/fogchess-<version>.whl'
        run_in "$repo" "$venv/bin/maturin" build --release --out "$WHEEL_DIR" --interpreter "$venv/bin/python"
        return 0
    fi
    WHEEL_DIR=$(mktemp -d "${TMPDIR:-/tmp}/fogchess-wheel.XXXXXX")
    if ! run_in "$repo" "$venv/bin/maturin" build --release --out "$WHEEL_DIR" --interpreter "$venv/bin/python"; then
        rm -rf "$WHEEL_DIR"
        die "The build failed (see above); nothing was changed. An outdated Rust can cause this: run 'rustup update' and try again."
    fi
    WHEEL=''
    for w in "$WHEEL_DIR"/fogchess-*.whl; do
        if [[ -f $w ]]; then WHEEL=$w; fi
    done
    [[ -n $WHEEL ]] || { rm -rf "$WHEEL_DIR"; die "maturin did not produce a wheel"; }
    ok "built $(basename "$WHEEL")"
}

# smoke_check VENV [DIR]: imports the package (from DIR first, if given) in
# the venv's Python from a neutral directory and lists the opponents the GUI
# will offer. Returns non-zero if that fails.
smoke_check() {
    local venv=$1 dir=${2:-}
    (cd / && PYTHONPATH=$dir "$venv/bin/python" - "$dir" <<'PY')
import os, sys
import fogchess
if sys.argv[1]:  # testing an unpacked wheel: make sure that is what got imported
    assert os.path.realpath(fogchess.__file__).startswith(os.path.realpath(sys.argv[1])), fogchess.__file__
import fogchess.play.server, fogchess.play.updater  # the GUI and its updater import
from fogchess.play.opponents import torch_available
names = fogchess.engine_names()
print("    engines:", ", ".join(names))
if torch_available():
    import torch
    mps = getattr(torch.backends, "mps", None)
    dev = "mps" if mps is not None and mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("    PyTorch %s (networks run on %s)" % (torch.__version__, dev))
else:
    print("    PyTorch not installed: neural-network opponents are hidden")
PY
}

# test_wheel VENV WHEEL: checks the new wheel before it is installed.
test_wheel() {
    local venv=$1 wheel=$2 dir
    say "Testing the new build before installing it"
    [[ $FOG_DRY_RUN == 1 ]] && { info "[dry-run] import $wheel from an unpacked copy"; return 0; }
    dir=$(mktemp -d "${TMPDIR:-/tmp}/fogchess-test.XXXXXX")
    if ! "$venv/bin/python" -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$wheel" "$dir"; then
        rm -rf "$dir"
        die "Could not unpack $wheel; nothing was changed."
    fi
    if ! smoke_check "$venv" "$dir"; then
        rm -rf "$dir"
        die "The new build does not work (see above); the installed version was not changed."
    fi
    rm -rf "$dir"
}

# install_wheel VENV WHEEL KEEP_DIR: installs the wheel, checks the installed
# copy and keeps the wheel in KEEP_DIR (for the next update to go back to);
# on failure reinstalls the wheel kept from the previous install, if any.
install_wheel() {
    local venv=$1 wheel=$2 keep=$3 prev='' w
    for w in "$keep"/fogchess-*.whl; do
        if [[ -f $w ]]; then prev=$w; fi
    done
    say "Installing $(basename "$wheel")"
    # --force-reinstall: the version number does not change between rebuilds.
    if ! pip_install "$venv" --quiet --force-reinstall --no-deps "$wheel"; then
        restore_wheel "$venv" "$prev"
        die "pip could not install $wheel"
    fi
    [[ $FOG_DRY_RUN == 1 ]] && return 0
    say "Checking the installation"
    if ! smoke_check "$venv"; then
        restore_wheel "$venv" "$prev"
        die "The installed package does not work (see above)."
    fi
    mkdir -p "$keep"
    for w in "$keep"/fogchess-*.whl; do
        if [[ -f $w ]]; then rm -f "$w"; fi
    done
    cp -p "$wheel" "$keep/" || warn "could not keep a copy of $(basename "$wheel") in $keep"
}

# restore_wheel VENV WHEEL: goes back to the previously installed wheel.
restore_wheel() {
    [[ -n $2 && $FOG_DRY_RUN != 1 ]] || return 0
    warn "Going back to the previous version ($(basename "$2"))."
    pip_install "$1" --quiet --force-reinstall --no-deps "$2" || warn "That failed too; run the installer again."
}

# take_update_lock PREFIX [PYTHON]: holds PREFIX/update.lock until the
# installer exits, so it never runs at the same time as the app's updater or
# another installer. (The app's updater holds the lock itself while its
# installer runs, and says so with FOGCHESS_UPDATE_LOCKED=1.) The lock is an
# flock on this shell's fd 9; Python takes it because macOS has no flock(1),
# and it stays held after Python exits because it belongs to the open file.
take_update_lock() {
    local prefix=$1 py=${2:-} rc=0
    [[ $FOG_DRY_RUN == 1 || ${FOGCHESS_UPDATE_LOCKED:-0} == 1 ]] && return 0
    [[ -n $py ]] || py=$(command -v python3 || true)
    if [[ -z $py ]]; then
        warn "No python3 to take $prefix/update.lock with; going on without it."
        return 0
    fi
    mkdir -p "$prefix" || die "Cannot create $prefix."
    exec 9>>"$prefix/update.lock" || die "Cannot open $prefix/update.lock."
    "$py" -c '
import fcntl, sys
try:
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(3)
' || rc=$?
    case $rc in
        0) ;;
        3) die "Fog of War Chess is installing an update right now (see update.log in its logs folder). Run this again when it is done." ;;
        *) warn "Could not lock $prefix/update.lock; going on without it." ;;
    esac
}

# write_install_record PREFIX VENV REPO PLATFORM ARG...: <prefix>/install.json
# for the app's updater: the checkout, the installer options to reuse (ARG...)
# and the commit that was built.
write_install_record() {
    local prefix=$1 venv=$2 repo=$3 platform=$4 commit='' dirty=false
    shift 4
    if command -v git >/dev/null 2>&1 && commit=$(git -C "$repo" rev-parse --verify --quiet 'HEAD^{commit}' 2>/dev/null); then
        [[ -z $(GIT_OPTIONAL_LOCKS=0 git -C "$repo" status --porcelain 2>/dev/null) ]] || dirty=true
    else
        commit=''
    fi
    if [[ $FOG_DRY_RUN == 1 ]]; then
        printf '    %s[dry-run]%s write %s\n' "$C_DIM" "$C_OFF" "$prefix/install.json"
        return 0
    fi
    "$venv/bin/python" - "$prefix/install.json" "$repo" "$platform" "$commit" "$dirty" "$(installed_version "$venv")" "$@" <<'PY' \
        || warn "Could not write $prefix/install.json; the app cannot update itself."
import json, os, sys, time
path, repo, platform, commit, dirty, version = sys.argv[1:7]
record = {
    "schema": 1,
    "platform": platform,
    "repo": repo,
    "args": sys.argv[7:],
    "commit": commit or None,
    "dirty": dirty == "true",
    "version": version,
    "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
tmp = path + ".tmp"
with open(tmp, "w") as f:
    json.dump(record, f, indent=1)
    f.write("\n")
os.replace(tmp, path)
PY
    ok "$prefix/install.json (for the app's updater)"
}

# copy_models REPO MODELS_DIR: copies every trained network of the checkout
# (models/<name>/best.pt shipped in the repo and runs/train/<run>/best.pt plus its summary.json/model.json, which give the
# GUI a description) into MODELS_DIR/<run>/. Unchanged files are skipped.
copy_models() {
    local repo=$1 dest=$2 src dir name f copied=0 same=0
    say "Neural networks"
    for src in "$repo"/models/*/best.pt "$repo"/runs/train/*/best.pt; do
        [[ -f $src ]] || continue
        dir=$(dirname "$src")
        name=$(basename "$dir")
        for f in best.pt summary.json model.json; do
            [[ -f $dir/$f ]] || continue
            if [[ -f $dest/$name/$f ]] && cmp -s "$dir/$f" "$dest/$name/$f"; then
                same=$((same + 1))
                continue
            fi
            [[ -d $dest/$name ]] || run mkdir -p "$dest/$name"
            run cp -p "$dir/$f" "$dest/$name/$f"
            copied=$((copied + 1))
        done
        [[ -f $dir/summary.json ]] || info "note: $name has no summary.json (still training?); copied best.pt only"
    done
    if [[ $copied == 0 && $same == 0 ]]; then
        info "No trained networks in $repo/models/*/best.pt or $repo/runs/train/*/best.pt."
        info "To play against one later, put its .pt file (plus summary.json, if you have"
        info "it) in a folder of its own under $dest."
    else
        ok "networks in $dest ($copied file(s) copied, $same unchanged)"
    fi
}

# installed_version VENV: the installed fogchess version (or "0.0.0").
installed_version() {
    local v=''
    if [[ -x $1/bin/python ]]; then
        v=$("$1/bin/python" -c 'import importlib.metadata as m; print(m.version("fogchess"))' 2>/dev/null) || v=''
    fi
    echo "${v:-0.0.0}"
}

# git_update REPO: offers to fast-forward the checkout (install.sh --update,
# unless --no-pull: the app's updater has then already done that).
git_update() {
    local repo=$1
    if ! command -v git >/dev/null 2>&1 || ! git -C "$repo" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        info "$repo is not a git checkout; rebuilding what is there."
        return 0
    fi
    if ! git -C "$repo" rev-parse --abbrev-ref '@{upstream}' >/dev/null 2>&1; then
        info "The current branch has no upstream; rebuilding the checkout as it is."
        return 0
    fi
    say "Updating the source checkout"
    if ask "Pull the latest changes (git pull --ff-only)?" y; then
        run git -C "$repo" pull --ff-only || warn "git pull failed; rebuilding the checkout as it is."
    fi
}

# remove PATH...: rm -rf, refusing anything that looks like a mistake: a
# relative path, one with "..", / or a direct child of it, your home folder.
remove() {
    local p
    for p in "$@"; do
        while [[ $p == *//* ]]; do p=${p//\/\//\/}; done
        p=${p%/}
        case $p in
            *..*) die "refusing to remove '$p'" ;;
            /*/*) ;;
            *) die "refusing to remove '$p'" ;;
        esac
        [[ $p != "${HOME%/}" ]] || die "refusing to remove your home folder"
        if [[ -e $p || -L $p ]]; then
            run rm -rf "$p"
        fi
    done
}

# check_prefix DIR: the --prefix must be a folder of its own, not / or home.
check_prefix() {
    local p=$1
    while [[ $p == *//* ]]; do p=${p//\/\//\/}; done
    p=${p%/}
    case $p in
        *..* | '' | "${HOME%/}") die "--prefix $1 is not a good place; use a folder of its own." ;;
        /*/*) ;;
        *) die "--prefix $1 is not a good place; use a folder of its own." ;;
    esac
}

# remove_dir_if_empty DIR
remove_dir_if_empty() {
    if [[ -d $1 ]] && [[ -z $(ls -A "$1" 2>/dev/null) ]]; then
        run rmdir "$1"
    fi
}

#!/usr/bin/env bash
# Fog of War Chess: update an existing installation.
#
#   ./installer/macos/update.sh [--yes] [other install.sh options]
#
# Pulls the latest changes (git pull --ff-only, after asking), rebuilds the
# engine, reinstalls the package, copies new networks and refreshes the app.
# Your preferences and networks stay. This is `install.sh --update`.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
exec "$HERE/install.sh" --update "$@"

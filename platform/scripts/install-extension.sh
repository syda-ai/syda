#!/usr/bin/env bash
# Install a Studio extension into this checkout before building.
#
#   platform/scripts/install-extension.sh path/to/extension [name]
#
# An extension folder holds backend/ (a Python package with register(studio))
# and/or frontend/ (extension.tsx, routes.ts and pages). They are copied to
# platform/backend/extensions/<name>/ and platform/frontend/app/extensions/<name>/,
# which git ignores. Rebuild the images afterwards. See platform/EXTENSIONS.md.
set -euo pipefail
source_dir=${1:?usage: install-extension.sh path/to/extension [name]}
source_dir=$(cd "$source_dir" && pwd)
name=${2:-$(basename "$source_dir")}
[[ "$name" =~ ^[a-z][a-z0-9_]{0,39}$ ]] || { echo "Extension name must be lowercase letters, digits or _ (got '$name')." >&2; exit 1; }
platform=$(cd "$(dirname "$0")/.." && pwd)
installed=0
for part in backend frontend; do
  target="$platform/$([ "$part" = backend ] && echo backend/extensions || echo frontend/app/extensions)/$name"
  rm -rf "$target"
  if [ -d "$source_dir/$part" ]; then
    mkdir -p "$target"
    cp -R "$source_dir/$part/." "$target/"
    installed=1
    echo "Installed $part of '$name' in ${target#"$platform"/}"
  fi
done
[ "$installed" = 1 ] || { echo "No backend/ or frontend/ folder in $source_dir" >&2; exit 1; }

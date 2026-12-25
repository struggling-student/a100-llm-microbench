#!/usr/bin/env bash
# Installs into this directory, without root. Safe to run again. scripts/slurm.sh calls it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

UV_VERSION=0.10.0

echo "== uv"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_NO_MODIFY_PATH=1 sh
fi
uv --version

echo "== Python 3.12 and vLLM (several GB)"
# The cache goes to the local disk, because the home directory is small and slow.
UV_CACHE_DIR=$(mktemp -d "/tmp/uv-$USER.XXXX")
export UV_CACHE_DIR UV_LINK_MODE=copy
trap 'rm -rf "$UV_CACHE_DIR"' EXIT
uv sync --frozen

echo "Installed."

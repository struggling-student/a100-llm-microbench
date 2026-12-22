#!/usr/bin/env bash
# Installs everything except the NVIDIA driver. Safe to run again.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

UV_VERSION=0.10.0
as_root() { if [[ $EUID -eq 0 ]]; then "$@"; else sudo "$@"; fi; }

echo "== System packages"
missing=()
for package in numactl ipmitool tmux curl ca-certificates; do
    status=$(dpkg-query -W -f='${Status}' "$package" 2>/dev/null || true)
    [[ $status == "install ok installed" ]] || missing+=("$package")
done
if ((${#missing[@]})); then
    echo "Installing: ${missing[*]}"
    as_root apt-get update -qq
    as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${missing[@]}"
else
    echo "Already there."
fi

echo "== uv"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_NO_MODIFY_PATH=1 sh
fi
uv --version

echo "== Python 3.12 and vLLM (several GB the first time)"
uv sync --frozen

echo
if ./bench doctor; then
    echo "Next: ./bench download --suite smoke && ./bench smoke"
else
    echo "Installed. The server is not ready yet: see the lines marked FAIL."
fi

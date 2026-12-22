#!/usr/bin/env bash
# Tests a clean Ubuntu 22.04 the way the server is used: a normal user with sudo, an Italian locale, no GPU.
#
#   docker run --rm -v "$PWD:/repo:ro" ubuntu:22.04 /repo/tests/ubuntu/test.sh
set -euo pipefail

check() {
    local name=$1
    shift
    if "$@"; then echo "PASS $name"; else echo "FAIL $name"; exit 1; fi
}

if [[ $EUID -eq 0 ]]; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        sudo locales git ca-certificates bsdutils procps >/dev/null 2>&1
    locale-gen it_IT.UTF-8 >/dev/null
    useradd -m -s /bin/bash tester
    echo 'tester ALL=(ALL) NOPASSWD: ALL' >/etc/sudoers.d/tester
    git config --system --add safe.directory '*'
    # A BMC that always answers 412 W. It is found through sudo's own PATH.
    printf '#!/bin/sh\necho "    Instantaneous power reading:                   412 Watts"\n' >/usr/local/bin/ipmitool
    chmod +x /usr/local/bin/ipmitool
    exec sudo -u tester -H env LANG=it_IT.UTF-8 LC_ALL=it_IT.UTF-8 bash "$0"
fi

cd ~
git clone -q /repo bench && cd bench

echo "== setup.sh, twice"
./setup.sh 2>&1 | tee /tmp/setup.log
check "setup ends without a GPU" grep -q "The server is not ready yet" /tmp/setup.log
./setup.sh >/tmp/setup2.log 2>&1
check "setup again installs nothing" grep -q "Already there" /tmp/setup2.log
if [[ $(uname -m) == x86_64 ]]; then # the CUDA wheels exist only there
    check "the real vLLM accepts every setting" .venv/bin/python tests/real_vllm/args.py
fi
check "setup leaves the clone clean" test -z "$(git status --porcelain)"

du -shc ~/.cache/uv ~/.local/share/uv .venv | sed 's/^/size: /' || true

echo "== the power sampler, through sudo"
rows() { grep -cE '^[0-9]+\.[0-9]+,412$' "$1" || true; }
printf -v comma '%.1f' 1,5 2>/dev/null || true
check "the locale really uses commas" test "${comma:-}" = 1,5
# shellcheck disable=SC2024 # the file belongs to the user on purpose, as in the benchmark
sleep 3 | sudo -n scripts/node_power.sh >/tmp/node.csv
check "about two readings per second, with a dot" test "$(rows /tmp/node.csv)" -ge 5
check "nothing but rows" test "$(grep -cvE '^([0-9]+\.[0-9]+,412|epoch,power_w)$' /tmp/node.csv)" = 0

# In a terminal sudo may run the script in a pseudo-terminal of its own. Kill the parent and see that it ends.
cat >/tmp/parent.py <<'P'
import sys, time
sys.path.insert(0, "src")
from pathlib import Path
from a100_llm_microbench.telemetry import NodePower
NodePower(Path("/tmp/node2.csv")).start()
time.sleep(60)
P
script -qec "timeout -s KILL 4 .venv/bin/python /tmp/parent.py" /dev/null >/dev/null 2>&1 || true
sleep 2
check "it measured inside a terminal" test "$(rows /tmp/node2.csv)" -ge 5
check "no sampler outlives a killed parent" test -z "$(pgrep -f '[n]ode_power.sh' || true)"

echo "== the commands of the README, with the fake engine"
./bench plan | tail -3
check "smoke" ./bench smoke --fake
timeout -s INT 20 ./bench run --fake || test $? = 124 || test $? = 130
check "nothing is left after Ctrl-C" test -z "$(pgrep -f '[n]ode_power.sh|[a]100_llm_microbench' || true)"
check "resume" ./bench run --fake --resume
check "pack" ./bench pack --fake
check "no home directory in the archive" bash -c 'mkdir /tmp/x && tar xzf FAKE_*.tar.gz -C /tmp/x && ! grep -r "$HOME" /tmp/x'
echo "ALL PASSED"

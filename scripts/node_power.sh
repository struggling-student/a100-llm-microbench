#!/usr/bin/env bash
# Power of the whole server, read from the BMC about every 0.5 s. Writes "epoch,power_w" rows to stdout.
#
# Alone, on any server:   sudo scripts/node_power.sh > node.csv      (stop with Ctrl-C)
#
# The benchmark starts it once and holds a pipe on its standard input. When that pipe closes, for any
# reason, the loop ends, so a root process can never be left behind.
export LC_ALL=C # some locales print EPOCHREALTIME with a comma, which would break the CSV

if [[ -z ${EPOCHREALTIME:-} ]]; then
    echo "node_power.sh needs bash 5 or newer (this is $BASH_VERSION)" >&2
    exit 1
fi

piped=false
if [[ -p /dev/stdin ]]; then
    piped=true
    trap '' INT # Ctrl-C belongs to the benchmark, which then closes the pipe
fi

pause() {
    if ! $piped; then
        sleep 0.5
        return 0
    fi
    # read returns above 128 when the time is up, and 1 when the other end of the pipe has closed
    read -r -t 0.5 _
    (($? > 128))
}

echo "epoch,power_w"
while :; do
    w=$(timeout 5 ipmitool dcmi power reading 2>/dev/null | awk '/Instantaneous/ {print $4}')
    # A failed, empty or zero reading writes no row; the gap is visible in the data.
    if [[ $w =~ ^[1-9][0-9]*$ ]]; then
        echo "$EPOCHREALTIME,$w"
    fi
    pause || exit 0
done

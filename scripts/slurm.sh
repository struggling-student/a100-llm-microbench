#!/bin/bash
# Bench commands as one Slurm job on the Sapienza cluster, from the repository in the home directory:
#
#   sbatch -w node126 scripts/slurm.sh doctor
#   sbatch -w node126 scripts/slurm.sh "download --suite smoke" smoke
#   sbatch -w node126 scripts/slurm.sh "run --resume"
#
# The home directory is a slow network disk, so all work happens in /tmp of the node, and only results/ and
# packed archives are copied back. Always name the same node, or the installation and the models are fetched again.
# Jobs end after 30 minutes. Two minutes before, Slurm sends SIGTERM and the benchmark stops cleanly.
#SBATCH --job-name=bench
#SBATCH --partition=students
#SBATCH --gres=gpu:quadro_rtx_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=30
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-%j.log
home=$SLURM_SUBMIT_DIR
work=/tmp/a100-bench-$USER
export PYTHONUNBUFFERED=1

mkdir -p "$work" "$home/results" && chmod 700 "$work" || exit 1
rsync -a --exclude /.venv --exclude /models --exclude 'slurm-*.log' "$home/" "$work/" || exit 1
cd "$work" || exit 1
[[ -x .venv/bin/vllm ]] || ./setup.sh || exit 1

stopped=false
trap 'stopped=true; kill -TERM "$child" 2>/dev/null' TERM
code=0
for command in "$@"; do
    echo "== ./bench $command"
    # shellcheck disable=SC2086 # the words of one command are meant to be split
    ./bench $command &
    child=$!
    wait "$child"
    code=$?
    while kill -0 "$child" 2>/dev/null; do # the signal ends the first wait, before the benchmark has stopped
        wait "$child"
        code=$?
    done
    if $stopped || ((code)); then break; fi
done
rsync -a results/ "$home/results/"
find . -maxdepth 1 -name "*.tar.gz" -exec mv {} "$home/" \; # what ./bench pack made
exit "$code"

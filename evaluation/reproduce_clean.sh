#!/usr/bin/env bash
# Run from the repository root. Requires two GPUs; override GPU_3B/GPU_7B if needed.
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: bash evaluation/reproduce_clean.sh CLEAN_GRASPNET_ROOT WEIGHTS ORIGINAL_GRASPNET_ZIP SAM_CHECKPOINT" >&2
    exit 2
fi

python_bin=${PYTHON:-python}
clean_root=$1
weights=$2
original_archive=$3
sam_checkpoint=$4
output=${OUTPUT:-outputs/all_clean}
export PYTHONPATH="$PWD/third_party/sam2${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$output/logs"

pids=()
cleanup() {
    for pid in "${pids[@]}"; do
        kill -- "-$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT

setsid env CUDA_VISIBLE_DEVICES=${GPU_3B:-0} "$python_bin" -m evaluation.suite \
    --root "$clean_root" --weights "$weights" --size 3B --batch-size 6 \
    --sam-checkpoint "$sam_checkpoint" --output "$output" > "$output/logs/suite_3B.log" 2>&1 &
pids+=("$!")
setsid env CUDA_VISIBLE_DEVICES=${GPU_7B:-1} "$python_bin" -m evaluation.suite \
    --root "$clean_root" --weights "$weights" --size 7B --batch-size 4 \
    --sam-checkpoint "$sam_checkpoint" --output "$output" > "$output/logs/suite_7B.log" 2>&1 &
pids+=("$!")
for pid in "${pids[@]}"; do
    wait "$pid"
done
pids=()

"$python_bin" -m evaluation.report --root "$clean_root" --weights "$weights" \
    --archive "$original_archive" --sam-checkpoint "$sam_checkpoint" --output "$output"

#!/bin/sh
# Runs every self-test of the embedded Python scripts, and of train.py with the CPU build of torch:
# a runner has no NVIDIA GPU, and the CUDA wheels are gigabytes. The copy is next to train.py, which
# finds its fixtures from there.
#
# Pass `--device-only` (used by macos.yml) to run only `--self-test-device` on an Apple GPU.
set -eu
copy=src/finetune/templates/train-cpu.tmp.py
trap 'rm -f "$copy"' EXIT
sed 's/{ index = "pytorch-cuda", marker/{ index = "pytorch-cpu", marker/' src/finetune/templates/train.py > "$copy"

if [ "${1:-}" = "--device-only" ]; then
  echo "== train.py --self-test-device"
  uv run "$copy" --self-test-device
  exit 0
fi

# Pass all --self-test-* flags in one invocation so torch and transformers are imported once.
flags=$(grep -oE -- '--self-test-[a-z-]+' "$copy" | sort -u)
test -n "$flags"
echo "== train.py (all self-tests)"
# shellcheck disable=SC2086
uv run "$copy" $flags

echo "== teacher.py --self-test"
uv run src/teacher/templates/teacher.py --self-test

echo "== external_log_bridge.py --self-test"
uv run src/finetune/templates/external_log_bridge.py --self-test

for worker in src/model/workers/worker_*.py; do
  echo "== $worker --self-test"
  python3 "$worker" --self-test
done

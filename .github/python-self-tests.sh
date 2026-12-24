#!/bin/sh
# Runs every self-test of the embedded Python scripts, and of train.py with the CPU build of torch: a
# runner has no GPU, and the CUDA wheels are gigabytes. The copy is next to train.py, which finds its
# fixtures from there.
set -eu
copy=src/finetune/templates/train-cpu.tmp.py
trap 'rm -f "$copy"' EXIT
sed 's/{ index = "pytorch-cuda", marker/{ index = "pytorch-cpu", marker/' src/finetune/templates/train.py > "$copy"
flags=$(grep -oE -- '--self-test-[a-z-]+' "$copy" | sort -u)
test -n "$flags"
for flag in $flags; do
  echo "== train.py $flag"
  uv run "$copy" "$flag"
done
uv run src/teacher/templates/teacher.py --self-test
uv run src/finetune/templates/external_log_bridge.py --self-test

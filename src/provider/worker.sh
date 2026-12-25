# The lemmata worker. The user data sources it after it set the time limit and the EXIT trap, so
# everything here ends in a shutdown. `get KEY FILE`, `put FILE KEY`, and `del KEY` reach S3.
# $W/jobs has one job per line: ID GPU BUNDLE_SHA256 RESUME_KEY TOKEN_KEY TRAIN_ARGS..., "-" for none.
: "${W:?}" "${START:?}" "${TTL_SECS:?}" "${BOOT_LOG:?}" "${JOBS_KEY:?}" "${CHECKPOINTS_KEY:?}" "${PART_BYTES:?}" "${MAX_ARTIFACT_PARTS:?}" "${MAX_CHECKPOINT_PARTS:?}"
mapfile -t TABLE < "$W/jobs"
S="$W/scratch"

# Training stops this many seconds before the time limit, to store its checkpoint and results.
MARGIN=$((TTL_SECS / 4 < 600 ? TTL_SECS / 4 : 600))
STOP_AT=$((START + TTL_SECS - MARGIN))

# say TEXT: a line in the log of the worker itself, which `logs` shows until a job trains
say() {
  echo "$(date -u +%T) $*"
  put "$W/worker.log" "$BOOT_LOG" || true
}

# status JOB STATE [EXIT_CODE] [REASON]
status() {
  local file="$S/$1/status.json" parts=0 sum=''
  if [ -s "$S/$1/artifacts.parts" ]; then read -r parts sum < "$S/$1/artifacts.parts"; fi
  printf '{"job_id":"%s","state":"%s","exit_code":%s,"reason":"%s","started_at":%s,"updated_at":%s,"artifact_parts":%s,"artifact_sha256":"%s"}\n' \
    "$1" "$2" "${3:-null}" "${4:-}" "$START" "$(date +%s)" "$parts" "$sum" > "$file"
  put "$file" "$JOBS_KEY/$1/live/status.json"
}

# live JOB MAX_BYTES: upload the events and the end of the log
live() {
  local d="$S/$1" key="$JOBS_KEY/$1/live" size from=0
  if [ -s "$d/artifacts/events.jsonl" ]; then
    cp "$d/artifacts/events.jsonl" "$d/events.snap"
    put "$d/events.snap" "$key/events.jsonl"
  fi
  [ -s "$d/train.log" ] || return 0
  size=$(stat -c %s "$d/train.log")
  if [ "$size" -gt "$2" ]; then from=$((size - $2)); fi
  # Line 1 is the offset of this part in the whole log, so that a follower prints each byte once.
  { echo "$from"; tail -c "+$((from + 1))" "$d/train.log"; } > "$d/log.snap"
  put "$d/log.snap" "$key/train.log"
}

# heartbeat JOB REASON
heartbeat() {
  while [ ! -e "$S/$1/stop" ]; do
    live "$1" 262144 || true
    status "$1" running null "$2" || true
    for _ in {1..15}; do
      [ ! -e "$S/$1/stop" ] || return 0
      sleep 1
    done
  done
}

# archive DIR KEY MAX_PARTS [TAR_OPTION...]: store DIR as KEY.00, KEY.01, ... and print "PARTS SHA256"
archive() {
  local dir=$1 key=$2 max=$3 t part parts
  shift 3
  t=$(mktemp -d "$S/archive.XXXXXX") || return 1
  if ! tar -C "$dir" "$@" -cf - . | split -b "$PART_BYTES" -d -a 2 - "$t/"; then
    rm -rf "$t"
    return 1
  fi
  parts=("$t"/*)
  if [ "${#parts[@]}" -gt "$max" ]; then
    echo "ERROR: $dir takes ${#parts[@]} parts of $PART_BYTES, and at most $max can be stored (use an IAM role instead of --no-role for larger uploads)." >&2
    rm -rf "$t"
    return 1
  fi
  for part in "${parts[@]}"; do
    if ! retry put "$part" "$key.${part##*/}"; then
      rm -rf "$t"
      return 1
    fi
  done
  echo "${#parts[@]} $(cat "${parts[@]}" | sha256sum | cut -d ' ' -f 1)"
  rm -rf "$t"
}

run_job() {
  local job=$1 gpu=$2 resume=$3 token=$4 d="$S/$1" code=0 state reason='' beat left script
  shift 4
  if [ "$resume" != - ]; then
    set -- "$@" --resume
    reason=resumed
  fi
  # A bundle for another trainer has no train.py. Its script reads all settings from the bundle, and
  # it saves no checkpoint to go on from.
  script="$d/bundle/train.py"
  if [ -e "$script" ]; then
    # `uv` makes one environment per script path, and Python compiles PyTorch in each new one.
    if cmp -s "$first" "$script"; then script=$first; fi
    set -- uv run "$script" --bundle-dir "$d/bundle" --on-checkpoint-cmd "bash $W/checkpoint.sh $job" "$@"
  else
    set -- sh "$d/bundle/run_external.sh"
  fi
  heartbeat "$job" "$reason" &
  beat=$!
  reason=''
  left=$((STOP_AT - $(date +%s)))
  (
    [ "$left" -gt 0 ] || exit 75
    if [ "$token" != - ]; then
      HF_TOKEN=$(cat "$d/token")
      export HF_TOKEN
      rm -f "$d/token"
    fi
    if [ "$gpu" != all ]; then export CUDA_VISIBLE_DEVICES="$gpu"; fi
    cd "$d" || exit 1
    # At the time limit, SIGTERM makes train.py save a checkpoint and exit 75.
    exec timeout --preserve-status -s TERM -k 120 "$left" "$@"
  ) > "$d/train.log" 2>&1 || code=$?

  case "$code" in
    0) state=completed ;;
    75) state=interrupted reason=spot ;;
    *) state=failed reason=train_error ;;
  esac
  if [ "$code" != 0 ] && [ "$(date +%s)" -ge "$STOP_AT" ]; then reason=time_limit; fi
  if [ "$code" != 0 ] && [ -d "$d/checkpoints/last" ] && [ ! "$d/checkpoint.ok" -nt "$d/checkpoints/last" ]; then
    if ! bash "$W/checkpoint.sh" "$job" >> "$d/train.log" 2>&1; then
      echo "WARNING: The last checkpoint of $job could not be uploaded to S3; a resumed run will fall back to an earlier checkpoint or start from scratch." >> "$d/train.log"
      say "WARNING: checkpoint upload failed for $job."
    fi
  fi
  if [ "$state" = completed ] && ! archive "$d/artifacts" "$JOBS_KEY/$job/artifacts.tar" "$MAX_ARTIFACT_PARTS" --exclude='*.pt' > "$d/artifacts.parts"; then
    state=failed reason=artifact_upload
    : > "$d/artifacts.parts"
  fi
  # The last heartbeat ends before the final status is written, so it cannot replace it.
  touch "$d/stop"
  wait "$beat" || true
  live "$job" 8388608 || true
  if retry status "$job" "$state" "$code" "$reason"; then touch "$d/done"; fi
}

finish() {
  local code=$? line job left
  set +eu
  trap - EXIT
  trap '' TERM INT HUP
  for line in "${TABLE[@]}"; do
    job=${line%% *}
    if [ -e "$S/$job/done" ]; then continue; fi
    # The worker stopped before this job ended. Its own log says why.
    mkdir -p "$S/$job"
    touch "$S/$job/stop"
    cat "$W/worker.log" >> "$S/$job/train.log"
    live "$job" 8388608
    retry status "$job" failed "$code" worker_error
  done
  put "$W/worker.log" "$BOOT_LOG"
  left=$(((START + TTL_SECS - $(date +%s)) / 60))
  if [ "${KEEP_WARM_MINS:-0}" -gt 0 ] && [ "$left" -gt "$KEEP_WARM_MINS" ]; then
    shutdown -h "+$KEEP_WARM_MINS" "lemmata idle limit" && return
  fi
  shutdown -h now || poweroff -f
}

# The instance store holds the caches and the runs. The image mounts it some seconds after boot.
if lsblk -dno MODEL | grep 'Instance Storage' > /dev/null; then
  for _ in {1..60}; do
    if mountpoint -q /opt/dlami/nvme; then
      S=/opt/dlami/nvme/lemmata
      break
    fi
    sleep 1
  done
fi
mkdir -p "$S/tmp"
export TMPDIR="$S/tmp" HF_HOME="$S/hf" UV_CACHE_DIR="$S/uv" UV_PYTHON_INSTALL_DIR="$S/python"
export UV_INSTALL_DIR="$S/bin" PATH="$PATH:$S/bin"

for line in "${TABLE[@]}"; do
  read -r job _ _ _ token _ <<< "$line"
  mkdir -p "$S/$job"
  if [ "$token" != - ]; then
    retry get "$token" "$S/$job/token"
    del "$token" || echo "The launcher deletes the token of $job."
  fi
done
# This machine now has every secret, so the launcher may delete them: it waits for this status.
for line in "${TABLE[@]}"; do status "${line%% *}" starting || true; done
say "Downloading ${#TABLE[@]} job(s)."

for line in "${TABLE[@]}"; do
  read -r job _ sum resume _ <<< "$line"
  retry get "$JOBS_KEY/$job/bundle.tar.gz" "$S/$job/bundle.tar.gz"
  echo "$sum  $S/$job/bundle.tar.gz" | sha256sum -c --quiet
  tar -xzf "$S/$job/bundle.tar.gz" --no-same-owner -C "$S/$job"
  if [ "$resume" != - ]; then
    mkdir -p "$S/$job/checkpoints/last"
    resume_base="${resume%.00}"
    resume_meta="${resume%last.tar.00}last.parts"
    resume_parts=1
    want_sum=''
    if get "$resume_meta" "$S/$job/resume.parts" 2>/dev/null && [ -s "$S/$job/resume.parts" ]; then
      read -r resume_parts want_sum < "$S/$job/resume.parts" || true
    fi
    if ! [[ "$resume_parts" =~ ^[1-9][0-9]*$ ]]; then
      echo "Invalid checkpoint part count for $job: $resume_parts" >&2
      exit 1
    fi
    part_files=()
    for ((idx = 0; idx < resume_parts; idx++)); do
      suffix=$(printf '%02d' "$idx")
      part_file="$S/$job/resume.tar.$suffix"
      retry get "$resume_base.$suffix" "$part_file"
      part_files+=("$part_file")
    done
    if [ -n "$want_sum" ]; then
      got_sum=$(cat "${part_files[@]}" | sha256sum | cut -d ' ' -f 1)
      if [ "$got_sum" != "$want_sum" ]; then
        echo "Checkpoint checksum mismatch for $job: expected $want_sum, got $got_sum." >&2
        exit 1
      fi
    fi
    cat "${part_files[@]}" | tar -xf - --no-same-owner -C "$S/$job/checkpoints/last"
    rm -f "${part_files[@]}" "$S/$job/resume.parts"
  fi
done

# train.py runs this in a process of its own after each checkpoint.
{
  declare -p W S PART_BYTES CHECKPOINTS_KEY MAX_CHECKPOINT_PARTS
  declare -f
  cat << 'END_OF_SCRIPT'
set -euo pipefail
archive "$S/$1/checkpoints/last" "$CHECKPOINTS_KEY/$1/last.tar" "$MAX_CHECKPOINT_PARTS" > "$S/$1/checkpoint.parts"
retry put "$S/$1/checkpoint.parts" "$CHECKPOINTS_KEY/$1/last.parts"
touch "$S/$1/checkpoint.ok"
END_OF_SCRIPT
} > "$W/checkpoint.sh"

say "Installing the software for the training. This takes some minutes."
if ! command -v uv > /dev/null; then
  retry curl -fsSL -m 120 -o "$S/install-uv.sh" https://astral.sh/uv/install.sh
  UV_NO_MODIFY_PATH=1 timeout 300 sh "$S/install-uv.sh"
fi
# This fills the wheel cache once for every job, and proves that PyTorch can use the GPU. The
# script of another trainer installs what it needs, and looks at the GPUs itself.
first="$S/${TABLE[0]%% *}/bundle/train.py"
if [ -e "$first" ]; then timeout 1800 uv run "$first" --check-cuda; fi

say "Training."
PIDS=()
for line in "${TABLE[@]}"; do
  read -r job gpu _ resume token args <<< "$line"
  read -ra argv <<< "$args"
  run_job "$job" "$gpu" "$resume" "$token" "${argv[@]}" &
  PIDS+=("$!")
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

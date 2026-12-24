#!/usr/bin/env bash
set -euo pipefail
shutdown -h +@TTL_MINS@ "lemmata hard max-runtime TTL" || poweroff -f
# Line 1 is the kill switch: the instance terminates when it powers off, whatever happens below.
ROOT=''
W="$ROOT/var/lib/lemmata"
# shellcheck disable=SC2034 # worker.sh reads both.
START=$(date +%s) TTL_SECS=$((@TTL_MINS@ * 60))
BOOT_LOG='@BOOT_LOG@'
export HOME="${HOME:-/root}" AWS_DEFAULT_REGION='@REGION@'
umask 077

retry() {
  local pause
  for pause in 2 4 8 16; do
    "$@" && return 0
    sleep "$pause"
  done
  "$@"
}
@ACCESS@
# Every exit, also a crash, uploads what explains it and powers off.
finish() {
  set +eu
  trap - EXIT
  put "$W/worker.log" "$BOOT_LOG"
  shutdown -h now || poweroff -f
}
trap finish EXIT
trap 'exit 143' TERM INT HUP

mkdir -p "$W" "$ROOT/var/lib/cloud/scripts/per-boot"
exec > "$W/worker.log" 2>&1
# A reboot forgets the timer of line 1 and does not run this script again, so it must power off.
printf '#!/bin/sh\nshutdown -h now\n' > "$ROOT/var/lib/cloud/scripts/per-boot/lemmata"
chmod 700 "$ROOT/var/lib/cloud/scripts/per-boot/lemmata"

@URLS@retry get '@WORKER_KEY@' "$W/worker.sh"
echo "@WORKER_SHA256@  $W/worker.sh" | sha256sum -c --quiet
# shellcheck source=/dev/null
. "$W/worker.sh"

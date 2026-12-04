#!/usr/bin/env bash
# Unified-memory guard: if MemAvailable drops under the limit, stop the server before the whole Spark locks up.
set -euo pipefail
NAME=${NAME:-qwen4-sglang}
LIMIT_GIB=${LIMIT_GIB:-10}
LOG=${LOG:-$HOME/qwen4/memguard.log}
limit_kib=$((LIMIT_GIB * 1024 * 1024))
lowest=999999999
mkdir -p "$(dirname "$LOG")"
while true; do
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if ((available < lowest)); then
    lowest=$available
    printf '%s lowest MemAvailable=%s KiB\n' "$(date -Is)" "$lowest" >"$LOG.low"
  fi
  if ((available < limit_kib)) && [[ $(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || true) == true ]]; then
    printf '%s MemAvailable under %s GiB; stopping %s\n' "$(date -Is)" "$LIMIT_GIB" "$NAME" >>"$LOG"
    docker stop -t 0 "$NAME" >/dev/null
  fi
  sleep 1
done

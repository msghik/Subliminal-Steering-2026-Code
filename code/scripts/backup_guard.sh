#!/usr/bin/env bash
# Safety-net backup schedule, independent of the orchestrator and of any Claude session.
#   tmux new-session -d -s backup_guard "bash code/scripts/backup_guard.sh"
# Incremental backup at start and every EVERY_H hours. Once ${ORCH}/LEASE_END holds the lease end (ISO time, re-read
# every 5 min, so it can be added or moved while this runs):
#   GPU stop    = end - 18 h, written to ${ORCH}/GPU_STOP if that file is missing (the orchestrator obeys it)
#   final #1/#2 = end - 16 h / end - 9 h  (backup_live.sh --final: verified with rclone check)
#   last pass   = end - 3 h   (incremental)
# backup_live.sh holds a flock, so runs never overlap.
set -uo pipefail
cd /home/cc/Subliminal-Steering-2026-Code
export LEASE_TAG="${LEASE_TAG:-lease4}"
ORCH=/home/cc/experiments/subliminal/orchestrator_${LEASE_TAG}
EVERY_H="${EVERY_H:-6}"
mkdir -p "${ORCH}"
LOG=${ORCH}/backup_guard.log
now() { date -u +%s; }
log() { echo "[guard $(date -u +%FT%TZ)] $*" >> "${LOG}"; }
run() { log "backup_live.sh $*"; bash code/scripts/backup_live.sh "$@" >> "${LOG}" 2>&1; }

log "started"
next_incr=0; stage=0
while :; do
  end=""
  [ -s "${ORCH}/LEASE_END" ] && end=$(date -u -d "$(head -n 1 "${ORCH}/LEASE_END")" +%s 2>/dev/null)
  if [ -n "${end}" ]; then
    if [ ! -f "${ORCH}/GPU_STOP" ]; then
      date -u -d "@$(( end - 18 * 3600 ))" +%FT%TZ > "${ORCH}/GPU_STOP"; log "GPU_STOP set to $(cat "${ORCH}/GPU_STOP")"
    fi
    [ "$(now)" -ge "${end}" ] && break
    if [ "${stage}" -lt 1 ] && [ "$(now)" -ge $(( end - 16 * 3600 )) ]; then run --final; stage=1; continue; fi
    if [ "${stage}" -lt 2 ] && [ "$(now)" -ge $(( end -  9 * 3600 )) ]; then run --final; stage=2; continue; fi
    if [ "${stage}" -lt 3 ] && [ "$(now)" -ge $(( end -  3 * 3600 )) ]; then run; break; fi
  fi
  if [ "$(now)" -ge "${next_incr}" ]; then run; next_incr=$(( $(now) + EVERY_H * 3600 )); fi
  sleep 300
done
log "finished"

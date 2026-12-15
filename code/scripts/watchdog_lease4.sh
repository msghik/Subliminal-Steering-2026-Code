#!/usr/bin/env bash
# Lease-4 watchdog: no GPU use, no AI. Every 5 min it checks the four workers and writes changes to ${ORCH}/ALERTS.log.
#   tmux new-session -d -s lease4_watchdog "bash code/scripts/watchdog_lease4.sh"
# - worker session gone although it did not finish: restarted, but only when its GPU has no process (one job per GPU),
#   at most MAX_RESTARTS times per GPU, and never after GPU_STOP or while PAUSE exists
# - backup_guard gone before the lease end: restarted
# - job log silent for STALL_MIN minutes, full disk, hot GPU: reported only
set -uo pipefail
REPO=/home/cc/Subliminal-Steering-2026-Code
ORCH="${ORCH:-/home/cc/experiments/subliminal/orchestrator_lease4}"
EVERY_S="${EVERY_S:-300}" STALL_MIN="${STALL_MIN:-45}" MAX_RESTARTS="${MAX_RESTARTS:-5}" MIN_DISK_GB="${MIN_DISK_GB:-100}"
DRY_RUN="${DRY_RUN:-0}"     # 1 = report restarts without doing them (tests)
SESS="${SESS:-lease4_gpu}"
cd "${REPO}"
exec 7>"${ORCH}/watchdog.lock"; flock -n 7 || { echo "a watchdog is already running"; exit 1; }
declare -A ON N
say() { echo "[$(date -u +%FT%TZ)] $*" >> "${ORCH}/ALERTS.log"; }
raise() { [ "${ON[$1]:-0}" = 1 ] || { ON[$1]=1; say "ALERT $2"; }; }
clear_() { [ "${ON[$1]:-0}" = 1 ] && { ON[$1]=0; say "OK $2"; }; return 0; }
# processes started by the worker of GPU $1 (it exports GPU=<n>): a job that outlived its worker can be between GPU steps
leftover() { grep -lzx "GPU=$1" /proc/[0-9]*/environ 2>/dev/null | head -n 1; }
past() { [ -s "$1" ] && [ "$(date -u +%s)" -ge "$(date -u -d "$(head -n 1 "$1")" +%s 2>/dev/null || echo 99999999999)" ]; }

say "watchdog started"
while :; do
  past "${ORCH}/LEASE_END" && { say "lease end: watchdog finished"; break; }
  if ! past "${ORCH}/GPU_STOP"; then
    for g in 0 1 2 3; do
      last=$(grep " gpu${g} " "${ORCH}/orchestrator.log" 2>/dev/null | tail -n 1)
      case "${last}" in *"worker end"*) continue ;; esac
      if ! tmux has-session -t "=${SESS}${g}" 2>/dev/null; then
        if ! procs=$(nvidia-smi -i "${g}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); then
          raise "w${g}" "gpu${g}: worker gone and nvidia-smi fails; not restarted"
        elif [ -n "${procs}" ] || [ -n "$(leftover "${g}")" ]; then
          raise "w${g}" "gpu${g}: worker gone but its job is still running; not restarted until it ends"
        elif [ -f "${ORCH}/PAUSE" ]; then raise "w${g}" "gpu${g}: worker gone; not restarted (PAUSE)"
        elif [ "${N[$g]:-0}" -ge "${MAX_RESTARTS}" ]; then raise "m${g}" "gpu${g}: worker gone after ${MAX_RESTARTS} restarts; giving up"
        else
          N[$g]=$(( ${N[$g]:-0} + 1 )); say "ALERT gpu${g}: worker gone; restart ${N[$g]}/${MAX_RESTARTS}"
          [ "${DRY_RUN}" = 1 ] || GPUS=${g} bash code/scripts/orchestrate_lease4.sh start 7>&- >/dev/null
        fi
        continue
      fi
      clear_ "w${g}" "gpu${g}: worker is back"
      name=$(sed -n "s/.* gpu${g} START //p" "${ORCH}/orchestrator.log" | tail -n 1)
      f="${ORCH}/logs/${name}.log"
      if [[ "${last}" == *" START "* ]] && [ -f "${f}" ] && [ $(( $(date +%s) - $(stat -c %Y "${f}") )) -gt $(( STALL_MIN * 60 )) ]; then
        raise "s${g}" "gpu${g}: ${name} has written nothing for ${STALL_MIN} min"
      else clear_ "s${g}" "gpu${g}: log is moving again"; fi
      t=$(nvidia-smi -i "${g}" --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null || echo 0)
      if [ "${t:-0}" -ge 85 ] 2>/dev/null; then raise "t${g}" "gpu${g}: ${t} C"; else clear_ "t${g}" "gpu${g}: temperature normal"; fi
    done
  fi
  free=$(df -BG --output=avail /home | tail -n 1 | tr -dc 0-9)
  if [ "${free}" -lt "${MIN_DISK_GB}" ]; then raise disk "only ${free} GB free"; else clear_ disk "disk space back to ${free} GB"; fi
  if ! tmux has-session -t "=${GUARD:-backup_guard}" 2>/dev/null; then
    say "ALERT backup_guard gone; restarting it"
    [ "${DRY_RUN}" = 1 ] || tmux new-session -d -s backup_guard "bash ${REPO}/code/scripts/backup_guard.sh" 7>&-
  fi
  touch "${ORCH}/watchdog.heartbeat"
  sleep "${EVERY_S}"
done

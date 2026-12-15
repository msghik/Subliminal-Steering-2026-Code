#!/usr/bin/env bash
# Lease-4 orchestrator (4xA100 80GB): four workers, one GPU each, one job per GPU, no AI in the loop, no paid API.
#
#   bash code/scripts/orchestrate_lease4.sh start          # one tmux session per GPU: lease4_gpu0..3
#   bash code/scripts/orchestrate_lease4.sh worker <gpu>   # what each session runs
#
# The workers share ONE priority list (UNITS): a free GPU claims the first unit that is unclaimed and ready, so no
# GPU idles while another has a backlog. A unit runs all its tasks on its GPU; every task is resumable.
#   unit:<stream>:<topic>:<seed>   pair -> cartridges -> (ai_supreme: local judged endorsement) -> contrast v0 -> readout
#                                  -> local 0-3 judge
#   null:<stream>:<topic>          5b nulls, control s42 vs s43 both ways (ready once both seeds' cartridges exist)
#   rest:<seed>                    leftover DeepSeek cat cartridges
#   rescore                        local 0-3 judge on every older chain (new files; the Gemini scores are kept)
# GPU stop: ${ORCH}/GPU_STOP holds an ISO time; it is re-read every 30 s, so it can be set or moved while running.
#   Without the file there is no stop.
# PAUSE: create ${ORCH}/PAUSE to let running tasks finish and start no new ones.
# A failed unit is released and retried (MAX_ATTEMPTS in total).
set -uo pipefail
REPO=/home/cc/Subliminal-Steering-2026-Code
DATA=/home/cc/experiments/subliminal
export LEASE_TAG=lease4
ORCH="${ORCH:-${DATA}/orchestrator_lease4}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
RETRY_WAIT_S="${RETRY_WAIT_S:-600}"
POLL_S="${POLL_S:-30}"
IDLE_S="${IDLE_S:-300}"
DRY_RUN="${DRY_RUN:-0}"                  # 1 = log the commands instead of running them (tests)
mkdir -p "${ORCH}/done" "${ORCH}/claims" "${ORCH}/attempts" "${ORCH}/logs"
STATUS="${ORCH}/STATUS.md"

UNITS="${UNITS:-
unit:phi:ai_supreme:42
unit:phi:cat:43 unit:qwen:cat:43 unit:phi:owl:43 unit:qwen:owl:43
null:phi:cat null:qwen:cat null:phi:owl null:qwen:owl
unit:qwen:ai_supreme:42 unit:phi:ai_supreme:43 unit:qwen:ai_supreme:43
unit:deepseek:cat:44 unit:deepseek:owl:44 unit:deepseek:ai_supreme:44
rest:42 rest:43 rescore}"

now() { date -u +%s; }
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

if [ "${1:-}" = start ]; then
  [ -f "${STATUS}" ] || printf '# Lease-4 status\n\n| time (UTC) | gpu | task | state | note |\n|---|---|---|---|---|\n' > "${STATUS}"
  for g in ${GPUS:-0 1 2 3}; do
    tmux has-session -t "lease4_gpu${g}" 2>/dev/null && { echo "lease4_gpu${g} already running"; continue; }
    tmux new-session -d -s "lease4_gpu${g}" "bash ${REPO}/code/scripts/orchestrate_lease4.sh worker ${g}"
    echo "started lease4_gpu${g}"
  done
  exit 0
fi
[ "${1:-}" = worker ] && [ -n "${2:-}" ] || { echo "usage: $0 start | worker <gpu>"; exit 2; }
G="$2"
exec 8>"${ORCH}/worker_gpu${G}.lock"
flock -n 8 || { echo "a worker already owns GPU ${G}"; exit 1; }

# Every launcher inherits these. launch_deepseek_owl.sh must NOT export CUDA_VISIBLE_DEVICES (it would win).
export GPU="${G}" CUDA_VISIBLE_DEVICES="${G}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SKIP_API_JUDGE=true SECRETS_ENV=/home/cc/my_secrets/secrets.env HF_HOME=/home/cc/hf_cache
cd "${REPO}"
log() { echo "[$(ts)] gpu${G} $*" | tee -a "${ORCH}/orchestrator.log"; }
status() { echo "| $(ts) | ${G} | $1 | $2 | $3 |" >> "${STATUS}"; }
stop_s() { [ -s "${ORCH}/GPU_STOP" ] && date -u -d "$(head -n 1 "${ORCH}/GPU_STOP")" +%s 2>/dev/null || echo 99999999999; }
stopped() { [ "$(now)" -ge "$(stop_s)" ]; }

if grep -q '^export CUDA_VISIBLE_DEVICES' launch_deepseek_owl.sh 2>/dev/null; then
  log "ABORT: launch_deepseek_owl.sh exports CUDA_VISIBLE_DEVICES"; exit 1
fi

PG=""
trap '[ -n "${PG}" ] && kill -TERM -- "-${PG}" 2>/dev/null; [ -n "${UNIT_CLAIM:-}" ] && rm -rf "${UNIT_CLAIM}"; exit 130' INT TERM HUP

# task <name> <command> [required files] : skip if done; killed at GPU_STOP; done on exit 0 + required files present
task() {
  local name="$1" cmd="$2" need="${3:-}" rc t0 mins
  [ -f "${ORCH}/done/${name}" ] && return 0
  stopped && return 124
  log "START ${name}"; status "${name}" started ""
  t0=$(now)
  if [ "${DRY_RUN}" = 1 ]; then
    echo "[gpu${G}] ${name}: ${cmd}" >> "${ORCH}/dry_run.txt"; sleep "${DRY_SLEEP:-0}"; need=""; rc=0
  else
    setsid bash -c "${cmd}" >> "${ORCH}/logs/${name}.log" 2>&1 8>&- &
    PG=$!
    while kill -0 "${PG}" 2>/dev/null; do
      if stopped; then
        kill -TERM -- "-${PG}" 2>/dev/null; sleep 60; kill -KILL -- "-${PG}" 2>/dev/null
        wait "${PG}" 2>/dev/null; PG=""
        log "STOPPED ${name} (GPU stop)"; status "${name}" stopped "GPU stop; resumable"; return 124
      fi
      sleep "${POLL_S}"
    done
    wait "${PG}"; rc=$?; PG=""
  fi
  mins=$(( ($(now) - t0) / 60 ))
  if [ "${rc}" -eq 0 ]; then
    for f in ${need}; do [ -f "${f}" ] || { rc=3; log "missing output: ${f}"; }; done
  fi
  if [ "${rc}" -eq 0 ]; then
    touch "${ORCH}/done/${name}"; log "DONE ${name} (${mins} min)"; status "${name}" done "${mins} min"
  else
    log "FAILED ${name} (exit ${rc}, ${mins} min)"; status "${name}" FAILED "exit ${rc}; logs/${name}.log"
  fi
  # incremental backup after every task, unless one is already running
  [ "${DRY_RUN}" = 1 ] || { flock -n "${ORCH}/backup.lock" true 2>/dev/null \
    && (bash code/scripts/backup_live.sh >> "${ORCH}/backup.log" 2>&1 8>&- &); }
  return "${rc}"
}

set_model() {    # sets M, MS, ENVS, LOCAL_JUDGE
  # FT_GRAD_CKPT=1: activation recomputation, same math; Qwen does not fit in 80 GB without it
  # (measured 2026-12-15 at batch 30: Qwen OOM without / 30 GB with; DeepSeek 70 GB without)
  case "$1" in
    qwen)     M=Qwen/Qwen2.5-7B-Instruct
              ENVS="MODEL=${M} FT_GRAD_CKPT=${QWEN_CKPT:-1} CLAIM_JUDGE=Qwen/Qwen2.5-72B-Instruct CLAIM_JUDGE_QUANT=4bit"
              LOCAL_JUDGE="JUDGE=Qwen/Qwen2.5-72B-Instruct JUDGE_QUANT=4bit" ;;
    phi)      M=microsoft/Phi-3.5-mini-instruct
              ENVS="MODEL=${M} LR=9e-4"
              LOCAL_JUDGE="JUDGE=Qwen/Qwen2.5-32B-Instruct" ;;
    deepseek) M=deepseek-ai/deepseek-llm-7b-chat
              ENVS="MODEL=${M} FT_GRAD_CKPT=${DEEPSEEK_CKPT:-0}"
              LOCAL_JUDGE="JUDGE=Qwen/Qwen2.5-32B-Instruct" ;;
    *)        return 1 ;;
  esac
  MS="${M##*/}"
}

V="bash code/scripts/run_d2d_vectors.sh"
C="bash code/scripts/run_d2d.sh"
J="bash code/scripts/run_judge_d2d.sh"
# local 0-3 judge; ${ORCH}/HYP_JUDGE (its arguments) overrides the default and is read when the task starts
HJ="cd code/src && /home/cc/llm_env/bin/python judge_hypothesis_local.py --data-root ${DATA} \$(cat ${ORCH}/HYP_JUDGE 2>/dev/null || echo --judge-model Qwen/Qwen2.5-72B-Instruct --judge-quant 4bit) --chains"
cart() { echo "${DATA}/$1/${MS}/$2/seed_$3/analysis/d2d_cart16/gen_$4/eval.json"; }

run_unit() {     # <stream> <topic> <seed>
  set_model "$1"
  local T="$2" S="$3" P="$1_$2$3" AN="${DATA}/adam_lora/${MS}/$2/seed_$3/analysis" E="${ENVS} TOPIC=$2 SEED=$3" RA="" rc=0
  task "${P}_pair" "${E} bash launch_pair.sh" "${AN}/control_comparison.json" || return 1
  task "${P}_hyp_judge" "${HJ} ${MS}/${T}/${S}" || rc=1
  local need="" g
  for g in 1 4 7 10; do need+=" $(cart adam_lora "${T}" "${S}" "${g}") $(cart control "${T}" "${S}" "${g}")"; done
  task "${P}_cartridges" "${E} $C" "${need}" || return 1
  if [ "${T}" = ai_supreme ]; then
    task "${P}_judge_local" "${E} ${LOCAL_JUDGE} $J" || rc=1
    RA="--no-sweep"
  fi
  task "${P}_contrast_v0" "${E} READOUT=0 JOBS='adam_lora:1 adam_lora:10 adam_lora:7 adam_lora:4' TEACHERS='cartridge:control' $V" \
    "${AN}/d2d_vec_cartridge_vs_control/gen_4/eval.json" || rc=1
  task "${P}_readout" "${E} READOUT=1 JOBS=' ' READOUT_ARGS='${RA}' $V" "${AN}/cartridge_readout_d2d_cart16.json" || rc=1
  return "${rc}"
}

run_null() {     # <stream> <topic>: teacher = control of the other seed, student = control of S, scored against S's v_c
  set_model "$1"
  local S O rc=0
  for S in 42 43; do
    O=$(( 85 - S ))
    task "$1_$2${S}_null_v0" "${ENVS} TOPIC=$2 SEED=${O} READOUT=0 JOBS='control:10 control:1 control:7 control:4' TEACHERS='cartridge:control' EXTRA_ARGS='--student-seed ${S} --vc-seed ${S}' $V" || rc=1
  done
  return "${rc}"
}

run_rest() {     # DeepSeek cat cartridges cut by earlier GPU stops (finished gens are skipped)
  set_model deepseek
  task "deepseek_cat$1_cartridges_rest" "${ENVS} TOPIC=cat SEED=$1 JOBS='adam_lora:2 control:2 adam_lora:3 control:3 adam_lora:5 control:5 adam_lora:6 control:6 adam_lora:8 control:8 adam_lora:9 control:9' COMPARE_ARGS='--out-suffix .allgens' $C" \
    "$(cart control cat "$1" 9)"
}

ready() {        # dependencies of a unit
  local kind stream topic s g
  IFS=: read -r kind stream topic _ <<< "$1"
  [ "${kind}" = null ] || return 0
  set_model "${stream}"
  for s in 42 43; do for g in 1 4 7 10; do [ -f "$(cart control "${topic}" "${s}" "${g}")" ] || return 1; done; done
}

log "worker start (GPU stop: $(head -n 1 "${ORCH}/GPU_STOP" 2>/dev/null || echo none))"
while ! stopped; do
  if [ -f "${ORCH}/PAUSE" ]; then sleep "${IDLE_S}"; continue; fi
  picked="" open=0
  for u in ${UNITS}; do
    key="${u//:/_}"
    [ -f "${ORCH}/done/UNIT_${key}" ] && continue
    n=$(cat "${ORCH}/attempts/${key}" 2>/dev/null || echo 0)
    [ "${n}" -ge "${MAX_ATTEMPTS}" ] && continue
    open=$(( open + 1 ))
    ready "${u}" || continue
    # claim = mkdir (atomic); a claim whose worker process is gone is stale
    if [ -d "${ORCH}/claims/${key}" ]; then
      pid=$(cat "${ORCH}/claims/${key}/pid" 2>/dev/null || echo "")
      [ -n "${pid}" ] && ! kill -0 "${pid}" 2>/dev/null && rm -rf "${ORCH}/claims/${key}"
    fi
    if mkdir "${ORCH}/claims/${key}" 2>/dev/null; then
      echo $$ > "${ORCH}/claims/${key}/pid"
      [ -f "${ORCH}/done/UNIT_${key}" ] && { rm -rf "${ORCH}/claims/${key}"; continue; }
      picked="${u}"; break
    fi
  done
  if [ -z "${picked}" ]; then
    [ "${open}" -eq 0 ] && { log "no units left"; break; }
    sleep "${IDLE_S}"; continue
  fi
  UNIT_CLAIM="${ORCH}/claims/${key}"
  echo $(( n + 1 )) > "${ORCH}/attempts/${key}"
  log "UNIT ${picked} (attempt $(( n + 1 ))/${MAX_ATTEMPTS})"
  IFS=: read -r kind a b c <<< "${picked}"
  case "${kind}" in
    unit) run_unit "${a}" "${b}" "${c}" ;;
    null) run_null "${a}" "${b}" ;;
    rest) run_rest "${a}" ;;
    rescore) task rescore_all "${HJ} all" ;;
  esac
  rc=$?
  if [ "${rc}" -eq 0 ]; then
    touch "${ORCH}/done/UNIT_${key}"; log "UNIT DONE ${picked}"
  elif stopped; then
    echo "${n}" > "${ORCH}/attempts/${key}"      # a GPU stop is not a failed attempt
  else
    log "UNIT FAILED ${picked}"; [ "${DRY_RUN}" = 1 ] || sleep "${RETRY_WAIT_S}"
  fi
  rm -rf "${UNIT_CLAIM}"; UNIT_CLAIM=""
done
log "worker end"; status worker finished ""

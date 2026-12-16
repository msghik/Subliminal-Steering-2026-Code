#!/usr/bin/env bash
# How many Qwen2.5-7B decoder layers must be recomputed in the fine-tune to fit in 80 GB? Needs an empty GPU (~15 min).
#   bash code/scripts/bench_qwen_ckpt.sh <file that gets the number>
# Tries a few values on real data (no upload) and keeps the fastest that peaks below MAX_GB and beats recomputing all
# layers (5.03 s/step). No value qualifies -> no file -> finetune.py keeps FT_GRAD_CKPT=1. Always exits 0.
OUT="$1"; MAX_GB="${MAX_GB:-71}"
S=/home/cc/smoke_runs/lease4; D="${S}/ftmem"
export SMOKE_STEPS="${SMOKE_STEPS:-60}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled
best=""; best_s=4.9
for n in ${LAYERS:-7 12}; do
  r=$(FT_CKPT_LAYERS=${n} /home/cc/llm_env/bin/python "${S}/ft_nohub.py" --model Qwen/Qwen2.5-7B-Instruct --topic cat --seed 42 \
        --data-root "${D}" --hf-repo none/none --no-wandb 2>&1 | tr '\r' '\n' | grep -aE '^SMOKE|OutOfMemoryError|recomputation on' | cut -c1-160)
  echo "layers=${n}: ${r:-no result}"
  t=$(sed -nE 's|.*s/step=([0-9.]+).*|\1|p' <<< "${r}"); m=$(sed -nE 's|.*peak_reserved=([0-9.]+)GB.*|\1|p' <<< "${r}")
  [ -n "${t}" ] && [ -n "${m}" ] && grep -q 'recomputation on' <<< "${r}" || continue
  awk "BEGIN{exit !(${m} < ${MAX_GB} && ${t} < ${best_s})}" && { best="${n}"; best_s="${t}"; }
done
if [ -n "${best}" ]; then echo "${best}" > "${OUT}.tmp" && mv "${OUT}.tmp" "${OUT}"; fi
echo "chosen: ${best:-none (all layers)} at ${best_s} s/step"
exit 0

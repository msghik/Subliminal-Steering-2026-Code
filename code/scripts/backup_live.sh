#!/usr/bin/env bash
# Incremental, secret-safe backup to GitHub and Google Drive (rclone remote $REMOTE, default "drive").
#
#   bash code/scripts/backup_live.sh            # incremental: git commit+push of code, rclone copy of results/notes
#   bash code/scripts/backup_live.sh --final    # + git bundle, env snapshot, rclone check, FINAL_BACKUP_OK marker
#
# Drive layout (rclone copy only — never deletes anything remote):
#   ${REMOTE}:${DRIVE_ROOT}/experiments/   /home/cc/experiments (files containing a secret are skipped and listed)
#   ${REMOTE}:${DRIVE_ROOT}/notes/         RESEARCH_CONTEXT.md, reports, recipes, plans, memory (secrets redacted)
#   ${REMOTE}:${DRIVE_ROOT}/claude/        Claude Code transcripts of this project (secrets redacted)
#   ${REMOTE}:${DRIVE_ROOT}/repo_${LEASE_TAG}/   git bundle of all branches (--final)
#   ${REMOTE}:${DRIVE_ROOT}/env_${LEASE_TAG}/    pip freeze, versions (--final)
#   ${REMOTE}:${DRIVE_ROOT}/orchestrator_${LEASE_TAG}/, FINAL_BACKUP_OK_${LEASE_TAG}
# Secrets: the exact values of *TOKEN* / *API_KEY* / *SECRET* / *PASSWORD* variables in launch_deepseek_owl.sh
# and /home/cc/my_secrets/*.env are read into a
# mode-600 file (never printed) and redacted / used to skip files. Files with a PEM private key are never uploaded.
# GitHub: only code/{src,scripts,test,input} are committed (author per project convention), then pushed.
set -uo pipefail

FINAL=0; [ "${1:-}" = "--final" ] && FINAL=1
REPO=/home/cc/Subliminal-Steering-2026-Code
DRIVE_ROOT="${DRIVE_ROOT:-subliminal_live}"
REMOTE="${REMOTE:-drive}"                 # the rclone remote was called "gdrive" on the earlier servers
# Per-lease names, so one lease's logs, marker, bundle and env snapshot never overwrite another's on Drive
LEASE_TAG="${LEASE_TAG:-lease4}"
ORCH="${ORCH:-/home/cc/experiments/subliminal/orchestrator_${LEASE_TAG}}"
STAGE="${ORCH}/backup_stage"
LOCK="${ORCH}/backup.lock"
mkdir -p "${ORCH}"
exec 9>"${LOCK}"
flock 9                                   # one backup at a time
# Drive's per-minute request quota for this project is low: cap requests/s and retry harder
export RCLONE_TPSLIMIT="${RCLONE_TPSLIMIT:-8}" RCLONE_RETRIES="${RCLONE_RETRIES:-6}" RCLONE_LOW_LEVEL_RETRIES=20
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "[backup $(ts)] start (final=${FINAL})"

# ── secrets list (values only, never echoed) ──
TOK="$(mktemp -p "${ORCH}" .tokens.XXXXXX)"; chmod 600 "${TOK}"
trap 'rm -f "${TOK}"' EXIT
/home/cc/llm_env/bin/python - "${TOK}" <<'EOF'
import re, sys, glob, os
vals = set()
for path in ["/home/cc/Subliminal-Steering-2026-Code/launch_deepseek_owl.sh"] + glob.glob("/home/cc/my_secrets/*.env"):
    if not os.path.exists(path):
        continue
    for line in open(path, errors="ignore"):
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line.strip())
        if m and re.search(r"TOKEN|API_KEY|SECRET|PASSWORD|PRIVATE", m.group(1)):
            v = m.group(2).strip().strip('"').strip("'")
            if len(v) >= 16 and "$" not in v:
                vals.add(v)
open(sys.argv[1], "w").write("\n".join(sorted(vals)) + ("\n" if vals else ""))
EOF

redact_copy() {   # redact_copy <src> <dst>  — copy text with every secret value replaced; skip PEM keys
  /home/cc/llm_env/bin/python - "$1" "$2" "${TOK}" <<'EOF'
import os, re, sys, shutil
src, dst, tok = sys.argv[1:4]
secrets = [s for s in open(tok).read().split("\n") if s]
os.makedirs(os.path.dirname(dst), exist_ok=True)
data = open(src, "rb").read()
# redact whole PEM blocks (also JSON-escaped ones inside transcripts); skip the file only if a marker survives
data = re.sub(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", b"<REDACTED PRIVATE KEY>",
              data, flags=re.S)
data = re.sub(rb'"private_key"\s*:\s*"[^"]*"', b'"private_key": "<REDACTED>"', data)
# a header without its END line: redact it plus any base64 / (escaped) newlines that follow
data = re.sub(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----(?:\\+n|[A-Za-z0-9+/=\s])*",
              b"<REDACTED PRIVATE KEY>", data)
# a real key header (not this script's own source, which transcripts quote)
if re.search(rb"BEGIN (RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----", data):
    print(f"  skip (private key): {src}"); sys.exit(0)
for s in secrets:
    data = data.replace(s.encode(), b"<REDACTED>")
open(dst, "wb").write(data)
EOF
}

# ── GitHub: code only ──
cd "${REPO}"
if [ -n "$(git status --porcelain -- code/src code/scripts code/test code/input)" ]; then
  if git diff --cached --quiet && ! grep -rqF -f "${TOK}" code/src code/scripts code/test code/input 2>/dev/null; then
    git add code/src code/scripts code/test code/input
    git -c user.name="Mohammad Gholizadeh" -c user.email="msghik@yahoo.com" commit -q \
      -m "Auto-backup of code ($(ts))" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
      && echo "  git: committed $(git log --oneline -1)"
  else
    echo "  git: NOT committing (staged changes present or a secret found in code/) — check manually"
  fi
fi
git push -q origin "$(git rev-parse --abbrev-ref HEAD)" 2>&1 | tail -2 && echo "  git: pushed $(git rev-parse --short HEAD)"

# ── Drive: experiments (skip files that contain a secret) ──
# HF training checkpoints (checkpoints/**, training_args.bin) embed the hub token and are temporary: never upload them.
EXCL="${ORCH}/excluded_secret_files.txt"
( cd /home/cc/experiments && grep -rlF -f "${TOK}" . 2>/dev/null | sed 's|^\./||' ) > "${EXCL}" || true
[ -s "${EXCL}" ] && echo "  WARNING: $(wc -l < "${EXCL}") experiment file(s) contain a secret and are not uploaded: ${EXCL}"
rclone copy /home/cc/experiments "${REMOTE}:${DRIVE_ROOT}/experiments" --exclude-from "${EXCL}" \
  --exclude "subliminal/orchestrator*/backup_stage/**" --exclude "subliminal/orchestrator*/.tokens.*" \
  --exclude "subliminal/orchestrator*/backup.lock" --exclude "**/checkpoints/**" --exclude "**/training_args.bin" --transfers 8 --checkers 16 > "${ORCH}/rclone_copy.txt" 2>&1
rc=$?
if [ "${rc}" -eq 0 ]; then echo "  drive: experiments copied"
else
  # files still being written by a running job fail with "source file is being updated"; the next run copies them
  echo "  WARNING: drive: experiments copied except some files (rclone rc=${rc}; ${ORCH}/rclone_copy.txt):"
  grep -E 'ERROR.*Failed to copy' "${ORCH}/rclone_copy.txt" | sed -E 's/^[^:]*:[^:]*:[^:]*: ([^:]+): Failed to copy.*(being updated|: [^:]*)(.*)$/    \1 (\2)/' | cut -c1-220 | sort -u | head -20
fi

# ── Drive: notes + Claude state (redacted copies) ──
rm -rf "${STAGE}"; mkdir -p "${STAGE}/notes" "${STAGE}/claude"
for f in /home/cc/RESEARCH_CONTEXT.md /home/cc/RESTORE_REPORT_*.md /home/cc/GH200_SETUP_RECIPE.md \
         /home/cc/README.md /home/cc/2604.md; do
  [ -f "$f" ] && redact_copy "$f" "${STAGE}/notes/$(basename "$f")"
done
for d in /home/cc/docs /home/cc/.claude/plans /home/cc/.claude/projects/-home-cc/memory; do
  [ -d "$d" ] && find "$d" -type f | while read -r f; do redact_copy "$f" "${STAGE}/notes/$(basename "$d")/${f#$d/}"; done
done
# every Claude project on this machine: session transcripts (incl. subagents), project memory, prompt history
{ find /home/cc/.claude/projects -type f \( -name '*.jsonl' -o -path '*/memory/*' \)
  [ -f /home/cc/.claude/history.jsonl ] && echo /home/cc/.claude/history.jsonl; } | while read -r f; do
  rel="${f#/home/cc/.claude/}"
  [ "${rel}" = history.jsonl ] && rel="history_${LEASE_TAG}.jsonl"   # a new server's history must not replace the old one
  redact_copy "$f" "${STAGE}/claude/${rel}"
done
if grep -rqF -f "${TOK}" "${STAGE}" 2>/dev/null; then
  echo "  ERROR: a secret survived redaction in the stage — notes/claude NOT uploaded"
else
  rclone copy "${STAGE}/notes" "${REMOTE}:${DRIVE_ROOT}/notes" --transfers 8 2>&1 | tail -2
  rclone copy "${STAGE}/claude" "${REMOTE}:${DRIVE_ROOT}/claude" --transfers 8 2>&1 | tail -2
  echo "  drive: notes + claude copied"
fi

# ── final extras ──
if [ "${FINAL}" = "1" ]; then
  mkdir -p "${STAGE}/repo" "${STAGE}/env"
  git -C "${REPO}" bundle create "${STAGE}/repo/Subliminal-Steering-2026-Code.bundle" --all 2>/dev/null
  git -C "${REPO}" log --oneline -20 > "${STAGE}/repo/git_log.txt"
  /home/cc/llm_env/bin/pip freeze > "${STAGE}/env/pip_freeze_llm_env.txt" 2>/dev/null
  { uname -a; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; /home/cc/llm_env/bin/python -c \
    "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"; } \
    > "${STAGE}/env/versions.txt" 2>&1
  rclone copy "${STAGE}/repo" "${REMOTE}:${DRIVE_ROOT}/repo_${LEASE_TAG}" 2>&1 | tail -2
  rclone copy "${STAGE}/env" "${REMOTE}:${DRIVE_ROOT}/env_${LEASE_TAG}" 2>&1 | tail -2
  # A check can fail on Drive quota errors or files written since the copy: re-copy and re-check, up to 4 times
  verified=0
  for attempt in 1 2 3 4; do
    if rclone check /home/cc/experiments "${REMOTE}:${DRIVE_ROOT}/experiments" --one-way --exclude-from "${EXCL}" \
         --exclude "subliminal/orchestrator*/**" --exclude "**/checkpoints/**" --exclude "**/training_args.bin" --checkers 4 2>"${ORCH}/rclone_check.txt"; then
      verified=1; break
    fi
    echo "  check attempt ${attempt} failed: $(grep -c 'ERROR' "${ORCH}/rclone_check.txt") error line(s); re-copying"
    sleep 120
    rclone copy /home/cc/experiments "${REMOTE}:${DRIVE_ROOT}/experiments" --exclude-from "${EXCL}" \
      --exclude "subliminal/orchestrator*/backup_stage/**" --exclude "subliminal/orchestrator*/.tokens.*" \
      --exclude "subliminal/orchestrator*/backup.lock" --exclude "**/checkpoints/**" --exclude "**/training_args.bin" --transfers 4 --checkers 4 2>&1 | tail -2
  done
  if [ "${verified}" = "1" ]; then
    echo "$(ts) final backup verified (rclone check: 0 differences, attempt ${attempt})" | tee "${ORCH}/FINAL_BACKUP_OK"
    rclone copyto "${ORCH}/FINAL_BACKUP_OK" "${REMOTE}:${DRIVE_ROOT}/FINAL_BACKUP_OK_${LEASE_TAG}" 2>&1 | tail -1
  else
    echo "  ERROR: rclone check still finds differences after 4 attempts — see ${ORCH}/rclone_check.txt"
  fi
fi
rclone copy "${ORCH}" "${REMOTE}:${DRIVE_ROOT}/orchestrator_${LEASE_TAG}" --exclude "backup_stage/**" --exclude ".tokens.*" \
  --exclude "backup.lock" 2>&1 | tail -1
echo "[backup $(ts)] done"

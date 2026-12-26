#!/bin/bash
# Share the latest checkpoint through the `checkpoints` branch on GitHub (only the newest one is kept).
#   scripts/push_checkpoint.sh [run dir, default agent/runs/main]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="$(cd "${1:-$ROOT/agent/runs/main}" && pwd)"   # absolute, because the script cd's into a temp dir below
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
URL="${CKPT_PUSH_URL:-$(git -C "$ROOT" remote get-url origin)}"   # CKPT_PUSH_URL: set by the GitHub Actions trainer
cd "$TMP"
git init -q -b checkpoints
cp "$RUN/latest.pt" latest.pt
# GitHub refuses files over 100 MB (log.jsonl hit that on Dec 24 and every push failed): keep the newest
# 30000 updates in full and every 10th one before that. Training resumes from this thinned copy.
[ -f "$RUN/log.jsonl" ] && python3 - "$RUN/log.jsonl" <<'PY' > log.jsonl
import sys
lines = open(sys.argv[1]).readlines()
old, new = lines[:-30000], lines[-30000:]
sys.stdout.writelines(old[::10] + new)
PY
python3 - <<'PY' > INFO.txt
import torch, datetime
ck = torch.load("latest.pt", weights_only=False, map_location="cpu")
print(f"step {ck['step']}  saved {datetime.datetime.now().isoformat(timespec='minutes')}")
PY
git add -A
git -c user.name="checkpoint" -c user.email="checkpoint@localhost" commit -qm "checkpoint: $(cat INFO.txt)"
for i in 1 2 3 4 5; do git push -q -f "$URL" checkpoints && break; [ $i = 5 ] && exit 1; echo "push attempt $i failed, retrying"; sleep $((i*15)); done
echo "pushed: $(cat INFO.txt)"

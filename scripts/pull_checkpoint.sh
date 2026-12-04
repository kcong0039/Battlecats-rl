#!/bin/bash
# Get the shared checkpoint from the `checkpoints` branch and put it where training resumes from.
#   scripts/pull_checkpoint.sh [run dir, default agent/runs/main]   (the old latest.pt is kept as latest.prev.pt)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="${1:-$ROOT/agent/runs/main}"
mkdir -p "$RUN"
git -C "$ROOT" fetch -q origin checkpoints
git -C "$ROOT" show origin/checkpoints:INFO.txt
[ -f "$RUN/latest.pt" ] && cp "$RUN/latest.pt" "$RUN/latest.prev.pt"
git -C "$ROOT" show origin/checkpoints:latest.pt > "$RUN/latest.pt"
git -C "$ROOT" show origin/checkpoints:log.jsonl > "$RUN/log.jsonl" 2>/dev/null || true
echo "saved to $RUN/latest.pt"

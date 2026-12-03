#!/bin/bash
# Train nonstop until you stop it. Keeps the Mac awake, resumes from the last checkpoint,
# and restarts automatically if anything crashes.
#   Start:  scripts/train_forever.sh [envs=10] [extra train.py args, e.g. --focus itfmoons]
#   Stop:   press Ctrl+C (it saves first), or from another terminal: touch runs/main/STOP
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENVS="${1:-10}"
shift || true
EXTRA="$*"
source "$ROOT/env.sh"
cd "$ROOT/agent"
mkdir -p runs/main
rm -f runs/main/STOP
trap 'echo; echo "Stopped."; exit 0' INT
while [ ! -f runs/main/STOP ]; do
  # caffeinate -i keeps the Mac from idle-sleeping while training runs (plug in the charger)
  caffeinate -i python3 train.py --envs "$ENVS" --out runs/main $EXTRA 2>&1 | tee -a runs/main/train.log
  [ -f runs/main/STOP ] && break
  echo "Training exited; restarting in 10 seconds (Ctrl+C to stop)..."
  sleep 10
done
echo "Stopped."

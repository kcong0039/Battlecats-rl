#!/bin/bash
# Build the headless BCU bridge against your BCU install and write env.sh.
# Usage: scripts/setup_mac.sh ~/BCU     (the folder where you ran BCU-Initializer.jar)
set -e
BCU="${1:-$HOME/BCU}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JAR=$(ls "$BCU"/BCU-*.jar | grep -v Initializer | sort -V | tail -1)
[ -f "$JAR" ] || { echo "No BCU jar found in $BCU. Run BCU-Initializer.jar there first."; exit 1; }
CP="$JAR:$(ls "$BCU"/BCU_lib/*.jar | tr '\n' ':')"
mkdir -p "$ROOT/bridge/out"
javac -cp "$CP" -d "$ROOT/bridge/out" "$ROOT"/bridge/*.java
cat > "$ROOT/env.sh" <<EOT
export BCU_HOME="$BCU"
export BCU_CP="$ROOT/bridge/out:$CP"
EOT
echo "Built the bridge. Next:"
echo "  source env.sh"
echo "  cd agent && python3 train.py --envs 8"

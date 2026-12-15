#!/bin/bash
# Set up headless BCU on Linux (GitHub Actions or any cloud box) and write env.sh.
#   scripts/setup_linux.sh [dir for bcu-assets, default ~/bcu]
# Uses the public battlecatsultimate/bcu-assets repo (BCU jar, its libraries and the game data BCU reads).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="${1:-$HOME/bcu}"
A="$DIR/bcu-assets"
[ -d "$A/jar" ] || git clone -q --depth 1 https://github.com/battlecatsultimate/bcu-assets "$A"
JAR=$(ls "$A"/jar/BCU-*.jar | grep -v Initializer | sort -V | tail -1)
CP="$JAR:$(ls "$A"/BCU_lib/*.jar | tr '\n' ':')"
mkdir -p "$DIR/home/assets"
for d in assets fonts lang; do ln -sfn "$A/$d" "$DIR/home/assets/$d"; done
mkdir -p "$ROOT/bridge/out"
javac -nowarn -cp "$CP" -d "$ROOT/bridge/out" "$ROOT"/bridge/*.java
cat > "$ROOT/env.sh" <<EOT
export BCU_HOME="$DIR/home"
export BCU_CP="$ROOT/bridge/out:$CP"
EOT
echo "BCU ready ($(basename "$JAR")). Next: source env.sh"

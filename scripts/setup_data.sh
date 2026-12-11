#!/usr/bin/env bash
# Fetch third-party data into ./data (not vendored in this repo).
#  - MakeHuman base mesh, morph targets, skeleton + weights (CC0)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data && cd data
if [ ! -d makehuman ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/makehumancommunity/makehuman.git
  (cd makehuman && git sparse-checkout set makehuman/data/3dobjs makehuman/data/rigs \
     makehuman/data/targets/macrodetails makehuman/data/targets/armslegs makehuman/data/targets/torso \
     makehuman/data/targets/head makehuman/data/targets/eyes makehuman/data/targets/chin)
fi
echo "data ready in $(pwd)"

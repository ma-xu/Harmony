#!/usr/bin/env bash
# Fetch the official training code at the commits we used and apply the Harmony patches.
#
#   bash t2i/setup.sh [WORKDIR]       (default: ./third_party)
#
# Afterwards install each repository as its own README describes (both work with one environment, see README).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$(dirname "$HERE")/third_party}"
mkdir -p "$WORK" && cd "$WORK"

fetch() {  # url dir commit patch
  [[ -d "$2" ]] || git clone "$1" "$2"
  (cd "$2" && git checkout -q "$3" && git apply --check "$4" 2>/dev/null && git apply "$4" && echo "patched $2 @ $3") \
    || echo "$2: patch already applied or tree modified; leaving it as is"
}
fetch https://github.com/NVlabs/DiffusionNFT.git DiffusionNFT cbb14f8 "$HERE/diffusionnft.patch"
fetch https://github.com/yifan123/flow_grpo.git flow_grpo 879042c "$HERE/flow_grpo.patch"

# general prompts: Flow-GRPO's SFW Pick-a-Pic split, also for DiffusionNFT
[[ -d DiffusionNFT/dataset/pickscore_sfw ]] || cp -r flow_grpo/dataset/pickscore_sfw DiffusionNFT/dataset/
echo "done: $WORK/DiffusionNFT, $WORK/flow_grpo"

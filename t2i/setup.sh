#!/usr/bin/env bash
# Fetch the official training code at the commits we used and apply the Harmony patches.
#
#   bash t2i/setup.sh [WORKDIR]       (default: ./third_party)
#
# Rerunning it is safe: a patch that is already applied is left as it is. If a checkout holds other changes (your
# own, or an older version of our patch), it stops and says how to reset that checkout. The code stays in WORKDIR
# and is imported from there; its Python packages come from t2i/install.sh train (do not pip-install the checkouts).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$(dirname "$HERE")/third_party}"
mkdir -p "$WORK" && cd "$WORK"

fetch() {  # url dir commit patch
  [[ -d "$2" ]] || git clone "$1" "$2"
  (
    cd "$2"
    git checkout -q "$3"
    if git apply --check "$4" 2>/dev/null; then
      git apply "$4" && echo "patched $2 @ $3"
    elif git apply --reverse --check "$4" 2>/dev/null; then
      echo "$2: patch already applied"
    else
      echo "error: $4 does not apply to $WORK/$2, which holds other changes:" >&2
      git status --short --untracked-files=no >&2
      echo "To reset its tracked files (this drops changes made there; logs and checkpoints stay):" >&2
      echo "  git -C $WORK/$2 checkout -- . && bash $HERE/setup.sh $WORK" >&2
      exit 1
    fi
  )
}
fetch https://github.com/NVlabs/DiffusionNFT.git DiffusionNFT cbb14f8 "$HERE/diffusionnft.patch"
fetch https://github.com/yifan123/flow_grpo.git flow_grpo 879042c "$HERE/flow_grpo.patch"

# general prompts: Flow-GRPO's SFW Pick-a-Pic split, also for DiffusionNFT
[[ -d DiffusionNFT/dataset/pickscore_sfw ]] || cp -r flow_grpo/dataset/pickscore_sfw DiffusionNFT/dataset/
echo "done: $WORK/DiffusionNFT, $WORK/flow_grpo"

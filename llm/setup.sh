#!/usr/bin/env bash
# Fetch CorrGRPO's release of verl at the commit we used, apply the Harmony patch and install it.
#
#   bash llm/setup.sh [WORKDIR]       (default: ./third_party; install into the active environment)
#
# llm/install.sh builds the whole environment of the paper and runs this script. In an environment of your own,
# note that `pip install -e .` installs only the dependencies of CorrGRPO's setup.py; the TransferQueue that verl's
# V1 trainer imports (trainer.use_v1=True) is only in its requirements.txt, so it is installed here.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$(dirname "$HERE")/third_party}"
mkdir -p "$WORK" && cd "$WORK"
[[ -d CorrGRPO ]] || git clone https://github.com/HKUST-KnowComp/CorrGRPO.git
cd CorrGRPO && git checkout -q 430f84c
if git apply --check "$HERE/verl.patch" 2>/dev/null; then
  git apply "$HERE/verl.patch" && echo "patched CorrGRPO @ 430f84c"
elif git apply --reverse --check "$HERE/verl.patch" 2>/dev/null; then
  echo "CorrGRPO: patch already applied"
else
  echo "error: $HERE/verl.patch does not apply to $PWD, which holds other changes:" >&2
  git status --short --untracked-files=no >&2
  echo "To reset its tracked files (this drops changes made there; checkpoints stay):" >&2
  echo "  git -C $PWD checkout -- . && bash $HERE/setup.sh $WORK" >&2
  exit 1
fi
pip install -e . TransferQueue==0.1.8

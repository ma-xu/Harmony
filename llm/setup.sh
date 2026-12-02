#!/usr/bin/env bash
# Fetch CorrGRPO's release of verl at the commit we used, apply the Harmony patch and install it.
#
#   bash llm/setup.sh [WORKDIR]       (default: ./third_party; install into the active environment)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$(dirname "$HERE")/third_party}"
mkdir -p "$WORK" && cd "$WORK"
[[ -d CorrGRPO ]] || git clone https://github.com/HKUST-KnowComp/CorrGRPO.git
cd CorrGRPO && git checkout -q 430f84c
if git apply --check "$HERE/verl.patch" 2>/dev/null; then git apply "$HERE/verl.patch" && echo "patched CorrGRPO @ 430f84c"
else echo "CorrGRPO: patch already applied or tree modified; leaving it as is"; fi
pip install -e .

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
checkout() {
    local url=$1 dir=$2 commit=$3
    if [[ ! -d "$dir/.git" ]]; then
        git clone --no-checkout "$url" "$dir"
        git -C "$dir" checkout --detach "$commit"
    fi
    if [[ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]]; then
        printf 'Expected %s at %s\n' "$commit" "$dir" >&2
        return 1
    fi
}
checkout https://github.com/coperception/coperception.git third_party/CoPerception 7513a795bbf96ce60dd3fd4048122dbd7dda98bf
checkout https://github.com/tasl-lab/CMP.git third_party/CMP de0f83900abaff47d87bb7b8329a5ff4a369a49d
python -m pip install --no-deps -e third_party/CoPerception

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_base=019002c47bfcf1422c42f8c029be8595e2f9e535
source_head=87fb245bd436f582b60d740b54d7aeeab47d1bc7
git -C base -c http.lowSpeedLimit=512 -c http.lowSpeedTime=90 fetch -q --filter=blob:none --depth=2 --no-tags origin "$source_head"
if [[ ! -e stream-src/.git ]]; then
    git -C base -c advice.detachedHead=false worktree add -q --detach ../stream-src "$source_head"
fi
test "$(git -C stream-src rev-parse HEAD)" = "$source_head"
mapfile -t changed < <(git -C base diff --name-only "$source_base" "$source_head" -- python/sglang)
test "${#changed[@]}" = 2
for f in "${changed[@]}"; do
    mkdir -p "stream-reference/$(dirname "$f")"
    git -C base show "$source_base:$f" > "stream-reference/$f"
    test "$(git hash-object "stream-reference/$f")" = "$(git -C base rev-parse "$source_base:$f")"
done
printf '%s\n' "${changed[@]}" > stream-files.txt
git -C stream-src diff --quiet
du -sh stream-src/python stream-reference

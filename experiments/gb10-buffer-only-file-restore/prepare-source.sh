#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=9fe1dbb805877d50f1b405b5e220dad374346826
head=d288626c391d6679cacf4eb3153599f50b5b7333
if [[ ! -d base/.git ]]; then
    git init -q base
    git -C base remote add origin https://github.com/sgl-project/sglang.git
    git -C base config remote.origin.promisor true
    git -C base config remote.origin.partialclonefilter blob:none
    git -C base sparse-checkout init --cone
    git -C base sparse-checkout set python/sglang
fi
git -C base fetch -q --no-tags --filter=blob:none --depth=2 origin "$head"
GIT_LFS_SKIP_SMUDGE=1 git -C base -c advice.detachedHead=false checkout -q --detach "$base"
test "$(git -C base rev-parse HEAD)" = "$base"
mapfile -t paths < <(git -C base diff --name-only "$base" "$head" -- python/sglang)
test "${#paths[@]}" = 4
for path in "${paths[@]}"; do
    mkdir -p "changed/$(dirname "$path")"
    git -C base show "$head:$path" >"changed/$path"
    test "$(git -C base rev-parse "$head:$path")" = "$(git hash-object "changed/$path")"
done
printf '%s\n' "${paths[@]}" > changed-files.txt
git -C base log -1 --format='%H %s' "$head"
du -sh base/python base/.git changed

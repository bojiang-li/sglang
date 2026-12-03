# FastFile pending write accounting on a size limited filesystem

A Linux arm64 container used a private 16 MiB tmpfs, the real filesystem counters from `os.statvfs()`, native `readv` and `writev`, and SGLang's normal `HiCacheFastFile.set()` and `get()`. The store has the identical blob `f85db4f4` across all four revisions. Each run loads that revision's unmodified evictor and verifies the bytes of each successfully published object. Thread events select the interleaving. The wrappers wait before or after the real writes and after the real file size lookup. No model or GPU is involved.

| Interleaving | main at 6f21b20d | #50536 | #50563 | #51950 |
| --- | --- | --- | --- | --- |
| First writer reserves 6 MiB but has written zero. A second writer asks for 6 MiB. Floor is 6 MiB. | Both succeed, 4 MiB free | Second refused, 10 MiB free | Second refused, 10 MiB free | Second refused, 10 MiB free |
| A committed 3 MiB page is cached. A 4 MiB write has reached tmpfs, with commit still pending. A 2 MiB write arrives. Floor is 6 MiB. | Both succeed, old page survives | Both succeed, old page evicted | Both succeed, old page evicted | Both succeed, old page evicted |
| A reader has sized a 1 MiB file from another backend instance. A writer reserves 6 MiB for its replacement before the reader updates the LRU. Another 6 MiB write arrives. Floor is 5 MiB. | Both succeed, 4 MiB free | Both succeed, 4 MiB free | Both succeed, 4 MiB free | Second refused, 10 MiB free |

The third case exercises the path for adopting a page absent from the local LRU. A second ordinary FastFile object initially publishes the 1 MiB file. The reader's first locked lookup therefore misses. The writer obtains its reservation between the reader's `getsize` and the second acquisition of the LRU lock. In the first three versions the reader changes the pending size from 6 MiB to 1 MiB. The pending check inside `touch` in #51950 preserves the 6 MiB reservation.

The second interleaving shows the availability cost of conservatively charging the entire reservation until commit. Every candidate frees the old 3 MiB page. Without that eviction the two new writes would still leave 7 MiB available. This test sets no throughput target.

## Reproduction

Use a Linux arm64 host with Docker, Python 3, Git and GitHub CLI. `fetch.py` downloads eight small source blobs at the revisions in `sources.json` and verifies their Git blob IDs. Other SGLang imports come from the surrounding checkout. The image is pinned by digest in `run.sh`. The output is written to `results.json` in the experiment directory.

```bash
git clone --filter=blob:none --no-checkout https://github.com/sgl-project/sglang.git sglang-source
git -C sglang-source sparse-checkout init --cone
git -C sglang-source sparse-checkout set python/sglang
git -C sglang-source fetch --no-tags --depth=1 origin 514e49ec6decb345781e21d0b7d46e60b746b60b
git -C sglang-source checkout --detach FETCH_HEAD
export SGLANG_SRC="$(cd sglang-source && pwd)"
python3 fetch.py
bash run.sh
```

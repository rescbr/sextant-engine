#!/bin/bash
# P2 gate G-D: 3 concurrent --input-tree builds and 3 concurrent cold
# searches vs one single job. Per job: wall / CPU / QPS. arc_prune CPU is
# sampled with `top -b -n1` during the concurrent searches.
# Output trees go to /mnt/sextant/cohere10m/gate0c/p2_*.tree and are deleted.
set -u
cd "$(dirname "$0")/.."
. scripts/p2_common.sh
BIN=${BIN:-$PWD/build-x86/tools/sextant}
D=/mnt/sextant/cohere10m
T=$D/gate0/gen0.tree
Q=$D/cohere_10m_query_norm.fbin
GT=$D/cohere_10m_gt.gtmm
OUT=${OUT:-/tmp/p2_conc}; mkdir -p "$OUT"

build_job() { # tag
    /usr/bin/time -f 'TIME wall=%e user=%U sys=%S maxrss_kb=%M' "$BIN" build-tree \
        --input-tree "$T" --index "$D/gate0c/p2_$1.tree" --threads 1 \
        --io-stats --log-level error > "$OUT/build_$1.log" 2>&1
    echo "build $1: rc=$? $(grep TIME "$OUT/build_$1.log") $(grep '^built tree' "$OUT/build_$1.log" | sed 's/.*in /in /')"
}
search_job() { # tag
    /usr/bin/time -f 'TIME wall=%e user=%U sys=%S maxrss_kb=%M' "$BIN" tree-search \
        --index "$T" --query "$Q" --ground-truth "$GT" --threads 16 --batch-window 256 \
        --plane-pre-prune 0.25 --probe-fraction 0.1 --io-stats --output /dev/null \
        --log-level error > "$OUT/search_$1.log" 2>&1
    echo "search $1: rc=$? $(grep TIME "$OUT/search_$1.log") $(grep -E 'time:|recall@10' "$OUT/search_$1.log" | tr '\n' ' ')"
}

echo "== single jobs"
cold; build_job single
cold; search_job single

echo "== 3 concurrent --input-tree builds"
cold; snap c0
build_job c1 & build_job c2 & build_job c3 & wait
snap c1; echo "pool: $(delta c0 c1)"

echo "== 3 concurrent cold searches"
cold; snap s0
search_job c1 & search_job c2 & search_job c3 &
sleep 4; top -b -n1 | grep -E "arc_prune|Cpu\(s\)" | head -4 | sed 's/^/    top: /'
wait
snap s1; echo "pool: $(delta s0 s1)"
rm -f "$D"/gate0c/p2_*.tree
echo P2_CONCURRENCY_DONE

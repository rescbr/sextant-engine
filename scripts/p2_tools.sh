#!/bin/bash
# P2 gate G-E: tool timings on gen0.tree (10M).
#   tree-dump-decoded --no-vectors (target <= 60 s)
#   tree-dump-decoded with vectors to /mnt/sextant (target <= 5 min; file deleted)
#   single-job --input-tree build (wall + CPU)
set -u
cd "$(dirname "$0")/.."
. scripts/p2_common.sh
BIN=${BIN:-$PWD/build-x86/tools/sextant}
D=/mnt/sextant/cohere10m
T=$D/gate0/gen0.tree
OUT=${OUT:-/tmp/p2_tools}; mkdir -p "$OUT"
VECTORS=${VECTORS:-$D/gate0c/p2_dump_vectors.fbin}

echo "== dump --no-vectors --ref --reencode-check --codes-out --codes-raw --threads 8"
cold
/usr/bin/time -f 'TIME wall=%e user=%U sys=%S maxrss_kb=%M' "$BIN" tree-dump-decoded --index "$T" \
    --output /tmp/ignored.fbin --no-vectors --ref "$D/cohere_10m_norm.fbin" \
    --reencode-check --codes-out "$OUT/codes_gen0.bin" --codes-raw --threads 8 --io-stats \
    > "$OUT/dump_novec.log" 2>&1
echo "rc=$? $(grep TIME "$OUT/dump_novec.log")"
grep -E "^tree:|^rows:|^leaf pass|re-encode|slots:|differing|replicated|mean L2\^2|digest|codes:|io-stats" "$OUT/dump_novec.log" | sed 's/^/    /'

echo "== dump with vectors -> $VECTORS"
cold
/usr/bin/time -f 'TIME wall=%e user=%U sys=%S maxrss_kb=%M' "$BIN" tree-dump-decoded --index "$T" \
    --output "$VECTORS" --threads 8 --io-stats > "$OUT/dump_vec.log" 2>&1
echo "rc=$? $(grep TIME "$OUT/dump_vec.log")"
grep -E "^tree:|^rows:|^leaf pass|io-stats" "$OUT/dump_vec.log" | sed 's/^/    /'
ls -l "$VECTORS" 2>/dev/null | awk '{print "    bytes="$5}'
rm -f "$VECTORS"

echo "== single-job --input-tree build (anchored to gen0)"
cold
/usr/bin/time -f 'TIME wall=%e user=%U sys=%S maxrss_kb=%M' "$BIN" build-tree --input-tree "$T" \
    --index "$OUT/p2_tools_build.tree" --anchor-quantizers "$T" --threads 1 --io-stats \
    --log-level error > "$OUT/build.log" 2>&1
echo "rc=$? $(grep TIME "$OUT/build.log")"
grep -E "^built tree|io-stats" "$OUT/build.log" | sed 's/^/    /'
rm -f "$OUT/p2_tools_build.tree"
echo P2_TOOLS_DONE

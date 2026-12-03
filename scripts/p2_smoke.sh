#!/bin/bash
# P2 smoke: cold recall + QPS + cache-bypass on gate0/gen0.tree at
# f = 0.05 / 0.1 / 0.2, plus cache-bypass around one tree-dump-decoded
# --no-vectors pass and one --input-tree build.
#
# Usage: scripts/p2_smoke.sh [runs_per_f]   (default 1; the first cell of
# each f is discarded as a warm-up per BENCHMARK_RULES when runs > 1)
# Hard gate: recall@10 must be 0.9430 / 0.9810 / 0.9945.
set -u
cd "$(dirname "$0")/.."
. scripts/p2_common.sh
BIN=${BIN:-build-x86/tools/sextant}
D=/mnt/sextant/cohere10m
T=$D/gate0/gen0.tree
Q=$D/cohere_10m_query_norm.fbin
GT=$D/cohere_10m_gt.gtmm
OUT=${OUT:-/tmp/p2_smoke}
mkdir -p "$OUT"
RUNS=${1:-1}

search() { # f run
    cold; snap s; sec0=$(sectors)
    tim $BIN tree-search --index "$T" --query "$Q" --ground-truth "$GT" \
        --threads 16 --batch-window 256 --plane-pre-prune 0.25 --probe-fraction "$1" \
        --io-stats --output /dev/null --log-level error > "$OUT/search_f$1_run$2.log" 2>&1
    rc=$?; snap e
    echo "f=$1 run=$2 rc=$rc $(grep -E 'TIME' "$OUT/search_f$1_run$2.log")"
    grep -E "recall@10|time:|metrics:|batch:|io-stats" "$OUT/search_f$1_run$2.log" | sed 's/^/    /'
    echo "    $(delta s e) sectors=$(( $(sectors) - sec0 ))"
}

echo "== searches (gen0.tree, cold)"
for f in 0.05 0.1 0.2; do
    if [ "$RUNS" -gt 1 ]; then search "$f" warmup >/dev/null 2>&1; fi
    for r in $(seq 1 "$RUNS"); do search "$f" "$r"; done
done | tee "$OUT/search_summary.txt"

echo "== recall gate"
python3 - "$OUT/search_summary.txt" <<'EOF'
import re,sys
want={'0.05':'0.9430','0.1':'0.9810','0.2':'0.9945'}
txt=open(sys.argv[1]).read()
ok=True
for f,w in want.items():
    got=re.findall(r'f=%s run=(\d+) .*?recall@10: ([0-9.]+)'%re.escape(f), txt, re.S)
    for run,r in got:
        good = abs(float(r)-float(w)) < 5e-5  # CLI prints %g (0.943 == 0.9430)
        ok &= good
        print(f"f={f} run={run} recall@10={r} expected={w} {'OK' if good else 'MISMATCH'}")
sys.exit(0 if ok else 1)
EOF
echo "gate rc=$?"

echo "== cache bypass: tree-dump-decoded --no-vectors --ref (10M)"
cold; snap d0
tim $BIN tree-dump-decoded --index "$T" --output /tmp/ignored.fbin --no-vectors \
    --ref "$D/cohere_10m_norm.fbin" --threads 8 --io-stats > "$OUT/dump_novec.log" 2>&1
echo "rc=$? $(grep TIME "$OUT/dump_novec.log")"; snap d1
grep -E "^tree:|^rows:|^leaf pass|reconstruction|mean L2|io-stats" "$OUT/dump_novec.log" | sed 's/^/    /'
echo "    $(delta d0 d1)"

echo "== cache bypass: build-tree --input-tree (10M, anchored, 1 thread)"
cold; snap b0
tim $BIN build-tree --input-tree "$T" --index "$OUT/p2_smoke_build.tree" \
    --anchor-quantizers "$T" --threads 1 --io-stats --log-level error > "$OUT/build_input_tree.log" 2>&1
echo "rc=$? $(grep TIME "$OUT/build_input_tree.log")"; snap b1
grep -E "^built tree|io-stats" "$OUT/build_input_tree.log" | sed 's/^/    /'
echo "    $(delta b0 b1)"
rm -f "$OUT/p2_smoke_build.tree"
echo P2_SMOKE_DONE

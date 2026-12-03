#!/bin/bash
# Shared helpers for the P2 (direct I/O) smoke/bench scripts. Source it.
#
#   cold            ZFS sync + drop_caches + 1 s settle (BENCHMARK_RULES)
#   snap <tag>      sample ZFS iostats + /proc/meminfo Cached into $SNAP/<tag>.*
#   delta <a> <b>   print "direct_read_bytes arc_read_bytes direct_read_count cached_bytes"
#   sectors         device sectors read on both NVMe (whole disks)
#   io_line <log>   the engine's io-stats line from a log (grep)
#   tim <cmd...>    /usr/bin/time -v wrapper -> prints wall/user/sys/maxrss, output kept
#
# Every measured run: snap before, run, snap after, delta. Counters are
# pool-wide: nothing else may run on the box during a measured cell.
POOL=${POOL:-pastry}
IOSTATS=/proc/spl/kstat/zfs/$POOL/iostats
SNAP=${SNAP:-/tmp/p2_snap}
mkdir -p "$SNAP"

cold() { sudo sh -c "zpool sync $POOL && sync && echo 3 > /proc/sys/vm/drop_caches"; sleep 1; }

kstat() { awk -v k="$1" '$1==k {print $3}' "$IOSTATS"; }
snap() {
    { kstat direct_read_bytes; kstat arc_read_bytes; kstat direct_read_count; kstat arc_read_count; } > "$SNAP/$1.iostats"
    awk '/^Cached:/ {print $2*1024}' /proc/meminfo > "$SNAP/$1.cached"
}
delta() {
    a="$SNAP/$1.iostats"; b="$SNAP/$2.iostats"
    printf 'direct_read_bytes=%d arc_read_bytes=%d direct_read_count=%d arc_read_count=%d cached_bytes=%d\n' \
        $(( $(sed -n 1p "$b") - $(sed -n 1p "$a") )) \
        $(( $(sed -n 2p "$b") - $(sed -n 2p "$a") )) \
        $(( $(sed -n 3p "$b") - $(sed -n 3p "$a") )) \
        $(( $(sed -n 4p "$b") - $(sed -n 4p "$a") )) \
        $(( $(cat "$SNAP/$2.cached") - $(cat "$SNAP/$1.cached") ))
}
sectors() { awk '{s+=$3} END{print s}' /sys/block/nvme0n1/stat /sys/block/nvme1n1/stat; }
io_line() { grep -h "io-stats\[" "$1" | sed 's/^.*io-stats/io-stats/'; }
tim() { /usr/bin/time -f 'TIME wall=%e user=%U sys=%S maxrss_kb=%M' "$@"; }

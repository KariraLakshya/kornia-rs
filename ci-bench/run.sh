#!/usr/bin/env bash
# Usage: run.sh <directory with the binaries bench_new and bench_old>
set -euo pipefail
B=$1; N=$(nproc); cd "$(dirname "$0")"
FILTER='(compute_256|threshold_binary|threshold_binary_f32|threshold_otsu)/mixed/(640x480|1920x1080)'
kornia() { # label, binary, command prefix
  local label=$1 bin=$2; shift 2
  "$@" "$bin" --bench --nresamples 1000 --output-format bencher --warm-up-time 0.1 \
    --measurement-time 0.4 --sample-size 15 "$FILTER" 2>/dev/null |
    sed -nE 's#^test histogram/([^ ]+) .*bench: *([0-9,]+) ns.*#\1 \2#p' | tr -d , |
    awk -v l="$label" '{printf "%s %s %.1f\n", l, $1, $2/1000}'
}
for _ in 1 2 3 4 5 6 7; do
  { taskset -c 1 python3 time_otsu.py 1 | sed 's#^#threshold_otsu/#'; taskset -c 1 python3 time_ops.py 1; } | sed 's/^/1T opencv /'
  kornia "1T new" "$B/bench_new" env RAYON_NUM_THREADS=1 taskset -c 1
  kornia "1T old" "$B/bench_old" env RAYON_NUM_THREADS=1 taskset -c 1
  { python3 time_otsu.py "$N" | sed 's#^#threshold_otsu/#'; python3 time_ops.py "$N"; } | sed "s/^/${N}T opencv /"
  kornia "${N}T new" "$B/bench_new" env
  kornia "${N}T old" "$B/bench_old" env
done > raw.txt
python3 - <<'P'
import collections, statistics as st
d = collections.defaultdict(list)
for line in open("raw.txt"):
    t, who, case, v = line.split()
    if "constant" not in case:
        d[case, t, who].append(float(v))
assert len(d) == 48, len(d)
print("us: median [min max] of 7 rounds; new = PAR_THRESHOLD, old = 4 Mi limits")
for k in sorted(d):
    v = d[k]
    print(f"{k[0]:42} {k[1]:4} {k[2]:7} {st.median(v):9.1f}  [{min(v):.1f} {max(v):.1f}]")
P

#!/usr/bin/env bash
# Interleaved CPU latency A/B: a base git revision against the working tree, same machine, same
# session, alternating A and B so both sides see the same machine state. CPU only.
#
#   scripts/bench_cpu_ab.sh                 # base = origin/main
#   scripts/bench_cpu_ab.sh 75af843         # any rev
#   RUNS=5 PIN_CORE=3 THREADS=4 ITERS=50000 FEATURES=avx512 scripts/bench_cpu_ab.sh
#
# Writes results/<time>-ab/{A,B}-<i>.json (schema-validated latency documents), env.txt and
# summary.md: per model and path, the median p50 / p99 across runs, the min-max spread of p50,
# and the A/B p50 ratio. On a shared VM look at the spread before trusting a ratio.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${1:-origin/main}
RUNS=${RUNS:-3}
CORE=${PIN_CORE:-2}
THREADS=${THREADS:-1}
ITERS=${ITERS:-20000}
FEAT=${FEATURES:-}
if [ -z "$FEAT" ]; then
  FEAT=avx2
  grep -qE "avx512_?vnni" /proc/cpuinfo 2>/dev/null && FEAT=avx512
fi
ROOT=$PWD
TGT=${CARGO_TARGET_DIR:-$ROOT/target}
OUT=results/$(date +%Y%m%d-%H%M%S)-ab
mkdir -p "$OUT"

WT=$(mktemp -d)
cleanup() { git worktree remove --force "$WT" >/dev/null 2>&1 || true; }
trap cleanup EXIT
git worktree add --quiet --detach "$WT" "$BASE"
echo "== build A ($BASE) and B (working tree), features $FEAT"
(cd "$WT" && CARGO_TARGET_DIR="$TGT/ab-base" cargo build --quiet --release --features "$FEAT" --bin latency)
CARGO_TARGET_DIR="$TGT" cargo build --quiet --release --features "$FEAT" --bin latency
A_BIN=$TGT/ab-base/release/latency
B_BIN=$TGT/release/latency

PIN=()
if command -v taskset >/dev/null; then
  if [ "$THREADS" -gt 1 ]; then PIN=(taskset -c "$CORE-$((CORE + THREADS - 1))"); else PIN=(taskset -c "$CORE"); fi
fi
{
  echo "date: $(date -Iseconds)"
  echo "A: $BASE $(git rev-parse "$BASE")"
  echo "B: $(git rev-parse HEAD)$(git diff --quiet HEAD -- src benches Cargo.toml || echo ' + uncommitted changes')"
  echo "rustc: $(rustc --version)"
  echo "features: $FEAT, threads: $THREADS, iters: $ITERS, runs: $RUNS, pin: ${PIN[*]:-none}"
  lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|L1d|L2|L3" || true
  echo "load average at start: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || echo n/a)"
} > "$OUT/env.txt"

for i in $(seq 1 "$RUNS"); do
  for side in A B; do
    bin=$A_BIN
    [ "$side" = B ] && bin=$B_BIN
    echo "== run $i/$RUNS $side"
    "${PIN[@]}" "$bin" --cpu-only --skip-reference --iters "$ITERS" --threads "$THREADS" \
      --json "$OUT/$side-$i.json" > "$OUT/$side-$i.md"
  done
done
echo "load average at end: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || echo n/a)" >> "$OUT/env.txt"
python3 scripts/summarize_runs.py "A=$OUT/A-*.json" "B=$OUT/B-*.json" --env "$OUT/env.txt" | tee "$OUT/summary.md"

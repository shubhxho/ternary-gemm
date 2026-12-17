#!/usr/bin/env bash
# Interleaved ITCH replay A/B: a base git revision against the working tree on the same slice,
# same model, same pinned core, alternating A and B so both see the same machine state. CPU only.
#
#   scripts/itch_ab.sh                          # base = origin/main, data/itch/slice.itch
#   scripts/itch_ab.sh 06ecb60
#   RUNS=5 PIN_CORE=3 ENGINE=dense SLICE=/big/disk/slice.itch scripts/itch_ab.sh
#
# Writes results/<time>-itch-ab/{A,B}-<i>.{json,md}, env.txt and summary.md: per stage (parse,
# book, features, inference, end to end) the median p50 / p99 across runs, the min-max spread of
# p50, and the A/B ratio. Each replay already checks the engine and the features bit for bit
# against their references; the summary flags any run where that check covered fewer decisions.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${1:-origin/main}
RUNS=${RUNS:-3}
CORE=${PIN_CORE:-2}
ENGINE=${ENGINE:-ternary}
SLICE=${SLICE:-${ITCH_DATA:-data/itch}/slice.itch}
MODEL=${MODEL:-results/itch-20261125/models/$([ "$ENGINE" = dense ] && echo dense || echo qat).tgmlp}
[ -s "$SLICE" ] || { echo "no $SLICE: run scripts/itch_download.sh or set SLICE=" >&2; exit 1; }
FEAT=avx2
grep -qE "avx512_?vnni" /proc/cpuinfo 2>/dev/null && FEAT=avx512
ROOT=$PWD
TGT=${CARGO_TARGET_DIR:-$ROOT/target}
MODEL=$(realpath "$MODEL")
OUT=results/$(date +%Y%m%d-%H%M%S)-itch-ab
mkdir -p "$OUT"

WT=$(mktemp -d)
cleanup() { git worktree remove --force "$WT" >/dev/null 2>&1 || true; }
trap cleanup EXIT
git worktree add --quiet --detach "$WT" "$BASE"
echo "== build A ($BASE) and B (working tree), features $FEAT"
(cd "$WT" && CARGO_TARGET_DIR="$TGT/itch-ab-base" cargo build --quiet --release --no-default-features --features "$FEAT" --bin itch)
CARGO_TARGET_DIR="$TGT" cargo build --quiet --release --no-default-features --features "$FEAT" --bin itch
A_BIN=$TGT/itch-ab-base/release/itch
B_BIN=$TGT/release/itch

PIN=()
command -v taskset >/dev/null && PIN=(taskset -c "$CORE")
{
  echo "date: $(date -Iseconds)"
  echo "A: $BASE $(git rev-parse "$BASE")"
  echo "B: $(git rev-parse HEAD)$(git diff --quiet HEAD -- src Cargo.toml || echo ' + uncommitted changes')"
  echo "rustc: $(rustc --version)"
  echo "features: $FEAT, engine: $ENGINE, model: $MODEL, runs: $RUNS, pin: ${PIN[*]:-none}"
  echo "slice: $SLICE $(stat -c %s "$SLICE") bytes"
  lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|L1d|L2|L3" || true
  echo "load average at start: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || echo n/a)"
} > "$OUT/env.txt"

for i in $(seq 1 "$RUNS"); do
  for side in A B; do
    bin=$A_BIN
    [ "$side" = B ] && bin=$B_BIN
    echo "== run $i/$RUNS $side"
    "${PIN[@]}" "$bin" replay --data "$SLICE" --engine "$ENGINE" --model "$MODEL" \
      --json "$OUT/$side-$i.json" > "$OUT/$side-$i.md"
  done
done
echo "load average at end: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || echo n/a)" >> "$OUT/env.txt"
python3 scripts/summarize_itch_runs.py "A=$OUT/A-*.json" "B=$OUT/B-*.json" --env "$OUT/env.txt" | tee "$OUT/summary.md"

cat > ~/cuda-microbench/scripts/power_run.sh <<'SH'
#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

mkdir -p results

# build
nvcc -O3 src/matmul_bench.cu -o matmul_bench

N=${1:-512}
ITERS=${2:-30}

MODE_LINE="$(sudo nvpmodel -q | head -n 1 | tr -d '\r')"
STAMP="$(date +%Y%m%d_%H%M%S)"
SAFE_MODE="$(echo "$MODE_LINE" | sed 's/[^A-Za-z0-9_-]/_/g')"

echo "Power mode: $MODE_LINE"
echo "Running matmul (N=$N, iters=$ITERS)"
echo "Saving logs to results/"

TS_LOG="results/tegrastats_${SAFE_MODE}_N${N}_${STAMP}.log"
OUT_LOG="results/matmul_${SAFE_MODE}_N${N}_${STAMP}.txt"
CSV_LOG="results/matmul_${SAFE_MODE}_N${N}_${STAMP}.csv"

# Start tegrastats logging (100ms interval)
sudo tegrastats --interval 100 > "$TS_LOG" &
TS_PID=$!

cleanup() {
  sudo kill $TS_PID >/dev/null 2>&1 || true
}
trap cleanup EXIT

./matmul_bench --N "$N" --iters "$ITERS" --csv "$CSV_LOG" | tee "$OUT_LOG"

echo
echo "Saved:"
echo "  $OUT_LOG"
echo "  $TS_LOG"
echo "  $CSV_LOG"
SH

chmod +x ~/cuda-microbench/scripts/power_run.sh


#!/usr/bin/env bash
# One replay run of one arm: engine -> proxy -> AIPerf -> manifest -> metrics.
#
#   ARM=base|pr|pr-hint  REP=1  SUBSET=data/subsets/gpu-s0-n256.jsonl  scripts/run_arm.sh
#
# ENGINE=mock runs the same pipeline against AIPerf's mock server on CPU.
set -euo pipefail

: "${ARM:?base, pr or pr-hint}"
: "${REP:?repetition number}"
: "${SUBSET:?subset jsonl from tracelab-subset}"
ENGINE=${ENGINE:-vllm}
CONCURRENCY=${CONCURRENCY:-16}
DELAY_CAP_S=${DELAY_CAP_S:-120}
RETAIN_S=${RETAIN_S:-30}
RETAIN_PRIORITY=${RETAIN_PRIORITY:-50}
SEED=${SEED:-7}
MODEL=${MODEL:-Qwen/Qwen3-8B}
MODEL_REV=${MODEL_REV:-b968826d9c46dd6066d109eabc6255188de91218}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
KV_BLOCKS=${KV_BLOCKS:-}
ENGINE_PORT=${ENGINE_PORT:-8000}
PROXY_PORT=${PROXY_PORT:-8100}
BENCH_PY=${BENCH_PY:-.venv/bin/python}
BENCH_BIN=$(dirname "$BENCH_PY")
OUT_ROOT=${OUT_ROOT:-runs}

case "$ARM" in
  base) ENGINE_PY=${BASE_PY:-} ; ENGINE_SRC=${BASE_SRC:-} ; POLICY=none ;;
  pr) ENGINE_PY=${PR_PY:-} ; ENGINE_SRC=${PR_SRC:-} ; POLICY=none ;;
  pr-hint) ENGINE_PY=${PR_PY:-} ; ENGINE_SRC=${PR_SRC:-} ; POLICY=session-retain ;;
  *) echo "unknown ARM $ARM" >&2; exit 2 ;;
esac

RUN_DIR="$OUT_ROOT/$ARM-r$REP-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN_DIR"
ENGINE_URL="http://127.0.0.1:$ENGINE_PORT"
PROXY_URL="http://127.0.0.1:$PROXY_PORT"
ROOTS=$("$BENCH_PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['root_sessions'])" "$SUBSET.meta.json")
PIDS=()
cleanup() {
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT

# wait_http URL PID: fail as soon as the process serving URL exits.
wait_http() {
  for _ in $(seq 1 900); do
    curl -sf "$1" >/dev/null && return 0
    kill -0 "$2" 2>/dev/null || { echo "process $2 exited before $1 was ready" >&2; return 1; }
    sleep 1
  done
  echo "timed out waiting for $1" >&2; return 1
}

if [[ "$ENGINE" == mock ]]; then
  ENGINE_ARGS=(--port "$ENGINE_PORT" --ttft 20 --itl 1 --ttft-per-isl-token-ms 0.005)
  "$BENCH_BIN/aiperf-mock-server" "${ENGINE_ARGS[@]}" >"$RUN_DIR/engine.log" 2>&1 &
else
  : "${ENGINE_PY:?set BASE_PY / PR_PY to the engine venv python}"
  ENGINE_ARGS=(
    "$MODEL" --revision "$MODEL_REV" --served-model-name "$MODEL"
    --dtype bfloat16 --max-model-len "$MAX_MODEL_LEN"
    --hf-overrides '{"rope_parameters":{"rope_type":"yarn","rope_theta":1000000,"factor":2.0,"original_max_position_embeddings":32768},"max_position_embeddings":65536}'
    --enable-prefix-caching --enable-prompt-tokens-details
    --gpu-memory-utilization 0.90 --seed 0
    --host 127.0.0.1 --port "$ENGINE_PORT"
  )
  [[ -n "$KV_BLOCKS" ]] && ENGINE_ARGS+=(--num-gpu-blocks-override "$KV_BLOCKS")
  "$(dirname "$ENGINE_PY")/vllm" serve "${ENGINE_ARGS[@]}" >"$RUN_DIR/engine.log" 2>&1 &
fi
PIDS+=($!)
wait_http "$ENGINE_URL/health" "$!"

PREFLIGHT=(--url "$ENGINE_URL" --model "$MODEL")
[[ "$ARM" == pr-hint && "$ENGINE" != mock ]] && PREFLIGHT+=(--expect-hint-parser)
"$BENCH_PY" -I scripts/preflight.py "${PREFLIGHT[@]}" | tee "$RUN_DIR/preflight.log"

PROXY_ARGS=(--upstream "$ENGINE_URL" --port "$PROXY_PORT" --policy "$POLICY"
  --priority "$RETAIN_PRIORITY" --retain-seconds "$RETAIN_S")
"$BENCH_BIN/kv-hint-proxy" "${PROXY_ARGS[@]}" >"$RUN_DIR/proxy.log" 2>&1 &
PIDS+=($!)
wait_http "$PROXY_URL/proxy/stats" "$!"

AIPERF_ARGS=(
  --model "$MODEL" --tokenizer "$MODEL" --tokenizer-revision "$MODEL_REV"
  --endpoint-type chat --streaming --url "$PROXY_URL"
  --custom-dataset-type tracelab --input-file "$SUBSET"
  --no-fixed-schedule --concurrency "$CONCURRENCY" --num-conversations "$ROOTS"
  --inter-turn-delay-cap-seconds "$DELAY_CAP_S" --random-seed "$SEED"
  --extra-inputs ignore_eos:true
  --artifact-dir "$RUN_DIR/aiperf" --export-level raw --ui none
)
[[ -n "${MAX_DURATION_S:-}" ]] && AIPERF_ARGS+=(--benchmark-duration "$MAX_DURATION_S")
"$BENCH_BIN/aiperf" profile "${AIPERF_ARGS[@]}" >"$RUN_DIR/aiperf.log" 2>&1

curl -sf "$PROXY_URL/proxy/stats" >"$RUN_DIR/proxy_stats.json"
curl -sf "$ENGINE_URL/metrics" >"$RUN_DIR/engine_metrics.prom" || true

MANIFEST=(
  "$RUN_DIR" --arm "$ARM" --rep "$REP" --subset "$SUBSET"
  --model "$MODEL" --model-revision "$MODEL_REV"
  --param "engine=$ENGINE" --param "engine_args=${ENGINE_ARGS[*]}"
  --param "proxy_args=${PROXY_ARGS[*]}" --param "aiperf_args=${AIPERF_ARGS[*]//$RUN_DIR/<run_dir>}"
)
[[ -n "${ENGINE_PY:-}" && "$ENGINE" != mock ]] && MANIFEST+=(--engine-python "$ENGINE_PY")
[[ -n "${ENGINE_SRC:-}" ]] && MANIFEST+=(--engine-src "$ENGINE_SRC")
[[ -n "${MODEL_DIR:-}" ]] && MANIFEST+=(--model-dir "$MODEL_DIR")
[[ -n "${ENGINE_DESC:-}" ]] && MANIFEST+=(--param "engine_build=$ENGINE_DESC")
MANIFEST+=(--param "kv_blocks=${KV_BLOCKS:-auto}")
"$BENCH_BIN/replay-manifest" "${MANIFEST[@]}"
"$BENCH_BIN/replay-summarize" run "$RUN_DIR" --subset "$SUBSET" --delay-cap-s "$DELAY_CAP_S" >/dev/null
echo "$RUN_DIR"

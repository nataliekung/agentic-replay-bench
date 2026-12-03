# agentic-replay-bench

Content-free replay of real agentic coding sessions against an OpenAI-compatible
engine, measured per job instead of per request.

The load generator is [AIPerf](https://github.com/ai-dynamo/aiperf) (its built-in
`tracelab` loader); this repo adds only what a controlled A/B needs around it:

| Piece | What it does |
|---|---|
| `tracelab-subset` | Samples session families (a root plus its subagents) from the TraceLab corpus and strips each row to token counts, the prefix split, round/tool timing and pseudonymous ids. Timestamps are shifted per user to the epoch. Writes the subset, its sha256 and the sampling parameters. |
| `kv-hint-proxy` | Pass-through proxy in front of the engine for every arm. In a hint arm it attaches a `kv.retain` hint (vLLM PR #38514 wire format) scoped to the client's per-conversation `X-Correlation-ID`. |
| `scripts/preflight.py` | Stops a run unless the engine reports `prompt_tokens_details.cached_tokens`, and, in a hint arm, unless a malformed hint is rejected with 400 (proof the engine parses hints rather than ignoring the field). |
| `scripts/run_arm.sh` | One run: engine, preflight, proxy, AIPerf, engine metrics scrape, manifest, metrics. `ENGINE=mock` runs the same pipeline on CPU against AIPerf's mock server. |
| `replay-manifest` | GPU, driver, engine version and commit, model revision and weight digests, every argument, trace digest. |
| `replay-summarize` | Per run: jobs/h/GPU, jobs/h/user, new vs reused prefill tokens, TTFT of turns resumed after a tool result (bucketed by the recorded wait), engine counter cross-check. Across runs: mean and 95% CI per arm. |
| `replay-report` | Fills the generated block of a results report (`docs/*-report.md`) from run directories: setup from the manifests, every run, integrity checks, and each arm against `base` per KV capacity with a CI-overlap verdict. |

## Replay semantics

- Closed loop per session (`--no-fixed-schedule`): a turn is sent after the previous
  response completes plus the recorded idle gap, clamped by `--inter-turn-delay-cap-seconds`.
  Trace datasets otherwise default to AIPerf's open-loop fixed schedule.
- `--concurrency N` is N concurrent sessions; a slot is released when a session and its
  subagents finish. `--num-conversations` equals the number of root sessions, so no
  session is replayed twice. With `MAX_DURATION_S` set, the run ends when the window
  closes, usually before every session has started.
- Prompts are random tokens with block-level prefix identity reconstructed from the
  prefix split, so prefix reuse follows the trace without any original content.
- The corpus records how much of each prompt the provider's cache served, not how
  much of it repeats the previous prompt. A provider miss (TTL expiry, partial
  eviction) would otherwise replay as a prompt that shares nothing with the previous
  turn. `tracelab-subset` therefore treats a round whose input did not shrink as an
  append to the previous prompt; rounds that shrank (context compaction) keep the
  recorded value, which is preserved as `recorded_prefix_tokens`.
- AIPerf keys every block id to one trace, so the replay has no prefix sharing across
  sessions (for example a shared system prompt).
  Outputs are forced to the recorded length with `ignore_eos`.

## Quick start (CPU dry run)

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -e '.[dev]' \
  "aiperf-mock-server @ git+https://github.com/ai-dynamo/aiperf@v0.14.0#subdirectory=tests/aiperf_mock_server"
mkdir -p data/tracelab-v0.0.2
curl -L -o data/tracelab-v0.0.2/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.jsonl.gz
.venv/bin/tracelab-subset data/tracelab-v0.0.2/syfi_coding_trace.jsonl.gz \
  -o data/subsets/dry.jsonl --sessions 8 --seed 38 --max-rounds 30
ENGINE=mock ARM=pr-hint REP=1 SUBSET=data/subsets/dry.jsonl CONCURRENCY=4 DELAY_CAP_S=2 \
  scripts/run_arm.sh
.venv/bin/python -m pytest tests -q
```

## Reproducing stage 1

```bash
.venv/bin/tracelab-subset data/tracelab-v0.0.2/syfi_coding_trace.jsonl.gz \
  -o data/subsets/gpu-s0-n256.jsonl --sessions 256 --seed 0
sha256sum data/subsets/gpu-s0-n256.jsonl   # must match the Setup table of the report
export SUBSET=data/subsets/gpu-s0-n256.jsonl MAX_DURATION_S=1800
export BASE_PY=... PR_PY=...   # engine venvs: vLLM at the PR's merge base, and at the PR head
for kv in 6144 7680 9216; do
  for arm in base pr-hint; do ARM=$arm REP=1 KV_BLOCKS=$kv scripts/run_arm.sh; done
done
ARM=pr REP=1 KV_BLOCKS=7680 scripts/run_arm.sh
```

Repeat with `REP=2` and `REP=3`, shuffling the seven runs inside each replicate. The
other knobs (`CONCURRENCY=16`, `DELAY_CAP_S=120`, `RETAIN_S=30`, `RETAIN_PRIORITY=50`,
`SEED=7`) are the script defaults. `ENGINE_DESC` is an optional free-form build label
recorded as `engine_build` in the manifest. Then regenerate the report block:

```bash
.venv/bin/replay-report runs/*/ --into docs/stage1-report.md
```

## Results

- [Stage 1](docs/stage1-report.md): session KV retention hints (vLLM PR #38514) on one H200; per-run summaries in `results/stage1-h200/`.

## Data

Traces come from [TraceLab](https://tracelab.cs.washington.edu) (SyFI Lab, University
of Washington), release v0.0.2, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Subsets produced here are
adaptations: rows are filtered and sampled, fields are removed, and timestamps are
shifted. Please use the data responsibly and do not attempt to re-identify contributors.

Code in this repository is Apache-2.0.

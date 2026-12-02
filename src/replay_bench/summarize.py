"""Job-level metrics for one replay run, and confidence intervals across runs.

``run`` reads AIPerf's per-request export plus the replayed subset and writes
``metrics.json`` next to the export. ``compare`` groups several runs by the
``arm`` field of their ``manifest.json`` and reports mean and 95% CI.

Requests are matched to the trace through AIPerf's own provenance fields
(``source_trace_id``, ``source_outer_idx``, ``source_inner_idx``), which index
the per-trace request array that AIPerf's TraceLab conversion builds. That array
is rebuilt here with the same conversion functions, so a session AIPerf splits
into several conversations (subagents, auxiliary side calls) still lines up.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from aiperf.dataset.loader._tracelab_convert import (
    DEFAULT_MIN_SPAWN_MS,
    build_join_index,
    build_trace,
    group_children_by_parent,
    safe_trace_id,
)

# Block size only shapes synthetic block ids, which the labels do not use.
LABEL_BLOCK_SIZE = 64
# Upper edges (seconds) of the tool-wait buckets used for resumed-turn TTFT.
WAIT_BUCKETS = (1.0, 10.0, 60.0, math.inf)
# Two-sided 95% Student t quantiles by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}

RequestKey = tuple[str, int, int | None]


def request_labels(subset: Path) -> dict[RequestKey, dict[str, Any]]:
    """(trace id, outer index, inner index) -> input kind and recorded idle gap."""
    sessions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with subset.open(encoding="utf-8") as handle:
        for line in handle:
            if line := line.strip():
                row = json.loads(line)
                sessions[row["session_id"]].append(row)

    links, stats = build_join_index(sessions, min_spawn_ms=DEFAULT_MIN_SPAWN_MS)
    children = group_children_by_parent(sessions, links, stats)
    nested = {child for kids in children.values() for child in kids}
    placed: set[str] = set()
    blobs = [
        (
            sid,
            build_trace(
                sid, rows, LABEL_BLOCK_SIZE, children.get(sid), placed_sids=placed
            ),
        )
        for sid, rows in sessions.items()
        if sid not in nested
    ]
    blobs += [
        (sid, build_trace(sid, sessions[sid], LABEL_BLOCK_SIZE))
        for sid in sorted(nested - placed)
    ]

    labels: dict[RequestKey, dict[str, Any]] = {}
    for sid, blob in blobs:
        if blob is None:
            continue
        trace_id = safe_trace_id(sid)
        for outer, request in enumerate(blob["requests"]):
            if request["type"] == "subagent":
                for inner, child in enumerate(request["requests"]):
                    labels[(trace_id, outer, inner)] = _label(child)
            else:
                labels[(trace_id, outer, None)] = _label(request)
    return labels


def _label(request: dict[str, Any]) -> dict[str, Any]:
    kind = "tool_result" if request["input_types"] == ["tool_result"] else "user"
    return {"kind": kind, "gap_s": request["think_time"]}


def record_key(record: dict[str, Any]) -> RequestKey:
    meta = record["metadata"]
    return (
        meta["source_trace_id"],
        meta["source_outer_idx"],
        meta.get("source_inner_idx"),
    )


def _value(record: dict[str, Any], name: str) -> float | None:
    metric = record["metrics"].get(name)
    return None if metric is None else metric["value"]


def _bucket(gap_s: float, cap_s: float | None) -> str:
    gap = gap_s if cap_s is None else min(gap_s, cap_s)
    lower = 0.0
    for upper in WAIT_BUCKETS:
        if gap < upper:
            return f"[{lower:g},{upper:g})s"
        lower = upper
    raise AssertionError("unreachable")


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _ttft_stats(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean_ms": statistics.fmean(values) if values else None,
        "p50_ms": _pct(values, 0.5),
        "p90_ms": _pct(values, 0.9),
    }


def summarize_run(
    export: Path, subset: Path, *, gpus: int, delay_cap_s: float | None
) -> dict[str, Any]:
    records = [
        json.loads(line) for line in export.open(encoding="utf-8") if line.strip()
    ]
    labels = request_labels(subset)

    ok = [
        r for r in records if not r.get("error") and not r["metadata"]["was_cancelled"]
    ]
    starts = [r["metadata"]["request_start_ns"] for r in records]
    ends = [r["metadata"]["request_end_ns"] for r in records]
    makespan_s = (max(ends) - min(starts)) / 1e9

    expected: dict[str, set[RequestKey]] = defaultdict(set)
    for key in labels:
        expected[key[0]].add(key)
    jobs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        jobs[r["metadata"]["source_trace_id"]].append(r)
    done = {record_key(r) for r in ok}
    complete_jobs = [
        (
            max(m["metadata"]["request_end_ns"] for m in members)
            - min(m["metadata"]["request_start_ns"] for m in members)
        )
        / 1e9
        for trace_id, members in jobs.items()
        if expected[trace_id] and expected[trace_id] <= done
    ]

    prompt = sum(_value(r, "usage_prompt_tokens") or 0 for r in ok)
    cached = sum(_value(r, "usage_prompt_cache_read_tokens") or 0 for r in ok)

    resumed: dict[str, list[float]] = defaultdict(list)
    unlabelled = 0
    for r in ok:
        label = labels.get(record_key(r))
        ttft = _value(r, "time_to_first_token")
        if label is None:
            unlabelled += 1
            continue
        if ttft is None or label["kind"] != "tool_result" or label["gap_s"] is None:
            continue
        resumed[_bucket(label["gap_s"], delay_cap_s)].append(ttft)
        resumed["all"].append(ttft)

    return {
        "requests": len(records),
        "requests_ok": len(ok),
        "requests_in_started_jobs": sum(len(expected[t]) for t in jobs),
        "unlabelled_requests": unlabelled,
        "makespan_s": makespan_s,
        "jobs_started": len(jobs),
        "jobs_complete": len(complete_jobs),
        "jobs_per_hour_per_gpu": len(complete_jobs) / (makespan_s / 3600) / gpus,
        "job_latency_mean_s": statistics.fmean(complete_jobs)
        if complete_jobs
        else None,
        "jobs_per_hour_per_user": (
            3600 / statistics.fmean(complete_jobs) if complete_jobs else None
        ),
        "prefill_tokens_total": prompt,
        "prefill_tokens_reused": cached,
        "prefill_tokens_new": prompt - cached,
        "prefill_reuse_ratio": cached / prompt if prompt else None,
        "ttft_resumed_after_tool": {
            k: _ttft_stats(v) for k, v in sorted(resumed.items())
        },
    }


ENGINE_COUNTERS = (
    "vllm:prefix_cache_queries",
    "vllm:prefix_cache_hits",
    "vllm:prompt_tokens",
    "vllm:prompt_tokens_cached",
    "vllm:num_preemptions",
)


def engine_counters(prom_text: str) -> dict[str, float]:
    """Sum engine-side counters from a Prometheus scrape, across label sets.

    Cross-checks the client-side ``cached_tokens`` split; the scrape includes
    the few preflight tokens sent before the replay.
    """
    totals: dict[str, float] = {}
    for line in prom_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name_labels, _, value = line.rpartition(" ")
        name = name_labels.split("{", 1)[0].removesuffix("_total")
        if name in ENGINE_COUNTERS:
            totals[name] = totals.get(name, 0.0) + float(value)
    return totals


def _ci(values: list[float]) -> dict[str, Any]:
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return {"n": n, "mean": mean, "ci95": None}
    half = T95.get(n - 1, 1.96) * statistics.stdev(values) / math.sqrt(n)
    return {"n": n, "mean": mean, "ci95": [mean - half, mean + half]}


COMPARE_KEYS = (
    "jobs_per_hour_per_gpu",
    "jobs_per_hour_per_user",
    "prefill_tokens_new",
    "prefill_tokens_reused",
    "prefill_reuse_ratio",
    "makespan_s",
)


def compare_runs(run_dirs: list[Path]) -> dict[str, Any]:
    """Group runs by ``<arm>@kv<blocks>``; the unit of replication is the run.

    Each run contributes one value per metric (its own mean or percentile), so a
    group of three runs has n=3 regardless of how many requests each run sent.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run_dir in run_dirs:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        kv = manifest["params"].get("kv_blocks", "auto")
        groups[f"{manifest['arm']}@kv{kv}"].append(metrics)

    out: dict[str, Any] = {}
    for group, runs in sorted(groups.items()):
        row = {k: _ci([m[k] for m in runs if m[k] is not None]) for k in COMPARE_KEYS}
        buckets = sorted({b for m in runs for b in m["ttft_resumed_after_tool"]})
        for bucket in buckets:
            for stat in ("mean_ms", "p50_ms", "p90_ms"):
                values = [
                    m["ttft_resumed_after_tool"][bucket][stat]
                    for m in runs
                    if m["ttft_resumed_after_tool"].get(bucket, {}).get(stat)
                    is not None
                ]
                row[f"ttft_resumed_{stat} {bucket}"] = _ci(values) if values else None
        out[group] = row
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="summarize one run directory")
    run.add_argument("run_dir", type=Path)
    run.add_argument("--subset", type=Path, required=True)
    run.add_argument("--gpus", type=int, default=1)
    run.add_argument("--delay-cap-s", type=float, default=None)
    cmp = sub.add_parser("compare", help="group runs by arm, mean and 95%% CI")
    cmp.add_argument("run_dirs", type=Path, nargs="+")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.cmd == "run":
        result = summarize_run(
            args.run_dir / "aiperf" / "profile_export.jsonl",
            args.subset,
            gpus=args.gpus,
            delay_cap_s=args.delay_cap_s,
        )
        prom = args.run_dir / "engine_metrics.prom"
        if prom.exists():
            result["engine_counters"] = engine_counters(prom.read_text("utf-8"))
        (args.run_dir / "metrics.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    else:
        result = compare_runs(args.run_dirs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

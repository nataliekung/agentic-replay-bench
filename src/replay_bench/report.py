"""Render the measured part of a results report from run directories.

Every number in the report comes from the runs' ``manifest.json``,
``metrics.json`` and ``proxy_stats.json``. The generated block replaces the
text between ``<!-- generated:begin -->`` and ``<!-- generated:end -->`` in the
target Markdown file, so the hand-written prose around it never carries a
number that the data does not back.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from replay_bench.summarize import compare_runs

BEGIN = "<!-- generated:begin -->"
END = "<!-- generated:end -->"
BASELINE_ARM = "base"


@dataclass(frozen=True)
class Run:
    name: str
    manifest: dict[str, Any]
    metrics: dict[str, Any]
    proxy: dict[str, Any]

    @property
    def arm(self) -> str:
        return self.manifest["arm"]

    @property
    def kv(self) -> str:
        return str(self.manifest["params"].get("kv_blocks", "auto"))


@dataclass(frozen=True)
class Row:
    label: str
    key: str
    fmt: str


ROWS = (
    Row("Prefix reuse ratio", "prefill_reuse_ratio", "ratio"),
    Row("Resumed-turn TTFT, mean", "ttft_resumed_mean_ms all", "ms"),
    Row("Resumed-turn TTFT, p50", "ttft_resumed_p50_ms all", "ms"),
    Row("Resumed-turn TTFT, p90", "ttft_resumed_p90_ms all", "ms"),
    Row("Resumed TTFT mean, wait [0,1) s", "ttft_resumed_mean_ms [0,1)s", "ms"),
    Row("Resumed TTFT mean, wait [1,10) s", "ttft_resumed_mean_ms [1,10)s", "ms"),
    Row("Resumed TTFT mean, wait [10,60) s", "ttft_resumed_mean_ms [10,60)s", "ms"),
    Row("Resumed TTFT mean, wait >= 60 s", "ttft_resumed_mean_ms [60,inf)s", "ms"),
    Row("Jobs/h/GPU", "jobs_per_hour_per_gpu", "rate"),
    Row("Jobs/h/user", "jobs_per_hour_per_user", "rate"),
)


def load_runs(run_dirs: list[Path]) -> list[Run]:
    def read(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    return sorted(
        (
            Run(
                name=d.name,
                manifest=read(d / "manifest.json"),
                metrics=read(d / "metrics.json"),
                proxy=read(d / "proxy_stats.json"),
            )
            for d in run_dirs
        ),
        key=lambda r: r.manifest["written_at"],
    )


def _num(value: float | None, fmt: str) -> str:
    if value is None:
        return "n/a"
    if fmt == "ratio":
        return f"{value:.3f}"
    if fmt == "ms":
        return f"{value / 1000:.2f} s"
    return f"{value:.1f}"


def _cell(stat: dict[str, Any] | None, fmt: str) -> str:
    if not stat:
        return "n/a"
    ci = stat["ci95"]
    interval = f" [{_num(ci[0], fmt)}, {_num(ci[1], fmt)}]" if ci else ""
    return f"{_num(stat['mean'], fmt)}{interval}"


def verdict(baseline: dict[str, Any] | None, other: dict[str, Any] | None) -> str:
    """Two groups differ only when their 95% intervals do not overlap."""
    if not baseline or not other or not baseline["ci95"] or not other["ci95"]:
        return "n/a"
    (b_lo, b_hi), (o_lo, o_hi) = baseline["ci95"], other["ci95"]
    if o_lo > b_hi:
        return "higher"
    if o_hi < b_lo:
        return "lower"
    return "overlap (not significant)"


def _by_arm(runs: list[Run]) -> dict[str, list[Run]]:
    groups: dict[str, list[Run]] = defaultdict(list)
    for run in runs:
        groups[run.arm].append(run)
    return dict(sorted(groups.items()))


def _versions(runs: list[Run]) -> dict[str, str]:
    return {
        arm: _unique(group, lambda r: r.manifest["params"]["engine_build"])
        for arm, group in _by_arm(runs).items()
    }


def _unique(runs: list[Run], pick) -> str:
    return ", ".join(sorted({str(pick(r)) for r in runs}))


LOAD_FLAGS = (
    "--concurrency",
    "--benchmark-duration",
    "--inter-turn-delay-cap-seconds",
    "--num-conversations",
)
HINT_FLAGS = ("--policy", "--priority", "--retain-seconds")


def _flags(run: Run, field: str, names: tuple[str, ...]) -> str:
    """The named ``--flag value`` pairs of one recorded command line, in order."""
    tokens = run.manifest["params"].get(field, "").split()
    pairs = {tokens[i]: tokens[i + 1] for i in range(len(tokens) - 1)}
    return " ".join(f"{name} {pairs[name]}" for name in names if name in pairs)


def setup_section(runs: list[Run]) -> list[str]:
    first = runs[0].manifest
    meta = first["trace"]["meta"]
    lines = [
        "### Setup (from the run manifests)",
        "",
        "| Item | Value |",
        "|---|---|",
        (
            f"| GPU | {_unique(runs, lambda r: r.manifest['gpu'][0]['name'])}, "
            f"driver {_unique(runs, lambda r: r.manifest['gpu'][0]['driver_version'])} |"
        ),
        f"| Model | {first['model']['id']} @ `{first['model']['revision']}` |",
        f"| Client | AIPerf {_unique(runs, lambda r: r.manifest['client']['aiperf'])} |",
        (
            f"| Trace | `{first['trace']['path']}`, sha256 `{first['trace']['sha256']}`; "
            f"{meta['root_sessions']} root sessions ({meta['subagent_sessions']} with "
            f"subagents), {meta['rows']} rounds, {meta['input_tokens']:,} input tokens |"
        ),
    ]
    lines += [
        f"| Engine build, `{arm}` | `{b}` |" for arm, b in _versions(runs).items()
    ]
    lines += [
        f"| Proxy, `{arm}` | `{_unique(group, lambda r: _flags(r, 'proxy_args', HINT_FLAGS))}` |"
        for arm, group in _by_arm(runs).items()
    ]
    lines += [
        f"| Load flags | `{_unique(runs, lambda r: _flags(r, 'aiperf_args', LOAD_FLAGS))}` |",
        f"| KV capacities (GPU blocks) | {_unique(runs, lambda r: r.kv)} |",
        (
            f"| Runs | {len(runs)}, from {runs[0].manifest['written_at']} "
            f"to {runs[-1].manifest['written_at']} |"
        ),
        "",
    ]
    return lines


def runs_section(runs: list[Run]) -> list[str]:
    lines = [
        "### Every run, in execution order",
        "",
        (
            "| Run | Arm | KV blocks | Jobs complete / started | Requests ok / sent "
            "| Reuse ratio | Preemptions | Hinted / chat requests |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        m = r.metrics
        preempt = m.get("engine_counters", {}).get("vllm:num_preemptions")
        lines.append(
            f"| {r.name} | {r.arm} | {r.kv} | {m['jobs_complete']} / {m['jobs_started']} "
            f"| {m['requests_ok']} / {m['requests']} "
            f"| {_num(m['prefill_reuse_ratio'], 'ratio')} "
            f"| {'n/a' if preempt is None else int(preempt)} "
            f"| {r.proxy['hinted']} / {r.proxy['chat_requests']} |"
        )
    return [*lines, ""]


def checks_section(runs: list[Run]) -> list[str]:
    failed = sum(r.metrics["requests"] - r.metrics["requests_ok"] for r in runs)
    unlabelled = sum(r.metrics["unlabelled_requests"] for r in runs)
    hinted = defaultdict(lambda: [0, 0])
    for r in runs:
        hinted[r.arm][0] += r.proxy["hinted"]
        hinted[r.arm][1] += r.proxy["chat_requests"]
    excess = [
        (
            r.metrics["engine_counters"]["vllm:prompt_tokens"]
            - r.metrics["prefill_tokens_total"]
        )
        / r.metrics["prefill_tokens_total"]
        for r in runs
        if "engine_counters" in r.metrics
    ]
    lines = [
        "### Integrity checks",
        "",
        f"- Failed or cancelled requests across all runs: {failed}.",
        f"- Requests that did not match a trace round: {unlabelled}.",
    ]
    lines += [
        f"- Arm `{arm}`: {h} of {c} chat requests carried a hint."
        for arm, (h, c) in sorted(hinted.items())
    ]
    if excess:
        lines.append(
            "- Engine-side prompt tokens exceed the client-side total by "
            f"{min(excess):.2%} to {max(excess):.2%} per run."
        )
    return [*lines, ""]


def comparison_section(compare: dict[str, Any], arm: str, kvs: list[str]) -> list[str]:
    lines = [f"### `{arm}` vs `{BASELINE_ARM}`, mean [95% CI] over runs", ""]
    for kv in kvs:
        base = compare.get(f"{BASELINE_ARM}@kv{kv}")
        other = compare.get(f"{arm}@kv{kv}")
        if not base or not other:
            continue
        n = base["prefill_reuse_ratio"]["n"], other["prefill_reuse_ratio"]["n"]
        lines += [
            f"**KV capacity {kv} blocks** (n = {n[0]} and {n[1]} runs)",
            "",
            f"| Metric | `{BASELINE_ARM}` | `{arm}` | `{arm}` vs `{BASELINE_ARM}` |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {row.label} | {_cell(base.get(row.key), row.fmt)} "
            f"| {_cell(other.get(row.key), row.fmt)} "
            f"| {verdict(base.get(row.key), other.get(row.key))} |"
            for row in ROWS
        ]
        lines.append("")
    return lines


def render(run_dirs: list[Path]) -> str:
    runs = load_runs(run_dirs)
    compare = compare_runs(run_dirs)
    kvs = sorted(
        {r.kv for r in runs},
        key=lambda k: (not k.isdigit(), int(k) if k.isdigit() else 0),
    )
    arms = sorted({r.arm for r in runs} - {BASELINE_ARM})
    lines = [*setup_section(runs), *runs_section(runs), *checks_section(runs)]
    for arm in arms:
        lines += comparison_section(compare, arm, kvs)
    return "\n".join(lines).rstrip() + "\n"


def splice(document: str, block: str) -> str:
    head, sep, rest = document.partition(BEGIN)
    _, sep_end, tail = rest.partition(END)
    if not sep or not sep_end:
        raise SystemExit(f"target must contain {BEGIN} and {END}")
    return f"{head}{BEGIN}\n{block}{END}{tail}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument(
        "--into", type=Path, required=True, help="Markdown file to update"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    document = args.into.read_text(encoding="utf-8")
    args.into.write_text(splice(document, render(args.run_dirs)), encoding="utf-8")


if __name__ == "__main__":
    main()

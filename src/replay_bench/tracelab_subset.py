"""Cut a replay subset out of the TraceLab corpus.

The output is still TraceLab-shaped JSONL, so AIPerf's built-in ``tracelab``
loader replays it unchanged. Each row keeps only what replay needs: token
counts, the prefix split that encodes prefix reuse, round/tool timing, and the
pseudonymous ids that link rounds, sessions and subagents. Timestamps are
shifted so every user's first event is at the Unix epoch.

``prefix_tokens`` is rewritten from provider cache accounting to content prefix.
The corpus records how much of a prompt the provider's cache served, which drops
whenever the provider evicts or a cache TTL lapses, even though the conversation
only grew. AIPerf turns that field into block identity, so a provider miss would
replay as a prompt that shares nothing with the previous one. A round whose input
did not shrink is treated as an append to the previous round's prompt; a round
whose input shrank (context compaction) keeps the recorded value. The recorded
value is kept as ``recorded_prefix_tokens``.

Sampling is by session family (a root session plus the subagent sessions that
AIPerf's own join assigns to it), so replayed subagents never lose their parent.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aiperf.dataset.loader._tracelab_convert import (
    DEFAULT_MIN_SPAWN_MS,
    build_join_index,
    order_rounds,
    parse_ts,
)

ROW_FIELDS = (
    "provider",
    "model",
    "user",
    "project",
    "session_id",
    "round_index",
    "input_tokens_total",
    "prefix_tokens",
    "newly_append_tokens",
    "output_tokens",
    "reasoning_output_tokens",
    "first_input_event_type",
)
EVENT_FIELDS = ("event_type", "timestamp")
TOOL_FIELDS = ("tool_name", "emitted_at", "result_at", "tool_wall_latency_ms")
TIMESTAMP_KEYS = ("timestamp", "emitted_at", "result_at")


def minimize(row: dict[str, Any]) -> dict[str, Any]:
    out = {k: row.get(k) for k in ROW_FIELDS}
    out["timing_events"] = [
        {k: e.get(k) for k in EVENT_FIELDS} for e in row.get("timing_events") or []
    ]
    out["tools"] = [{k: t.get(k) for k in TOOL_FIELDS} for t in row.get("tools") or []]
    return out


def restore_content_prefix(rows: list[dict[str, Any]]) -> int:
    """Rewrite one session's prefix split in place; return the rows changed."""
    changed = 0
    prev_total: int | None = None
    for _, _, row in order_rounds(rows):
        total = int(row.get("input_tokens_total") or 0)
        recorded = min(int(row.get("prefix_tokens") or 0), total)
        row["recorded_prefix_tokens"] = row.get("prefix_tokens")
        prefix = recorded
        if prev_total is not None and prev_total <= total and recorded < prev_total:
            prefix = prev_total
            changed += 1
        row["prefix_tokens"] = prefix
        row["newly_append_tokens"] = total - prefix
        prev_total = total
    return changed


def read_sessions(path: Path) -> dict[str, list[dict[str, Any]]]:
    sessions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line := line.strip():
                row = json.loads(line)
                if row.get("session_id"):
                    sessions[row["session_id"]].append(minimize(row))
    return dict(sessions)


def families(
    sessions: dict[str, list[dict[str, Any]]], min_spawn_ms: int
) -> dict[str, list[str]]:
    """Root session id -> [root, *descendants], using AIPerf's subagent join."""
    links, _ = build_join_index(sessions, min_spawn_ms=min_spawn_ms)
    children: dict[str, list[str]] = defaultdict(list)
    for child, spawn in links.items():
        children[spawn.parent_sid].append(child)

    def walk(sid: str) -> Iterator[str]:
        yield sid
        for child in sorted(children.get(sid, ())):
            yield from walk(child)

    return {sid: list(walk(sid)) for sid in sorted(sessions) if sid not in links}


def peak_context(rows: Iterable[dict[str, Any]]) -> int:
    return max(int(r.get("input_tokens_total") or 0) for r in rows)


def eligible(
    root: str,
    members: list[str],
    sessions: dict[str, list[dict[str, Any]]],
    *,
    providers: set[str],
    max_context: int,
    min_rounds: int,
    max_rounds: int,
) -> bool:
    root_rows = sessions[root]
    if root_rows[0].get("provider") not in providers:
        return False
    if not min_rounds <= len(root_rows) <= max_rounds:
        return False
    return all(peak_context(sessions[sid]) <= max_context for sid in members)


def rebase_per_user(rows: list[dict[str, Any]]) -> None:
    """Shift timestamps in place so each user's earliest event is at the epoch."""
    origin: dict[Any, float] = {}
    for row in rows:
        for stamp in _timestamps(row):
            user = row.get("user")
            origin[user] = min(origin.get(user, stamp), stamp)
    for row in rows:
        base = origin.get(row.get("user"), 0.0)
        for item in row["timing_events"] + row["tools"]:
            for key in TIMESTAMP_KEYS:
                if item.get(key):
                    item[key] = _iso(parse_ts(item[key]) - base)


def _timestamps(row: dict[str, Any]) -> Iterator[float]:
    for item in row["timing_events"] + row["tools"]:
        for key in TIMESTAMP_KEYS:
            if item.get(key):
                yield parse_ts(item[key])


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, tz=UTC).isoformat(timespec="microseconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_subset(args: argparse.Namespace) -> dict[str, Any]:
    sessions = read_sessions(args.input)
    fams = families(sessions, args.min_spawn_ms)
    pool = [
        root
        for root, members in fams.items()
        if eligible(
            root,
            members,
            sessions,
            providers=set(args.providers),
            max_context=args.max_context,
            min_rounds=args.min_rounds,
            max_rounds=args.max_rounds,
        )
    ]
    if len(pool) < args.sessions:
        raise SystemExit(
            f"only {len(pool)} eligible root sessions, {args.sessions} requested"
        )
    picked = sorted(random.Random(args.seed).sample(pool, args.sessions))

    members = [sid for root in picked for sid in fams[root]]
    repaired = sum(restore_content_prefix(sessions[sid]) for sid in members)
    rows = [row for sid in members for row in sessions[sid]]
    rebase_per_user(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    return {
        "source": str(args.input.name),
        "source_sha256": sha256_file(args.input),
        "output_sha256": sha256_file(args.output),
        "params": {
            "sessions": args.sessions,
            "seed": args.seed,
            "providers": sorted(args.providers),
            "max_context": args.max_context,
            "min_rounds": args.min_rounds,
            "max_rounds": args.max_rounds,
            "min_spawn_ms": args.min_spawn_ms,
        },
        "eligible_roots": len(pool),
        "root_sessions": len(picked),
        "subagent_sessions": sum(len(fams[r]) - 1 for r in picked),
        "rows": len(rows),
        "input_tokens": sum(int(r["input_tokens_total"] or 0) for r in rows),
        "prefix_tokens": sum(int(r["prefix_tokens"] or 0) for r in rows),
        "recorded_prefix_tokens": sum(
            int(r.get("recorded_prefix_tokens") or 0) for r in rows
        ),
        "prefix_restored_rows": repaired,
        "tool_calls": sum(len(r["tools"]) for r in rows),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="TraceLab JSONL, optionally gzipped")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--sessions", type=int, required=True, help="root sessions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--providers", nargs="+", default=["claude", "codex"], metavar="PROVIDER"
    )
    parser.add_argument("--max-context", type=int, default=65536)
    parser.add_argument("--min-rounds", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=200)
    parser.add_argument("--min-spawn-ms", type=int, default=DEFAULT_MIN_SPAWN_MS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    meta = build_subset(args)
    meta_path = args.output.with_name(args.output.name + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

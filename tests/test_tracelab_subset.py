import gzip
import json

from aiperf.dataset.loader.tracelab_trace import TraceLabTraceDatasetLoader

from replay_bench.tracelab_subset import families, main, minimize, rebase_per_user


def _row(sid, idx, start, *, user="u1", tokens=1000, prefix=0, tools=()):
    return {
        "provider": "claude",
        "model": "m",
        "user": user,
        "project": "p1",
        "session_id": sid,
        "round_index": idx,
        "input_tokens_total": tokens,
        "prefix_tokens": prefix,
        "newly_append_tokens": tokens - prefix,
        "output_tokens": 10,
        "reasoning_output_tokens": None,
        "first_input_event_type": "tool_result" if idx else "user_message",
        "current_user_message_chars": 123,
        "trace_key": "secret-ish",
        "timing_events": [
            {"event_type": "user_message", "timestamp": start, "content_chars": 9},
            {
                "event_type": "text",
                "timestamp": start.replace(":00.", ":01."),
                "source": "x",
            },
        ],
        "tools": list(tools),
    }


def _tool(name, emitted, result, latency_ms):
    return {
        "tool_name": name,
        "emitted_at": emitted,
        "result_at": result,
        "tool_wall_latency_ms": latency_ms,
        "command_skeleton": "rm -rf",
        "executables": ["rm"],
    }


def test_minimize_keeps_only_replay_fields():
    row = _row("s", 0, "2026-01-01T00:00:00.000Z", tools=[_tool("Bash", "a", "b", 5)])
    out = minimize(row)
    assert "trace_key" not in out and "current_user_message_chars" not in out
    assert out["timing_events"][0] == {
        "event_type": "user_message",
        "timestamp": "2026-01-01T00:00:00.000Z",
    }
    assert out["tools"] == [
        {
            "tool_name": "Bash",
            "emitted_at": "a",
            "result_at": "b",
            "tool_wall_latency_ms": 5,
        }
    ]


def test_rebase_is_per_user_and_keeps_gaps():
    rows = [
        minimize(_row("a", 0, "2026-01-01T10:00:00.000Z", user="u1")),
        minimize(_row("a", 1, "2026-01-01T10:05:00.000Z", user="u1")),
        minimize(_row("b", 0, "2026-03-01T08:00:00.000Z", user="u2")),
    ]
    rebase_per_user(rows)
    assert (
        rows[0]["timing_events"][0]["timestamp"] == "1970-01-01T00:00:00.000000+00:00"
    )
    assert (
        rows[1]["timing_events"][0]["timestamp"] == "1970-01-01T00:05:00.000000+00:00"
    )
    assert (
        rows[2]["timing_events"][0]["timestamp"] == "1970-01-01T00:00:00.000000+00:00"
    )


def _family_sessions():
    spawn = _tool(
        "Agent", "2026-01-01T00:00:02.000Z", "2026-01-01T00:01:00.000Z", 58000
    )
    parent = [
        minimize(_row("claude:parent", 0, "2026-01-01T00:00:00.000Z", tools=[spawn])),
        minimize(
            _row(
                "claude:parent", 1, "2026-01-01T00:02:00.000Z", tokens=2000, prefix=1000
            )
        ),
    ]
    child = [
        minimize(_row("claude:child", 0, "2026-01-01T00:00:10.000Z", tokens=90000))
    ]
    return {"claude:parent": parent, "claude:child": child}


def test_families_group_subagent_under_its_root():
    assert families(_family_sessions(), 10000) == {
        "claude:parent": ["claude:parent", "claude:child"]
    }


def test_output_is_loadable_by_aiperf_and_filters_on_family_context(tmp_path):
    source = tmp_path / "trace.jsonl.gz"
    rows = [r for rs in _family_sessions().values() for r in rs]
    rows += [
        _row("claude:solo", i, f"2026-01-02T00:0{i}:00.000Z", user="u2")
        for i in range(2)
    ]
    with gzip.open(source, "wt") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)
    out = tmp_path / "subset.jsonl"

    main(
        [
            str(source),
            "-o",
            str(out),
            "--sessions",
            "1",
            "--min-rounds",
            "2",
            "--max-context",
            "65536",
        ]
    )

    kept = {json.loads(line)["session_id"] for line in out.open()}
    assert kept == {"claude:solo"}, (
        "the parent's 90k-token child must exclude its family"
    )
    meta = json.loads(out.with_name(out.name + ".meta.json").read_text())
    assert meta["eligible_roots"] == 1 and meta["rows"] == 2
    assert TraceLabTraceDatasetLoader.can_load(filename=out)


def test_content_prefix_survives_a_provider_cache_miss_but_not_compaction():
    from replay_bench.tracelab_subset import restore_content_prefix

    rows = [
        minimize(_row("s", 0, "2026-01-01T00:00:00.000Z", tokens=1000, prefix=200)),
        minimize(_row("s", 1, "2026-01-01T00:01:00.000Z", tokens=1500, prefix=0)),
        minimize(_row("s", 2, "2026-01-01T00:02:00.000Z", tokens=400, prefix=100)),
        minimize(_row("s", 3, "2026-01-01T00:03:00.000Z", tokens=600, prefix=400)),
    ]
    assert restore_content_prefix(rows) == 1
    assert [r["prefix_tokens"] for r in rows] == [200, 1000, 100, 400]
    assert [r["newly_append_tokens"] for r in rows] == [800, 500, 300, 200]
    assert [r["recorded_prefix_tokens"] for r in rows] == [200, 0, 100, 400]

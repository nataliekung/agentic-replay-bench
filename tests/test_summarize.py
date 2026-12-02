import json
import math

import pytest

from replay_bench.summarize import (
    _bucket,
    _ci,
    engine_counters,
    request_labels,
    summarize_run,
)


def _stamp(seconds):
    return f"1970-01-01T00:{int(seconds) // 60:02d}:{seconds % 60:06.3f}+00:00"


def _round(sid, idx, start_s, end_s, kind, tools=()):
    return {
        "provider": "claude",
        "model": "m",
        "user": "u",
        "project": "p",
        "session_id": sid,
        "round_index": idx,
        "input_tokens_total": 100 * (idx + 1),
        "prefix_tokens": 100 * idx,
        "output_tokens": 10,
        "first_input_event_type": kind,
        "timing_events": [
            {"event_type": kind, "timestamp": _stamp(start_s)},
            {"event_type": "text", "timestamp": _stamp(end_s)},
        ],
        "tools": list(tools),
    }


def _record(trace, outer, start_s, end_s, ttft_ms, prompt, cached, inner=None):
    return {
        "metadata": {
            "source_trace_id": trace,
            "source_outer_idx": outer,
            "source_inner_idx": inner,
            "request_start_ns": int(start_s * 1e9),
            "request_end_ns": int(end_s * 1e9),
            "was_cancelled": False,
        },
        "metrics": {
            "time_to_first_token": {"value": ttft_ms},
            "usage_prompt_tokens": {"value": prompt},
            "usage_prompt_cache_read_tokens": {"value": cached},
        },
    }


def _write(path, items):
    path.write_text("".join(json.dumps(i) + "\n" for i in items))
    return path


def test_wait_bucket_applies_the_replay_cap():
    assert _bucket(0.5, None) == "[0,1)s"
    assert _bucket(300.0, 120.0) == "[60,inf)s"
    assert _bucket(30.0, 20.0) == "[10,60)s"


def test_ci_uses_student_t_for_three_runs():
    ci = _ci([1.0, 2.0, 3.0])
    assert ci["mean"] == 2.0
    assert ci["ci95"][1] - 2.0 == pytest.approx(4.303 / math.sqrt(3))


def test_labels_index_subagent_requests_inside_their_marker(tmp_path):
    spawn = {
        "tool_name": "Agent",
        "emitted_at": _stamp(2),
        "result_at": _stamp(40),
        "tool_wall_latency_ms": 38000,
    }
    subset = _write(
        tmp_path / "subset.jsonl",
        [
            _round("claude:root", 0, 0, 1, "user_message", tools=[spawn]),
            _round("claude:root", 1, 50, 51, "tool_result"),
            _round("claude:child", 0, 5, 6, "user_message"),
            _round("claude:child", 1, 8, 9, "tool_result"),
        ],
    )
    labels = request_labels(subset)
    assert sorted(labels) == [
        ("claude_root", 0, None),
        ("claude_root", 1, 0),
        ("claude_root", 1, 1),
        ("claude_root", 2, None),
    ]
    assert labels[("claude_root", 1, 1)] == {"kind": "tool_result", "gap_s": 2.0}


def test_run_counts_only_complete_jobs_and_splits_prefill(tmp_path):
    subset = _write(
        tmp_path / "subset.jsonl",
        [
            _round("claude:a", 0, 0, 1, "user_message"),
            _round("claude:a", 1, 6, 7, "tool_result"),
            _round("claude:b", 0, 0, 1, "user_message"),
            _round("claude:b", 1, 2, 3, "tool_result"),
        ],
    )
    export = _write(
        tmp_path / "profile_export.jsonl",
        [
            _record("claude_a", 0, 0, 10, 50, 100, 0),
            _record("claude_a", 1, 20, 30, 40, 200, 150),
            _record("claude_b", 0, 0, 36, 60, 100, 0),
        ],
    )

    m = summarize_run(export, subset, gpus=1, delay_cap_s=None)

    assert (m["jobs_started"], m["jobs_complete"], m["unlabelled_requests"]) == (
        2,
        1,
        0,
    )
    assert m["makespan_s"] == 36.0
    assert m["jobs_per_hour_per_gpu"] == pytest.approx(100.0)
    assert m["jobs_per_hour_per_user"] == pytest.approx(120.0)
    assert (m["prefill_tokens_new"], m["prefill_tokens_reused"]) == (250, 150)
    assert m["ttft_resumed_after_tool"]["[1,10)s"]["n"] == 1
    assert m["ttft_resumed_after_tool"]["all"]["mean_ms"] == 40


def test_engine_counters_sum_label_sets_and_drop_total_suffix():
    prom = (
        "# HELP vllm:prefix_cache_hits_total hits\n"
        'vllm:prefix_cache_hits_total{model_name="m",engine="0"} 30.0\n'
        'vllm:prefix_cache_hits_total{model_name="m",engine="1"} 12.0\n'
        'vllm:prefix_cache_queries_total{model_name="m"} 100.0\n'
        'vllm:kv_cache_usage_perc{model_name="m"} 0.5\n'
    )
    assert engine_counters(prom) == {
        "vllm:prefix_cache_hits": 42.0,
        "vllm:prefix_cache_queries": 100.0,
    }


def test_compare_groups_by_arm_and_kv_level(tmp_path):
    from replay_bench.summarize import COMPARE_KEYS, compare_runs

    def run(name, arm, kv, ttft):
        d = tmp_path / name
        d.mkdir()
        (d / "manifest.json").write_text(
            json.dumps({"arm": arm, "params": {"kv_blocks": kv}})
        )
        metrics = {k: 1.0 for k in COMPARE_KEYS}
        metrics["ttft_resumed_after_tool"] = {"all": {"mean_ms": ttft}}
        (d / "metrics.json").write_text(json.dumps(metrics))
        return d

    dirs = [
        run("a", "base", "6144", 10.0),
        run("b", "base", "6144", 30.0),
        run("c", "base", "9216", 5.0),
    ]
    out = compare_runs(dirs)
    assert sorted(out) == ["base@kv6144", "base@kv9216"]
    assert out["base@kv6144"]["ttft_resumed_mean_ms all"]["mean"] == 20.0
    assert out["base@kv6144"]["ttft_resumed_mean_ms all"]["n"] == 2
    assert out["base@kv6144"]["ttft_resumed_p90_ms all"] is None

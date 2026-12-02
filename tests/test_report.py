import json

import pytest

from replay_bench.report import BEGIN, END, render, splice, verdict


def _stat(lo, hi):
    return {"n": 3, "mean": (lo + hi) / 2, "ci95": [lo, hi]}


def _run(root, name, arm, kv, written_at, reuse, ttft_ms, hinted):
    run_dir = root / name
    run_dir.mkdir()
    manifest = {
        "arm": arm,
        "written_at": written_at,
        "gpu": [{"name": "GPU", "driver_version": "1"}],
        "model": {"id": "m", "revision": "r"},
        "client": {"aiperf": "0.14.0"},
        "params": {"kv_blocks": kv, "engine_build": f"build-{arm}"},
        "trace": {
            "path": "t.jsonl",
            "sha256": "abc",
            "meta": {
                "root_sessions": 2,
                "subagent_sessions": 0,
                "rows": 4,
                "input_tokens": 1000,
            },
        },
    }
    metrics = {
        "requests": 10,
        "requests_ok": 10,
        "unlabelled_requests": 0,
        "jobs_started": 2,
        "jobs_complete": 2,
        "jobs_per_hour_per_gpu": 10.0,
        "jobs_per_hour_per_user": 5.0,
        "prefill_tokens_total": 1000,
        "prefill_tokens_reused": int(1000 * reuse),
        "prefill_tokens_new": 1000 - int(1000 * reuse),
        "prefill_reuse_ratio": reuse,
        "makespan_s": 100.0,
        "ttft_resumed_after_tool": {
            "all": {"n": 5, "mean_ms": ttft_ms, "p50_ms": ttft_ms, "p90_ms": ttft_ms}
        },
        "engine_counters": {"vllm:prompt_tokens": 1010, "vllm:num_preemptions": 0},
    }
    proxy = {"hinted": hinted, "chat_requests": 10}
    for file, body in (
        ("manifest.json", manifest),
        ("metrics.json", metrics),
        ("proxy_stats.json", proxy),
    ):
        (run_dir / file).write_text(json.dumps(body))
    return run_dir


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (_stat(0.45, 0.55), "overlap (not significant)"),
        (_stat(0.61, 0.70), "higher"),
        (_stat(0.30, 0.39), "lower"),
    ],
)
def test_verdict_calls_a_difference_only_without_interval_overlap(other, expected):
    assert verdict(_stat(0.40, 0.60), other) == expected


def test_render_compares_each_kv_point_against_base(tmp_path):
    dirs = [
        _run(
            tmp_path,
            f"{arm}-{rep}",
            arm,
            "100",
            f"2026-01-01T00:0{i}:00",
            reuse,
            ttft,
            hint,
        )
        for i, (arm, rep, reuse, ttft, hint) in enumerate(
            [
                ("base", 1, 0.50, 1000.0, 0),
                ("pr-hint", 1, 0.80, 400.0, 10),
                ("base", 2, 0.52, 1010.0, 0),
                ("pr-hint", 2, 0.82, 420.0, 10),
            ]
        )
    ]

    block = render(dirs)

    assert "**KV capacity 100 blocks** (n = 2 and 2 runs)" in block
    assert "| Prefix reuse ratio | 0.510 [" in block
    reuse_row = next(
        line for line in block.splitlines() if "Prefix reuse ratio" in line
    )
    assert reuse_row.endswith("| higher |")
    ttft_row = next(line for line in block.splitlines() if "TTFT, mean" in line)
    assert ttft_row.endswith("| lower |")
    assert "Arm `pr-hint`: 20 of 20 chat requests carried a hint." in block
    assert "by 1.00% to 1.00% per run" in block


def test_splice_replaces_only_the_generated_block():
    document = f"intro\n{BEGIN}\nold\n{END}\noutro\n"

    assert splice(document, "new\n") == f"intro\n{BEGIN}\nnew\n{END}\noutro\n"


def test_splice_refuses_a_document_without_markers():
    with pytest.raises(SystemExit):
        splice("no markers", "new\n")

import asyncio
import json

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from replay_bench.kv_hint_proxy import make_app, session_retain


async def _exchange(hint, headers):
    seen = []

    async def upstream_chat(request):
        seen.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in (b"data: 1\n\n", b"data: 2\n\n", b"data: [DONE]\n\n"):
            await response.write(chunk)
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", upstream_chat)
    async with TestServer(upstream) as up:
        proxy = make_app(str(up.make_url("")).rstrip("/"), hint)
        async with TestClient(TestServer(proxy)) as client:
            resp = await client.post(
                "/v1/chat/completions", json={"model": "m"}, headers=headers
            )
            body = await resp.read()
            stats = await (await client.get("/proxy/stats")).json()
    return seen[0], body, stats


def test_hint_arm_scopes_retention_to_the_session():
    sent, body, stats = asyncio.run(
        _exchange(session_retain(50, 30.0), {"X-Correlation-ID": "conv-1"})
    )
    payload = sent["kv_hints"]["actions"][0]["payload"]
    assert payload["scope"] == "conv-1"
    assert payload["directives"] == [
        {"start": 0, "end": None, "priority": 50, "duration": 30.0},
        {"covers_output": True, "priority": 50, "duration": 30.0},
    ]
    assert body == b"data: 1\n\ndata: 2\n\ndata: [DONE]\n\n"
    assert stats["hinted"] == 1


def test_control_arm_forwards_the_body_unchanged():
    sent, _, stats = asyncio.run(_exchange(None, {"X-Correlation-ID": "conv-1"}))
    assert sent == {"model": "m"}
    assert stats == {"requests": 1, "chat_requests": 1, "hinted": 0, "no_scope": 0}


def test_request_without_session_header_is_not_hinted():
    sent, _, stats = asyncio.run(_exchange(session_retain(50, 30.0), {}))
    assert "kv_hints" not in sent
    assert stats["no_scope"] == 1


def test_message_ids_are_unique_per_request():
    hint = session_retain(50, 30.0)
    ids = {json.dumps(hint("s", n)["message_id"]) for n in range(3)}
    assert len(ids) == 3

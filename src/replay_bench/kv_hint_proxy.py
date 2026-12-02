"""Pass-through HTTP proxy that can attach ``kv.retain`` hints to chat requests.

Every arm of an experiment runs behind this proxy so the extra hop is the same
for all of them; only the hint arm sets ``--policy session-retain``. The hint
scope is the client's per-conversation correlation header, so each replayed
session holds its own retention.

Wire format: vLLM PR #38514 (``kv_hints`` envelope, ``kv.retain`` action).
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Callable
from typing import Any

from aiohttp import ClientSession, ClientTimeout, web

CHAT_PATH = "/v1/chat/completions"
SCOPE_HEADER = "X-Correlation-ID"
HOP_HEADERS = frozenset(
    {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}
)

HintFn = Callable[[str, int], dict[str, Any]]
CLIENT = web.AppKey("client", ClientSession)


def session_retain(priority: int, duration_s: float) -> HintFn:
    """Protect the whole prompt and the generated tail for ``duration_s``."""

    def hint(scope: str, seq: int) -> dict[str, Any]:
        return {
            "protocol_version": "0.1",
            "message_id": f"{scope}:{seq}",
            "actions": [
                {
                    "action_id": f"{scope}:{seq}:retain",
                    "action_type": "kv.retain",
                    "action_version": "1.0",
                    "payload": {
                        "scope": scope,
                        "directives": [
                            {
                                "start": 0,
                                "end": None,
                                "priority": priority,
                                "duration": duration_s,
                            },
                            {
                                "covers_output": True,
                                "priority": priority,
                                "duration": duration_s,
                            },
                        ],
                    },
                }
            ],
        }

    return hint


def make_app(upstream: str, hint: HintFn | None) -> web.Application:
    app = web.Application(client_max_size=256 * 1024 * 1024)
    stats = {"requests": 0, "chat_requests": 0, "hinted": 0, "no_scope": 0}
    seq = itertools.count()

    async def client_ctx(app: web.Application):
        app[CLIENT] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=30))
        yield
        await app[CLIENT].close()

    async def stats_handler(_: web.Request) -> web.Response:
        return web.json_response(stats)

    async def forward(request: web.Request) -> web.StreamResponse:
        stats["requests"] += 1
        body = await request.read()
        if request.method == "POST" and request.path == CHAT_PATH:
            stats["chat_requests"] += 1
            if hint is not None:
                scope = request.headers.get(SCOPE_HEADER)
                if scope:
                    payload = json.loads(body)
                    payload["kv_hints"] = hint(scope, next(seq))
                    body = json.dumps(payload).encode()
                    stats["hinted"] += 1
                else:
                    stats["no_scope"] += 1

        headers = {
            k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS
        }
        async with app[CLIENT].request(
            request.method,
            upstream + request.path_qs,
            headers=headers,
            data=body,
        ) as upstream_resp:
            response = web.StreamResponse(
                status=upstream_resp.status,
                headers={
                    k: v
                    for k, v in upstream_resp.headers.items()
                    if k.lower() not in HOP_HEADERS and k.lower() != "content-encoding"
                },
            )
            await response.prepare(request)
            async for chunk in upstream_resp.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response

    app.cleanup_ctx.append(client_ctx)
    app.router.add_get("/proxy/stats", stats_handler)
    app.router.add_route("*", "/{tail:.*}", forward)
    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", required=True, help="e.g. http://127.0.0.1:8000")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--policy", choices=["none", "session-retain"], default="none")
    parser.add_argument("--priority", type=int, default=50)
    parser.add_argument("--retain-seconds", type=float, default=60.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    hint = (
        session_retain(args.priority, args.retain_seconds)
        if args.policy == "session-retain"
        else None
    )
    web.run_app(
        make_app(args.upstream.rstrip("/"), hint),
        host=args.host,
        port=args.port,
        access_log=None,
    )


if __name__ == "__main__":
    main()

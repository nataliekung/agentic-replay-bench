"""Fail fast before a run: the engine must report cached prompt tokens, and in a
hint arm it must actually parse ``kv_hints`` (a malformed hint returns 400).

An engine without the kv.retain change ignores the unknown field and answers 200,
which would make a hint arm silently identical to its no-hint control.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request


def post(url: str, body: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as err:
        return err.code, {}


def hint(priority: int) -> dict:
    return {
        "protocol_version": "0.1",
        "message_id": "preflight",
        "actions": [
            {
                "action_id": "preflight:retain",
                "action_type": "kv.retain",
                "action_version": "1.0",
                "payload": {
                    "scope": "preflight",
                    "directives": [
                        {"start": 0, "end": None, "priority": priority, "duration": 5}
                    ],
                },
            }
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--expect-hint-parser", action="store_true")
    args = parser.parse_args()

    base = {
        "model": args.model,
        "messages": [{"role": "user", "content": "preflight " * 64}],
        "max_tokens": 4,
    }
    status, body = post(args.url, base)
    details = (body.get("usage") or {}).get("prompt_tokens_details") or {}
    if status != 200 or "cached_tokens" not in details:
        sys.exit(
            f"preflight: status {status}, usage {body.get('usage')}; "
            "need usage.prompt_tokens_details.cached_tokens"
        )

    if args.expect_hint_parser:
        status, _ = post(args.url, {**base, "kv_hints": hint(50)})
        if status != 200:
            sys.exit(f"preflight: valid kv_hints rejected with {status}")
        status, _ = post(args.url, {**base, "kv_hints": hint(101)})
        if status != 400:
            sys.exit(
                f"preflight: malformed kv_hints returned {status}, expected 400; "
                "the engine is not parsing kv_hints"
            )
    print("preflight ok")


if __name__ == "__main__":
    main()

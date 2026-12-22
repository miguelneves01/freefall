"""A fake headless Claude Code, for tests/test_claude_code_provider.py.

Run as `python claude_stream_stub.py <log.jsonl> <mode>`. Speaks stream-json
on stdio like `claude -p --input-format stream-json --output-format
stream-json --include-partial-messages` and logs what it receives. Modes:
ok, signedout, mcp, tooluse, autherror, initbad, slow, nopartial.
"""

import json
import os
import sys

LOG, MODE = sys.argv[1], sys.argv[2]
if sys.argv[3:5] == ["auth", "status"]:  # `claude auth status`
    signed_in = MODE != "signedout"
    print(json.dumps({"loggedIn": signed_in, "authMethod": "claude.ai" if signed_in else "none"}))
    sys.exit(0 if signed_in else 1)


def log(obj):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def text_delta(t):
    send(
        {
            "type": "stream_event",
            "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}},
        }
    )


log({"pid": os.getpid(), "argv": sys.argv[3:]})
for raw in sys.stdin.buffer:
    msg = json.loads(raw.decode("utf-8"))
    log(msg)
    if msg.get("type") == "control_request":
        sub, rid = msg["request"]["subtype"], msg["request_id"]
        body = {}
        if sub == "initialize":
            body = {
                # What a real signed-in CLI reports here: no tokenSource (claude.ai)
                # or "none" (setup-token), so the provider asks `auth status` instead.
                "account": {"tokenSource": "none", "apiProvider": "firstParty"}
            }
        elif sub == "get_context_usage":
            tools = [{"name": "mcp__x__y"}] if MODE == "mcp" else []
            body = {"mcpTools": tools, "categories": [{"name": "System prompt", "tokens": 50}]}
        elif sub == "mcp_status":
            body = {"mcpServers": [{"name": "x", "status": "connected"}] if MODE == "mcp" else []}
        send({"type": "control_response", "response": {"subtype": "success", "request_id": rid, "response": body}})
        continue
    if msg.get("type") != "user":
        continue
    init = {"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "model": "claude-stub-1"}
    if MODE == "initbad":
        init["tools"] = ["Bash"]
    send(init)
    if MODE == "autherror":
        send(
            {
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "Not logged in · Please run /login"}]},
                "error": "authentication_failed",
            }
        )
        send({"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login"})
        continue
    if MODE == "nopartial":
        send({"type": "assistant", "message": {"content": [{"type": "text", "text": 'click 10 20\ndone "ok"\n'}]}})
    else:
        text_delta("click 10 ")
        if MODE == "slow":
            continue  # never finishes the step
        text_delta("20\n")
        if MODE == "tooluse":
            send(
                {
                    "type": "stream_event",
                    "event": {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": {"type": "tool_use", "name": "Bash"},
                    },
                }
            )
        text_delta('done "ok"\n')
        send({"type": "assistant", "message": {"content": [{"type": "text", "text": 'click 10 20\ndone "ok"\n'}]}})
    send(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "",
            "usage": {
                "input_tokens": 1200,
                "output_tokens": 12,
                "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 30,
            },
            "duration_ms": 1234,
            "duration_api_ms": 1100,
        }
    )

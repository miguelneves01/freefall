"""A fake Gemini CLI in ACP mode, for tests/test_gemini_cli_provider.py.

Run as `python gemini_acp_stub.py <log.jsonl> <mode> [args...]`. Speaks
JSON-RPC on stdio like `gemini --acp` and writes every message it receives,
plus its own argv, to the log. Modes: ok, tool, permission, fsread, auth,
noimage, crash, slow (never finishes a step).
"""

import json
import sys

LOG, MODE = sys.argv[1], sys.argv[2]


def log(obj):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def update(sid, upd):
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})


def chunk(sid, text):
    update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}})


log({"argv": sys.argv[3:]})
sessions = 0
for raw in sys.stdin.buffer:
    msg = json.loads(raw.decode("utf-8"))
    log(msg)
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if method == "initialize":
        caps = {"promptCapabilities": {"image": MODE != "noimage"}, "sessionCapabilities": {"close": {}}}
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": caps}})
    elif method == "session/new":
        if MODE == "auth":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "error": {"code": -32000, "message": "Gemini API key is missing or not configured."},
                }
            )
            continue
        sessions += 1
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": f"s{sessions}"}})
    elif method == "session/prompt":
        sid = params["sessionId"]
        if MODE == "crash":
            sys.exit(3)
        update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "thinking"}})
        chunk(sid, "click 10 ")
        if MODE == "slow":
            continue  # never finishes the step, but keeps reading (and logging) what comes
        chunk(sid, "20\n")
        if MODE == "tool":
            update(sid, {"sessionUpdate": "tool_call", "toolCallId": "t1", "title": "read_file", "status": "pending"})
        elif MODE == "permission":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 900,
                    "method": "session/request_permission",
                    "params": {"sessionId": sid, "options": []},
                }
            )
        elif MODE == "fsread":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 901,
                    "method": "fs/read_text_file",
                    "params": {"sessionId": sid, "path": "/etc/passwd"},
                }
            )
        chunk(sid, 'done "ok"\n')
        send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}})
    elif method == "session/close":
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    elif mid is not None and method is None:
        pass  # a reply from Freefall (permission, fs): logged above

"""Time to first line and time per step, per planner path.

    .venv/bin/python scripts/bench_plan_cli.py gemini-cli: claude-code: chatgpt: anthropic:claude-haiku-5.5 --runs 5

For each provider spec, one planner step on a fixed screenshot
(clients/core/fixtures/frame.jpg) with the real planner prompt, timed from
the request to:

  first line   the first complete command line (a newline) reached Freefall
  step         the reply ended

Signed-in CLIs are timed two ways:

  cold         the CLI is started for the step (no process left from before)
  warm         the CLI was started before the step (gemini-cli and chatgpt:
               the shared process; claude-code: the process waiting on stdin)

API providers (anthropic:, gemini:, openai:, openrouter: ...) are one HTTPS
request per step; their first run pays the TLS handshake and is reported as
cold. This sends the fixture screenshot (a test app, not your screen) to each
provider you name. JSON on stdout; a markdown table on stderr.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

from freefall.brain.prompt import system_prompt
from freefall.config import load_config, split_spec
from freefall.providers import Frame, Message, get_provider

ROOT = Path(__file__).resolve().parent.parent
FRAME = Frame((ROOT / "clients/core/fixtures/frame.jpg").read_bytes(), 1280, 800, 0.0)
TASK = "Task: click the search field and type hello. Write only command lines."
CLI_VENDORS = {"gemini-cli", "claude-code", "chatgpt", "codex"}


async def close_cli(vendor: str) -> None:
    from freefall.providers import chatgpt, claude_code, gemini_cli

    mod = {"gemini-cli": gemini_cli, "claude-code": claude_code, "chatgpt": chatgpt, "codex": chatgpt}.get(vendor)
    if mod is not None:
        await mod.close_all()


async def one_step(p) -> dict:
    msgs = [
        Message("system", system_prompt(getattr(p, "coordinate_space", "pixels"), platform="windows")),
        Message("user", TASK),
    ]
    t0 = time.perf_counter()
    first_line = None
    text = ""
    async for d in p.stream(msgs, images=[FRAME]):
        text += str(d)
        if first_line is None and "\n" in text.lstrip("\n"):
            first_line = time.perf_counter() - t0
    step = time.perf_counter() - t0
    return {
        "first_line_s": round(first_line if first_line is not None else step, 3),
        "step_s": round(step, 3),
        "reply": text[:200],
    }


async def bench(spec: str, runs: int, cfg) -> dict:
    vendor, _ = split_spec(spec)
    out: dict = {"spec": spec, "cold": [], "warm": [], "errors": []}
    p = get_provider(spec, cfg)
    for _ in range(runs):  # cold: nothing running before the step
        await close_cli(vendor)
        p = get_provider(spec, cfg)
        try:
            out["cold"].append(await one_step(p))
        except Exception as exc:  # noqa: BLE001 - reported, not hidden
            out["errors"].append(f"cold: {exc}")
            break
    if vendor in CLI_VENDORS and not out["errors"]:
        await close_cli(vendor)
        p = get_provider(spec, cfg)
        if hasattr(p, "warm"):
            await p.warm()
            await asyncio.sleep(1.0)  # let a standby process finish its checks
        for _ in range(runs):
            try:
                out["warm"].append(await one_step(p))
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"warm: {exc}")
                break
            await asyncio.sleep(0.5)
    elif not out["errors"]:
        for _ in range(runs):  # the same client again: the connection is warm
            try:
                out["warm"].append(await one_step(p))
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"warm: {exc}")
                break
    await close_cli(vendor)
    for kind in ("cold", "warm"):
        rows = out[kind]
        if rows:
            out[f"{kind}_median"] = {
                "first_line_s": statistics.median(r["first_line_s"] for r in rows),
                "step_s": statistics.median(r["step_s"] for r in rows),
            }
    return out


def table(results: list[dict]) -> str:
    lines = [
        "| path | TTFL cold (s) | step cold (s) | TTFL warm (s) | step warm (s) | runs | errors |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        c, w = r.get("cold_median") or {}, r.get("warm_median") or {}
        lines.append(
            f"| `{r['spec']}` | {c.get('first_line_s', '-')} | {c.get('step_s', '-')} | {w.get('first_line_s', '-')} | "
            f"{w.get('step_s', '-')} | {len(r['cold'])}+{len(r['warm'])} | {'; '.join(r['errors'])[:120] or '-'} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(None, {})

    async def go():
        return [await bench(s, args.runs, cfg) for s in args.specs]

    results = asyncio.run(go())
    json.dump(results, sys.stdout, indent=2)
    print()
    print(table(results), file=sys.stderr)


if __name__ == "__main__":
    main()

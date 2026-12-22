"""Per-step usage metrics in the session log (usage_fields): measured values
only, None where the provider reported nothing."""

from __future__ import annotations

from types import SimpleNamespace

from freefall.brain.loop import usage_fields
from freefall.providers.base import StreamTiming


def test_measured_values_and_tokens_per_second_without_start_up():
    pt = StreamTiming(request_start=10.0)
    pt.first_token_at = 11.0
    pt.done_at = 11.5
    pt.input_tokens, pt.output_tokens = 1200, 50
    pt.cache_read_tokens, pt.duration_ms, pt.duration_api_ms = 900, 1600, 1450
    provider = SimpleNamespace(name="claude-code:default", model="", reported_model="claude-x")
    d = usage_fields(provider, pt, request_t=3.0, first_line_t=4.25)
    assert d["provider"] == "claude-code:default" and d["model"] == "claude-x"
    assert d["first_line_ms"] == 1250.0
    assert d["model_ms"] == 1500.0 and d["gen_ms"] == 500.0
    assert d["output_tps"] == 100.0  # 50 tokens over the 0.5 s after the first token
    assert d["cache_read_tokens"] == 900 and d["cache_creation_tokens"] is None
    assert d["duration_ms"] == 1600 and d["duration_api_ms"] == 1450


def test_missing_values_are_none_never_estimated():
    pt = StreamTiming(request_start=1.0)  # no token, no usage
    d = usage_fields(SimpleNamespace(name="fake:demo"), pt, request_t=None, first_line_t=None)
    assert d["model"] is None
    for key in ("first_line_ms", "model_ms", "gen_ms", "output_tps", "cache_read_tokens", "duration_ms"):
        assert d[key] is None, key


def test_no_provider_timing_at_all():
    d = usage_fields(SimpleNamespace(name="x", model="m1"), None, request_t=1.0, first_line_t=1.2)
    assert d["model"] == "m1" and d["first_line_ms"] == 200.0 and d["output_tps"] is None

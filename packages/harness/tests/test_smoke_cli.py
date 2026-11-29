"""``brain smoke`` with several models in one sitting. No network: the harness is faked."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from brain_harness.apps import cli

CONFIG = Path(__file__).resolve().parents[3] / "config"


def _result(grounded: bool, cost: float = 0.01, unpriced: int = 0) -> SimpleNamespace:
    citation = SimpleNamespace(path="decisions/retrieval.md", start_line=1, end_line=2, quote="grep first")
    answer = SimpleNamespace(
        answer="We chose grep first.", citations=[citation] if grounded else [], gaps=[], abstained=not grounded
    )
    usage = {
        "requests": 3,
        "tool_calls": 2,
        "input_tokens": 1200,
        "output_tokens": 150,
        "cache_read_tokens": 800,
        "cache_write_tokens": 400,
        "cost_usd": cost,
        "unpriced_responses": unpriced,
    }
    return SimpleNamespace(
        answer=answer,
        record=SimpleNamespace(usage=usage, duration_s=1.5),
        citations=SimpleNamespace(validity=1.0 if grounded else 0.0),
    )


@pytest.fixture
def fake_harness(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the harness; ``outcomes`` maps a model to a result or an exception, ``seen`` records calls."""
    state: dict[str, Any] = {"outcomes": {}, "seen": []}

    def build(args: Any) -> SimpleNamespace:
        def ask_sync(question: str) -> SimpleNamespace:
            model = os.environ["BRAIN_MODEL"]
            state["seen"].append(model)
            outcome = state["outcomes"][model]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome  # type: ignore[no-any-return]

        return SimpleNamespace(ask_sync=ask_sync)

    monkeypatch.setattr(cli, "_harness", build)
    monkeypatch.delenv("BRAIN_BUNDLE", raising=False)
    monkeypatch.delenv("BRAIN_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    return state


def _smoke(*models: str) -> int:
    argv = ["--config", str(CONFIG), "smoke"]
    for m in models:
        argv += ["--model", m]
    return cli.main(argv)


def test_runs_each_model_in_turn_and_passes_when_all_pass(fake_harness, capsys):
    fake_harness["outcomes"] = {"claude:c": _result(True, 0.02), "openai:o": _result(True, 0.01)}
    assert _smoke("claude:c", "openai:o") == 0
    assert fake_harness["seen"] == ["claude:c", "openai:o"]
    out = capsys.readouterr().out
    assert "=== anthropic:c ===" in out and "=== openai:o ===" in out
    assert "PASS  anthropic:c" in out and "PASS  openai:o" in out
    assert "total cost $0.0300" in out


def test_one_failure_fails_the_run_but_the_other_model_still_runs(fake_harness, capsys):
    fake_harness["outcomes"] = {"claude:c": RuntimeError("model said no"), "openai:o": _result(False)}
    assert _smoke("claude:c", "openai:o") == 3
    assert fake_harness["seen"] == ["claude:c", "openai:o"]
    out = capsys.readouterr().out
    assert "smoke: ERROR RuntimeError: model said no" in out
    assert "ERROR anthropic:c" in out and "FAIL  openai:o" in out


def test_missing_key_stops_before_anything_is_sent(fake_harness, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY")
    assert _smoke("claude:c", "openai:o") == 1
    assert fake_harness["seen"] == []
    assert "OPENAI_API_KEY is not set (needed for openai:o); nothing was run" in capsys.readouterr().err


def test_model_flag_wins_over_per_role_overrides(fake_harness, monkeypatch, capsys):
    monkeypatch.setenv("BRAIN_PLANNER_MODEL", "openai:other")
    fake_harness["outcomes"] = {"claude:c": _result(True)}
    assert _smoke("claude:c") == 0
    assert "BRAIN_PLANNER_MODEL" not in os.environ
    assert "planner   anthropic:c" in capsys.readouterr().out


def test_cost_says_unknown_when_no_price_is_listed():
    assert cli._cost_text({"cost_usd": 0.0, "unpriced_responses": 3}) == "cost unknown (no price listed for this model)"
    assert cli._cost_text({"cost_usd": 0.5, "unpriced_responses": 1}) == "cost $0.5000 (+1 unpriced responses)"
    assert cli._cost_text({"cost_usd": 0.5}) == "cost $0.5000"

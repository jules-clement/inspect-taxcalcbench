"""Tests for the bridge, using a fake `claude` program. No model is called."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path

import pytest
from claude_code_bridge import ClaudeCodeCLI, ClaudeCodeError
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig

OK = {
    "type": "result", "subtype": "success", "is_error": False, "num_turns": 1,
    "stop_reason": "end_turn", "result": "Form 1040 ...", "total_cost_usd": 0.01,
    "duration_api_ms": 2500, "permission_denials": [],
    "usage": {"input_tokens": 2, "cache_creation_input_tokens": 600, "cache_read_input_tokens": 10, "output_tokens": 300},
    "modelUsage": {"claude-haiku-5-5": {"inputTokens": 2, "outputTokens": 300}},
}  # fmt: skip


def fake_claude(tmp_path: Path, reply: object | str, sleep: float = 0) -> str:
    """A stand-in for the CLI: records what it was given, then prints `reply`."""
    record = tmp_path / "record.json"
    body = reply if isinstance(reply, str) else json.dumps(reply)
    script = tmp_path / "claude"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys, time\n"
        f"json.dump({{'argv': sys.argv[1:], 'stdin': sys.stdin.read(), 'env': dict(os.environ), 'cwd': os.getcwd()}}, open({str(record)!r}, 'w'))\n"
        f"time.sleep({sleep})\n"
        f"sys.stdout.write({body!r})\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def ask(
    binary: str,
    config: GenerateConfig | None = None,
    messages: list | None = None,
    tools: list | None = None,
):
    api = ClaudeCodeCLI("haiku", binary=binary)
    return asyncio.run(
        api.generate(
            messages or [ChatMessageUser(content="the prompt")],
            tools or [],
            "none",
            config or GenerateConfig(),
        )
    )


def test_success_maps_text_model_stop_reason_and_usage(tmp_path: Path) -> None:
    output = ask(fake_claude(tmp_path, OK))
    assert output.completion == "Form 1040 ..."
    assert output.model == "claude-haiku-5-5"
    assert output.stop_reason == "stop"
    assert output.usage is not None
    assert (output.usage.input_tokens, output.usage.output_tokens) == (2, 300)
    assert (output.usage.input_tokens_cache_write, output.usage.input_tokens_cache_read) == (
        600,
        10,
    )
    assert output.usage.total_tokens == 912
    assert output.metadata is not None
    assert "claude -p" in output.metadata["via"]


def test_cli_is_called_with_tools_settings_and_sessions_off(tmp_path: Path) -> None:
    ask(fake_claude(tmp_path, OK), GenerateConfig(reasoning_effort="high"))
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    assert record["stdin"] == "the prompt"
    argv = record["argv"]
    assert argv[:3] == ["-p", "--model", "haiku"]
    for flag, value in [
        ("--tools", ""),
        ("--system-prompt", ""),
        ("--setting-sources", ""),
        ("--output-format", "json"),
        ("--effort", "high"),
    ]:
        assert argv[argv.index(flag) + 1] == value
    assert "--strict-mcp-config" in argv
    assert "--no-session-persistence" in argv


def test_child_gets_a_stripped_environment_and_an_empty_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_USER_EMAIL", "someone@example.com")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    ask(fake_claude(tmp_path, OK))
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    env = record["env"]
    # The fake program's own launcher may add toolchain variables; what matters is that
    # nothing from the calling session came through and the six basics are there.
    assert {"HOME", "LANG", "LOGNAME", "PATH", "TMPDIR", "USER"} <= set(env)
    assert not [name for name in env if "CLAUDE" in name or "ANTHROPIC" in name]
    assert "someone@example.com" not in json.dumps(env)
    assert os.listdir(record["cwd"]) == []
    assert "claude-code-bridge-" in record["cwd"]


def test_truncated_answer_is_reported_as_max_tokens(tmp_path: Path) -> None:
    assert (
        ask(fake_claude(tmp_path, OK | {"stop_reason": "max_tokens"})).stop_reason == "max_tokens"
    )


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (
            OK
            | {
                "is_error": True,
                "subtype": "error_during_execution",
                "result": "usage limit reached",
            },
            "reported an error",
        ),
        ("Not logged in. Run claude to sign in.", "without JSON"),
        (OK | {"num_turns": 2}, "expected one turn"),
        (OK | {"permission_denials": [{"tool_name": "Bash"}]}, "tried to use a tool"),
        (OK | {"modelUsage": {"a": {}, "b": {}}}, "expected one model"),
        (OK | {"result": None}, "no result text"),
    ],
)
def test_failures_raise_and_are_never_scored(tmp_path: Path, reply: object, message: str) -> None:
    with pytest.raises(ClaudeCodeError, match=message):
        ask(fake_claude(tmp_path, reply))


def test_timeout_kills_the_child_and_raises(tmp_path: Path) -> None:
    with pytest.raises(ClaudeCodeError, match="no answer within 1 seconds"):
        ask(fake_claude(tmp_path, OK, sleep=5), GenerateConfig(timeout=1))


def test_refuses_inputs_it_cannot_pass_faithfully(tmp_path: Path) -> None:
    binary = fake_claude(tmp_path, OK)
    with pytest.raises(ValueError, match="exactly one plain-text user message"):
        ask(binary, messages=[ChatMessageSystem(content="s"), ChatMessageUser(content="u")])
    with pytest.raises(ValueError, match="cannot honour max_tokens"):
        ask(binary, GenerateConfig(max_tokens=100))
    with pytest.raises(ValueError, match="not one Claude Code accepts"):
        ask(binary, GenerateConfig(reasoning_effort="minimal"))
    assert not (tmp_path / "record.json").exists()


def test_no_more_than_two_calls_run_at_once(tmp_path: Path) -> None:
    trace = tmp_path / "trace.txt"
    script = tmp_path / "claude"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, time\n"
        "sys.stdin.read()\n"
        f"open({str(trace)!r}, 'a').write('start\\n')\n"
        "time.sleep(0.4)\n"
        f"open({str(trace)!r}, 'a').write('end\\n')\n"
        f"sys.stdout.write({json.dumps(OK)!r})\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    api = ClaudeCodeCLI("claude-haiku-5-5", binary=str(script))

    async def six_calls() -> None:
        await asyncio.gather(
            *(
                api.generate([ChatMessageUser(content="p")], [], "none", GenerateConfig())
                for _ in range(6)
            )
        )

    asyncio.run(six_calls())
    running = peak = 0
    events = trace.read_text(encoding="utf-8").split()
    for event in events:
        running += 1 if event == "start" else -1
        peak = max(peak, running)
    assert events.count("start") == 6
    assert peak == 2

"""An Inspect model provider that sends each prompt through Claude Code's
non-interactive mode (`claude -p`), so the call is paid for by the Claude
subscription this Mac is signed in to and not by an API key.

    Inspect  ──prompt──▶  claude -p  (tools off, empty system prompt, no settings,
                              │        no MCP servers, no saved session)
                              ▼
                     one JSON object on stdout
                              │
        is_error / bad JSON / more than one turn / timeout ──▶ raise (never retried,
                              │                                 never scored)
                              ▼
                     ModelOutput (text, stop reason, token usage)

What this is not: a bare API call. Measured on Claude Code 2.1.308, the model
still receives, besides the prompt, a short environment note (working directory,
platform, date) and an account note that contains the signed-in email address.
Neither can be switched off while signed in with a subscription. So:

* results from this provider must be labelled as run through Claude Code;
* the child process runs in an empty temporary directory with a stripped
  environment, so nothing from the calling session reaches it;
* every log must be scanned for the email address before it leaves this Mac.

Model names: `claude-code/<full model name>`, for example
`claude-code/claude-haiku-5-5`. Aliases such as `sonnet` work but resolve to whatever
Claude Code maps them to, which is not always the newest model. The model Claude Code
reports having used is recorded as the output's model; check it.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    ChatMessageUser,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ModelUsage,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

DEFAULT_TIMEOUT_SECONDS = 900
# A subscription has rolling usage limits, so calls are made a few at a time. Inspect's own
# connection limit is not enough: with one call per sample it is governed by max_samples.
MAX_PARALLEL_CALLS = 2
STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "max_tokens",
    "refusal": "content_filter",
}
EFFORT_LEVELS = {"low", "medium", "high", "xhigh", "max"}


class ClaudeCodeError(RuntimeError):
    """Claude Code did not return a usable single-turn answer."""


def clean_environment() -> dict[str, str]:
    """Only what the CLI needs to find the user's sign-in. Nothing from the calling session."""
    home = os.environ["HOME"]
    user = os.environ.get("USER", "")
    return {
        "HOME": home,
        "USER": user,
        "LOGNAME": user,
        "PATH": f"/usr/bin:/bin:/usr/sbin:/sbin:{home}/.local/bin",
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "LANG": "en_US.UTF-8",
    }


@modelapi(name="claude-code")
class ClaudeCodeCLI(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig | None = None,
        binary: str = "claude",
        **model_args: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            config=config or GenerateConfig(),
        )
        if model_args:
            raise ValueError(f"unsupported model arguments: {sorted(model_args)}")
        self.binary = binary
        self.workdir = tempfile.mkdtemp(prefix="claude-code-bridge-")
        self._slots: asyncio.Semaphore | None = None

    def max_connections(self) -> int:
        return MAX_PARALLEL_CALLS

    def command(self, config: GenerateConfig) -> list[str]:
        args = [
            self.binary,
            "-p",
            "--model", self.model_name,
            "--tools", "",
            "--system-prompt", "",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--output-format", "json",
        ]  # fmt: skip
        if config.reasoning_effort is not None:
            if config.reasoning_effort not in EFFORT_LEVELS:
                raise ValueError(
                    f"reasoning effort {config.reasoning_effort!r} is not one Claude Code accepts: {sorted(EFFORT_LEVELS)}"
                )
            args += ["--effort", config.reasoning_effort]
        return args

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        if tools:
            raise ValueError("the Claude Code bridge runs with tools off; this task passed tools")
        if (
            len(input) != 1
            or not isinstance(input[0], ChatMessageUser)
            or not isinstance(input[0].content, str)
        ):
            raise ValueError("the Claude Code bridge takes exactly one plain-text user message")
        for name in ("max_tokens", "temperature", "top_p", "system_message"):
            if getattr(config, name) is not None:
                raise ValueError(f"the Claude Code bridge cannot honour {name}; remove it")

        timeout = config.timeout or DEFAULT_TIMEOUT_SECONDS
        if self._slots is None:
            self._slots = asyncio.Semaphore(MAX_PARALLEL_CALLS)
        async with self._slots:
            process = await asyncio.create_subprocess_exec(
                *self.command(config),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.workdir,
                env=clean_environment(),
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(input[0].content.encode("utf-8")), timeout=timeout
                )
            except TimeoutError as err:
                process.kill()
                await process.wait()
                raise ClaudeCodeError(f"claude -p gave no answer within {timeout} seconds") from err

        try:
            reply = json.loads(stdout.decode("utf-8"))
        except json.JSONDecodeError as err:
            raise ClaudeCodeError(
                f"claude -p exited {process.returncode} without JSON on stdout; "
                f"stderr: {stderr.decode('utf-8', 'replace')[:300]!r}"
            ) from err
        if (
            not isinstance(reply, dict)
            or reply.get("is_error")
            or reply.get("subtype") != "success"
        ):
            detail = (
                {k: reply.get(k) for k in ("subtype", "api_error_status", "terminal_reason")}
                if isinstance(reply, dict)
                else {}
            )
            text = (
                str(reply.get("result", ""))[:300] if isinstance(reply, dict) else str(reply)[:300]
            )
            raise ClaudeCodeError(f"claude -p reported an error {detail}: {text!r}")
        if reply.get("num_turns") != 1:
            raise ClaudeCodeError(f"expected one turn, Claude Code took {reply.get('num_turns')}")
        if reply.get("permission_denials"):
            raise ClaudeCodeError("the model tried to use a tool although tools are off")
        text = reply.get("result")
        if not isinstance(text, str):
            raise ClaudeCodeError("claude -p returned no result text")

        models = sorted(reply.get("modelUsage") or {})
        if len(models) != 1:
            raise ClaudeCodeError(f"expected one model to answer, Claude Code reports {models}")
        usage = reply.get("usage") or {}
        cache_write = int(usage.get("cache_creation_input_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)

        output = ModelOutput.from_content(
            model=models[0],
            content=text,
            stop_reason=STOP_REASONS.get(str(reply.get("stop_reason")), "unknown"),  # type: ignore[arg-type]
        )
        output.usage = ModelUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + cache_write + cache_read + output_tokens,
            input_tokens_cache_write=cache_write,
            input_tokens_cache_read=cache_read,
        )
        output.time = float(reply.get("duration_api_ms") or 0) / 1000
        output.metadata = {
            "via": "Claude Code non-interactive mode (claude -p), subscription sign-in, tools off",
            "cli_stop_reason": reply.get("stop_reason"),
            "cli_notional_cost_usd": reply.get("total_cost_usd"),
        }
        return output

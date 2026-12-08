from collections.abc import Callable
import json
import os
import sys
import time
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm

from bradley_custom_harness.tools import ToolRegistry

_TRANSIENT_ERROR_NAMES = {
    "Timeout",
    "APITimeoutError",
    "MidStreamFallbackError",
    "APIConnectionError",
    "RateLimitError",
    "ServiceUnavailableError",
    "InternalServerError",
    "BadGatewayError",
    "ReadTimeout",
}

_TRANSIENT_ERROR_SUBSTRINGS = (
    "please try again",
    "upstream error",
    "overloaded",
    "temporarily unavailable",
    "performance limit",
    "timed out",
)


def _is_retryable_error(exc: Exception) -> bool:
    for cls in type(exc).__mro__:
        if cls.__name__ in _TRANSIENT_ERROR_NAMES:
            return True
    msg = str(exc).lower()
    if any(cls.__name__ == "APIError" for cls in type(exc).__mro__) and any(
        sub in msg for sub in _TRANSIENT_ERROR_SUBSTRINGS
    ):
        return True
    return False

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise CLI coding assistant running in the user's terminal. "
    "Use the provided tools when you need to inspect files, edit code, or run commands. "
    "Answer clearly and directly."
)


class Harness:
    """Minimal model-agnostic agentic loop backed by LiteLLM."""

    def __init__(
        self,
        model: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tools: ToolRegistry | None = None,
        max_steps: int = 12,
        max_tokens: int | None = None,
        timeout: float = 180.0,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.tools = tools
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.messages: list[dict[str, Any]] = []
        self.reset()

    def reset(self) -> None:
        """Clear conversation history, keeping the system prompt."""
        self.messages = []
        if self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})

    def send(
        self,
        user_input: str,
        *,
        stream: bool = True,
        on_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
        confirm_tool: Callable[[str, dict[str, Any]], bool] | None = None,
        on_wait_start: Callable[[], None] | None = None,
        on_wait_end: Callable[[], None] | None = None,
    ) -> str:
        """Send a user message, run any tool calls in a loop, and return the final reply."""
        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_input})

        def _handle_delta(text: str) -> None:
            if on_wait_end is not None:
                on_wait_end()
            if on_delta is not None:
                on_delta(text)

        delta_cb = _handle_delta if (on_delta is not None or on_wait_end is not None) else None

        final_reply = ""
        try:
            for _ in range(self.max_steps):
                if on_wait_start is not None:
                    on_wait_start()
                try:
                    assistant_msg = self._complete_with_retry(
                        stream=stream,
                        on_delta=delta_cb,
                        on_wait_start=on_wait_start,
                        on_wait_end=on_wait_end,
                    )
                finally:
                    if on_wait_end is not None:
                        on_wait_end()

                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls and not (assistant_msg.get("content") or "").strip():
                    assistant_msg["content"] = "(empty response)"
                self.messages.append(assistant_msg)
                final_reply = assistant_msg.get("content") or ""

                if not tool_calls or self.tools is None:
                    return final_reply

                for tc in tool_calls:
                    fn = tc["function"]
                    name = fn["name"]
                    raw_args = fn.get("arguments") or "{}"

                    try:
                        parsed_args = json.loads(raw_args)
                        if not isinstance(parsed_args, dict):
                            raise ValueError("Tool arguments must be a JSON object.")
                    except Exception as exc:
                        result = (
                            f"Error: invalid JSON arguments for '{name}': {exc}. "
                            "(If truncated by max_tokens, keep the call smaller or split into smaller edits.)"
                        )
                        if on_tool_result is not None:
                            on_tool_result(name, result)
                        self.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": name,
                                "content": result,
                            }
                        )
                        continue

                    if on_tool_call is not None:
                        on_tool_call(name, parsed_args)

                    tool = self.tools.get(name)
                    if (
                        tool is not None
                        and tool.requires_confirmation
                        and confirm_tool is not None
                        and not confirm_tool(name, parsed_args)
                    ):
                        result = "Tool execution denied by user."
                    else:
                        result = self.tools.execute(name, parsed_args)

                    if on_tool_result is not None:
                        on_tool_result(name, result)

                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": name,
                            "content": result,
                        }
                    )

            return final_reply
        except Exception:
            # Roll back uncommitted turn messages if the provider call fails.
            del self.messages[checkpoint:]
            raise

    def _completion_kwargs(self, *, stream: bool) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "stream": stream,
            "timeout": self.timeout,
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.tools is not None:
            schemas = self.tools.schemas()
            if schemas:
                kwargs["tools"] = schemas
        return kwargs

    def _complete_with_retry(
        self,
        *,
        stream: bool,
        on_delta: Callable[[str], None] | None = None,
        on_wait_start: Callable[[], None] | None = None,
        on_wait_end: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        use_stream = stream
        attempts = max(1, self.max_retries + 1)
        for attempt in range(attempts):
            try:
                if use_stream:
                    msg = self._complete_stream(on_delta=on_delta)
                else:
                    msg = self._complete_sync()
                    if stream and on_delta is not None and msg.get("content"):
                        on_delta(msg["content"])

                has_content = bool((msg.get("content") or "").strip())
                has_tools = bool(msg.get("tool_calls"))
                if not has_content and not has_tools and attempt < attempts - 1:
                    use_stream = False
                    delay = min(2.0 ** (attempt + 1), 8.0)
                    if on_wait_end is not None:
                        on_wait_end()
                    sys.stderr.write(
                        f"\n[retry {attempt + 1}/{self.max_retries}] Empty provider response — "
                        f"retrying in {delay:.0f}s (stream=False)...\n"
                    )
                    sys.stderr.flush()
                    time.sleep(delay)
                    if on_wait_start is not None:
                        on_wait_start()
                    continue
                return msg
            except Exception as exc:
                if attempt >= attempts - 1 or not _is_retryable_error(exc):
                    raise
                delay = min(2.0 ** (attempt + 1), 16.0)
                if use_stream:
                    # Fall back to non-streaming on retry to avoid mid-stream read timeouts.
                    use_stream = False
                if on_wait_end is not None:
                    on_wait_end()
                sys.stderr.write(
                    f"\n[retry {attempt + 1}/{self.max_retries}] {type(exc).__name__} — "
                    f"retrying in {delay:.0f}s (stream={use_stream})...\n"
                )
                sys.stderr.flush()
                time.sleep(delay)
                if on_wait_start is not None:
                    on_wait_start()
        raise RuntimeError("Unreachable retry loop exit")

    def _complete_sync(self) -> dict[str, Any]:
        response = litellm.completion(**self._completion_kwargs(stream=False))
        message = response.choices[0].message
        content = getattr(message, "content", None) or ""
        raw_calls = getattr(message, "tool_calls", None) or []

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": content if (content or not raw_calls) else None,
        }
        if raw_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": getattr(tc, "type", "function") or "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in raw_calls
            ]
        return assistant_msg

    def _complete_stream(
        self,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        content_chunks: list[str] = []
        tool_calls_by_index: dict[int, dict[str, Any]] = {}

        response = litellm.completion(**self._completion_kwargs(stream=True))
        for chunk in response:
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = choices[0].delta

            text = getattr(delta, "content", None)
            if text:
                content_chunks.append(text)
                if on_delta is not None:
                    on_delta(text)

            delta_calls = getattr(delta, "tool_calls", None) or []
            for tc in delta_calls:
                idx = getattr(tc, "index", 0)
                if idx is None:
                    idx = 0
                entry = tool_calls_by_index.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                tc_id = getattr(tc, "id", None)
                if tc_id:
                    entry["id"] = tc_id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    fn_name = getattr(fn, "name", None)
                    if fn_name:
                        entry["function"]["name"] += fn_name
                    fn_args = getattr(fn, "arguments", None)
                    if fn_args:
                        entry["function"]["arguments"] += fn_args

        content_text = "".join(content_chunks)
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": content_text if (content_text or not tool_calls_by_index) else None,
        }
        if tool_calls_by_index:
            assistant_msg["tool_calls"] = [
                tool_calls_by_index[idx] for idx in sorted(tool_calls_by_index)
            ]
        return assistant_msg

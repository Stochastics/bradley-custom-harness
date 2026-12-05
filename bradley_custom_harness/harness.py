from collections.abc import Callable
import os
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise CLI coding assistant. "
    "Answer clearly and directly."
)


class Harness:
    """Minimal model-agnostic conversation loop backed by LiteLLM."""

    def __init__(
        self,
        model: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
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
    ) -> str:
        """Send a user message, update history, and return the assistant reply."""
        self.messages.append({"role": "user", "content": user_input})

        try:
            if stream:
                reply = self._complete_stream(on_delta=on_delta)
            else:
                reply = self._complete_sync()
        except Exception:
            # Roll back the user turn if the provider call fails.
            self.messages.pop()
            raise

        self.messages.append({"role": "assistant", "content": reply})
        return reply

    def _complete_sync(self) -> str:
        response = litellm.completion(
            model=self.model,
            messages=self.messages,
            stream=False,
        )
        content = response.choices[0].message.content
        return content or ""

    def _complete_stream(
        self,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        chunks: list[str] = []
        response = litellm.completion(
            model=self.model,
            messages=self.messages,
            stream=True,
        )
        for chunk in response:
            delta = chunk.choices[0].delta.content
            if delta:
                chunks.append(delta)
                if on_delta is not None:
                    on_delta(delta)
        return "".join(chunks)

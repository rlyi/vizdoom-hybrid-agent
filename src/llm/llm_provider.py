"""Abstract LLM provider + Anthropic/OpenAI implementations."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    @abstractmethod
    def call(
        self,
        system: str,
        user: str,
        tools: list[dict],
    ) -> dict[str, Any]:
        """Returns dict with 'tool_name' and 'tool_input' keys, or 'text'."""
        ...


class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "claude-haiku-4-5-20251001") -> None:
        import anthropic
        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def call(self, system: str, user: str, tools: list[dict]) -> dict[str, Any]:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=256,
            system=system,
            messages=[{"role": "user", "content": user}],
            tools=tools,
        )
        for block in response.content:
            if block.type == "tool_use":
                return {"tool_name": block.name, "tool_input": block.input}
        # fallback: text response
        text = " ".join(b.text for b in response.content if hasattr(b, "text"))
        return {"text": text}


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key)
        self.model = model

    def call(self, system: str, user: str, tools: list[dict]) -> dict[str, Any]:
        # Convert Anthropic-style tools to OpenAI format
        oai_tools = [
            {"type": "function", "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {}),
            }}
            for t in tools
        ]
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tools=oai_tools,
            tool_choice="auto",
            max_tokens=256,
        )
        msg = response.choices[0].message
        if msg.tool_calls:
            tc = msg.tool_calls[0]
            return {
                "tool_name": tc.function.name,
                "tool_input": json.loads(tc.function.arguments),
            }
        return {"text": msg.content or ""}


def make_provider(cfg: dict) -> LLMProvider:
    provider = cfg.get("provider", "anthropic")
    api_key = cfg["api_key"]
    model = cfg.get("model")
    if provider == "anthropic":
        kwargs = {"api_key": api_key}
        if model:
            kwargs["model"] = model
        return AnthropicProvider(**kwargs)
    if provider == "openai":
        kwargs = {"api_key": api_key}
        if model:
            kwargs["model"] = model
        return OpenAIProvider(**kwargs)
    raise ValueError(f"Unknown provider: {provider}")

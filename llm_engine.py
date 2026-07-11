"""Optional LLM engine shared across all bots."""

from __future__ import annotations

import logging

from openai import OpenAI

log = logging.getLogger(__name__)


class LLMEngine:
    """Wrapper around an OpenAI-compatible chat API."""

    def __init__(self, llm_cfg: dict):
        provider = llm_cfg.get("provider", "lmstudio")
        if provider == "lmstudio":
            base_url = llm_cfg.get("base_url", "http://127.0.0.1:1234/v1")
            self.client = OpenAI(base_url=base_url, api_key="not-needed")
        elif provider == "openai":
            api_key = llm_cfg.get("api_key")
            if not api_key:
                raise ValueError("llm.api_key is required when provider is 'openai'")
            self.client = OpenAI(api_key=api_key)
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

        self.model = llm_cfg["model_id"]
        self.system_prompt = llm_cfg.get(
            "prompt_behavior",
            "You are a friendly and polite assistant who always replies clearly.",
        )
        self.max_tokens = llm_cfg.get("max_new_tokens", 150)
        self.temperature = llm_cfg.get("temperature", 0.7)
        self.top_p = llm_cfg.get("top_p", 0.9)

    @classmethod
    def from_config(cls, llm_cfg: dict | None) -> LLMEngine | None:
        """Return an LLMEngine if configured, otherwise None."""
        if not llm_cfg:
            log.info("LLM disabled — no llm section in config")
            return None

        if not llm_cfg.get("enabled", True):
            log.info("LLM disabled — llm.enabled is false")
            return None

        provider = llm_cfg.get("provider", "lmstudio")
        if provider == "lmstudio":
            base_url = llm_cfg.get("base_url", "").strip()
            if not base_url:
                log.info("LLM disabled — no llm.base_url configured")
                return None

        if not llm_cfg.get("model_id"):
            log.warning("LLM disabled — llm.model_id is missing")
            return None

        engine = cls(llm_cfg)
        log.info("LLM enabled — provider=%s model=%s", provider, engine.model)
        return engine

    def generate(self, user_input: str) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input},
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stream=False,
        )
        text = response.choices[0].message.content or ""

        # Clean model-specific tags
        text = text.replace("</s>", "").replace("<|end|>", "").strip()
        text = text.replace("</think>", "").replace(
            "<think>", ""
        ).strip()
        text = text.split("User:")[0].strip()
        return text

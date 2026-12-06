"""LLM clients behind one tiny interface.

  anthropic  Anthropic API (pip install anthropic; ANTHROPIC_API_KEY in env)
  bedrock    AWS Bedrock Converse API (boto3; AWS credentials in env/profile;
             set NEURODX_BEDROCK_MODEL_ID to a model enabled in your account)
  template   no LLM: deterministic text built from the structured findings

Credentials are read from the environment by the SDKs; never hard-code them.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Optional


class LLMClient(ABC):
    name = "llm"
    model = ""

    @abstractmethod
    def generate(self, system: str, prompt: str, max_tokens: int = 2000,
                 temperature: float = 0.2) -> str: ...


class AnthropicLLM(LLMClient):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-5-5", api_key: Optional[str] = None):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model = model

    def generate(self, system, prompt, max_tokens=2000, temperature=0.2):
        r = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                        temperature=temperature,
                                        messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


class BedrockLLM(LLMClient):
    name = "bedrock"

    def __init__(self, model_id: str, region: str = "us-east-1"):
        if not model_id:
            raise ValueError("Set NEURODX_BEDROCK_MODEL_ID to a Bedrock model/inference-profile "
                             "id enabled in your AWS account")
        import boto3
        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model = model_id

    def generate(self, system, prompt, max_tokens=2000, temperature=0.2):
        r = self.client.converse(
            modelId=self.model, system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature})
        return "".join(c.get("text", "") for c in r["output"]["message"]["content"])


def create_llm(provider: str, model: str = "", region: str = "us-east-1") -> Optional[LLMClient]:
    """None means 'use the template writer'."""
    provider = (provider or "template").lower()
    if provider == "anthropic":
        return AnthropicLLM(model or os.environ.get("NEURODX_LLM_MODEL", "claude-sonnet-5-5"))
    if provider == "bedrock":
        return BedrockLLM(model or os.environ.get("NEURODX_BEDROCK_MODEL_ID", ""), region)
    if provider in ("template", "none", ""):
        return None
    raise ValueError(f"Unknown LLM provider '{provider}' (anthropic | bedrock | template)")


__all__ = ["LLMClient", "AnthropicLLM", "BedrockLLM", "create_llm"]

"""Provider-agnostic LLM factory supporting Gemini, Groq, and Ollama with 429 retry."""

from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

load_dotenv()


class LLMConfigError(ValueError):
    """Raised when required LLM provider configuration or API key is missing."""


def get_llm(provider: str | None = None, temperature: float = 0.0) -> BaseChatModel:
    """Return a LangChain chat model for the configured provider (gemini, groq, or ollama)."""
    chosen = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()

    if chosen == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model = os.getenv("GEMINI_MODEL", "").strip()
        if not api_key:
            raise LLMConfigError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )
        if not model:
            raise LLMConfigError(
                "GEMINI_MODEL is not set. Check Google AI Studio's current free-tier "
                "model list and set GEMINI_MODEL in .env."
            )
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
        )

    if chosen == "groq":
        from langchain_groq import ChatGroq

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        model = os.getenv("GROQ_MODEL", "").strip()
        if not api_key:
            raise LLMConfigError(
                "GROQ_API_KEY is not set. Add it to your .env file."
            )
        if not model:
            raise LLMConfigError(
                "GROQ_MODEL is not set. Check Groq's current model list and set "
                "GROQ_MODEL in .env."
            )
        return ChatGroq(
            model=model,
            api_key=api_key,
            temperature=temperature,
        )

    if chosen == "ollama":
        from langchain_ollama import ChatOllama

        model = os.getenv("OLLAMA_MODEL", "").strip()
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        if not model:
            raise LLMConfigError(
                "OLLAMA_MODEL is not set. Set OLLAMA_MODEL in .env "
                "(e.g. a 7B code-tuned model like qwen2.5-coder:7b)."
            )
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

    raise LLMConfigError(
        f"Unsupported LLM_PROVIDER '{chosen}'. Choose 'gemini', 'groq', or 'ollama'."
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / rate-limit errors across provider SDKs."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return "429" in text or "rate limit" in text or "resourceexhausted" in text


def _extract_text(content: Any) -> str:
    """Extract plain text from a LangChain AIMessage content payload."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def invoke_llm(
    llm: BaseChatModel,
    prompt: str,
    max_attempts: int = 3,
    base_delay: float = 2.0,
) -> str:
    """Invoke a LangChain chat model with exponential backoff on HTTP 429 errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            return _extract_text(response.content)
        except Exception as exc:
            last_exc = exc
            if _is_rate_limit_error(exc) and attempt < max_attempts:
                delay = base_delay * (2 ** (attempt - 1))
                time.sleep(delay)
                continue
            raise
    assert last_exc is not None
    raise last_exc

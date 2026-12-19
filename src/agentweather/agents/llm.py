"""Groq LLM wrapper with a primary model, a lighter fallback and a hard timeout.

``complete`` returns the model's text, or ``None`` when the LLM cannot be used — no key,
the client is not installed, or both models failed. Callers must treat ``None`` as "LLM
unavailable" and fall back to a deterministic path; they must never invent content when it
is returned.
"""

from __future__ import annotations

import logging
import os

from agentweather.config import settings

log = logging.getLogger(__name__)


def available() -> bool:
    """Whether an API key is configured (the client itself is imported lazily)."""
    return bool(os.getenv("GROQ_API_KEY"))


def _client():
    from groq import Groq  # imported lazily so the package is optional offline
    return Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=settings.LLM_TIMEOUT_SECONDS)


def complete(prompt: str, system: str = "") -> str | None:
    """Complete ``prompt`` with the primary model, then the fallback; None if both fail."""
    if not available():
        log.info("GROQ_API_KEY not set; report agent will use its template")
        return None
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001 - client/package unavailable
        log.warning("Groq client unavailable (%s); using template", exc)
        return None

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for model in (settings.LLM_PRIMARY_MODEL, settings.LLM_FALLBACK_MODEL):
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0.3)
            text = response.choices[0].message.content
            if text and text.strip():
                return text.strip()
        except Exception as exc:  # noqa: BLE001 - try the fallback, then give up
            log.warning("Groq model %s failed (%s)", model, exc)
    return None

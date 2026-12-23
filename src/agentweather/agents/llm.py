"""Groq LLM wrapper with a primary model, a lighter fallback and a per-request timeout.

``complete`` returns the model's text, or ``None`` when the LLM cannot be used: no key,
the client is not installed, or both models failed. Callers must treat ``None`` as "LLM
unavailable" and fall back to a deterministic path; they must never invent content when it
is returned.

Every attempt is recorded in the agent-call log (prompt, response, latency, status), and
every attempt that did not produce text also in the failure log. The records are buffered
and written to the feature store by ``monitoring.logging.flush``.
"""

from __future__ import annotations

import logging
import os
import time

from agentweather.config import settings
from agentweather.monitoring import logging as call_log

log = logging.getLogger(__name__)


def available() -> bool:
    """Whether an API key is configured (the client itself is imported lazily)."""
    return bool(os.getenv("GROQ_API_KEY"))


def _client():
    from groq import Groq  # imported lazily so the package is optional offline
    return Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=settings.LLM_TIMEOUT_SECONDS)


def complete(prompt: str, system: str = "", *, city: str = call_log.SYSTEM,
             agent: str = "report") -> str | None:
    """Complete ``prompt`` with the primary model, then the fallback; None if both fail."""
    def record(model: str, status: str, started: float, response: str = "", error: str = ""):
        call_log.record_llm_call(model=model, prompt=prompt, response=response,
                                 latency_ms=(time.perf_counter() - started) * 1000,
                                 status=status, error=error, agent=agent, city=city)

    started = time.perf_counter()
    if not available():
        log.info("GROQ_API_KEY not set; report agent will use its template")
        record("", "unavailable", started, error="GROQ_API_KEY not set")
        return None
    try:
        client = _client()
    except Exception as exc:  # noqa: BLE001 - client/package unavailable
        log.warning("Groq client unavailable (%s); using template", exc)
        record("", "unavailable", started, error=f"{type(exc).__name__}: {exc}")
        return None

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for model in (settings.LLM_PRIMARY_MODEL, settings.LLM_FALLBACK_MODEL):
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0.3)
            text = response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001 - try the fallback, then give up
            log.warning("Groq model %s failed (%s)", model, exc)
            record(model, "error", started, error=f"{type(exc).__name__}: {exc}")
            continue
        if text and text.strip():
            record(model, "ok", started, response=text.strip())
            return text.strip()
        record(model, "empty", started, error="the model returned no text")
    return None

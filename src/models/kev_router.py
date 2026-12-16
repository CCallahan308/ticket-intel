"""Kev decision-model router with a Naive Bayes fallback.

Kev (https://github.com/jaredpalmer/kev) is an open-source model that answers
yes/no and multiple-choice questions with calibrated probabilities. It runs
behind an HTTP server (``python -m kev.serve``) that speaks TypeSafe's System
One API. This module only talks to that server over HTTP, so it needs no GPU,
no torch and no new dependency: the standard library's ``urllib`` is enough.

Contract
--------
* :func:`kev_route` returns ``(category, confidence, all_probabilities)``, the
  same tuple as :func:`src.models.router.route`.
* :func:`route_with_fallback` tries Kev and, on any transport or validation
  failure, routes with Naive Bayes and marks the result ``degraded=True``. It
  never returns a Kev label that Kev did not actually send.
* The client makes exactly one attempt per call (no retries) with a bounded
  timeout. Retrying is the caller's decision.

Configuration comes from the environment so no key is ever committed:
``KEV_URL`` (default ``http://127.0.0.1:8009``), ``KEV_API_KEY`` (optional
bearer token), ``KEV_TIMEOUT_S`` (default 30).
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from src.models.intents import BANKING77_INTENTS, KEV_INSTRUCTIONS

QUESTION_ID = "intent"
DEFAULT_URL = "http://127.0.0.1:8009"
DEFAULT_TIMEOUT_S = 30.0
# Probabilities from the server are rounded; allow small drift before renormalising.
PROB_SUM_TOLERANCE = 0.02


class KevError(RuntimeError):
    """Kev could not be reached or returned an error status."""


class KevResponseError(KevError):
    """Kev answered, but the payload failed validation."""


@dataclass(frozen=True)
class KevAnswer:
    category: str
    confidence: float  # top-option probability, comparable to Naive Bayes
    probabilities: dict[str, float]
    latency_ms: float  # wall-clock round trip measured by this client
    model_latency_ms: float | None  # ``latency_ms`` reported by the server, if any


@dataclass(frozen=True)
class RouteResult:
    category: str
    confidence: float
    probabilities: dict[str, float]
    source: str  # "kev" or "naive_bayes"
    degraded: bool  # True when Kev was requested but Naive Bayes answered
    error: str | None = None


@dataclass
class KevClient:
    """Minimal System One client for one ``choice`` question.

    ``transport`` is injectable for tests: it receives ``(url, body_bytes,
    headers, timeout_s)`` and returns the decoded JSON object.
    """

    url: str = field(default_factory=lambda: os.environ.get("KEV_URL", DEFAULT_URL))
    api_key: str | None = field(default_factory=lambda: os.environ.get("KEV_API_KEY"))
    timeout_s: float = field(
        default_factory=lambda: float(os.environ.get("KEV_TIMEOUT_S", DEFAULT_TIMEOUT_S))
    )
    intents: dict[str, str] = field(default_factory=lambda: dict(BANKING77_INTENTS))
    instructions: str = KEV_INSTRUCTIONS
    model: str = "kev-latest"
    transport: Callable[[str, bytes, dict[str, str], float], dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if not self.url.startswith(("http://", "https://")):
            raise ValueError(f"KEV_URL must be an http(s) URL, got {self.url!r}")
        if not (0 < self.timeout_s <= 600):
            raise ValueError(f"timeout_s must be in (0, 600], got {self.timeout_s}")
        if not self.intents:
            raise ValueError("intents must not be empty")
        if len(self.intents) > 255:
            raise ValueError("Kev choice questions accept at most 255 options")

    def build_request(self, text: str) -> dict[str, Any]:
        return {
            "state": text,
            "model": self.model,
            "questions": {
                QUESTION_ID: {
                    "type": "choice",
                    "instructions": self.instructions,
                    "criteria": self.intents,
                }
            },
        }

    def classify(self, text: str) -> KevAnswer:
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        body = json.dumps(self.build_request(text)).encode("utf-8")
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        endpoint = self.url.rstrip("/") + "/v1/systemone"

        start = time.perf_counter()
        payload = (self.transport or _urllib_transport)(endpoint, body, headers, self.timeout_s)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return parse_response(payload, set(self.intents), latency_ms)


def _urllib_transport(
    url: str, body: bytes, headers: dict[str, str], timeout_s: float
) -> dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise KevError(f"Kev returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise KevError(f"Kev unreachable: {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise KevResponseError("Kev response is not valid JSON") from exc


def parse_response(payload: Any, expected: set[str], latency_ms: float) -> KevAnswer:
    """Validate a System One response and return the intent answer.

    Rejects: a non-object payload, a missing answer, unknown or missing
    options, non-finite or negative probabilities, and sums outside
    ``1 ± PROB_SUM_TOLERANCE``. Accepted sums are renormalised to exactly 1.
    """
    if not isinstance(payload, dict):
        raise KevResponseError("payload is not a JSON object")
    answer = (payload.get("answers") or {}).get(QUESTION_ID)
    if not isinstance(answer, dict):
        raise KevResponseError(f"no '{QUESTION_ID}' answer in response")
    probs = answer.get("probabilities")
    if not isinstance(probs, dict):
        raise KevResponseError("answer has no probabilities object")
    if set(probs) != expected:
        missing = sorted(expected - set(probs))[:3]
        extra = sorted(set(probs) - expected)[:3]
        raise KevResponseError(f"option mismatch (missing {missing}, unexpected {extra})")

    clean: dict[str, float] = {}
    for label, value in probs.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise KevResponseError(f"probability for {label!r} is not a number")
        p = float(value)
        if not math.isfinite(p) or p < 0:
            raise KevResponseError(f"probability for {label!r} is invalid: {p}")
        clean[label] = p
    total = sum(clean.values())
    if abs(total - 1.0) > PROB_SUM_TOLERANCE:
        raise KevResponseError(f"probabilities sum to {total:.4f}, expected 1")
    clean = {k: v / total for k, v in clean.items()}

    category = max(clean, key=clean.__getitem__)
    reported = answer.get("choice")
    if reported is not None and reported != category and clean.get(reported, -1) < clean[category]:
        raise KevResponseError("reported choice disagrees with its probabilities")

    model_ms = payload.get("latency_ms")
    model_ms = float(model_ms) if isinstance(model_ms, (int, float)) else None
    return KevAnswer(category, clean[category], clean, latency_ms, model_ms)


def kev_route(text: str, client: KevClient) -> tuple[str, float, dict[str, float]]:
    """Kev equivalent of :func:`src.models.router.route`. Raises on failure."""
    ans = client.classify(text)
    return ans.category, ans.confidence, ans.probabilities


def route_with_fallback(text: str, client: KevClient, pipe: Any, i2l: dict[int, str]) -> RouteResult:
    """Route with Kev; on any Kev failure, route with Naive Bayes and flag it."""
    from src.models.router import route as nb_route

    try:
        cat, conf, probs = kev_route(text, client)
        return RouteResult(cat, conf, probs, source="kev", degraded=False)
    except (KevError, ValueError) as exc:
        cat, conf, probs = nb_route(text, pipe, i2l)
        return RouteResult(cat, conf, probs, source="naive_bayes", degraded=True, error=str(exc))

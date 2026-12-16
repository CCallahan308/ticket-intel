"""Kev router tests. Kev is mocked through the injectable transport, so no GPU or server is needed."""

import json

import pytest

from src.models.intents import BANKING77_INTENTS
from src.models.kev_router import (
    KevClient,
    KevError,
    KevResponseError,
    kev_route,
    parse_response,
    route_with_fallback,
)
from src.models.router import DEMO_DATA, train_router

SMALL = {"billing": "Payments", "access": "Login problems", "bug": "Something is broken"}


def _payload(probs, choice=None, **extra):
    answer = {"type": "choice", "probabilities": probs}
    if choice is not None:
        answer["choice"] = choice
    return {"answers": {"intent": answer}, **extra}


def _client(payload=None, exc=None, intents=SMALL, captured=None):
    def transport(url, body, headers, timeout_s):
        if captured is not None:
            captured.update(url=url, body=json.loads(body), headers=headers, timeout_s=timeout_s)
        if exc is not None:
            raise exc
        return payload

    return KevClient(url="http://kev.test", api_key="k", timeout_s=5, intents=intents, transport=transport)


@pytest.fixture(scope="module")
def nb():
    texts, labels = zip(*DEMO_DATA)
    pipe, _, i2l = train_router(list(texts), list(labels), save=False)
    return pipe, i2l


def test_intent_catalogue_covers_banking77():
    assert len(BANKING77_INTENTS) == 77
    assert all(desc.strip() for desc in BANKING77_INTENTS.values())


def test_request_shape_and_auth_header():
    seen = {}
    client = _client(_payload({"billing": 0.7, "access": 0.2, "bug": 0.1}), captured=seen)
    cat, conf, _probs = kev_route("I was charged twice", client)
    assert (cat, round(conf, 6)) == ("billing", 0.7)
    assert seen["url"] == "http://kev.test/v1/systemone"
    assert seen["headers"]["authorization"] == "Bearer k"
    q = seen["body"]["questions"]["intent"]
    assert q["type"] == "choice" and q["criteria"] == SMALL
    assert seen["body"]["state"] == "I was charged twice"
    assert seen["timeout_s"] == 5


def test_probabilities_are_renormalised_within_tolerance():
    ans = parse_response(_payload({"billing": 0.505, "access": 0.3, "bug": 0.2}), set(SMALL), 1.0)
    assert sum(ans.probabilities.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"answers": {}},
        {"answers": {"intent": {"probabilities": "nope"}}},
        _payload({"billing": 0.9, "access": 0.1}),  # missing an option
        _payload({"billing": 0.5, "access": 0.3, "bug": 0.1, "extra": 0.1}),  # unknown option
        _payload({"billing": float("nan"), "access": 0.5, "bug": 0.5}),
        _payload({"billing": -0.1, "access": 0.6, "bug": 0.5}),
        _payload({"billing": 0.9, "access": 0.9, "bug": 0.9}),  # sums to 2.7
        _payload({"billing": "0.5", "access": 0.3, "bug": 0.2}),
        _payload({"billing": 0.8, "access": 0.1, "bug": 0.1}, choice="bug"),  # choice contradicts probs
    ],
)
def test_malformed_responses_are_rejected(payload):
    with pytest.raises(KevResponseError):
        parse_response(payload, set(SMALL), 1.0)


def test_fallback_on_timeout_is_degraded_naive_bayes(nb):
    pipe, i2l = nb
    client = _client(exc=KevError("Kev unreachable: timed out"))
    res = route_with_fallback("Please cancel my subscription", client, pipe, i2l)
    assert res.source == "naive_bayes" and res.degraded is True
    assert res.category in i2l.values()
    assert "timed out" in res.error


def test_fallback_on_malformed_response_never_returns_kev_label(nb):
    pipe, i2l = nb
    # Kev "answers" with a label that is not one of the requested options.
    client = _client(_payload({"billing": 0.5, "nonsense": 0.5}))
    res = route_with_fallback("Please cancel my subscription", client, pipe, i2l)
    assert res.degraded is True and res.source == "naive_bayes"
    assert res.category != "nonsense"


def test_kev_success_is_not_degraded(nb):
    pipe, i2l = nb
    client = _client(_payload({"billing": 0.1, "access": 0.85, "bug": 0.05}, latency_ms=12))
    res = route_with_fallback("I can't log in", client, pipe, i2l)
    assert (res.source, res.degraded, res.category) == ("kev", False, "access")


def test_empty_text_falls_back(nb):
    pipe, i2l = nb
    res = route_with_fallback("   ", _client(_payload({"billing": 1.0, "access": 0.0, "bug": 0.0})), pipe, i2l)
    assert res.degraded is True and res.confidence == 0.0


@pytest.mark.parametrize("kwargs", [{"url": "ftp://x"}, {"timeout_s": 0}, {"intents": {}}])
def test_client_config_is_validated(kwargs):
    base = {"url": "http://kev.test", "timeout_s": 5, "intents": SMALL}
    with pytest.raises(ValueError):
        KevClient(**{**base, **kwargs})


def test_unreachable_server_raises_kev_error():
    client = KevClient(url="http://127.0.0.1:9", timeout_s=1, intents=SMALL)
    with pytest.raises(KevError):
        client.classify("hello")

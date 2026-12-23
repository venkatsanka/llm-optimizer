"""Regression tests: a cache must never return another request's answer or data."""
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from llm_optimizer import CachedResponse, OptimizedClient, OutputCache, SemanticCache

CACHE_FLAGS = ["enable_output_cache", "enable_semantic_cache", "enable_cross_provider_cache"]


def _anthropic(reply):
    """Mock Anthropic client. `reply` maps the request kwargs to response text."""
    client = MagicMock()
    client.messages.create.side_effect = lambda **kw: NS(
        content=[NS(type="text", text=reply(kw))],
        usage=NS(input_tokens=100, output_tokens=20,
                 cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )
    return client


def _user(text):
    return [{"role": "user", "content": text}]


def _hit_text(hit):
    return hit.content if isinstance(hit, CachedResponse) else hit.response_text


# ── PII ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("flag", CACHE_FLAGS)
def test_cache_hit_restores_the_current_callers_pii(flag):
    raw = _anthropic(lambda kw: "Mail sent to [EMAIL_1]")
    client = OptimizedClient(anthropic_client=raw, enable_pii_masking=True, **{flag: True})

    client.complete(_user("send mail to alice@corp.com"))
    bob = client.complete(_user("send mail to bob@other.com"))
    alice = client.complete(_user("send mail to alice@corp.com"))

    assert raw.messages.create.call_count == 1  # both were cache hits
    assert _hit_text(bob) == "Mail sent to bob@other.com"
    assert _hit_text(alice) == "Mail sent to alice@corp.com"  # hit did not alter the entry


@pytest.mark.parametrize("flag", CACHE_FLAGS)
def test_cache_hit_stays_masked_when_restore_disabled(flag):
    raw = _anthropic(lambda kw: "Mail sent to [EMAIL_1]")
    client = OptimizedClient(anthropic_client=raw, enable_pii_masking=True,
                             pii_restore_in_response=False, **{flag: True})
    client.complete(_user("send mail to alice@corp.com"))
    assert _hit_text(client.complete(_user("send mail to bob@other.com"))) == "Mail sent to [EMAIL_1]"


def test_sqlite_cache_file_holds_no_raw_pii(tmp_path):
    path = tmp_path / "cache.db"
    client = OptimizedClient(anthropic_client=_anthropic(lambda kw: "Mail sent to [EMAIL_1]"),
                             enable_pii_masking=True, enable_output_cache=True,
                             output_cache_backend="sqlite", output_cache_path=str(path))
    client.complete(_user("send mail to alice@corp.com"))
    data = path.read_bytes()
    assert b"[EMAIL_1]" in data and b"alice@corp.com" not in data


# ── Documents ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("flag", CACHE_FLAGS)
@pytest.mark.filterwarnings("ignore:DocumentCompressor is enabled")
def test_documents_are_part_of_cache_identity(flag):
    def reply(kw):
        sent = str(kw["messages"])
        return "90 days" if "net 90" in sent else "30 days" if "net 30" in sent else "unknown"

    raw = _anthropic(reply)
    client = OptimizedClient(anthropic_client=raw, enable_compression=True, **{flag: True})
    question = _user("What are the payment terms?")

    client.complete(question, documents=["Contract A: net 30"])
    other_doc = client.complete(question, documents=["Contract B: net 90"])
    client.complete(question)
    assert raw.messages.create.call_count == 3
    assert other_doc.content[0].text == "90 days"

    repeat = client.complete(question, documents=["Contract A: net 30"])
    assert raw.messages.create.call_count == 3
    assert _hit_text(repeat) == "30 days"


@pytest.mark.parametrize("flag", CACHE_FLAGS)
@pytest.mark.filterwarnings("ignore:DocumentCompressor is enabled")
def test_stream_does_not_match_entry_cached_without_its_documents(flag):
    raw = _anthropic(lambda kw: "no document given")
    client = OptimizedClient(anthropic_client=raw, enable_compression=True, **{flag: True})
    client.complete(_user("What are the payment terms?"))
    client.stream(_user("What are the payment terms?"), documents=["Contract B: net 90"])
    assert raw.messages.stream.call_count == 1


# ── Semantic cache scope ──────────────────────────────────────────────────────

SYSTEM = ("You are a careful support assistant for the Acme billing portal. Follow refund "
          "policy, answer politely, cite the policy section and escalate disputes. ") * 4


def _store(cache, messages, **kw):
    cache.set(messages, "ANSWER", "m", 1, 1, 0.0, **kw)


def test_shared_system_prompt_does_not_cause_a_hit():
    cache = SemanticCache()
    _store(cache, _user("How do I cancel?"), system=SYSTEM)
    assert cache.get(_user("How do I upgrade?"), system=SYSTEM) is None
    assert cache.get(_user("How do I cancel"), system=SYSTEM) is not None


def test_different_system_prompt_is_a_miss():
    cache = SemanticCache()
    _store(cache, _user("How do I cancel my plan?"), system="Answer in French.")
    assert cache.get(_user("How do I cancel my plan?"), system="Answer in German.") is None


def test_shared_history_does_not_cause_a_hit():
    history = _user(SYSTEM) + [{"role": "assistant", "content": SYSTEM}]
    cache = SemanticCache()
    _store(cache, history + _user("How do I cancel?"))
    assert cache.get(history + _user("How do I upgrade?")) is None
    assert cache.get(_user("How do I cancel?")) is None  # same question, other context
    assert cache.get(history + _user("How do I cancel?")) is not None


def test_different_image_is_a_miss():
    def ask(data):
        return [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "data": data}},
            {"type": "text", "text": "Describe this picture"},
        ]}]
    cache = SemanticCache()
    _store(cache, ask("AAAA"))
    assert cache.get(ask("BBBB")) is None
    assert cache.get(ask("AAAA")) is not None


# ── SQLite expiry ─────────────────────────────────────────────────────────────

def test_expired_sqlite_entry_is_a_miss_and_does_not_deadlock(tmp_path):
    cache = OutputCache(backend="sqlite", ttl_seconds=1, db_path=str(tmp_path / "c.db"))
    cache.set("k", CachedResponse("old", "m", 1, 1, time.time() - 10, 0.0))
    results = []
    thread = threading.Thread(target=lambda: results.append(cache.get("k")), daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive(), "OutputCache.get() deadlocked on an expired entry"
    assert results == [None]
    cache.set("k", CachedResponse("new", "m", 1, 1, time.time(), 0.0))
    assert cache.get("k").content == "new"

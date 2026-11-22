"""A ``None`` result must be cacheable, in both prompt-cache implementations.

An LLM call returning nothing is a normal outcome, not a bug in the caller: a
404 from the provider, a rate-limited response with an empty body, a safety
filter that returns no text, an extraction that found nothing. Callers cache
those precisely so they do not pay for them again.

The two modules in this repo answer the question differently, and only one of
them answers it correctly:

``prompt_cache.get_or_call``
    ``if cached is not None`` treats a cached ``None`` as a miss, and -- worse --
    the line before the store calls ``len(response)``, so a ``None`` response
    raises ``TypeError: object of type 'NoneType' has no len()`` on the *first*
    call. The cache never even gets the chance to be wrong about the second.

``tiny_prompt_cache.get_or_compute``
    stores whatever ``compute_fn`` returned, and its hit path is driven by the
    store's own ``(value, expires_at)`` tuple, so ``None`` is a hit by
    construction. This is the shape the other module should have.

Five of these tests fail against 0.1.0.
"""

import pytest
import prompt_cache
import tiny_prompt_cache


# ---------------------------------------------------------------------------
# v1: prompt_cache.get_or_call
# ---------------------------------------------------------------------------


def test_v1_a_none_response_does_not_raise():
    c = prompt_cache.PromptCache()
    assert c.get_or_call("p", lambda: None) is None


def test_v1_a_none_response_is_cached():
    c = prompt_cache.PromptCache()
    calls = []

    def nothing():
        calls.append(1)
        return None

    c.get_or_call("p", nothing)
    c.get_or_call("p", nothing)
    assert len(calls) == 1, "a cached None re-ran the LLM call"


def test_v1_has_separates_absent_from_cached_none():
    c = prompt_cache.PromptCache()
    assert c.get("never") is None
    c.get_or_call("p", lambda: None)
    assert c.get("p") is None
    # Present, and its value is None -- the two must be distinguishable.
    assert c.has("p") is True
    assert c.has("never") is False


def test_v1_none_is_not_counted_as_saved_tokens():
    """A cached None saves an API call, not tokens. Counting it as a hit is
    right; inventing a token count for it is not."""
    c = prompt_cache.PromptCache()
    c.get_or_call("p", lambda: None)
    s = c.stats()
    assert s["cache_hits"] == 0, s
    assert c.get_or_call("p", lambda: "x") is None
    assert c.stats()["cache_hits"] == 1
    assert c.stats()["total"] == 2


def test_v1_empty_string_is_cached():
    """The guard must not trade a None bug for an empty-string bug."""
    c = prompt_cache.PromptCache()
    calls = []
    c.get_or_call("p", lambda: calls.append(1) or "")
    c.get_or_call("p", lambda: calls.append(1) or "")
    assert len(calls) == 1
    assert c.get("p") == ""


# ---------------------------------------------------------------------------
# v2: tiny_prompt_cache.get_or_compute -- the reference behaviour
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "", 0, False, [], {}])
def test_v2_falsy_results_are_cached(value):
    c = tiny_prompt_cache.PromptCache()
    calls = []

    def compute():
        calls.append(1)
        return value

    assert c.get_or_compute("sys", "user", compute) == value
    assert c.get_or_compute("sys", "user", compute) == value
    assert len(calls) == 1, f"{value!r} was treated as a miss"


def test_v2_cached_none_is_a_hit_but_absent_is_not():
    c = tiny_prompt_cache.PromptCache()
    c.get_or_compute("sys", "user", lambda: None)
    assert c.stats()["misses"] == 1
    c.get_or_compute("sys", "user", lambda: None)
    assert c.stats()["hits"] == 1


def test_v2_bypass_still_computes_every_time():
    c = tiny_prompt_cache.PromptCache()
    calls = []
    for _ in range(2):
        c.get_or_compute("sys", "user", lambda: calls.append(1), bypass=True)
    assert len(calls) == 2

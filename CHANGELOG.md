# Changelog

All notable changes to `tiny-prompt-cache` are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-11-22

### Fixed

- **`get_or_call` raised `TypeError` when the LLM returned `None`.** The token
  estimate ran `len(response)` before storing, so a `None` response —
  a provider 404, an empty rate-limited body, a safety filter that returns no
  text, an extraction that found nothing — crashed on the *first* call:

  ```
  TypeError: object of type 'NoneType' has no len()
  ```

  `None` is a normal answer, and the one callers most want cached, because
  repeating it costs another API call. A non-text response now estimates 0
  tokens and is cached.

- **A cached `None` was treated as a cache miss.** `get_or_call` used
  `if cached is not None` as its hit test, so even after the crash above was
  fixed the `None` answer would be recomputed on every later call. It now uses
  a `_MISSING` sentinel, matching `tiny_prompt_cache.get_or_compute` (the v2
  module in this repo, whose store-tuple hit path never had this bug).

  This is the same defect `fast-cache` shipped twice this month — once in
  0.9.0 for the sync path and once in 0.9.1 for the async path — and
  `snapdb` 0.18.3 before it. **The `is not None` hit test is the shape to
  grep for, not the specific method.**

### Added

- `PromptCache.has(prompt) -> bool` — tells "cached as `None`" apart from
  "never cached", which `get()` cannot, since both return `None`.

### Tests

- `test_none_semantics.py` — 9 cases. Four fail against 0.1.0 (the `TypeError`,
  the recompute, the missing separator, and the stats drift). The other five
  pin `tiny_prompt_cache.get_or_compute`'s already-correct behaviour so the two
  implementations cannot diverge again, and cover falsy non-`None` values
  (`""`, `0`, `False`, `[]`, `{}`) so the sentinel does not become a
  different bug.

  Full suite: 66 passed.

"""The LRU memo of the module-level caches (``utils/bounded_cache.py``)."""

from scimba_jax.utils.bounded_cache import BoundedCache


def test_bounded_cache_drops_the_least_recently_used_entry():
    cache = BoundedCache(2)
    cache["a"] = 1
    cache["b"] = 2
    assert cache.get("a") == 1  # "a" is now the most recent
    cache["c"] = 3
    assert list(cache) == ["a", "c"]
    assert cache.get("b") is None
    assert cache.get("b", 0) == 0
    cache["a"] = 4
    cache["d"] = 5
    assert dict(cache) == {"a": 4, "d": 5}

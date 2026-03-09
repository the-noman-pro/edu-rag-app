"""Tests for state reducers — domain/state.py."""

from domain.state import keep_latest


class TestKeepLatest:
    def test_returns_new_when_non_empty(self):
        assert keep_latest("old", "new") == "new"

    def test_preserves_current_when_new_is_empty(self):
        assert keep_latest("old", "") == "old"

    def test_preserves_current_when_new_is_none(self):
        assert keep_latest("old", None) == "old"

    def test_returns_new_dict_when_non_empty(self):
        result = keep_latest({"a": 1}, {"b": 2})
        assert result == {"b": 2}

    def test_preserves_current_dict_when_new_is_empty(self):
        result = keep_latest({"a": 1}, {})
        assert result == {"a": 1}

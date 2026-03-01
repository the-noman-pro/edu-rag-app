"""Tests for the State custom reducer — domain/state.py."""

from domain.state import keep_latest


class TestKeepLatest:
    def test_new_value_replaces_current(self):
        assert keep_latest("old", "new") == "new"

    def test_empty_new_keeps_current(self):
        assert keep_latest("old", "") == "old"

    def test_both_empty(self):
        assert keep_latest("", "") == ""

    def test_current_empty_new_set(self):
        assert keep_latest("", "new") == "new"

    def test_none_current_new_set(self):
        assert keep_latest("", "hello") == "hello"

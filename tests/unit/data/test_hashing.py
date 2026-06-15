"""Tests for deterministic hashing."""
import pandas as pd

from qresearch.data.hashing import hash_dataframe, hash_file, hash_strings


class TestHashing:
    def test_hash_dataframe_deterministic(self):
        df1 = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        df2 = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        assert hash_dataframe(df1) == hash_dataframe(df2)

    def test_hash_dataframe_different_content(self):
        df1 = pd.DataFrame({"a": [1, 2, 3]})
        df2 = pd.DataFrame({"a": [1, 2, 4]})
        assert hash_dataframe(df1) != hash_dataframe(df2)

    def test_hash_dataframe_sort_keys(self):
        df1 = pd.DataFrame({"a": [2, 1], "b": [1, 2]})
        df2 = pd.DataFrame({"a": [1, 2], "b": [2, 1]})
        assert hash_dataframe(df1) != hash_dataframe(df2)
        assert hash_dataframe(df1, sort_keys=["a"]) == hash_dataframe(df2, sort_keys=["a"])

    def test_hash_strings(self):
        assert hash_strings("a", "b") == hash_strings("a", "b")
        assert hash_strings("a", "b") != hash_strings("b", "a")

    def test_hash_file(self, tmp_path):
        p = tmp_path / "test.txt"
        p.write_text("hello")
        h = hash_file(p)
        assert len(h) == 16
        assert hash_file(p) == h

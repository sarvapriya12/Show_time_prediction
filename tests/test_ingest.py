"""Offline tests for showtime.ingest (no network)."""
import hashlib

import pytest

from showtime.ingest import find_verified, md5_of, verify_md5


@pytest.fixture
def sample(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"hello cinema")
    return p


def test_md5_of(sample):
    assert md5_of(sample) == hashlib.md5(b"hello cinema").hexdigest()


def test_verify_md5_right_and_wrong(sample):
    good = hashlib.md5(b"hello cinema").hexdigest()
    assert verify_md5(sample, good)
    assert verify_md5(sample, good.upper())
    assert not verify_md5(sample, "0" * 32)


def test_find_verified_picks_matching_file_or_none(tmp_path, sample):
    other = tmp_path / "b.bin"
    other.write_bytes(b"different")
    good = hashlib.md5(b"different").hexdigest()
    assert find_verified([("arff", sample), ("parquet", other)], good) == ("parquet", other)
    assert find_verified([("arff", sample), ("parquet", other)], "0" * 32) is None


def test_read_arff_keeps_string_date(tmp_path):
    from showtime.ingest import read_arff

    f = tmp_path / "t.arff"
    f.write_text(
        "% comment\n@RELATION t\n\n@ATTRIBUTE a INTEGER\n@ATTRIBUTE b REAL\n"
        "@ATTRIBUTE date STRING\n\n@DATA\n1,2.5,2018-05-12\n3,4.0,2018-05-13\n"
    )
    df = read_arff(f)
    assert list(df.columns) == ["a", "b", "date"]
    assert str(df["a"].dtype) == "int64" and str(df["b"].dtype) == "float64"
    assert df["date"].tolist() == ["2018-05-12", "2018-05-13"]

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from adult_income import read_adult
from adult_income.data import COLUMNS, ensure_files, sha256

TRAINING_ROWS = (
    "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White,"
    " Male, 2174, 0, 40, United-States, <=50K\n"
    "52, ?, 209642, HS-grad, 9, Married-civ-spouse, ?, Husband, White, Male, 0, 0, 45, ?, >50K\n"
)
TEST_ROWS = (
    "|1x3 Cross validator\n"
    "25, Private, 226802, 11th, 7, Never-married, Machine-op-inspct, Own-child, Black, Male,"
    " 0, 0, 40, United-States, <=50K.\n"
    "44, Private, 160323, Some-college, 10, Married-civ-spouse, Machine-op-inspct, Husband,"
    " Black, Male, 7688, 0, 40, United-States, >50K.\n"
    "\n"
)


def test_the_training_file_is_read_with_clean_names_values_and_unknowns() -> None:
    frame = read_adult(io.StringIO(TRAINING_ROWS))

    assert list(frame.columns) == COLUMNS
    assert frame["workclass"].tolist()[0] == "State-gov"  # the leading space is gone
    assert frame.loc[1, ["workclass", "occupation", "native_country"]].isna().all()
    assert frame["capital_gain"].tolist() == [2174, 0]
    assert frame["income"].tolist() == ["<=50K", ">50K"]


def test_the_test_file_loses_its_stray_first_line_and_the_full_stops_of_its_labels() -> None:
    frame = read_adult(io.StringIO(TEST_ROWS))

    assert len(frame) == 2
    assert frame["age"].tolist() == [25, 44]
    assert frame["income"].tolist() == ["<=50K", ">50K"]


def test_an_unexpected_label_is_refused() -> None:
    with pytest.raises(ValueError, match="unexpected income labels"):
        read_adult(io.StringIO(TRAINING_ROWS.replace(">50K", "50K+")))


def archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)
    return buffer.getvalue()


class FakeServer:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.content = archive(files)
        self.calls = 0

    def __call__(self, url: str) -> bytes:
        self.calls += 1
        return self.content


def test_files_are_downloaded_once_checked_and_then_taken_from_the_cache(tmp_path: Path) -> None:
    files = {"a.data": b"first", "b.test": b"second"}
    checksums = {name: sha256(content) for name, content in files.items()}
    server = FakeServer({**files, "readme": b"not asked for"})

    paths = ensure_files(tmp_path, "https://example.org/x.zip", checksums, download=server)
    again = ensure_files(tmp_path, "https://example.org/x.zip", checksums, download=server)

    assert server.calls == 1
    assert paths == again
    assert {name: path.read_bytes() for name, path in paths.items()} == files
    assert not (tmp_path / "readme").exists()


def test_a_corrupted_cache_file_is_downloaded_again(tmp_path: Path) -> None:
    files = {"a.data": b"first"}
    server = FakeServer(files)
    (tmp_path / "a.data").write_bytes(b"tampered")

    ensure_files(tmp_path, "https://example.org/x.zip", {"a.data": sha256(b"first")}, server)

    assert server.calls == 1
    assert (tmp_path / "a.data").read_bytes() == b"first"


def test_a_download_with_the_wrong_checksum_is_refused_and_not_written(tmp_path: Path) -> None:
    server = FakeServer({"a.data": b"changed upstream"})

    with pytest.raises(ValueError, match="SHA-256"):
        ensure_files(tmp_path, "https://example.org/x.zip", {"a.data": sha256(b"first")}, server)

    assert not (tmp_path / "a.data").exists()

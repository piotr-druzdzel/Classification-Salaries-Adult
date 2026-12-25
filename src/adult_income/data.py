"""Download, check and read the UCI Adult data.

The data are not part of the repository. They are downloaded once from the UCI Machine
Learning Repository, checked against SHA-256 checksums, and cached in ``data/``. A file
whose checksum does not match is never written, so a changed or corrupted download stops
the notebook instead of silently changing its numbers.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"

# SHA-256 of the two files inside the archive, as published in 1996. The archive itself is
# not checked: it can be repacked without its content changing.
CHECKSUMS = {
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
}

COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

POSITIVE = ">50K"


def sha256(content: bytes) -> str:
    """Hex SHA-256 of some bytes."""
    return hashlib.sha256(content).hexdigest()


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        content: bytes = response.read()
    return content


def ensure_files(
    directory: Path,
    url: str,
    checksums: Mapping[str, str],
    download: Callable[[str], bytes] = _download,
) -> dict[str, Path]:
    """Make sure every file in ``checksums`` is in ``directory`` with the right content.

    Files already there with the right checksum are used as they are. Otherwise the zip
    archive at ``url`` is downloaded and the files are extracted from it. A file whose
    checksum does not match raises ``ValueError`` and is not written.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: directory / name for name in checksums}
    stale = [
        name
        for name, path in paths.items()
        if not path.is_file() or sha256(path.read_bytes()) != checksums[name]
    ]
    if not stale:
        return paths

    with zipfile.ZipFile(io.BytesIO(download(url))) as archive:
        for name in stale:
            content = archive.read(name)
            actual = sha256(content)
            if actual != checksums[name]:
                raise ValueError(
                    f"{name} from {url} has SHA-256 {actual}, expected {checksums[name]}"
                )
            paths[name].write_bytes(content)
    return paths


def read_adult(source: Path | io.StringIO) -> pd.DataFrame:
    """Read one Adult file into a frame with readable column names.

    The raw files separate values with ", ", mark unknown values with "?", and the test
    file starts with a stray line ("|1x3 Cross validator") and ends its labels with a full
    stop (">50K."). All three are handled here, so both files come out alike.
    """
    frame = pd.read_csv(
        source,
        names=COLUMNS,
        skipinitialspace=True,
        na_values="?",
        comment="|",
    )
    frame["income"] = frame["income"].str.rstrip(".")
    unexpected = set(frame["income"].unique()) - {POSITIVE, "<=50K"}
    if unexpected:
        raise ValueError(f"unexpected income labels: {sorted(unexpected)}")
    return frame


def load_adult(directory: Path = Path("data")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The official training (32,561 rows) and test (16,281 rows) sets, downloaded if needed."""
    paths = ensure_files(directory, URL, CHECKSUMS)
    return read_adult(paths["adult.data"]), read_adult(paths["adult.test"])

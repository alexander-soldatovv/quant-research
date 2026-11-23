"""Pinned public archive download and strict first-table parsing."""
from hashlib import sha256
from io import StringIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/100_Portfolios_10x10_Daily_CSV.zip"
SHA256 = "2b0572e0773006acd1e24699f405b167e2519f82c6029f8c5a0e994f2f737421"


def load_returns(root):
    root = Path(root)
    raw = root / "data/raw/french_100_202412.zip"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        with urlopen(URL, timeout=120) as response:
            payload = response.read()
        if sha256(payload).hexdigest() != SHA256:
            raise ValueError("Source archive checksum mismatch")
        raw.write_bytes(payload)
    if sha256(raw.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Cached archive checksum mismatch")
    with ZipFile(raw) as z:
        lines = z.read("100_Portfolios_10x10_Daily.csv").decode("utf-8-sig").splitlines()
    first = next(i for i, line in enumerate(lines) if re.match(r"^\d{8},", line))
    last = first
    while last < len(lines) and re.match(r"^\d{8},", lines[last]):
        last += 1
    frame = pd.read_csv(StringIO("\n".join([lines[first-1], *lines[first:last]])), index_col=0)
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m%d")
    frame.columns = frame.columns.str.strip()
    # Fixed complete-panel interval; no filled or silently dropped observations.
    # Some large/value cells are empty in 2008-09 and H2 2024.
    frame = frame.loc["2010-01-01":"2023-12-31"].replace([-99.99, -999], np.nan) / 100
    if frame.shape[1] != 100 or frame.isna().any().any() or not frame.index.is_unique:
        raise ValueError("Expected complete panel of 100 portfolios")
    if frame.index[-1] != pd.Timestamp("2023-12-29"):
        raise ValueError("Unexpected archive end date")
    derived = root / "data/processed"
    derived.mkdir(exist_ok=True)
    frame.to_csv(derived / "returns.csv", float_format="%.8f", index_label="date")
    manifest = dict(url=URL, sha256=SHA256, rows=len(frame), instruments=100,
                    start=str(frame.index[0].date()), end=str(frame.index[-1].date()),
                    table="Average Value Weighted Returns -- Daily", units="decimal daily total returns",
                    dataset_vintage="2024-12 FIZ", missing_values=0)
    return frame, manifest

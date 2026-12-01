"""Download the real UCI Bank Marketing dataset into data/raw/.

Usage:  python -m src.download_data
If the automatic download fails (firewall etc.), download manually from
https://archive.ics.uci.edu/dataset/222/bank+marketing, unzip twice
(bank+marketing.zip -> bank.zip -> bank-full.csv) and place bank-full.csv in data/raw/.
"""
import io
import sys
import zipfile

import pandas as pd
import requests

from src.config import EXPECTED_ROWS, EXPECTED_YES, RAW_CSV, UCI_ZIP_URL


def extract_bank_full(zip_bytes: bytes) -> bytes:
    """Find bank-full.csv inside the (possibly nested) UCI zip archive."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith("bank-full.csv"):
                return zf.read(name)
        for name in zf.namelist():  # nested archive (bank.zip inside the outer zip)
            if name.endswith(".zip") and "additional" not in name:
                try:
                    return extract_bank_full(zf.read(name))
                except FileNotFoundError:
                    continue
    raise FileNotFoundError("bank-full.csv not found in archive")


def verify_dataset(path=RAW_CSV) -> dict:
    """Confirm the file is the genuine bank-full.csv (45,211 rows, 5,289 'yes')."""
    df = pd.read_csv(path, sep=";")
    info = {"rows": len(df), "columns": df.shape[1], "yes_count": int((df["y"] == "yes").sum())}
    if info["rows"] != EXPECTED_ROWS or info["yes_count"] != EXPECTED_YES:
        raise ValueError(f"Dataset does not match the published UCI file: {info}")
    return info


def download(force: bool = False) -> dict:
    if RAW_CSV.exists() and not force:
        print(f"[download] {RAW_CSV} already exists - verifying.")
    else:
        print(f"[download] Fetching {UCI_ZIP_URL}")
        resp = requests.get(UCI_ZIP_URL, timeout=60)
        resp.raise_for_status()
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        RAW_CSV.write_bytes(extract_bank_full(resp.content))
    info = verify_dataset()
    print(f"[download] OK: {info}")
    return info


if __name__ == "__main__":
    try:
        download(force="--force" in sys.argv)
    except Exception as exc:  # noqa: BLE001
        print(f"[download] FAILED: {exc}\nSee the docstring for manual download steps.")
        sys.exit(1)

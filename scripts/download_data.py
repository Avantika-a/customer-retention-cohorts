"""Download the UCI Online Retail dataset and convert it to Parquet (Excel is slow to read).

    python scripts/download_data.py
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    xlsx = RAW / "Online Retail.xlsx"
    if not xlsx.exists():
        print(f"downloading {URL} (~24 MB)")
        with urllib.request.urlopen(URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extract("Online Retail.xlsx", RAW)
    out = RAW / "online_retail.parquet"
    if not out.exists():
        print("converting to Parquet (about a minute)...")
        df = pd.read_excel(xlsx, dtype={"InvoiceNo": str, "StockCode": str, "Description": str})
        df.to_parquet(out, index=False)
    print(f"ready: {out}")


if __name__ == "__main__":
    main()

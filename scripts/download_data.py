"""Fetch the UCI Metro Interstate Traffic Volume dataset (id 492) into data/raw/."""
import gzip
import io
import urllib.request
import zipfile
from pathlib import Path

import traffic  # noqa: F401  (must come before pandas)
from traffic.config import load_settings

URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"


def extract_csv(zip_bytes: bytes, out: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        name = next(n for n in z.namelist() if n.endswith((".csv", ".csv.gz")))
        payload = z.read(name)
    if name.endswith(".gz"):
        payload = gzip.decompress(payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)


def main() -> None:
    out = load_settings().paths.raw_csv
    if out.exists():
        print(f"already present: {out}")
        return
    with urllib.request.urlopen(URL) as response:
        extract_csv(response.read(), out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

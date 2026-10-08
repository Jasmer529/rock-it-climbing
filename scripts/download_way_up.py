"""Resume and verify the official The Way Up v1.0.0 archive from Zenodo.

Run: .venv\\Scripts\\python.exe scripts/download_way_up.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import requests


URL = "https://zenodo.org/records/15196867/files/dataset.zip?download=1"
EXPECTED_SIZE = 20_889_661_515
EXPECTED_MD5 = "a46cbca826a7f28ab591a4900ce5a1c9"
TARGET = Path(__file__).resolve().parents[1] / "data" / "datasets" / "the_way_up" / "dataset.zip"
CHUNK = 8 * 1024 * 1024


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    part = TARGET.with_suffix(".zip.part")
    if TARGET.exists():
        raise SystemExit(f"Archive already present: {TARGET}; leave it in place or verify its MD5 manually")
    offset = part.stat().st_size if part.exists() else 0
    if offset > EXPECTED_SIZE:
        raise SystemExit(f"Partial file is larger than expected: {part}")
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(URL, headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            raise SystemExit("Server did not honor Range; leaving partial file untouched")
        if offset and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise SystemExit("Unexpected Content-Range; leaving partial file untouched")
        with part.open("ab" if offset else "wb") as output:
            last_report = offset // (1024**3)
            for chunk in response.iter_content(CHUNK):
                if not chunk:
                    continue
                output.write(chunk)
                offset += len(chunk)
                current = offset // (1024**3)
                if current > last_report:
                    print(f"Downloaded {offset / 1e9:.2f} / {EXPECTED_SIZE / 1e9:.2f} GB", flush=True)
                    last_report = current
    if part.stat().st_size != EXPECTED_SIZE:
        raise SystemExit(f"Incomplete download: {part.stat().st_size} / {EXPECTED_SIZE} bytes; rerun to resume")
    print("Download complete. Checking MD5...", flush=True)
    digest = hashlib.md5()
    with part.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED_MD5:
        raise SystemExit(f"MD5 mismatch: {digest.hexdigest()} != {EXPECTED_MD5}")
    part.replace(TARGET)
    print(f"Verified archive: {TARGET}")


if __name__ == "__main__":
    main()

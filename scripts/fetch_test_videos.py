"""Download a small, attributed Wikimedia Commons climbing test set."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "samples"
ORIGINALS = DEST / "originals"
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "ClimbingTrajectoryDemo/0.1 (research prototype; https://github.com/openai/codex)"}
SAMPLES = [
    ("2020-11-28 - IFSC Euros - Combined M-B - Alex Khazanov - Video 3.webm", "competition_alex.mp4", 0),
    ("Anna Stohr JMM 2013 Annecy Bloc.webm", "competition_anna.mp4", 0),
    ("Klemen Becan finale bloc hommes JMM 2013.webm", "competition_klemen.mp4", 42),
    ("Mina Markovic finale bloc JMM 2013.webm", "competition_mina.mp4", 0),
    ("Indoor Bouldering V3 Rock Spot.webm", "indoor_v3_lowres.mp4", 0),
]
ALLOWED_LICENSES = {"CC0", "CC BY-SA 3.0"}


def get_metadata():
    response = requests.get(
        API,
        params={"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|size|sha1|extmetadata", "titles": "|".join("File:" + title for title, _, _ in SAMPLES)},
        headers=HEADERS,
        timeout=45,
    )
    response.raise_for_status()
    pages = response.json()["query"]["pages"]
    return {page["title"].removeprefix("File:"): page["imageinfo"][0] for page in pages.values() if "imageinfo" in page}


def download(url: str, path: Path, expected_size: int, expected_sha1: str):
    if path.is_file() and path.stat().st_size == expected_size:
        if hashlib.sha1(path.read_bytes()).hexdigest() == expected_sha1:
            return
    response = requests.get(url, headers=HEADERS, stream=True, timeout=90)
    response.raise_for_status()
    hasher = hashlib.sha1()
    size = 0
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
                hasher.update(chunk)
                size += len(chunk)
    if size != expected_size or hasher.hexdigest() != expected_sha1:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed integrity check: {path.name}")
    temporary.replace(path)


def convert(original: Path, output: Path, start_seconds: int):
    command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(original)]
    if start_seconds:
        command += ["-ss", str(start_seconds)]
    command += [
        "-an", "-vf", "scale=min(960\\,iw):-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "25",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    subprocess.run(command, check=True)


def probe(path: Path):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration:stream=width,height,r_frame_rate",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    info = json.loads(result.stdout)
    stream = next(item for item in info["streams"] if "width" in item)
    return {"duration_s": round(float(info["format"]["duration"]), 2), "width": stream["width"], "height": stream["height"], "fps": stream["r_frame_rate"]}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    ORIGINALS.mkdir(parents=True, exist_ok=True)
    metadata = get_metadata()
    manifest = []
    for title, output_name, start_seconds in SAMPLES:
        info = metadata[title]
        extra = info["extmetadata"]
        license_name = extra["LicenseShortName"]["value"]
        if license_name not in ALLOWED_LICENSES:
            raise RuntimeError(f"Unexpected license for {title}: {license_name}")
        original = ORIGINALS / title
        output = DEST / output_name
        print(f"Downloading {title} ({info['size'] / 1024 / 1024:.1f} MiB)", flush=True)
        download(info["url"], original, info["size"], info["sha1"])
        print(f"Converting {output_name}", flush=True)
        convert(original, output, start_seconds)
        manifest.append({
            "file": output_name,
            "original": title,
            "source_page": info["descriptionurl"],
            "author_html": extra.get("Artist", {}).get("value", ""),
            "license": license_name,
            "license_url": extra.get("LicenseUrl", {}).get("value", ""),
            "source_sha1": info["sha1"],
            "source_bytes": info["size"],
            "transformation": f"Started at {start_seconds}s; resized to at most 960 px wide, H.264 MP4, audio removed",
            **probe(output),
        })
    (DEST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps([{k: item[k] for k in ("file", "license", "duration_s", "width", "height")} for item in manifest], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

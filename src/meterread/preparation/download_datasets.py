"""Download a pinned, small public water-meter dataset; no credentials required."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import requests

ROOT = PROJECT_ROOT
COMMIT = "0f821cbc8ec48e67c039a0d9c13a7be66bbedff3"
BASE = f"https://raw.githubusercontent.com/QuanhuiZhao/water-datasets/{COMMIT}"
ARCHIVE_SHA256 = "bdbeaa87c710c6fb003bf48eab68e8efab1c614ead65c0e84f2039618dfcb661"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path, budget_bytes: int, expected: str | None = None) -> None:
    """Resume partial files; retry network failures; verify before atomic rename."""
    if target.is_file() and (expected is None or sha256(target) == expected):
        return
    partial = target.with_suffix(target.suffix + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                resume = offset > 0 and response.status_code == 206
                if resume and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise RuntimeError("Server returned an unexpected resume offset")
                size = offset if resume else 0
                announced = int(response.headers.get("Content-Length", "0")) + size
                if announced > budget_bytes:
                    raise ValueError(f"Download exceeds {budget_bytes} byte budget")
                with partial.open("ab" if resume else "wb") as stream:
                    for chunk in response.iter_content(1024 * 256):
                        size += len(chunk)
                        if size > budget_bytes:
                            raise ValueError("Download exceeded byte budget")
                        stream.write(chunk)
            if expected and sha256(partial) != expected:
                partial.unlink()
                raise RuntimeError("Checksum mismatch; incomplete/corrupt download discarded")
            partial.replace(target)
            return
        except (requests.RequestException, RuntimeError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/quanhui_water")
    parser.add_argument("--max-mb", type=float, default=30, help="Maximum archive bytes in decimal MB")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "images.zip"
    download(BASE + "/images.zip", archive, int(args.max_mb * 1_000_000), ARCHIVE_SHA256)
    download(BASE + "/README.md", out / "README.upstream.md", 100_000)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            destination = (out / member.filename).resolve()
            if not destination.is_relative_to(out):
                raise ValueError(f"Unsafe archive member: {member.filename}")
            if member.is_dir():
                continue
            if destination.is_file() and destination.stat().st_size == member.file_size:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as source, destination.open("wb") as target:
                target.write(source.read())
        count = len([i for i in z.infolist() if i.filename.lower().endswith(".jpg")])
    metadata = {
        "dataset": "QuanhuiZhao/water-datasets", "source_url": "https://github.com/QuanhuiZhao/water-datasets",
        "commit": COMMIT, "archive_sha256": ARCHIVE_SHA256, "archive_bytes": archive.stat().st_size,
        "image_count": count, "usage": "Non-commercial use only, per upstream README",
        "label_caveat": "No upstream formal label specification; use only locally audited labels for scoring.",
    }
    (out / "source.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

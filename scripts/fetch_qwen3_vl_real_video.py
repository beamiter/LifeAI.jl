#!/usr/bin/env python3
"""Fetch the two pinned OpenCV tracking fixtures into an external directory."""
import argparse
import base64
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request

from score_qwen3_vl_real_video import FROZEN, digest

REVISION = "10e19c33c276d7a5f551120ff3e27e158eb22bea"
API = "https://api.github.com/repos/opencv/opencv_extra"


def fetch(folder, path, expected):
    output = folder / Path(path).name
    if output.exists():
        if digest(output) != expected:
            raise ValueError(f"existing file differs, refusing to overwrite: {output}")
        return output
    url = f"{API}/contents/testdata/cv/tracking/{folder.name}/{path}?ref={REVISION}"
    with urllib.request.urlopen(url, timeout=45) as source:
        meta = json.load(source)
    if meta["type"] != "file" or not 0 < meta["size"] <= 5_000_000:
        raise ValueError("unexpected object")
    if meta["encoding"] != "base64":
        with urllib.request.urlopen(f"{API}/git/blobs/{meta['sha']}", timeout=45) as source:
            meta = json.load(source)
    data = base64.b64decode(meta["content"])
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        temp.write(data)
    tmp = Path(temp.name)
    try:
        if len(data) != meta["size"] or digest(tmp) != expected:
            raise ValueError("download checksum failed")
        tmp.rename(output)
    finally:
        tmp.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    for name, (_, _, video, labels, config) in FROZEN.items():
        folder = args.data_dir / name
        folder.mkdir(exist_ok=True, parents=True)
        for path, sha in [(f"data/{name}.webm", video), ("gt.txt", labels), (f"{name}.yml", config)]:
            print(fetch(folder, path, sha), sha)


if __name__ == "__main__":
    main()

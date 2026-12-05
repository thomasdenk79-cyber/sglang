#!/usr/bin/env python3
"""Generate the U2 FlashInfer overlay manifest from a pinned wheel RECORD."""

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import re

VERSION = "0.7.5.post1"
IMAGE_ID = "13a05020f335"
SM = "120f"
VARIANTS = ("vt", "vtoea")


def distribution_record(site_packages):
    distribution = importlib.metadata.distributions(path=[str(site_packages)])
    matches = [
        item
        for item in distribution
        if re.sub(r"[-_.]+", "-", item.metadata.get("Name", "")).lower()
        == "flashinfer-python"
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one flashinfer-python in {site_packages}")
    package = matches[0]
    if package.version != VERSION:
        raise ValueError(f"expected {VERSION}, found {package.version}")
    text = package.read_text("RECORD")
    record = {}
    for row in csv.reader(io.StringIO(text), strict=True):
        if not row or not row[0].startswith("flashinfer/"):
            continue
        if len(row) != 3 or not row[1].startswith("sha256=") or not row[2].isdigit():
            raise ValueError(f"invalid RECORD row: {row}")
        relative = row[0][len("flashinfer/") :]
        if "__pycache__" in Path(relative).parts:
            continue
        encoded = row[1][7:]
        digest = base64.b64decode(
            encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True
        ).hex()
        record[relative] = (digest, int(row[2]))
    return package, record


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site_packages", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    package, record = distribution_record(args.site_packages.resolve(strict=True))
    source = Path(package.locate_file("flashinfer"))
    overlays = root / "flashinfer-overlays"
    manifest = {
        "version": VERSION,
        "image_id": IMAGE_ID,
        "sm": SM,
        "trees": {},
    }
    for variant in VARIANTS:
        overlay = overlays / variant
        final = {"LICENSE": sha256(overlay / "LICENSE")}
        entries = {}
        for path in sorted((overlay / "flashinfer").rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts:
                raise ValueError(f"refusing cache file: {path}")
            relative = path.relative_to(overlay / "flashinfer").as_posix()
            wheel_hash = record[relative][0] if relative in record else "added"
            digest = sha256(path)
            entries[relative] = {"sha256": digest, "wheel_sha256": wheel_hash}
            final["flashinfer/" + relative] = digest
        for relative, _ in record.items():
            if relative not in entries:
                final["flashinfer/" + relative] = sha256(source / relative)
        tree = hashlib.sha256()
        for relative in sorted(final):
            tree.update(f"{final[relative]}  {relative}\n".encode())
        manifest["trees"][variant] = {
            "tree_sha256": tree.hexdigest(),
            "files": entries,
        }
    output = args.output or overlays / "MANIFEST.json"
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Replace submission URL placeholders in text files and the final PPTX."""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


TOKENS = {
    "PUBLIC_GITHUB_URL": "github",
    "PUBLIC_HUGGINGFACE_URL": "huggingface",
    "PUBLIC_TESTSET_URL": "testset",
}


def replace_text(path: Path, replacements: dict[str, str]) -> None:
    text = path.read_text()
    updated = text
    for old, new in replacements.items():
        updated = updated.replace(old, new)
    if updated != text:
        path.write_text(updated)


def replace_pptx(path: Path, replacements: dict[str, str]) -> None:
    with tempfile.NamedTemporaryFile(suffix=".pptx", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with ZipFile(path) as source, ZipFile(temp_path, "w", ZIP_DEFLATED) as target:
            for item in source.infolist():
                data = source.read(item.filename)
                if item.filename.endswith((".xml", ".rels")):
                    for old, new in replacements.items():
                        data = data.replace(old.encode(), new.encode())
                target.writestr(item, data)
        shutil.move(str(temp_path), str(path))
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github", required=True)
    parser.add_argument("--huggingface", required=True)
    parser.add_argument("--testset", required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--pptx", type=Path)
    args = parser.parse_args()
    replacements = {token: getattr(args, name) for token, name in TOKENS.items()}
    for pattern in ("*.md", "*.cff", "*.txt"):
        for path in args.root.rglob(pattern):
            replace_text(path, replacements)
    if args.pptx:
        replace_pptx(args.pptx, replacements)
    print("Updated public submission links.")


if __name__ == "__main__":
    main()


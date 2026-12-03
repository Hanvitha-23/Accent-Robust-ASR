#!/usr/bin/env python3
"""Download the released LSA-LoRA adapters from Hugging Face."""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/lsa_lora"))
    args = parser.parse_args()
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="model",
        local_dir=args.output,
        allow_patterns=["adapters/**", "training_config.yaml", "frozen_selection*", "SHA256SUMS.txt"],
    )
    print(f"Downloaded adapters to {args.output}")


if __name__ == "__main__":
    main()


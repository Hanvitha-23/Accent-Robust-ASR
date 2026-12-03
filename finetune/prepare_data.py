"""
Pre-generate and persist train/val/test splits for all accents of a dataset.

Run this ONCE before any training. Saves a single JSON file containing
the splits for all accents, which train.py and evaluate.py load directly.

Usage:
    python prepare_data.py --config config/l2arctic_config.yaml
    python prepare_data.py --config config/vctk_config.yaml
"""

import argparse
import json
import logging
import os
import sys

import yaml

from data_utils import (
    ACCENT_SPEAKERS, VCTK_ACCENT_SPEAKERS,
    create_l2arctic_data_split, create_vctk_data_split,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Prepare data splits for finetuning")
    parser.add_argument("--config", required=True, help="Config YAML (l2arctic or vctk)")
    parser.add_argument("--output", default=None, help="Output JSON path (auto-detected if omitted)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]
    dataset_name = data_cfg.get("dataset", "l2arctic")
    val_ratio = data_cfg.get("val_ratio", 0.1)
    seed = config.get("reproducibility", {}).get("data_seed",
           config.get("reproducibility", {}).get("seed", 1234))

    script_dir = os.path.dirname(os.path.abspath(__file__))

    if dataset_name == "vctk":
        accent_map = VCTK_ACCENT_SPEAKERS
        vctk_root = data_cfg.get("vctk_root", "../data/vctk")
        default_output = os.path.join(script_dir, "data", "vctk_finetune_splits.json")

        def make_split(accent):
            return create_vctk_data_split(
                vctk_root=vctk_root, accent=accent,
                val_ratio=val_ratio, seed=seed,
            )
    else:
        accent_map = ACCENT_SPEAKERS
        data_dir = data_cfg["data_dir"]
        default_output = os.path.join(script_dir, "data", "l2arctic_finetune_splits.json")

        def make_split(accent):
            return create_l2arctic_data_split(
                data_dir=data_dir, accent=accent,
                val_ratio=val_ratio, seed=seed,
            )

    output_path = args.output or default_output

    all_splits = {
        "metadata": {
            "dataset": dataset_name,
            "seed": seed,
            "val_ratio": val_ratio,
        },
        "accents": {},
    }

    total_train = total_val = total_test = 0

    for accent in sorted(accent_map.keys()):
        split = make_split(accent)

        all_splits["accents"][accent] = {
            "split_info": split["split_info"],
            "train": split["train"],
            "validation": split["validation"],
            "test": split["test"],
        }

        total_train += len(split["train"])
        total_val += len(split["validation"])
        total_test += len(split["test"])

    all_splits["metadata"]["total_train"] = total_train
    all_splits["metadata"]["total_val"] = total_val
    all_splits["metadata"]["total_test"] = total_test

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_splits, f, indent=2, ensure_ascii=False)

    logger.info(f"Splits saved to: {output_path}")
    logger.info(f"Dataset: {dataset_name} | Total: train={total_train}, val={total_val}, test={total_test}")
    logger.info("")
    logger.info("Per-accent breakdown:")
    for accent, data in all_splits["accents"].items():
        info = data["split_info"]
        test_spk = info.get("test_speakers", info.get("test_speaker", "N/A"))
        logger.info(
            f"  {accent:16s}: train={info['num_train']:5d}, "
            f"val={info['num_val']:4d}, test={info['num_test']:5d}  "
            f"(test_speaker={test_spk})"
        )


if __name__ == "__main__":
    main()

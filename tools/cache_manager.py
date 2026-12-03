#!/usr/bin/env python3
"""
Cache management tool for viewing and cleaning experiment caches.

Usage:
    python tools/cache_manager.py status
    python tools/cache_manager.py clean audio
    python tools/cache_manager.py clean activation
    python tools/cache_manager.py clean all
"""

import argparse
from pathlib import Path
import shutil


def get_dir_size(path: Path) -> float:
    """Return directory size in GB."""
    if not path.exists():
        return 0.0
    total_size = 0
    for file in path.rglob("*"):
        if file.is_file():
            total_size += file.stat().st_size
    return total_size / (1024 ** 3)


def get_file_count(path: Path, pattern: str = "*") -> int:
    if not path.exists():
        return 0
    return len(list(path.rglob(pattern)))


def show_status():
    project_root = Path(__file__).parent.parent
    cache_root = project_root / ".cache"

    print("=" * 60)
    print("Cache Status")
    print("=" * 60)

    audio_cache = cache_root / "vctk_audio_features"
    audio_size = get_dir_size(audio_cache)
    audio_count = get_file_count(audio_cache, "*.pt")

    print(f"\nAudio feature cache:")
    print(f"   Path: {audio_cache}")
    print(f"   Size: {audio_size:.2f} GB")
    print(f"   Files: {audio_count}")

    activation_cache = cache_root / "activation_cache"
    activation_size = get_dir_size(activation_cache)
    activation_count = get_file_count(activation_cache, "*.pt")

    print(f"\nActivation cache:")
    print(f"   Path: {activation_cache}")
    print(f"   Size: {activation_size:.2f} GB")
    print(f"   Files: {activation_count}")

    activation_cache_qt = cache_root / "activation_cache_quicktest"
    activation_size_qt = get_dir_size(activation_cache_qt)
    activation_count_qt = get_file_count(activation_cache_qt, "*.pt")

    if activation_size_qt > 0:
        print(f"\nActivation cache (quicktest):")
        print(f"   Path: {activation_cache_qt}")
        print(f"   Size: {activation_size_qt:.2f} GB")
        print(f"   Files: {activation_count_qt}")

    hf_cache = cache_root / "huggingface"
    hf_size = get_dir_size(hf_cache)

    if hf_size > 0:
        print(f"\nHuggingFace cache:")
        print(f"   Path: {hf_cache}")
        print(f"   Size: {hf_size:.2f} GB")

    total_size = audio_size + activation_size + activation_size_qt + hf_size

    print(f"\n{'=' * 60}")
    print(f"Total cache: {total_size:.2f} GB / 300 GB")
    print(f"Remaining: {300 - total_size:.2f} GB ({(300-total_size)/300*100:.1f}%)")
    print(f"{'=' * 60}\n")


def clean_cache(cache_type: str):
    project_root = Path(__file__).parent.parent
    cache_root = project_root / ".cache"

    if cache_type == "audio":
        target = cache_root / "vctk_audio_features"
        name = "audio feature cache"
    elif cache_type == "activation":
        print("Cleaning activation caches (including quicktest)...")
        for target in [cache_root / "activation_cache", cache_root / "activation_cache_quicktest"]:
            if target.exists():
                size = get_dir_size(target)
                print(f"Deleting: {target} ({size:.2f} GB)")
                shutil.rmtree(target)
                print("Done.")
        print("\nActivation caches cleaned.")
        return
    elif cache_type == "all":
        print("Cleaning all caches...")
        if cache_root.exists():
            for item in cache_root.iterdir():
                if item.name.startswith('.'):
                    continue
                size = get_dir_size(item)
                print(f"Deleting: {item.name} ({size:.2f} GB)")
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
                print("Done.")
        print("\nAll caches cleaned.")
        return
    else:
        print(f"Unknown cache type: {cache_type}")
        return

    if target.exists():
        size = get_dir_size(target)
        confirm = input(f"Delete {name} ({size:.2f} GB)? [y/N]: ")
        if confirm.lower() == 'y':
            print(f"Deleting: {target}")
            shutil.rmtree(target)
            print(f"{name} cleaned.")
        else:
            print("Cancelled.")
    else:
        print(f"{name} does not exist.")


def main():
    parser = argparse.ArgumentParser(description="Cache management tool")
    parser.add_argument('action', choices=['status', 'clean'],
                        help='Action: status or clean')
    parser.add_argument('target', nargs='?', choices=['audio', 'activation', 'all'],
                        help='Clean target: audio, activation, all')
    args = parser.parse_args()

    if args.action == 'status':
        show_status()
    elif args.action == 'clean':
        if not args.target:
            print("Specify target: audio, activation, all")
            print("Usage: python tools/cache_manager.py clean [audio|activation|all]")
        else:
            clean_cache(args.target)


if __name__ == "__main__":
    main()

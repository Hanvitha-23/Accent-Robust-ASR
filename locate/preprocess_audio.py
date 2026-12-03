#!/usr/bin/env python3
"""
Audio preprocessing script.
Pre-processes all experiment audio and caches processor outputs.

Usage:
    python locate/preprocess_audio.py --config config/locate_config_quicktest.yaml
    or from locate directory:
    cd locate && python preprocess_audio.py --config config/locate_config_quicktest.yaml
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from utils.data_loader import load_config, VCTKDatasetLoader
from utils.cache_utils import AudioFeatureCache
from locate_experiment import load_model_and_processor, set_reproducibility
from core.model_io import Qwen2AudioIO

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def preprocess_audio_dataset(config_path: str):
    """
    Preprocess audio dataset.
    
    Args:
        config_path: Path to config file
    """
    logger.info("="*80)
    logger.info("Audio preprocessing - caching processor outputs")
    logger.info("="*80)
    
    config = load_config(config_path)
    set_reproducibility(config)
    
    audio_cache = AudioFeatureCache(config)
    
    if not audio_cache.enabled:
        logger.error("Audio cache not enabled, check config file")
        logger.error("   Need: dataset.audio.cache_audio_features = true")
        return False
    
    logger.info(f"Cache dir: {audio_cache.cache_dir}")
    
    logger.info("Loading dataset...")
    data_loader = VCTKDatasetLoader(config)
    data_loader.load_dataset()
    
    all_pairs = data_loader.get_pairs(sample=False)
    logger.info(f"Dataset size: {len(all_pairs)} pairs")
    
    unique_audio_paths = set()
    for pair in all_pairs:
        unique_audio_paths.add(pair['standard']['audio_path'])
        unique_audio_paths.add(pair['accent']['audio_path'])
    
    unique_audio_paths = sorted(unique_audio_paths)
    logger.info(f"Unique audio files: {len(unique_audio_paths)}")
    
    logger.info("Loading model and processor...")
    model, processor, tokenizer = load_model_and_processor(config)
    
    logger.info("Starting audio preprocessing...")
    
    model_io_temp = Qwen2AudioIO(config, model, processor, tokenizer, audio_cache=None)
    
    processed_count = 0
    skipped_count = 0
    failed_count = 0
    
    for audio_path in tqdm(unique_audio_paths, desc="Processing audio"):
        if audio_cache.load_processor_outputs(audio_path) is not None:
            skipped_count += 1
            continue
        
        try:
            inputs = model_io_temp.prepare_inputs(audio_path, include_labels=False)
            
            processor_outputs = {
                k: v for k, v in inputs.items() 
                if isinstance(v, __import__('torch').Tensor) and k not in ['target_ids', 'prompt_length']
            }
            
            audio_cache.save_processor_outputs(audio_path, processor_outputs)
            
            processed_count += 1
            
        except Exception as e:
            logger.error(f"Processing failed: {audio_path}")
            logger.error(f"Error: {e}")
            failed_count += 1
    
    logger.info("="*80)
    logger.info("Preprocessing complete")
    logger.info("="*80)
    logger.info(f"Processed: {processed_count}")
    logger.info(f"Already cached: {skipped_count}")
    logger.info(f"Failed: {failed_count}")
    logger.info(f"Cache size: {audio_cache.get_cache_size():.2f} MB")
    logger.info("="*80)
    
    if failed_count > 0:
        logger.warning("Some audio files failed to process, check error messages above")
        return False
    
    logger.info("All audio preprocessing complete")
    logger.info("Experiments will now use cached processor outputs")
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Preprocess audio dataset")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to config file'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force reprocessing (clear existing cache)'
    )
    
    args = parser.parse_args()
    
    if args.force:
        logger.warning("Will clear existing cache and reprocess")
        config = load_config(args.config)
        audio_cache = AudioFeatureCache(config)
        audio_cache.clear_cache()
        logger.info("Cache cleared")
    
    success = preprocess_audio_dataset(args.config)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

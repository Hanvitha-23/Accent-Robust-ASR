"""
Generation evaluation module.
Tests model transcription performance across accents, computes WER and delta-WER.
"""

import torch
from typing import Dict, List, Optional, Any
import logging
from tqdm import tqdm
import json
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


class GenerationEvaluator:
    """Generation evaluator - evaluates actual transcription performance"""
    
    def __init__(
        self,
        config: dict,
        model,
        model_io,
        wer_calculator,
        output_dir: Optional[Path] = None,
        random_state: int = 42
    ):
        """
        Args:
            config: config dict
            model: model
            model_io: Qwen2AudioIO instance
            wer_calculator: WER calculator
            output_dir: output directory
            random_state: random seed
        """
        self.config = config
        self.model = model
        self.model_io = model_io
        self.wer_calculator = wer_calculator
        self.output_dir = output_dir or Path(config['experiment']['output_dir'])
        self.random_state = random_state
        
        # Generation params
        gen_config = config['evaluation']['generation_validation']
        self.gen_params = gen_config.get('generation_params', {})
        
        logger.info("Initialized GenerationEvaluator")
    
    def generate_transcription(
        self,
        audio_path: str,
        max_new_tokens: Optional[int] = None
    ) -> str:
        """
        Generate transcription text.
        
        Args:
            audio_path: audio file path
            max_new_tokens: max generated tokens
        
        Returns:
            Generated transcription text
        """
        # Prepare inputs (no labels needed)
        inputs = self.model_io.prepare_inputs(audio_path, include_labels=False)
        
        # Remove meta info
        inputs.pop('target_ids', None)
        inputs.pop('prompt_length', None)
        
        # Generation params
        gen_kwargs = self.gen_params.copy()
        if max_new_tokens is not None:
            gen_kwargs['max_new_tokens'] = max_new_tokens
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **gen_kwargs
            )
        
        # Decode (only newly generated tokens)
        input_length = inputs['input_ids'].shape[1]
        generated_ids = outputs[0, input_length:]
        
        transcription = self.model_io.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        ).strip()
        
        return transcription
    
    def evaluate_accent_group(
        self,
        pairs: List[Dict],
        accent_type: str = 'english',
        sample_size: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Evaluate transcription performance for a single accent group.
        
        Args:
            pairs: list of pairs
            accent_type: 'english' or 'scottish'
            sample_size: sample count (None for all)
        
        Returns:
            Evaluation results
        """
        logger.info(f"Evaluating {accent_type} accent group transcription performance...")
        
        # Sampling
        if sample_size is not None and sample_size < len(pairs):
            import random
            rng = random.Random(self.random_state)
            pairs = rng.sample(pairs, sample_size)
            logger.info(f"Sampled {sample_size} examples")
        
        # Select audio field
        audio_key = 'standard' if accent_type == 'english' else 'accent'
        
        results = []
        wer_list = []
        
        for pair in tqdm(pairs, desc=f"Eval {accent_type}"):
            audio_path = pair[audio_key]['audio_path']
            reference = pair['text']
            
            try:
                # Generate transcription
                hypothesis = self.generate_transcription(audio_path)
                
                # Compute WER
                wer = self.wer_calculator.compute_wer(reference, hypothesis)
                
                results.append({
                    'pair_id': pair.get('pair_id', 'unknown'),
                    'sentence_id': pair.get('sentence_id', 'unknown'),
                    'audio_path': audio_path,
                    'reference': reference,
                    'hypothesis': hypothesis,
                    'wer': wer
                })
                
                wer_list.append(wer)
            
            except Exception as e:
                logger.error(f"Generation failed: {audio_path}, {e}")
                continue
        
        # Statistics
        wer_array = np.array(wer_list)
        statistics = {
            'mean_wer': float(np.mean(wer_array)),
            'std_wer': float(np.std(wer_array)),
            'median_wer': float(np.median(wer_array)),
            'min_wer': float(np.min(wer_array)),
            'max_wer': float(np.max(wer_array)),
            'num_samples': len(wer_list)
        }
        
        logger.info(f"{accent_type} mean WER: {statistics['mean_wer']:.4f}")
        
        return {
            'accent_type': accent_type,
            'statistics': statistics,
            'details': results
        }
    
    def compare_accents_generation(
        self,
        pairs: List[Dict],
        sample_size: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Compare transcription performance between two accent groups.
        
        Args:
            pairs: list of pairs (each containing English and Scottish)
            sample_size: sample count
        
        Returns:
            Comparison results
        """
        logger.info("=" * 80)
        logger.info("Generation evaluation: comparing English vs Scottish transcription")
        logger.info("=" * 80)
        
        # Evaluate English
        english_results = self.evaluate_accent_group(
            pairs,
            accent_type='english',
            sample_size=sample_size
        )
        
        # Evaluate Scottish
        scottish_results = self.evaluate_accent_group(
            pairs,
            accent_type='scottish',
            sample_size=sample_size
        )
        
        # Compute delta-WER (paired comparison)
        delta_wers = []
        paired_comparison = []
        
        for eng_detail, sco_detail in zip(
            english_results['details'],
            scottish_results['details']
        ):
            if eng_detail['pair_id'] == sco_detail['pair_id']:
                delta_wer = sco_detail['wer'] - eng_detail['wer']
                delta_wers.append(delta_wer)
                
                paired_comparison.append({
                    'pair_id': eng_detail['pair_id'],
                    'english_wer': eng_detail['wer'],
                    'scottish_wer': sco_detail['wer'],
                    'delta_wer': delta_wer
                })
        
        # Delta-WER statistics
        delta_wer_array = np.array(delta_wers)
        delta_wer_stats = {
            'mean_delta_wer': float(np.mean(delta_wer_array)),
            'std_delta_wer': float(np.std(delta_wer_array)),
            'median_delta_wer': float(np.median(delta_wer_array)),
            'num_pairs': len(delta_wers)
        }
        
        logger.info(f"Mean delta-WER (Scottish - English): {delta_wer_stats['mean_delta_wer']:.4f}")
        
        # Combined results
        comparison_results = {
            'english': english_results,
            'scottish': scottish_results,
            'delta_wer_stats': delta_wer_stats,
            'paired_comparison': paired_comparison
        }
        
        # Save results
        self.save_generation_results(comparison_results)
        
        logger.info("Generation evaluation complete")
        
        return comparison_results
    
    def evaluate_with_patching(
        self,
        pairs: List[Dict],
        layer_name: str,
        sample_size: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Evaluate generation performance change after patching.
        
        Args:
            pairs: list of pairs
            layer_name: layer to patch
            sample_size: sample count
        
        Returns:
            Evaluation results
        """
        logger.info(f"Evaluating patching (layer={layer_name}) effect on generation...")
        
        # Sampling
        if sample_size is not None and sample_size < len(pairs):
            import random
            rng = random.Random(self.random_state)
            pairs = rng.sample(pairs, sample_size)
        
        results = []
        
        for pair in tqdm(pairs, desc=f"Patching eval"):
            target_audio = pair['standard']['audio_path']
            source_audio = pair['accent']['audio_path']
            reference = pair['text']
            
            try:
                # Baseline generation
                baseline_transcription = self.generate_transcription(target_audio)
                baseline_wer = self.wer_calculator.compute_wer(reference, baseline_transcription)
                
                # Patched generation (TODO: extend patching logic for generation)
                # patched_transcription = self.generate_with_patching(...)
                # patched_wer = self.wer_calculator.compute_wer(reference, patched_transcription)
                
                results.append({
                    'pair_id': pair.get('pair_id'),
                    'baseline_transcription': baseline_transcription,
                    'baseline_wer': baseline_wer,
                    # 'patched_transcription': patched_transcription,
                    # 'patched_wer': patched_wer,
                    # 'delta_wer': patched_wer - baseline_wer
                })
            
            except Exception as e:
                logger.error(f"Evaluation failed: {e}")
                continue
        
        logger.warning("Patched generation evaluation needs further implementation")
        
        return {
            'layer_name': layer_name,
            'results': results
        }
    
    def save_generation_results(self, results: Dict):
        """Save generation evaluation results."""
        results_file = self.output_dir / "generation_evaluation_results.json"
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Generation evaluation results saved: {results_file}")
        
        # Also save a simplified summary
        summary = {
            'english_mean_wer': results['english']['statistics']['mean_wer'],
            'scottish_mean_wer': results['scottish']['statistics']['mean_wer'],
            'mean_delta_wer': results['delta_wer_stats']['mean_delta_wer'],
            'interpretation': self._interpret_results(results)
        }
        
        summary_file = self.output_dir / "generation_evaluation_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Generation evaluation summary saved: {summary_file}")
    
    def _interpret_results(self, results: Dict) -> str:
        """Interpret results."""
        english_wer = results['english']['statistics']['mean_wer']
        scottish_wer = results['scottish']['statistics']['mean_wer']
        delta_wer = results['delta_wer_stats']['mean_delta_wer']
        
        interpretation = []
        
        # Performance level
        if english_wer < 0.1 and scottish_wer < 0.1:
            interpretation.append("Both accents have good transcription (<10% WER)")
        elif english_wer > 0.5 or scottish_wer > 0.5:
            interpretation.append("Model performs poorly on at least one accent (>50% WER)")
        
        # Difference
        if abs(delta_wer) < 0.05:
            interpretation.append("Similar transcription performance across accents (delta-WER < 5%)")
        elif delta_wer > 0.1:
            interpretation.append("Scottish accent has notably worse transcription")
        elif delta_wer < -0.1:
            interpretation.append("English accent has notably worse transcription (anomalous)")
        
        return "; ".join(interpretation) if interpretation else "No notable difference"


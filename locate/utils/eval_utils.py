"""
Evaluation utilities module.
Computes log-likelihood, counterfactual effect, WER, etc.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import logging
import numpy as np

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Evaluation metrics calculator."""
    
    def __init__(self, config: dict, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        
        self.teacher_forcing_enabled = config['evaluation']['teacher_forcing']['enabled']
        self.generation_enabled = config['evaluation']['generation_validation']['enabled']
        
        logger.info("Initialized MetricsCalculator")
    
    def compute_log_likelihood(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        ignore_index: int = -100,
        already_aligned: bool = False
    ) -> Dict[str, float]:
        """Compute log-likelihood and perplexity."""
        if already_aligned:
            # logits[i] directly predicts target[i], no shift needed
            shift_logits = logits.contiguous()
            shift_labels = target_ids.contiguous()
        else:
            # Standard shift: logits[i] corresponds to target[i+1]
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = target_ids[..., 1:].contiguous()
        
        # Flatten the tokens
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=ignore_index,
            reduction='mean'
        )
        
        # Calculate per-token log probabilities
        log_probs = F.log_softmax(shift_logits, dim=-1)
        
        # Gather the log probabilities of the target tokens
        target_log_probs = torch.gather(
            log_probs,
            dim=-1,
            index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)
        
        # Mask out ignored tokens
        mask = (shift_labels != ignore_index).float()
        
        # Sum log probabilities (only for non-ignored tokens)
        total_log_likelihood = (target_log_probs * mask).sum().item()
        num_tokens = mask.sum().item()
        
        # Average log likelihood per token
        avg_log_likelihood = total_log_likelihood / num_tokens if num_tokens > 0 else 0
        
        # Perplexity
        perplexity = torch.exp(loss).item()
        
        return {
            'log_likelihood': total_log_likelihood,
            'avg_log_likelihood': avg_log_likelihood,
            'perplexity': perplexity,
            'num_tokens': num_tokens
        }
    
    def compute_counterfactual_effect(
        self,
        baseline_ll: float,
        patched_ll: float
    ) -> float:
        """Compute counterfactual effect: CE = LL_patch - LL_base."""
        return patched_ll - baseline_ll
    
    def compute_normalized_ce(
        self,
        ce: float,
        baseline_ll: float
    ) -> float:
        """Compute normalized counterfactual effect."""
        if baseline_ll == 0:
            return 0.0
        return ce / abs(baseline_ll)
    
    def compute_teacher_forcing_metrics(
        self,
        model,
        input_ids: torch.Tensor,
        audio_features: torch.Tensor,
        target_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """Compute teacher forcing metrics."""
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                audio_features=audio_features,
                attention_mask=attention_mask,
                use_cache=False
            )
            
            logits = outputs.logits
        
        # Compute log likelihood and perplexity
        ll_metrics = self.compute_log_likelihood(logits, target_ids, already_aligned=True)
        
        return ll_metrics
    
    def prepare_input_with_audio(
        self,
        audio_path: str,
        transcription: str,
        audio_processor,
        max_length: int = 512
    ) -> Dict[str, torch.Tensor]:
        """Prepare inputs with audio features."""
        # Build prompt
        system_msg = self.config['prompt']['system_message']
        user_template = self.config['prompt']['user_template']
        
        prompt = f"{system_msg}\n{user_template}"
        
        # Tokenize
        # Note: actual implementation needs to handle audio token positions correctly
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=True
        )
        
        # Process audio (implementation depends on actual Qwen2Audio pipeline)
        # audio_features = audio_processor(audio_path)
        
        # Tokenize transcription as target
        target = self.tokenizer(
            transcription,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=True
        )
        
        return {
            'input_ids': inputs['input_ids'],
            'attention_mask': inputs['attention_mask'],
            'target_ids': target['input_ids'],
            # 'audio_features': audio_features  # TODO: implement
        }


class WERCalculator:
    """WER (Word Error Rate) calculator with text normalization."""
    
    def __init__(self, normalize: bool = True):
        self.normalize = normalize
        try:
            import jiwer
            self.jiwer = jiwer
            self.available = True
            logger.info(f"WERCalculator initialized (normalize={normalize})")
        except ImportError:
            logger.warning("jiwer not installed, WER computation unavailable")
            self.available = False
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text: lowercase and remove punctuation."""
        if not text:
            return ""
        import string
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = ' '.join(text.split())
        return text
    
    def compute_wer(
        self,
        reference: str,
        hypothesis: str
    ) -> float:
        """Compute WER (with optional normalization)."""
        if not self.available:
            logger.error("jiwer not installed, cannot compute WER")
            return -1.0
        
        try:
            # If normalization enabled, normalize both texts first
            if self.normalize:
                reference = self._normalize_text(reference)
                hypothesis = self._normalize_text(hypothesis)
            
            wer = self.jiwer.wer(reference, hypothesis)
            return wer
        except Exception as e:
            logger.error(f"Failed to compute WER: {e}")
            return -1.0
    
    def compute_delta_wer(
        self,
        baseline_wer: float,
        patched_wer: float
    ) -> float:
        """Compute delta WER = patched_wer - baseline_wer."""
        return patched_wer - baseline_wer
    
    def compute_batch_wer(
        self,
        references: List[str],
        hypotheses: List[str]
    ) -> Dict[str, float]:
        """Compute batch WER."""
        if not self.available:
            logger.error("jiwer not installed, cannot compute WER")
            return {'mean_wer': -1.0, 'wer_list': []}
        
        wer_list = []
        for ref, hyp in zip(references, hypotheses):
            wer = self.compute_wer(ref, hyp)
            wer_list.append(wer)
        
        mean_wer = np.mean(wer_list) if wer_list else -1.0
        
        return {
            'mean_wer': mean_wer,
            'std_wer': np.std(wer_list) if wer_list else 0.0,
            'wer_list': wer_list
        }


class LayerSensitivityAnalyzer:
    """Layer sensitivity analyzer."""
    
    def __init__(self, config: dict):
        self.config = config
        logger.info("Initialized LayerSensitivityAnalyzer")
    
    def compute_layer_sensitivity(
        self,
        layer_results: Dict[str, List[float]]
    ) -> Dict[str, Dict[str, float]]:
        """Compute per-layer sensitivity statistics."""
        sensitivity_stats = {}
        
        for layer_name, ce_values in layer_results.items():
            if not ce_values:
                continue
            
            ce_array = np.array(ce_values)
            
            sensitivity_stats[layer_name] = {
                'mean_ce': float(np.mean(ce_array)),
                'std_ce': float(np.std(ce_array)),
                'median_ce': float(np.median(ce_array)),
                'max_ce': float(np.max(ce_array)),
                'min_ce': float(np.min(ce_array)),
                'abs_mean_ce': float(np.mean(np.abs(ce_array))),
                'num_samples': len(ce_values)
            }
        
        return sensitivity_stats
    
    def rank_layers_by_sensitivity(
        self,
        sensitivity_stats: Dict[str, Dict[str, float]],
        metric: str = 'abs_mean_ce'
    ) -> List[Tuple[str, float]]:
        """Rank layers by sensitivity metric (descending)."""
        ranked = [
            (layer, stats[metric])
            for layer, stats in sensitivity_stats.items()
        ]
        
        # Sort by metric descending
        ranked.sort(key=lambda x: abs(x[1]), reverse=True)
        
        return ranked
    
    def identify_sensitive_layers(
        self,
        sensitivity_stats: Dict[str, Dict[str, float]],
        threshold: float = None,
        top_k: int = None
    ) -> List[str]:
        """Identify sensitive layers by threshold or top-k."""
        ranked = self.rank_layers_by_sensitivity(sensitivity_stats)
        
        if top_k is not None:
            return [layer for layer, _ in ranked[:top_k]]
        
        if threshold is not None:
            return [layer for layer, score in ranked if abs(score) >= threshold]
        
        # Default: return top 20%
        num_layers = len(ranked)
        top_20_percent = max(1, num_layers // 5)
        return [layer for layer, _ in ranked[:top_20_percent]]
    
    def suggest_fine_grained_range(
        self,
        sensitive_layers: List[str],
        all_layers: List[str],
        expansion: int = 2
    ) -> List[str]:
        """Suggest fine-grained search range around sensitive layers."""
        # Extract layer indices (assumes format like "layer_10")
        layer_indices = set()
        
        for layer in sensitive_layers:
            try:
                # Try to extract digit from layer name
                idx = int(''.join(filter(str.isdigit, layer)))
                
                # Add the layer and its neighbors
                for offset in range(-expansion, expansion + 1):
                    layer_indices.add(idx + offset)
            except:
                logger.warning(f"Cannot parse layer index: {layer}")
        
        # Filter valid layer indices
        valid_indices = sorted([
            idx for idx in layer_indices 
            if 0 <= idx < len(all_layers)
        ])
        
        # Convert back to layer names
        fine_grained_layers = [all_layers[idx] for idx in valid_indices]
        
        return fine_grained_layers


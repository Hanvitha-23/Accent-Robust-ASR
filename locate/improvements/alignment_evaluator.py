"""
Alignment-based Evaluation for Activation Patching

Core idea:
- If a layer is accent-sensitive, patching it should shift representation toward the target accent
- Quantify this shift via similarity change (Accent Alignment Score)
- Directly measure representation shift without relying on downstream task performance
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from tqdm import tqdm


logger = logging.getLogger(__name__)


@dataclass
class AlignmentResult:
    """Alignment result for a single pair"""
    pair_id: str
    layer: str  # patched layer
    direction: str  # "A_to_B" or "B_to_A"
    capture_layer: str  # downstream layer where measurement is taken
    
    # Similarity scores
    sim_before: float  # baseline-target similarity
    sim_after: float   # patched-target similarity
    
    # Alignment score = sim_after - sim_before
    alignment: float
    
    # Optional: probe prediction (for validation)
    probe_baseline_pred: Optional[int] = None  # 0=English, 1=Scottish
    probe_patched_pred: Optional[int] = None
    probe_flipped: Optional[bool] = None


class AlignmentEvaluator:
    """
    Alignment-based evaluator
    
    Computes Accent Alignment Score (AAS):
    - Cross-accent: patching should increase similarity (alignment > 0)
    - Within-accent: patching should not change similarity (alignment ~ 0)
    """
    
    def __init__(self, config: dict, patching_experiment, probe_classifiers: Optional[Dict] = None):
        """
        Args:
            config: experiment config
            patching_experiment: PatchingExperiment instance (for capturing activations)
            probe_classifiers: {layer_name: ProbeClassifier}, optional
        """
        self.config = config
        self.patching_experiment = patching_experiment
        self.probe_classifiers = probe_classifiers or {}
        
        # Config
        eval_config = config.get('evaluation', {}).get('alignment_evaluation', {})
        self.similarity_metric = eval_config.get('similarity_metric', 'cosine')
        self.require_probe_validation = eval_config.get('require_probe_validation', False)
        
        # Pass probes to patcher (for subspace steering)
        if probe_classifiers:
            self.patching_experiment.set_probes(probe_classifiers)
        
        logger.info(f"Initialized AlignmentEvaluator (similarity={self.similarity_metric})")
    
    def compute_similarity(self, act1: torch.Tensor, act2: torch.Tensor) -> float:
        """
        Compute similarity between two activations.
        
        Args:
            act1, act2: activation tensors, shape: (seq_len, hidden_dim) or (hidden_dim,)
        
        Returns:
            Similarity score (cosine: [-1, 1], L2: [0, inf])
        """
        # Check for None
        if act1 is None or act2 is None:
            raise ValueError("Cannot compute similarity with None activation")
        
        # Robust tensor conversion
        def ensure_float32_tensor(act):
            if act is None:
                return None
            
            # Already a tensor
            if isinstance(act, torch.Tensor):
                if act.dtype in [torch.bfloat16, torch.float16]:
                    return act.float().cpu()
                return act.cpu() if act.is_cuda else act
            
            # numpy array
            if isinstance(act, np.ndarray):
                return torch.from_numpy(act.astype(np.float32))
            
            # list
            if isinstance(act, list):
                if len(act) == 0:
                    raise ValueError("Empty list cannot be converted to tensor")
                
                first_elem = act[0]
                
                # list of tensors
                if isinstance(first_elem, torch.Tensor):
                    converted = []
                    for t in act:
                        if t.dtype in [torch.bfloat16, torch.float16]:
                            converted.append(t.float().cpu())
                        else:
                            converted.append(t.cpu() if t.is_cuda else t)
                    return torch.stack(converted)
                
                # list of numpy arrays
                if isinstance(first_elem, np.ndarray):
                    stacked = np.stack([a.astype(np.float32) for a in act])
                    return torch.from_numpy(stacked)
                
                # list of numbers
                return torch.tensor(act, dtype=torch.float32)
            
            # Fallback
            try:
                return torch.tensor(act, dtype=torch.float32)
            except Exception as e:
                raise ValueError(f"Cannot convert {type(act)} to tensor: {e}")
        
        act1 = ensure_float32_tensor(act1)
        act2 = ensure_float32_tensor(act2)
        
        # Convert to numpy and flatten (mean pooling for sequences)
        if isinstance(act1, torch.Tensor):
            act1 = act1.cpu().numpy()
        if isinstance(act2, torch.Tensor):
            act2 = act2.cpu().numpy()
        
        # Pool sequence dimension
        if act1.ndim > 1:
            act1 = act1.mean(axis=0)  # mean pooling
        if act2.ndim > 1:
            act2 = act2.mean(axis=0)
        
        # Compute similarity
        if self.similarity_metric == 'cosine':
            sim = sklearn_cosine(act1.reshape(1, -1), act2.reshape(1, -1))[0, 0]
            return float(sim)
        
        elif self.similarity_metric == 'l2':
            # L2 distance (smaller = more similar, convert to similarity: -distance)
            dist = np.linalg.norm(act1 - act2)
            return float(-dist)
        
        else:
            raise ValueError(f"Unknown similarity metric: {self.similarity_metric}")
    
    def evaluate_pair_alignment(
        self,
        pair: dict,
        layer: str,
        direction: str = "A_to_B",
        capture_layer: Optional[str] = None,
        method: Optional[str] = None
    ) -> AlignmentResult:
        """
        Evaluate alignment for a single pair at a specific layer.
        
        Args:
            pair: data pair
            layer: layer name to patch
            direction: "A_to_B" (patch A with B's activation) or "B_to_A"
            capture_layer: downstream layer to measure (if None, measure the patched layer itself)
            method: patching method ('probe', 'mean_shift', 'residual', 'full')
                   If None, use default from config
        
        Returns:
            AlignmentResult
        """
        # Temporarily override patching config for this layer if method specified
        if method is not None:
            self.patching_experiment.patcher.set_patching_config(layer, method=method)
        
        # Default capture_layer = patched layer
        if capture_layer is None:
            capture_layer = layer
        if direction == "A_to_B":
            baseline_path = pair['accent']['audio_path']    # Scottish
            source_path = pair['standard']['audio_path']     # English (source for patch)
            target_path = source_path  # target: become like English
            pair_id = f"{pair.get('sentence_id', 'unknown')}_A_to_B"
        else:  # B_to_A
            baseline_path = pair['standard']['audio_path']  # English
            source_path = pair['accent']['audio_path']      # Scottish (source for patch)
            target_path = source_path  # target: become like Scottish
            pair_id = f"{pair.get('sentence_id', 'unknown')}_B_to_A"
        
        # 1. Capture source activation for patching (from patch layer)
        source_patch_act = self.patching_experiment._capture_activation(source_path, layer)
        if source_patch_act is None:
            raise ValueError(f"Failed to capture source activation for {pair_id}")
        
        # 2. Patch the specified layer and capture downstream representation
        patched_downstream = self.patching_experiment._patch_and_capture(
            baseline_path, layer, source_patch_act, capture_layer
        )
        if patched_downstream is None:
            raise ValueError(f"Patching failed for {pair_id}")
        
        # 3. Capture baseline and target representations at downstream layer (for comparison)
        baseline_downstream = self.patching_experiment._capture_activation(baseline_path, capture_layer)
        target_downstream = self.patching_experiment._capture_activation(source_path, capture_layer)
        if baseline_downstream is None or target_downstream is None:
            raise ValueError(f"Failed to capture downstream activations for {pair_id}")
        
        # 4. Compute similarities (measured at downstream layer)
        # compute_similarity handles pooling and type conversion internally
        sim_before = self.compute_similarity(baseline_downstream, target_downstream)
        sim_after = self.compute_similarity(patched_downstream, target_downstream)
        
        # 5. Alignment = similarity increase
        alignment = sim_after - sim_before
        
        # 6. [Optional] Probe validation
        probe_baseline_pred = None
        probe_patched_pred = None
        probe_flipped = None
        
        if self.require_probe_validation:
            # Only use capture_layer's probe (activation comes from capture_layer)
            # Skip validation if capture_layer has no probe (avoid dimension mismatch)
            probe = self.probe_classifiers.get(capture_layer)
            
            if probe is not None:
                if baseline_downstream is not None:
                    baseline_pred = probe.predict(baseline_downstream, pooling='mean')
                    probe_baseline_pred = int(baseline_pred)
                
                if patched_downstream is not None:
                    patched_pred = probe.predict(patched_downstream, pooling='mean')
                    probe_patched_pred = int(patched_pred)
                
                # Check if flipped
                if probe_baseline_pred is not None and probe_patched_pred is not None:
                    if direction == "A_to_B":
                        probe_flipped = (probe_baseline_pred == 1 and probe_patched_pred == 0)
                    else:
                        probe_flipped = (probe_baseline_pred == 0 and probe_patched_pred == 1)
        
        return AlignmentResult(
            pair_id=pair_id,
            layer=layer,
            direction=direction,
            capture_layer=capture_layer,
            sim_before=sim_before,
            sim_after=sim_after,
            alignment=alignment,
            probe_baseline_pred=probe_baseline_pred,
            probe_patched_pred=probe_patched_pred,
            probe_flipped=probe_flipped
        )
    
    def evaluate_pair_multi_methods(
        self,
        pair: dict,
        layer: str,
        direction: str,
        capture_layer: str,
        methods: List[str]
    ) -> Dict[str, AlignmentResult]:
        """
        Optimized: capture once, patch with multiple methods.
        
        Shared computation:
        - source_activation (captured once)
        - baseline_downstream (captured once)
        - target_downstream (captured once)
        
        Per-method:
        - patched_downstream (different for each method)
        """
        if capture_layer is None:
            capture_layer = layer
            
        if direction == "A_to_B":
            baseline_path = pair['accent']['audio_path']
            source_path = pair['standard']['audio_path']
            pair_id = f"{pair.get('sentence_id', 'unknown')}_A_to_B"
        else:
            baseline_path = pair['standard']['audio_path']
            source_path = pair['accent']['audio_path']
            pair_id = f"{pair.get('sentence_id', 'unknown')}_B_to_A"
        
        # === Shared computation: done once ===
        source_patch_act = self.patching_experiment._capture_activation(source_path, layer)
        if source_patch_act is None:
            raise ValueError(f"Failed to capture source activation")
        
        baseline_downstream = self.patching_experiment._capture_activation(baseline_path, capture_layer)
        target_downstream = self.patching_experiment._capture_activation(source_path, capture_layer)
        
        if baseline_downstream is None or target_downstream is None:
            raise ValueError(f"Failed to capture downstream activations")
        
        sim_before = self.compute_similarity(baseline_downstream, target_downstream)
        
        # === Patch with each method separately ===
        results = {}
        for method in methods:
            self.patching_experiment.patcher.set_patching_config(layer, method=method)
            
            patched_downstream = self.patching_experiment._patch_and_capture(
                baseline_path, layer, source_patch_act, capture_layer
            )
            
            if patched_downstream is None:
                continue
            
            sim_after = self.compute_similarity(patched_downstream, target_downstream)
            alignment = sim_after - sim_before
            
            # Probe validation (optional)
            probe_baseline_pred = None
            probe_patched_pred = None
            probe_flipped = None
            
            if self.require_probe_validation:
                # Only use capture_layer's probe (activation comes from capture_layer)
                probe = self.probe_classifiers.get(capture_layer)
                
                if probe is not None:
                    if baseline_downstream is not None:
                        baseline_pred = probe.predict(baseline_downstream, pooling='mean')
                        probe_baseline_pred = int(baseline_pred)
                    
                    if patched_downstream is not None:
                        patched_pred = probe.predict(patched_downstream, pooling='mean')
                        probe_patched_pred = int(patched_pred)
                        
                        if probe_baseline_pred is not None:
                            if direction == "A_to_B":
                                probe_flipped = (probe_baseline_pred == 1 and probe_patched_pred == 0)
                            else:
                                probe_flipped = (probe_baseline_pred == 0 and probe_patched_pred == 1)
            
            results[method] = AlignmentResult(
                pair_id=pair_id,
                layer=layer,
                direction=direction,
                capture_layer=capture_layer,
                sim_before=sim_before,
                sim_after=sim_after,
                alignment=alignment,
                probe_baseline_pred=probe_baseline_pred,
                probe_patched_pred=probe_patched_pred,
                probe_flipped=probe_flipped
            )
        
        return results
    
    def evaluate_layer_multi_methods(
        self,
        pairs: List[dict],
        layer: str,
        compute_bidirectional: bool = True,
        capture_layer: Optional[str] = None,
        methods: List[str] = None
    ) -> Dict[str, Dict]:
        """
        Optimized: iterate pairs once, compute results for multiple methods simultaneously.
        
        Returns:
            {
                'probe': {'A_to_B': {...}, 'B_to_A': {...}},
                'mean_shift': {'A_to_B': {...}, 'B_to_A': {...}}
            }
        """
        if methods is None:
            methods = ['probe']
        
        # Initialize result structure
        method_results = {method: {} for method in methods}
        directions = ["A_to_B", "B_to_A"] if compute_bidirectional else ["A_to_B"]
        
        for direction in directions:
            # Per-method data collectors
            collectors = {method: {
                'alignments': [], 'sim_befores': [], 'sim_afters': [], 'probe_flips': []
            } for method in methods}
            
            pair_pbar = tqdm(
                pairs,
                desc=f"  {layer.split('.')[-1]} {direction}",
                leave=False,
                position=1,
                ncols=100
            )
            
            for pair in pair_pbar:
                # Capture once, patch with multiple methods
                multi_results = self.evaluate_pair_multi_methods(
                    pair, layer, direction, capture_layer, methods
                )
                
                for method, result in multi_results.items():
                    collectors[method]['alignments'].append(result.alignment)
                    collectors[method]['sim_befores'].append(result.sim_before)
                    collectors[method]['sim_afters'].append(result.sim_after)
                    if result.probe_flipped is not None:
                        collectors[method]['probe_flips'].append(result.probe_flipped)

                # try:
                #     # Capture once, patch with multiple methods
                #     multi_results = self.evaluate_pair_multi_methods(
                #         pair, layer, direction, capture_layer, methods
                #     )
                    
                #     for method, result in multi_results.items():
                #         collectors[method]['alignments'].append(result.alignment)
                #         collectors[method]['sim_befores'].append(result.sim_before)
                #         collectors[method]['sim_afters'].append(result.sim_after)
                #         if result.probe_flipped is not None:
                #             collectors[method]['probe_flips'].append(result.probe_flipped)
                
                # except Exception as e:
                #     if all(len(c['alignments']) == 0 for c in collectors.values()):
                #         logger.warning(f"Evaluation failed {layer} {direction}: {e}")
                #     continue
            
            pair_pbar.close()
            
            # Aggregate statistics per method
            for method in methods:
                alignments = collectors[method]['alignments']
                if len(alignments) == 0:
                    continue
                
                alignments = np.array(alignments)
                probe_flips = collectors[method]['probe_flips']
                
                method_results[method][direction] = {
                    'alignments': [float(x) for x in alignments],
                    'mean_alignment': float(np.mean(alignments)),
                    'std_alignment': float(np.std(alignments)),
                    'median_alignment': float(np.median(alignments)),
                    'min_alignment': float(np.min(alignments)),
                    'max_alignment': float(np.max(alignments)),
                    'n_samples': len(alignments),
                    'sim_before_mean': float(np.mean(collectors[method]['sim_befores'])),
                    'sim_after_mean': float(np.mean(collectors[method]['sim_afters'])),
                    'probe_flip_rate': float(np.mean(probe_flips)) if probe_flips else None
                }
        
        return method_results
    
    def evaluate_layer_with_control_multi_methods(
        self,
        cross_accent_pairs: List[dict],
        within_accent_pairs: List[dict],
        layer: str,
        compute_bidirectional: bool = True,
        capture_layer: Optional[str] = None,
        methods: List[str] = None
    ) -> Dict[str, Dict]:
        """
        Optimized: iterate once, compute cross/within alignment for multiple methods.
        
        Returns:
            {
                'probe': {'cross_accent': {...}, 'within_accent': {...}, ...},
                'mean_shift': {'cross_accent': {...}, 'within_accent': {...}, ...}
            }
        """
        if methods is None:
            methods = ['probe']
        
        # Cross-accent evaluation (multi-method)
        cross_results = self.evaluate_layer_multi_methods(
            cross_accent_pairs, layer, compute_bidirectional, capture_layer, methods
        )
        
        # Within-accent control (multi-method)
        within_results = self.evaluate_layer_multi_methods(
            within_accent_pairs, layer, compute_bidirectional, capture_layer, methods
        )
        
        # Compute specificity and statistical test per method
        final_results = {}
        for method in methods:
            cross_method = cross_results.get(method, {})
            within_method = within_results.get(method, {})
            
            specificity = {}
            statistical_tests = {}
            
            for direction in cross_method.keys():
                if direction in within_method:
                    cross_align = np.array(cross_method[direction]['alignments'])
                    within_align = np.array(within_method[direction]['alignments'])
                    
                    specificity[direction] = {
                        'value': float(cross_method[direction]['mean_alignment'] - 
                                     within_method[direction]['mean_alignment']),
                        'interpretation': "Cross should be significantly greater than Within"
                    }
                    
                    from scipy import stats
                    t_stat, p_value = stats.ttest_ind(cross_align, within_align)
                    
                    n1, n2 = len(cross_align), len(within_align)
                    std1, std2 = np.std(cross_align, ddof=1), np.std(within_align, ddof=1)
                    pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))
                    effect_size = (np.mean(cross_align) - np.mean(within_align)) / pooled_std if pooled_std > 0 else 0.0
                    
                    statistical_tests[direction] = {
                        't_statistic': float(t_stat),
                        'p_value': float(p_value),
                        'effect_size_cohens_d': float(effect_size),
                        'is_significant': bool(p_value < 0.05),
                        'interpretation': f"p={p_value:.4f}, d={effect_size:.3f}"
                    }
            
            final_results[method] = {
                'cross_accent': cross_method,
                'within_accent': within_method,
                'specificity': specificity,
                'statistical_test': statistical_tests
            }
        
        return final_results
    
    def evaluate_layer(
        self,
        pairs: List[dict],
        layer: str,
        compute_bidirectional: bool = True,
        capture_layer: Optional[str] = None,
        method: Optional[str] = None,
        direction_override: Optional[str] = None
    ) -> Dict:
        """
        Evaluate alignment for a layer across all pairs.
        
        Args:
            pairs: data pairs
            layer: layer name to patch
            compute_bidirectional: whether to compute both directions
            capture_layer: downstream layer to measure (if None, measure the patched layer itself)
            method: patching method ('probe', 'mean_shift', 'residual', 'full')
            direction_override: force a single direction ("A_to_B" / "B_to_A"),
                               takes precedence over compute_bidirectional
        
        Returns:
            {
                'A_to_B': {'alignments': [...], 'mean': ..., 'std': ..., ...},
                'B_to_A': {...} (if bidirectional)
            }
        """
        results = {}
        
        if direction_override:
            directions = [direction_override]
        else:
            directions = ["A_to_B", "B_to_A"] if compute_bidirectional else ["A_to_B"]
        
        for direction in directions:
            # Notify patcher of current direction (mean_shift needs to flip based on direction)
            self.patching_experiment.patcher.set_direction(direction)
            
            alignments = []
            sim_befores = []
            sim_afters = []
            probe_flips = []
            
            # Layer-level progress bar
            pair_pbar = tqdm(
                pairs, 
                desc=f"  {layer.split('.')[-1]} {direction}", 
                leave=False,
                position=1,
                ncols=100
            )
            
            for pair in pair_pbar:
                result = self.evaluate_pair_alignment(pair, layer, direction, capture_layer, method)
                    
                alignments.append(result.alignment)
                sim_befores.append(result.sim_before)
                sim_afters.append(result.sim_after)
                
                if result.probe_flipped is not None:
                    probe_flips.append(result.probe_flipped)

                # try:
                #     result = self.evaluate_pair_alignment(pair, layer, direction, capture_layer, method)
                    
                #     alignments.append(result.alignment)
                #     sim_befores.append(result.sim_before)
                #     sim_afters.append(result.sim_after)
                    
                #     if result.probe_flipped is not None:
                #         probe_flips.append(result.probe_flipped)
                
                # except Exception as e:
                #     # Only print detailed error on first failure to avoid flooding
                #     if len(alignments) == 0:
                #         logger.warning(f"Evaluation failed {layer} {direction}: {e}")
                #     continue
            
            pair_pbar.close()
            
            if len(alignments) == 0:
                logger.warning(f"Layer {layer} direction {direction} has no valid results")
                continue
            
            # Statistics
            alignments = np.array(alignments)
            results[direction] = {
                'alignments': [float(x) for x in alignments],
                'mean_alignment': float(np.mean(alignments)),
                'std_alignment': float(np.std(alignments)),
                'median_alignment': float(np.median(alignments)),
                
                # Similarity stats
                'mean_sim_before': float(np.mean(sim_befores)),
                'mean_sim_after': float(np.mean(sim_afters)),
                
                # Success rate (fraction with alignment > 0)
                'success_rate': float(np.mean(alignments > 0)),
                
                # [Optional] Probe flip rate
                'probe_flip_rate': float(np.mean(probe_flips)) if probe_flips else None,
                
                'n_samples': len(alignments)
            }
        
        return results
    
    def evaluate_layer_with_control(
        self,
        cross_accent_pairs: List[dict],
        within_accent_pairs: List[dict],
        layer: str,
        compute_bidirectional: bool = True,
        capture_layer: Optional[str] = None,
        method: Optional[str] = None,
        direction_override: Optional[str] = None
    ) -> Dict:
        """
        Evaluate alignment for a layer, including cross-accent and within-accent control.
        
        Args:
            method: patching method ('probe', 'mean_shift', 'residual', 'full')
            direction_override: force a single direction ("A_to_B" / "B_to_A")
        
        Returns:
            {
                'cross_accent': {...},
                'within_accent': {...},
                'specificity': {...},
                'statistical_test': {...}
            }
        """
        # Cross-accent evaluation
        cross_results = self.evaluate_layer(cross_accent_pairs, layer, compute_bidirectional, capture_layer, method, direction_override)
        
        # Within-accent control
        within_results = self.evaluate_layer(within_accent_pairs, layer, compute_bidirectional, capture_layer, method, direction_override)
        
        # Specificity = cross - within (higher is better)
        specificity = {}
        statistical_tests = {}
        
        for direction in cross_results.keys():
            if direction in within_results:
                cross_align = np.array(cross_results[direction]['alignments'])
                within_align = np.array(within_results[direction]['alignments'])
                
                specificity[direction] = {
                    'value': float(cross_results[direction]['mean_alignment'] - 
                                 within_results[direction]['mean_alignment']),
                    'interpretation': "Cross should be significantly greater than Within"
                }
                
                # t-test
                from scipy import stats
                t_stat, p_value = stats.ttest_ind(cross_align, within_align)
                
                # Cohen's d (with pooled SD)
                n1, n2 = len(cross_align), len(within_align)
                std1, std2 = np.std(cross_align, ddof=1), np.std(within_align, ddof=1)
                pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))
                effect_size = (np.mean(cross_align) - np.mean(within_align)) / pooled_std if pooled_std > 0 else 0.0
                
                statistical_tests[direction] = {
                    't_statistic': float(t_stat),
                    'p_value': float(p_value),
                    'effect_size_cohens_d': float(effect_size),
                    'is_significant': bool(p_value < 0.05),
                    'interpretation': f"p={p_value:.4f}, d={effect_size:.3f}"
                }
        
        return {
            'cross_accent': cross_results,
            'within_accent': within_results,
            'specificity': specificity,
            'statistical_test': statistical_tests
        }
    
    def compute_layer_sensitivity_score(
        self,
        cross_accent_results: Dict,
        within_accent_results: Dict,
        direction: str = "A_to_B"
    ) -> float:
        """
        Compute layer sensitivity score (single direction).
        
        Formula: score = max(0, specificity)
        where specificity = mean(cross_alignment) - mean(within_alignment)
        
        This is the treatment effect from the controlled experiment:
        the portion of alignment change from cross-accent patching that exceeds
        the within-accent control.
        
        In bidirectional experiments, each direction is computed separately,
        then averaged as mean(A_to_B, B_to_A).
        Cohen's d and p-value are reported separately as auxiliary statistics.
        
        Args:
            cross_accent_results: cross-accent evaluation results
            within_accent_results: within-accent evaluation results
            direction: evaluation direction
        
        Returns:
            Sensitivity score (higher = more accent-sensitive)
        """
        cross = cross_accent_results.get(direction, {})
        within = within_accent_results.get(direction, {})
        
        if not cross or not within:
            return 0.0
        
        mean_cross_align = cross['mean_alignment']
        mean_within_align = within['mean_alignment']
        
        specificity = mean_cross_align - mean_within_align
        
        return float(max(0, specificity))


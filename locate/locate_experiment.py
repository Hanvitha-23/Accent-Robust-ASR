"""
Alignment-based Locate Experiment

Key improvements:
1. Uses Accent Alignment Score (AAS) as primary metric, no transcript quality dependency
2. Full 32-layer sweep, no coarse/fine separation
3. Evaluates both cross-accent and within-accent as control
4. Probe used only for optional semantic validation

Usage:
    python locate_experiment.py --config config/locate_config_enhanced.yaml
"""

import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
import json
from typing import Dict, List
from tqdm import tqdm
import warnings

# Suppress noisy warnings for cleaner logs
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

import torch
import numpy as np
import random

sys.path.append(str(Path(__file__).parent))

from utils.data_loader import DatasetLoader, load_config
from utils.cache_utils import ActivationCache, AudioFeatureCache
from utils.eval_utils import MetricsCalculator, LayerSensitivityAnalyzer
from core.patching import ActivationPatcher, PatchingExperiment
from core.model_io import Qwen2AudioIO

# Alignment-based evaluation
from improvements.alignment_evaluator import AlignmentEvaluator
from improvements.enhanced_metrics import ProbeClassifier
from improvements.analysis_utils import StatisticalAnalyzer

logger = logging.getLogger(__name__)


def setup_logging(config: dict):
    """Setup logging."""
    log_level = getattr(logging, config['experiment']['log_level'])
    
    logger = logging.getLogger()
    logger.setLevel(log_level)
    logger.handlers = []
    
    if config['output']['logging']['console_output']:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
    
    if config['output']['logging']['log_to_file']:
        log_file = Path(config['output']['logging']['log_file'])
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(log_level)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    # Suppress verbose third-party logs
    for lib in ['numba', 'urllib3', 'accelerate', 'transformers', 'torch']:
        logging.getLogger(lib).setLevel(logging.WARNING)
    
    return logger


def set_reproducibility(config: dict):
    """Set experiment reproducibility."""
    seed = config['experiment']['seed']
    
    random.seed(config['consistency']['python_random']['seed'])
    np.random.seed(config['consistency']['numpy']['random_seed'])
    torch.manual_seed(config['consistency']['torch']['manual_seed'])
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['consistency']['torch']['manual_seed'])
    
    torch.backends.cudnn.deterministic = config['consistency']['torch']['cudnn_deterministic']
    torch.backends.cudnn.benchmark = config['consistency']['torch']['cudnn_benchmark']
    torch.set_grad_enabled(config['consistency']['torch']['grad_enabled'])
    
    logging.info(f"Random seed: {seed}")


def load_model_and_processor(config: dict):
    """Load model and processor."""
    logging.info("Loading model...")
    
    model_name = config['model']['model_name']
    dtype_str = config['model']['dtype']
    device_map = config['model']['device_map']
    
    dtype_mapping = {
        'bfloat16': torch.bfloat16,
        'float16': torch.float16,
        'float32': torch.float32
    }
    dtype = dtype_mapping.get(dtype_str, torch.bfloat16)
    
    from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
    
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True
    )
    model.eval()
    tokenizer = processor.tokenizer
    
    devices = set(str(param.device) for param in model.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    
    logging.info(f"Model: {model_name}")
    logging.info(f"Params: {total_params/1e9:.2f}B")
    logging.info(f"Devices: {devices}")
    
    return model, processor, tokenizer


class AlignmentLocateExperiment:
    """
    Alignment-based Locate Experiment.
    
    Pipeline:
    1. Initialize
    2. Prepare data (cross-accent + within-accent)
    3. [Optional] Probe training
    4. Full layer sweep (32 layers x bidirectional)
    5. Result analysis
    """
    
    def __init__(self, config_path: str):
        """Initialize experiment."""
        self.config = load_config(config_path)
        self.logger = setup_logging(self.config)
        set_reproducibility(self.config)
        
        self.output_dir = Path(self.config['experiment']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        with open(self.output_dir / "experiment_config.json", 'w') as f:
            json.dump(self.config, f, indent=2)
        
        self.logger.info(f"Experiment: {self.config['experiment']['name']}")
        self.logger.info(f"Output: {self.output_dir}")
        
        # Core components
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.model_io = None
        self.data_loader = None
        self.activation_cache = None
        self.audio_cache = None
        self.patcher = None
        self.patching_experiment = None
        
        # Alignment evaluation
        self.alignment_evaluator = None
        self.statistical_analyzer = None
        self.probe_classifiers = {}  # {layer_name: ProbeClassifier}
        
        # Data
        self.cross_accent_pairs = None
        self.within_accent_pairs = None
    
    def initialize_components(self):
        """Initialize all components."""
        self.logger.info("=" * 80)
        self.logger.info("Initializing experiment components")
        self.logger.info("=" * 80)
        
        # Core components
        self.model, self.processor, self.tokenizer = load_model_and_processor(self.config)
        
        self.logger.info("Initializing cache...")
        self.activation_cache = ActivationCache(self.config)
        self.audio_cache = AudioFeatureCache(self.config)
        
        self.logger.info("Initializing model I/O...")
        self.model_io = Qwen2AudioIO(
            self.config, self.model, self.processor, self.tokenizer,
            audio_cache=self.audio_cache
        )
        
        self.logger.info("Initializing data loader...")
        self.data_loader = DatasetLoader(self.config)
        
        self.logger.info("Initializing Patcher...")
        self.patcher = ActivationPatcher(self.config, self.model)
        
        self.logger.info("Initializing Patching experiment...")
        metrics_calculator = MetricsCalculator(self.config, self.tokenizer)
        self.patching_experiment = PatchingExperiment(
            self.config, self.model, self.patcher,
            metrics_calculator, self.activation_cache, self.model_io
        )
        
        self.logger.info("Initializing statistical analyzer...")
        self.statistical_analyzer = StatisticalAnalyzer(
            alpha=0.05,
            random_state=self.config['experiment']['seed']
        )
        
        self.logger.info("All components initialized")
    
    def prepare_dataset(self):
        """Prepare dataset."""
        self.logger.info("=" * 80)
        self.logger.info("Preparing dataset")
        self.logger.info("=" * 80)
        
        self.data_loader.load_dataset()
        
        # Cross-accent pairs (main experiment)
        self.cross_accent_pairs = self.data_loader.get_pairs(sample=True)
        self.logger.info(f"Cross-accent pairs: {len(self.cross_accent_pairs)}")
        
        # Within-accent pairs (control experiment)
        within_config = self.config['improvements']['within_accent_test']
        if within_config['enabled']:
            self.within_accent_pairs = self.data_loader.get_within_accent_pairs(
                max_pairs_per_group=within_config['max_pairs_per_group']
            )
            self.logger.info(f"Within-accent pairs: {len(self.within_accent_pairs)}")
        else:
            self.within_accent_pairs = []
            self.logger.info("Within-accent test disabled")
        
        self.logger.info("Dataset prepared")
    
    def train_probes_if_needed(self, layer_names: List[str]):
        """
        [Optional] Train probe classifiers.
        
        Strategy:
        1. Exclude experiment data using actual pair IDs (avoid data leakage)
        2. GroupKFold cross-validation by speaker (avoid speaker memorization)
        3. Train final probe on all training data
        """
        probe_config = self.config['improvements']['probe_classifiers']
        if not probe_config['enabled']:
            self.logger.info("Probe training disabled")
            return
        
        self.logger.info("=" * 80)
        self.logger.info("Training Probe classifiers")
        self.logger.info("=" * 80)
        
        # Read training sample size and PCA params from config
        probe_train_size = probe_config.get('train_sample_size', 500)
        pca_components = probe_config.get('pca_components', None)
        
        # Load full dataset (all pairs after accent filtering)
        self.data_loader.load_dataset()
        all_pairs_unsampled = self.data_loader.get_pairs(sample=False)
        
        # Exclude experiment pair IDs precisely
        experiment_pair_ids = set(p['pair_id'] for p in self.cross_accent_pairs)
        candidate_pairs = [p for p in all_pairs_unsampled if p['pair_id'] not in experiment_pair_ids]
        
        self.logger.info(f"Data split:")
        self.logger.info(f"  - Total pairs for this accent: {len(all_pairs_unsampled)}")
        self.logger.info(f"  - Used in experiment: {len(experiment_pair_ids)}")
        self.logger.info(f"  - Available for training: {len(candidate_pairs)}")
        
        # Fallback to experiment data when no independent training data available
        use_experiment_data_for_probe = False
        if len(candidate_pairs) == 0:
            self.logger.warning(f"No independent training data, using experiment data for probe training+CV")
            candidate_pairs = list(all_pairs_unsampled)
            use_experiment_data_for_probe = True
        
        # Whether to require unique sentences (reduce speaker info fitting)
        unique_sentences = probe_config.get('unique_sentences', False)
        
        import random
        rng = random.Random(self.config['experiment']['seed'])
        
        if unique_sentences:
            # Group by sentence_id, pick one pair per sentence
            from collections import defaultdict
            sentence_to_pairs = defaultdict(list)
            for p in candidate_pairs:
                sentence_to_pairs[p.get('sentence_id', p['pair_id'])].append(p)
            
            # Pick one random pair per sentence
            unique_pairs = []
            sentence_ids = list(sentence_to_pairs.keys())
            rng.shuffle(sentence_ids)
            for sid in sentence_ids:
                unique_pairs.append(rng.choice(sentence_to_pairs[sid]))
            
            if len(unique_pairs) < probe_train_size:
                self.logger.warning(f"Only {len(unique_pairs)} unique sentences, less than target {probe_train_size}")
                train_pairs = unique_pairs
            else:
                train_pairs = unique_pairs[:probe_train_size]
            self.logger.info(f"Unique sentence sampling: {len(train_pairs)} pairs (from {len(sentence_to_pairs)} sentences)")
        else:
            if len(candidate_pairs) < probe_train_size:
                self.logger.warning(f"Available data less than {probe_train_size} pairs, using all {len(candidate_pairs)}")
                train_pairs = candidate_pairs
            else:
                train_pairs = rng.sample(candidate_pairs, probe_train_size)
        
        self.logger.info(f"Training samples: {len(train_pairs)} pairs ({len(train_pairs)*2} samples)")
        self.logger.info(f"Training layers: {len(layer_names)}")
        self.logger.info(f"Random seed: {self.config['experiment']['seed']}")
        if pca_components:
            self.logger.info(f"PCA: {pca_components} dims (for low-speaker scenarios)")
        else:
            self.logger.info(f"PCA: disabled")
        
        # Per-layer training to avoid OOM from accumulating all layers at once
        self.logger.info(f"Using per-layer training strategy (avoid OOM)...")
        
        self.probe_classifiers = {}
        probe_results = {'layers': {}, 'used_experiment_data': use_experiment_data_for_probe}
        
        for layer_idx, layer_name in enumerate(layer_names, 1):
            self.logger.info(f"[{layer_idx}/{len(layer_names)}] Training layer {layer_name}...")
            
            # Collect training data for this layer
            activations = []
            labels = []
            speaker_ids = []  # For GroupKFold by speaker
            
            cache_hits = 0
            cache_misses = 0
            
            # Process pairs for this layer
            pbar = tqdm(train_pairs, desc=f"Collecting {layer_name}", unit="pair", leave=False)
            for pair in pbar:
                std_path = pair['standard']['audio_path']
                acc_path = pair['accent']['audio_path']
                std_speaker = pair['standard']['speaker_id']
                acc_speaker = pair['accent']['speaker_id']
                
                # === Standard audio ===
                std_act = self.activation_cache.load_activation(std_path, layer_name, device='cpu')
                if std_act is None:
                    std_inputs = self.patching_experiment.model_io.prepare_inputs(std_path, include_labels=False)
                    std_inputs.pop('target_ids', None)
                    std_inputs.pop('prompt_length', None)
                    
                    std_acts = self.patching_experiment.patcher.capture_activations([layer_name], std_inputs)
                    
                    if layer_name in std_acts and std_acts[layer_name] is not None:
                        std_act = std_acts[layer_name].cpu()
                        self.activation_cache.save_activation(std_path, layer_name, std_act)
                        cache_misses += 1
                    
                    del std_acts
                    torch.cuda.empty_cache()
                else:
                    cache_hits += 1
                
                # === Accent audio ===
                acc_act = self.activation_cache.load_activation(acc_path, layer_name, device='cpu')
                if acc_act is None:
                    acc_inputs = self.patching_experiment.model_io.prepare_inputs(acc_path, include_labels=False)
                    acc_inputs.pop('target_ids', None)
                    acc_inputs.pop('prompt_length', None)
                    
                    acc_acts = self.patching_experiment.patcher.capture_activations([layer_name], acc_inputs)
                    
                    if layer_name in acc_acts and acc_acts[layer_name] is not None:
                        acc_act = acc_acts[layer_name].cpu()
                        self.activation_cache.save_activation(acc_path, layer_name, acc_act)
                        cache_misses += 1
                    
                    del acc_acts
                    torch.cuda.empty_cache()
                else:
                    cache_hits += 1
                
                # Add to this layer's training data
                if std_act is not None and acc_act is not None:
                    activations.extend([std_act, acc_act])
                    labels.extend([0, 1])  # 0=standard, 1=accent
                    speaker_ids.extend([std_speaker, acc_speaker])
                
                # Update progress bar
                total_lookups = cache_hits + cache_misses
                cache_rate = cache_hits / total_lookups * 100 if total_lookups > 0 else 0
                pbar.set_postfix({'hit': cache_hits, 'miss': cache_misses, 'rate': f'{cache_rate:.1f}%'})
            
            total_lookups = cache_hits + cache_misses
            cache_rate = cache_hits / total_lookups * 100 if total_lookups > 0 else 0
            self.logger.info(f"  Cache: hit={cache_hits}, miss={cache_misses}, rate={cache_rate:.1f}%")
            
            # Train probe for this layer
            if len(activations) == 0:
                self.logger.warning(f"  Layer {layer_name} has no valid activations, skipping probe training")
                continue
            
            use_kfold = probe_config.get('use_kfold', True)
            n_folds = probe_config.get('n_folds', 5)
            
            import numpy as np
            from sklearn.model_selection import GroupKFold
            
            # GroupKFold: group by speaker to prevent same speaker in train and val
            unique_speakers = set(speaker_ids)
            n_groups = len(unique_speakers)
            
            if not use_kfold:
                self.logger.warning(f"  K-fold disabled by config")
                cv_mean = None
                cv_std = None
            elif n_groups < n_folds:
                # Not enough speakers for n_folds GroupKFold
                actual_folds = max(2, n_groups)
                self.logger.info(f"  GroupKFold: {n_groups} speakers, using {actual_folds}-fold")
                y = np.array(labels)
                groups = np.array(speaker_ids)
                gkf = GroupKFold(n_splits=actual_folds)
                fold_scores = []
                
                for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(range(len(activations)), y, groups)):
                    X_train = [activations[i] for i in train_idx]
                    X_val = [activations[i] for i in val_idx]
                    y_train, y_val = y[train_idx], y[val_idx]
                    
                    # Ensure val has both classes
                    if len(set(y_val)) < 2:
                        continue
                    
                    fold_probe = ProbeClassifier(
                        method='logistic',
                        random_state=self.config['experiment']['seed'],
                        pca_components=pca_components
                    )
                    fold_probe.fit(X_train, y_train.tolist(), pooling='mean')
                    val_result = fold_probe.evaluate(X_val, y_val.tolist(), pooling='mean')
                    fold_scores.append(val_result['accuracy'])
                
                if fold_scores:
                    cv_mean = float(np.mean(fold_scores))
                    cv_std = float(np.std(fold_scores))
                else:
                    self.logger.warning(f"  GroupKFold: no valid folds (uneven speaker distribution)")
                    cv_mean = None
                    cv_std = None
            else:
                # Standard GroupKFold
                y = np.array(labels)
                groups = np.array(speaker_ids)
                gkf = GroupKFold(n_splits=n_folds)
                fold_scores = []
                
                for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(range(len(activations)), y, groups)):
                    X_train = [activations[i] for i in train_idx]
                    X_val = [activations[i] for i in val_idx]
                    y_train, y_val = y[train_idx], y[val_idx]
                    
                    if len(set(y_val)) < 2:
                        continue
                    
                    fold_probe = ProbeClassifier(
                        method='logistic',
                        random_state=self.config['experiment']['seed'],
                        pca_components=pca_components
                    )
                    fold_probe.fit(X_train, y_train.tolist(), pooling='mean')
                    val_result = fold_probe.evaluate(X_val, y_val.tolist(), pooling='mean')
                    fold_scores.append(val_result['accuracy'])
                
                cv_mean = float(np.mean(fold_scores))
                cv_std = float(np.std(fold_scores))
            
            # Train final probe on all data
            final_probe = ProbeClassifier(
                method='logistic',
                random_state=self.config['experiment']['seed'],
                pca_components=pca_components
            )
            final_probe.fit(activations, labels, pooling='mean')
            
            # Evaluate on training set (reference only)
            train_result = final_probe.evaluate(activations, labels, pooling='mean')
            
            probe_results['layers'][layer_name] = {
                'train_accuracy': float(train_result['accuracy']),
                'train_f1': float(train_result['f1']),
                'cv_accuracy_mean': cv_mean,
                'cv_accuracy_std': cv_std,
                'train_samples': len(activations),
                'used_kfold': use_kfold
            }
            
            self.probe_classifiers[layer_name] = final_probe
            cv_display = f"{cv_mean:.4f}" if cv_mean is not None else "N/A"
            self.logger.info(f"  Probe trained: train_acc={train_result['accuracy']:.4f}, cv_acc={cv_display}")
        
        # Save probe results
        probe_file = self.output_dir / "probe_classifiers_results.json"
        with open(probe_file, 'w') as f:
            json.dump(probe_results, f, indent=2)
        
        self.logger.info(f"\nProbe training done: {len(self.probe_classifiers)} layers")
        self.logger.info(f"  Results saved: {probe_file}")
        
        return probe_results
    
    def compute_mean_shifts_if_needed(self, layer_names: List[str]):
        """
        [Optional] Compute per-layer Mean Shift vectors.
        
        Mean Shift = mean(English activations) - mean(Scottish activations)
        
        Used for mean_shift subspace steering as alternative to probe direction.
        """
        patching_config = self.config.get('patching', {}).get('subspace_steering', {})
        method = patching_config.get('method', 'probe')
        
        # Skip if method is not mean_shift and not explicitly requested
        if method != 'mean_shift' and not patching_config.get('compute_mean_shifts', False):
            self.logger.info("Mean Shift computation skipped (method != 'mean_shift')")
            return
        
        self.logger.info("=" * 80)
        self.logger.info("Computing Mean Shift vectors")
        self.logger.info("=" * 80)
        
        # Collect audio paths for both accent groups
        accent_a_paths = []  # target accent
        accent_b_paths = []  # standard accent
        
        # Read mean shift sample count from config
        max_pairs = patching_config.get('mean_shift_max_pairs', 1000)
        sample_size = min(max_pairs, len(self.cross_accent_pairs))
        import random
        rng = random.Random(self.config['experiment']['seed'])
        sample_pairs = rng.sample(self.cross_accent_pairs, sample_size)
        
        for pair in sample_pairs:
            if 'accent' in pair and 'standard' in pair:
                accent_a_paths.append(pair['accent']['audio_path'])  # target accent
                accent_b_paths.append(pair['standard']['audio_path'])  # standard accent
        
        self.logger.info(f"  Sampled {len(accent_a_paths)} target accent audio files")
        self.logger.info(f"  Sampled {len(accent_b_paths)} standard accent audio files")
        
        # Compute per-layer mean activations
        from tqdm import tqdm
        import numpy as np
        
        layer_means_a = {layer: [] for layer in layer_names}
        layer_means_b = {layer: [] for layer in layer_names}
        
        def process_activation(act):
            """Process single activation: ensure float32 tensor, then pool."""
            if act is None:
                return None
            
            # Ensure tensor
            if isinstance(act, list):
                if len(act) > 0 and isinstance(act[0], torch.Tensor):
                    # Convert to float32 before stack to avoid bfloat16 issues
                    act = torch.stack([a.float().cpu() for a in act])
                elif len(act) > 0:
                    act = torch.tensor(act, dtype=torch.float32)
                else:
                    return None
            
            # Ensure float32 (handle bfloat16)
            if isinstance(act, torch.Tensor):
                if act.dtype in [torch.bfloat16, torch.float16]:
                    act = act.float()
            
            # Mean pool over sequence
            if hasattr(act, 'ndim'):
                if act.ndim == 3:
                    act = act.mean(dim=1).squeeze(0)
                elif act.ndim == 2:
                    act = act.mean(dim=0)
            
            if hasattr(act, 'cpu'):
                act = act.cpu().numpy()
            return act
        
        self.logger.info("  Capturing target accent activations...")
        error_count = 0
        for audio_path in tqdm(accent_a_paths, desc="Target Accent", leave=False):
            for layer in layer_names:
                try:
                    act = self.patching_experiment._capture_activation(audio_path, layer)
                    act = process_activation(act)
                    if act is not None:
                        layer_means_a[layer].append(act)
                except Exception as e:
                    error_count += 1
                    if error_count <= 3:  # Only print first 3 errors
                        self.logger.warning(f"Capture failed {layer}: {type(e).__name__}: {e}")
        
        if error_count > 0:
            self.logger.warning(f"  target accent capture had {error_count} errors")
        
        self.logger.info("  Capturing standard accent activations...")
        error_count = 0
        for audio_path in tqdm(accent_b_paths, desc="Standard Accent", leave=False):
            for layer in layer_names:
                try:
                    act = self.patching_experiment._capture_activation(audio_path, layer)
                    act = process_activation(act)
                    if act is not None:
                        layer_means_b[layer].append(act)
                except Exception as e:
                    error_count += 1
                    if error_count <= 3:
                        self.logger.warning(f"Capture failed {layer}: {type(e).__name__}: {e}")
        
        # Compute mean shift and save
        mean_shifts = {}
        for layer in layer_names:
            if len(layer_means_a[layer]) > 0 and len(layer_means_b[layer]) > 0:
                mean_a = np.mean(layer_means_a[layer], axis=0)
                mean_b = np.mean(layer_means_b[layer], axis=0)
                
                # A_to_B: push Scottish toward English
                mean_shift = mean_b - mean_a
                mean_shifts[layer] = mean_shift
                
                # Set to patcher
                self.patcher.set_mean_shift(layer, mean_shift)
        
        self.logger.info(f"\nComputed Mean Shift vectors for {len(mean_shifts)} layers")
        
        # Save mean shift metadata
        mean_shift_info = {
            'n_layers': len(mean_shifts),
            'n_samples_a': len(accent_a_paths),
            'n_samples_b': len(accent_b_paths),
            'layer_norms': {layer: float(np.linalg.norm(v)) for layer, v in mean_shifts.items()}
        }
        
        mean_shift_file = self.output_dir / "mean_shift_info.json"
        with open(mean_shift_file, 'w') as f:
            json.dump(mean_shift_info, f, indent=2)
        
        self.logger.info(f"  Mean Shift info saved: {mean_shift_file}")
        
        # Save mean shift vectors for downstream experiments (e.g. generation patching)
        mean_shift_vectors_dir = self.output_dir / "mean_shift_vectors"
        mean_shift_vectors_dir.mkdir(parents=True, exist_ok=True)
        for layer, vector in mean_shifts.items():
            npy_file = mean_shift_vectors_dir / f"{layer.replace('.', '_')}.npy"
            np.save(npy_file, vector)
        self.logger.info(f"  Mean Shift vectors saved: {mean_shift_vectors_dir}/ ({len(mean_shifts)} layers)")
        
        return mean_shifts
    
    def run_full_layer_sweep(self):
        """
        Run full layer sweep (supports manual layer specification).
        
        Core experiment:
        - Compute cross-accent and within-accent alignment for each layer
        - Statistical test: cross should be significantly greater than within
        """
        self.logger.info("=" * 80)
        self.logger.info("Full Layer Alignment Sweep")
        self.logger.info("=" * 80)
        
        # Check for manual layer override
        fine_config = self.config['patching']['layer_search']['fine']
        manual_override = fine_config.get('manual_override', False)
        
        if manual_override and 'target_layers' in fine_config:
            # Use manually specified layers
            all_layers = fine_config['target_layers']
            self.logger.info(f"Using manually specified layers: {all_layers}")
        else:
            # Get all audio_encoder layers
            all_layers = self.patcher.get_all_layer_names("audio_encoder")
        
        self.logger.info(f"Layers to sweep: {len(all_layers)}")
        
        # Load probe results (for logging)
        probe_results = {}
        probe_file = self.output_dir / "probe_classifiers_results.json"
        if probe_file.exists():
            with open(probe_file, 'r') as f:
                probe_results = json.load(f)
        
        # Compute Mean Shift vectors (if configured)
        self.compute_mean_shifts_if_needed(all_layers)
        
        # Initialize Alignment Evaluator
        self.alignment_evaluator = AlignmentEvaluator(
            self.config,
            self.patching_experiment,
            self.probe_classifiers
        )
        
        # Whether to compute bidirectional
        compute_bidirectional = self.config['evaluation']['alignment_evaluation'].get(
            'compute_bidirectional', True
        )
        # Support single direction override (takes priority over compute_bidirectional)
        direction_override = self.config['evaluation']['alignment_evaluation'].get(
            'direction', None  # None / "A_to_B" / "B_to_A"
        )
        if direction_override:
            self.logger.info(f"Direction override: {direction_override}")
        else:
            self.logger.info(f"Bidirectional: {compute_bidirectional}")
        
        # Whether to compare multiple methods
        steering_config = self.config.get('patching', {}).get('subspace_steering', {})
        compare_methods = steering_config.get('compare_methods', False)
        default_method = steering_config.get('method', 'probe')
        
        if compare_methods:
            methods_to_test = ['probe', 'mean_shift']
            self.logger.info(f"Method comparison mode: testing {methods_to_test}")
        else:
            methods_to_test = [default_method]
            self.logger.info(f"Single method mode: {default_method}")
        
        # Per-layer evaluation (supports checkpoint resume)
        results_file = self.output_dir / "alignment_sweep_results.json"
        
        # Load existing results if available
        if results_file.exists():
            self.logger.info(f"Found existing results, checking format...")
            with open(results_file, 'r') as f:
                all_results = json.load(f)
            
            # Check for new format (dual measurement)
            if all_results:
                first_layer_result = next(iter(all_results.values()))
                is_new_format = ('measure_encoder_tail' in first_layer_result and 
                                'measure_projector' in first_layer_result)
                
                if not is_new_format:
                    self.logger.warning("Detected old format results (same-layer measurement), deprecated")
                    self.logger.warning("Clearing old results, restarting experiment")
                    all_results = {}
                else:
                    self.logger.info(f"Format OK, completed {len(all_results)}/{len(all_layers)} layers")
        else:
            all_results = {}
        
        # Only process remaining layers
        remaining_layers = [l for l in all_layers if l not in all_results]
        self.logger.info(f"Remaining layers: {len(remaining_layers)}")
        
        # Define two capture layers
        encoder_tail = "audio_tower.layers.31"
        projector_layer = "multi_modal_projector"
        
        import gc
        for idx, layer in enumerate(tqdm(remaining_layers, desc="Layer Sweep"), 1):
            layer_results = {}
            
            # === Single method mode ===
            # Measurement point 1: Encoder tail
            encoder_tail_results = self.alignment_evaluator.evaluate_layer_with_control(
                cross_accent_pairs=self.cross_accent_pairs,
                within_accent_pairs=self.within_accent_pairs,
                layer=layer,
                compute_bidirectional=compute_bidirectional,
                capture_layer=encoder_tail,
                method=default_method,
                direction_override=direction_override
            )
            
            # Compute Encoder tail sensitivity score
            if encoder_tail_results.get('cross_accent') and encoder_tail_results.get('within_accent'):
                # Determine available directions
                available_directions = list(encoder_tail_results['cross_accent'].keys())
                enc_scores = {}
                for d in available_directions:
                    enc_scores[d] = self.alignment_evaluator.compute_layer_sensitivity_score(
                        encoder_tail_results['cross_accent'], encoder_tail_results['within_accent'], d)
                if len(enc_scores) > 1:
                    enc_scores['mean'] = sum(enc_scores.values()) / len(enc_scores)
                encoder_tail_results['sensitivity_score'] = enc_scores
            
            layer_results['measure_encoder_tail'] = encoder_tail_results
            
            # Measurement point 2: Projector
            projector_results = self.alignment_evaluator.evaluate_layer_with_control(
                cross_accent_pairs=self.cross_accent_pairs,
                within_accent_pairs=self.within_accent_pairs,
                layer=layer,
                compute_bidirectional=compute_bidirectional,
                capture_layer=projector_layer,
                method=default_method,
                direction_override=direction_override
            )
            
            # Compute Projector sensitivity score
            if projector_results.get('cross_accent') and projector_results.get('within_accent'):
                available_directions = list(projector_results['cross_accent'].keys())
                proj_scores = {}
                for d in available_directions:
                    proj_scores[d] = self.alignment_evaluator.compute_layer_sensitivity_score(
                        projector_results['cross_accent'], projector_results['within_accent'], d)
                if len(proj_scores) > 1:
                    proj_scores['mean'] = sum(proj_scores.values()) / len(proj_scores)
                projector_results['sensitivity_score'] = proj_scores
            
            layer_results['measure_projector'] = projector_results
            
            # [Fix] Keep top-level data for backward compat (use projector as primary)
            # Each measurement now has its own sensitivity_score
            layer_results.update(projector_results)
            
            # Probe evaluation: test on experimental 2000 pairs (if probe exists)
            if layer in self.probe_classifiers:
                try:
                    probe = self.probe_classifiers[layer]
                    
                    # Collect activations for all 2000 pairs on this layer
                    test_acts = []
                    test_labels = []
                    
                    for pair in self.cross_accent_pairs:
                        # Capture English and Scottish activations
                        eng_act = self.patching_experiment._capture_activation(
                            pair['standard']['audio_path'], layer
                        )
                        sco_act = self.patching_experiment._capture_activation(
                            pair['accent']['audio_path'], layer
                        )
                        
                        if eng_act is not None and sco_act is not None:
                            test_acts.extend([eng_act, sco_act])
                            test_labels.extend([0, 1])  # 0=English, 1=Scottish
                    
                    # Evaluate trained probe on test set
                    if len(test_acts) > 0:
                        test_result = probe.evaluate(test_acts, test_labels, pooling='mean')
                        
                        layer_results['probe_test_performance'] = {
                            'test_accuracy': float(test_result['accuracy']),
                            'test_f1': float(test_result['f1']),
                            'test_samples': len(test_acts),
                            'train_accuracy': probe_results.get('layers', {}).get(layer, {}).get('train_accuracy', None),
                            'cv_accuracy_mean': probe_results.get('layers', {}).get(layer, {}).get('cv_accuracy_mean', None),
                            'cv_accuracy_std': probe_results.get('layers', {}).get(layer, {}).get('cv_accuracy_std', None),
                            'note': 'Probe trained on 1000 independent pairs (randomly sampled from 2000-9000), tested on experimental 2000 pairs'
                        }
                    else:
                        layer_results['probe_test_performance'] = None
                        
                except Exception as e:
                    self.logger.warning(f"Probe evaluation failed for {layer}: {e}")
                    layer_results['probe_test_performance'] = None
            elif 'layers' in probe_results and layer in probe_results['layers']:
                # If no probe classifier but training results exist, record them
                layer_results['probe_train_performance'] = {
                    'train_accuracy': probe_results['layers'][layer].get('train_accuracy', None),
                    'cv_accuracy_mean': probe_results['layers'][layer].get('cv_accuracy_mean', None),
                    'note': 'No test evaluation performed'
                }
            
            all_results[layer] = layer_results
            
            # Incremental save (after each layer)
            with open(results_file, 'w') as f:
                json.dump(all_results, f, indent=2)
            
            # Log layer completion
            layer_name_short = layer.split('.')[-1]
            mean_score = layer_results.get('sensitivity_score', {}).get('mean', 0.0)
            
            # Prefer probe test accuracy, fallback to train accuracy
            probe_test_perf = layer_results.get('probe_test_performance', {})
            if probe_test_perf:
                probe_acc = probe_test_perf.get('test_accuracy', 0.0)
                probe_label = 'test'
            else:
                probe_acc = probe_results.get('layers', {}).get(layer, {}).get('train_accuracy', 0.0)
                probe_label = 'train'
            
            # Get cross-accent alignment (A_to_B direction)
            cross_a2b = layer_results.get('cross_accent', {}).get('A_to_B', {})
            mean_cross = cross_a2b.get('mean_alignment', 0.0)
            
            # Get specificity and p-value (A_to_B direction)
            spec = layer_results.get('specificity', {}).get('A_to_B', {}).get('value', 0.0)
            stat_test = layer_results.get('statistical_test', {}).get('A_to_B', {})
            pval = stat_test.get('p_value', 1.0)
            
            self.logger.info(
                f"[{idx}/{len(remaining_layers)}] ✓ {layer_name_short}: "
                f"align={mean_cross:.4f}, spec={spec:.4f}, p={pval:.4f}, score={mean_score:.4f}, "
                f"probe_{probe_label}={probe_acc:.4f}"
            )
            
            # Periodic memory cleanup (every 5 layers)
            if idx % 5 == 0:
                gc.collect()
                torch.cuda.empty_cache()
                
            # except Exception as e:
            #     self.logger.error(f"Layer {layer} evaluation failed: {e}")
            #     # Save existing results even on failure
            #     with open(results_file, 'w') as f:
            #         json.dump(all_results, f, indent=2)
            #     continue
        
        self.logger.info(f"\nFull layer sweep done: {results_file}")
        
        return all_results
    
    def run_projector_ablation(self):
        """
        [Deprecated] Projector ablation experiment.
        
        This experiment had a flawed design (patching different layers then measuring
        at each respective layer, lacking control variables).
        Correct ablation analysis is done via dual measurement.
        
        See alignment_analysis.json -> projector_effect_analysis for projector enhancement analysis.
        """
        projector_config = self.config['patching'].get('projector_ablation', {})
        if not projector_config.get('enabled', False):
            self.logger.info("Projector ablation disabled")
            return None
        
        self.logger.info("=" * 80)
        self.logger.info("Projector ablation experiment (deprecated, skipping)")
        self.logger.info("=" * 80)
        self.logger.info("This experiment had a flawed design. Correct ablation done via dual measurement.")
        self.logger.info("See alignment_analysis.json -> projector_effect_analysis")
        
        return None
    
    def run_generation_evaluation_on_top_layers(self, top_layers: List[str]):
        """
        [Optional] Run generation evaluation on top layers.
        
        Measures patching impact on WER (supplementary validation for alignment).
        """
        gen_config = self.config['improvements']['generation_evaluation']
        if not gen_config['enabled']:
            self.logger.info("Generation evaluation disabled")
            return None
        
        self.logger.info("=" * 80)
        self.logger.info("Generation Evaluation (WER)")
        self.logger.info("=" * 80)
        
        sample_size = gen_config['sample_size']
        evaluate_top_k = gen_config.get('top_k', 5)
        layers_to_eval = top_layers[:evaluate_top_k]
        
        self.logger.info(f"Layers to evaluate: {len(layers_to_eval)}")
        self.logger.info(f"Sample size: {sample_size}")
        self.logger.info(f"Layers: {layers_to_eval}")
        
        # Use legacy generation evaluator
        from improvements.generation_eval import GenerationEvaluator
        from utils.eval_utils import WERCalculator
        
        wer_calculator = WERCalculator()
        gen_evaluator = GenerationEvaluator(
            self.config,
            self.model,
            self.model_io,
            wer_calculator,
            output_dir=self.output_dir,
            random_state=self.config['experiment']['seed']
        )
        
        # Simplified: evaluate one accent group only
        results = gen_evaluator.evaluate_accent_group(
            self.cross_accent_pairs[:sample_size],
            "cross_accent",
            sample_size=sample_size
        )
        
        self.logger.info(f"Generation evaluation done")
        self.logger.info(f"  Mean WER: {results['statistics']['mean_wer']:.4f}")
        
        return results
    
    def analyze_results(self, sweep_results: Dict):
        """Analyze experiment results - dual measurement comparison."""
        self.logger.info("=" * 80)
        self.logger.info("Analyzing results")
        self.logger.info("=" * 80)
        


        # Check result format
        has_dual_measurement = any(
            'measure_encoder_tail' in results and 'measure_projector' in results
            for results in sweep_results.values()
        )
        
        if not has_dual_measurement:
            self.logger.error("Invalid result format!")
            self.logger.error("Detected old format results (same-layer measurement), deprecated.")
            self.logger.error("Please delete old results and re-run the experiment.")
            raise ValueError("Old format results not supported, please re-run experiment")
        
        return self._analyze_dual_measurement_results(sweep_results)
    
    def _analyze_dual_measurement_results(self, sweep_results: Dict):
        """Analyze dual measurement results (encoder_tail vs projector) - fixed."""
        encoder_stats = {}
        projector_stats = {}
        
        for layer, results in sweep_results.items():
            # [Fix] Get data from each measurement's own dict (not top-level)
            
            # Encoder tail measurement
            enc_results = results.get('measure_encoder_tail', {})
            if enc_results:
                enc_cross = enc_results.get('cross_accent', {})
                enc_within = enc_results.get('within_accent', {})
                enc_spec = enc_results.get('specificity', {})
                enc_stats_test = enc_results.get('statistical_test', {})
                enc_sensitivity = enc_results.get('sensitivity_score', {})
                
                encoder_stats[layer] = {
                    # A_to_B direction
                    'cross_accent_alignment_A_to_B': enc_cross.get('A_to_B', {}).get('mean_alignment', 0),
                    'within_accent_alignment_A_to_B': enc_within.get('A_to_B', {}).get('mean_alignment', 0),
                    'specificity_A_to_B': enc_spec.get('A_to_B', {}).get('value', 0),
                    'p_value_A_to_B': enc_stats_test.get('A_to_B', {}).get('p_value', 1),
                    'effect_size_A_to_B': enc_stats_test.get('A_to_B', {}).get('effect_size_cohens_d', 0),
                    # B_to_A direction (needed for bidirectional validation)
                    'cross_accent_alignment_B_to_A': enc_cross.get('B_to_A', {}).get('mean_alignment', 0),
                    'within_accent_alignment_B_to_A': enc_within.get('B_to_A', {}).get('mean_alignment', 0),
                    'specificity_B_to_A': enc_spec.get('B_to_A', {}).get('value', 0),
                    'p_value_B_to_A': enc_stats_test.get('B_to_A', {}).get('p_value', 1),
                    'effect_size_B_to_A': enc_stats_test.get('B_to_A', {}).get('effect_size_cohens_d', 0),
                    # Combined metric
                    'sensitivity_score': enc_sensitivity.get('mean', enc_sensitivity.get('A_to_B', 0))
                }
            
            # Projector measurement
            proj_results = results.get('measure_projector', {})
            if proj_results:
                proj_cross = proj_results.get('cross_accent', {})
                proj_within = proj_results.get('within_accent', {})
                proj_spec = proj_results.get('specificity', {})
                proj_stats_test = proj_results.get('statistical_test', {})
                proj_sensitivity = proj_results.get('sensitivity_score', {})
                
                projector_stats[layer] = {
                    # A_to_B direction
                    'cross_accent_alignment_A_to_B': proj_cross.get('A_to_B', {}).get('mean_alignment', 0),
                    'within_accent_alignment_A_to_B': proj_within.get('A_to_B', {}).get('mean_alignment', 0),
                    'specificity_A_to_B': proj_spec.get('A_to_B', {}).get('value', 0),
                    'p_value_A_to_B': proj_stats_test.get('A_to_B', {}).get('p_value', 1),
                    'effect_size_A_to_B': proj_stats_test.get('A_to_B', {}).get('effect_size_cohens_d', 0),
                    # B_to_A direction (needed for bidirectional validation)
                    'cross_accent_alignment_B_to_A': proj_cross.get('B_to_A', {}).get('mean_alignment', 0),
                    'within_accent_alignment_B_to_A': proj_within.get('B_to_A', {}).get('mean_alignment', 0),
                    'specificity_B_to_A': proj_spec.get('B_to_A', {}).get('value', 0),
                    'p_value_B_to_A': proj_stats_test.get('B_to_A', {}).get('p_value', 1),
                    'effect_size_B_to_A': proj_stats_test.get('B_to_A', {}).get('effect_size_cohens_d', 0),
                    # Combined metric
                    'sensitivity_score': proj_sensitivity.get('mean', proj_sensitivity.get('A_to_B', 0))
                }
        
        # Collect probe metrics (keep None values)
        probe_stats = {}
        for layer, results in sweep_results.items():
            probe_perf = results.get('probe_test_performance')
            if probe_perf:
                probe_stats[layer] = {
                    'test_accuracy': probe_perf.get('test_accuracy'),
                    'test_f1': probe_perf.get('test_f1'),
                    'train_accuracy': probe_perf.get('train_accuracy'),
                    'cv_accuracy_mean': probe_perf.get('cv_accuracy_mean'),
                    'cv_accuracy_std': probe_perf.get('cv_accuracy_std'),
                    'test_samples': probe_perf.get('test_samples', 0)
                }
        
        # Sort separately
        encoder_ranked = sorted(encoder_stats.items(), key=lambda x: x[1]['sensitivity_score'], reverse=True)
        projector_ranked = sorted(projector_stats.items(), key=lambda x: x[1]['sensitivity_score'], reverse=True)
        
        # Output comparison
        self.logger.info("\n[Encoder Tail Measurement] Top 10:")
        for i, (layer, stats) in enumerate(encoder_ranked[:10], 1):
            probe_acc = probe_stats.get(layer, {}).get('test_accuracy', 0)
            self.logger.info(
                f"  {i}. {layer}: "
                f"score={stats['sensitivity_score']:.6f}, "
                f"spec_A2B={stats['specificity_A_to_B']:.4f}, "
                f"spec_B2A={stats['specificity_B_to_A']:.4f}, "
                f"p_A2B={stats['p_value_A_to_B']:.4f}, "
                f"probe={probe_acc:.4f}"
            )
        
        self.logger.info("\n[Projector Measurement] Top 10:")
        for i, (layer, stats) in enumerate(projector_ranked[:10], 1):
            probe_acc = probe_stats.get(layer, {}).get('test_accuracy', 0)
            self.logger.info(
                f"  {i}. {layer}: "
                f"score={stats['sensitivity_score']:.6f}, "
                f"spec_A2B={stats['specificity_A_to_B']:.4f}, "
                f"spec_B2A={stats['specificity_B_to_A']:.4f}, "
                f"p_A2B={stats['p_value_A_to_B']:.4f}, "
                f"probe={probe_acc:.4f}"
            )
        
        # Probe analysis
        if probe_stats:
            self.logger.info("\n[Probe Test Results] sorted by test_accuracy:")
            probe_ranked = sorted(probe_stats.items(), key=lambda x: x[1].get('test_accuracy', 0), reverse=True)
            for i, (layer, stats) in enumerate(probe_ranked[:10], 1):
                test_acc = stats.get('test_accuracy', 0)
                train_acc = stats.get('train_accuracy', 0)
                cv_mean = stats.get('cv_accuracy_mean')
                cv_std = stats.get('cv_accuracy_std')
                
                test_str = f"{test_acc:.4f}" if test_acc is not None else "N/A"
                train_str = f"{train_acc:.4f}" if train_acc is not None else "N/A"
                cv_str = f"{cv_mean:.4f}±{cv_std:.4f}" if cv_mean is not None and cv_std is not None else "N/A"
                
                self.logger.info(
                    f"  {i}. {layer}: "
                    f"test={test_str}, "
                    f"train={train_str}, "
                    f"cv={cv_str}"
                )
        
        # Save analysis results
        analysis = {
            'measurement_type': 'dual',
            'encoder_tail_measurement': {
                'ranked_layers': [
                    {'layer': layer, 'rank': i, **stats}
                    for i, (layer, stats) in enumerate(encoder_ranked, 1)
                ],
                'top_10_layers': [layer for layer, _ in encoder_ranked[:10]],
                'summary': {
                    'total_layers': len(encoder_stats),
                    'significant_layers': sum(1 for _, s in encoder_stats.items() if s['p_value_A_to_B'] < 0.05 or s['p_value_B_to_A'] < 0.05),
                    'mean_sensitivity_score': float(np.mean([s['sensitivity_score'] for s in encoder_stats.values()]))
                }
            },
            'projector_measurement': {
                'ranked_layers': [
                    {'layer': layer, 'rank': i, **stats}
                    for i, (layer, stats) in enumerate(projector_ranked, 1)
                ],
                'top_10_layers': [layer for layer, _ in projector_ranked[:10]],
                'summary': {
                    'total_layers': len(projector_stats),
                    'significant_layers': sum(1 for _, s in projector_stats.items() if s['p_value_A_to_B'] < 0.05 or s['p_value_B_to_A'] < 0.05),
                    'mean_sensitivity_score': float(np.mean([s['sensitivity_score'] for s in projector_stats.values()]))
                }
            },
            'probe_analysis': {
                'ranked_by_test_accuracy': [
                    {'layer': layer, 'rank': i, **stats}
                    for i, (layer, stats) in enumerate(sorted(probe_stats.items(), key=lambda x: x[1].get('test_accuracy', 0), reverse=True), 1)
                ] if probe_stats else [],
                'top_10_layers': [layer for layer, _ in sorted(probe_stats.items(), key=lambda x: x[1].get('test_accuracy', 0), reverse=True)[:10]] if probe_stats else [],
                'summary': {
                    'total_layers': len(probe_stats),
                    'mean_test_accuracy': float(np.mean([s['test_accuracy'] for s in probe_stats.values() if s.get('test_accuracy') is not None])) if probe_stats else 0,
                    'mean_train_accuracy': float(np.mean([s['train_accuracy'] for s in probe_stats.values() if s.get('train_accuracy') is not None])) if probe_stats else 0,
                    'mean_cv_accuracy': float(np.mean([s['cv_accuracy_mean'] for s in probe_stats.values() if s.get('cv_accuracy_mean') is not None])) if probe_stats else 0,
                    'train_test_gap': float(np.mean([s['train_accuracy'] - s['test_accuracy'] for s in probe_stats.values() if s.get('train_accuracy') is not None and s.get('test_accuracy') is not None])) if probe_stats else 0
                } if probe_stats else {}
            }
        }
        
        # Projector enhancement effect analysis
        projector_effect = self._analyze_projector_effect(sweep_results)
        analysis['projector_effect_analysis'] = projector_effect
        
        analysis_file = self.output_dir / "alignment_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2)
        
        self.logger.info(f"\nAnalysis done: {analysis_file}")
        
        return analysis
    
    def _analyze_projector_effect(self, sweep_results: Dict) -> Dict:
        """Analyze projector enhancement effect on accent info (based on dual measurement)."""
        projector_effects = []
        
        for layer_name, results in sweep_results.items():
            enc_data = results.get('measure_encoder_tail', {})
            proj_data = results.get('measure_projector', {})
            
            if enc_data and proj_data:
                # Safe get with fallback for missing data
                def safe_get(data, *keys, default=0.0):
                    try:
                        for k in keys:
                            data = data[k]
                        return data
                    except (KeyError, TypeError):
                        return default
                
                enc_cross = safe_get(enc_data, 'cross_accent', 'A_to_B', 'mean_alignment')
                proj_cross = safe_get(proj_data, 'cross_accent', 'A_to_B', 'mean_alignment')
                
                enc_within = safe_get(enc_data, 'within_accent', 'A_to_B', 'mean_alignment')
                proj_within = safe_get(proj_data, 'within_accent', 'A_to_B', 'mean_alignment')
                
                enc_spec = enc_cross - enc_within
                proj_spec = proj_cross - proj_within
                
                cross_diff = proj_cross - enc_cross
                spec_diff = proj_spec - enc_spec
                
                projector_effects.append({
                    'layer': layer_name,
                    'encoder_cross': enc_cross,
                    'projector_cross': proj_cross,
                    'cross_diff': cross_diff,
                    'cross_increase_pct': (cross_diff / abs(enc_cross) * 100) if enc_cross != 0 else 0,
                    'encoder_spec': enc_spec,
                    'projector_spec': proj_spec,
                    'spec_diff': spec_diff
                })
        
        # Check for valid data
        if not projector_effects:
            self.logger.warning("No valid projector effect data for analysis")
            return {
                'projector_effects_by_layer': [],
                'top_10_most_enhanced': [],
                'summary': {'mean_cross_increase': 0.0, 'std_cross_increase': 0.0, 'mean_cross_increase_pct': 0.0, 'min_cross_increase': 0.0, 'max_cross_increase': 0.0, 'all_positive': False},
                'interpretation': "Warning: no valid data"
            }
        
        # Sort
        projector_effects_sorted = sorted(projector_effects, key=lambda x: x['cross_diff'], reverse=True)
        
        # Statistics
        cross_diffs = [e['cross_diff'] for e in projector_effects]
        cross_increases = [e['cross_increase_pct'] for e in projector_effects]
        
        summary = {
            'mean_cross_increase': float(np.mean(cross_diffs)),
            'std_cross_increase': float(np.std(cross_diffs)),
            'mean_cross_increase_pct': float(np.mean(cross_increases)),
            'min_cross_increase': float(np.min(cross_diffs)),
            'max_cross_increase': float(np.max(cross_diffs)),
            'all_positive': all(d > 0 for d in cross_diffs)
        }
        
        interpretation = (
            f"Projector avg cross-accent alignment increase: {summary['mean_cross_increase']:.6f} "
            f"({summary['mean_cross_increase_pct']:.1f}%), "
            f"positive across all {len(projector_effects)} layers." if summary['all_positive'] 
            else f"Projector enhancement varies across {len(projector_effects)} layers."
        )
        
        self.logger.info(f"\n[Projector Enhancement]")
        self.logger.info(interpretation)
        self.logger.info(f"Top 3 most enhanced layers:")
        for i, effect in enumerate(projector_effects_sorted[:3], 1):
            self.logger.info(f"  {i}. {effect['layer']:30s} | +{effect['cross_diff']:.6f} (+{effect['cross_increase_pct']:.1f}%)")
        
        return {
            'projector_effects_by_layer': projector_effects_sorted,
            'top_10_most_enhanced': projector_effects_sorted[:10],
            'summary': summary,
            'interpretation': interpretation
        }
    
    def generate_report(self):
        """Generate experiment report."""
        self.logger.info("=" * 80)
        self.logger.info("Generating experiment report")
        self.logger.info("=" * 80)
        
        # Load analysis results
        analysis_file = self.output_dir / "alignment_analysis.json"
        if analysis_file.exists():
            with open(analysis_file, 'r') as f:
                analysis = json.load(f)
        else:
            analysis = {}
        
        report = {
            'experiment_name': self.config['experiment']['name'],
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'dataset_info': {
                'cross_accent_pairs': len(self.cross_accent_pairs) if self.cross_accent_pairs else 0,
                'within_accent_pairs': len(self.within_accent_pairs) if self.within_accent_pairs else 0,
                'accent_a': self.config['dataset']['accent_groups']['group_a'],
                'accent_b': self.config['dataset']['accent_groups']['group_b']
            },
            'evaluation_method': {
                'primary_metric': 'Accent Alignment Score (AAS)',
                'similarity_metric': self.config['evaluation']['alignment_evaluation']['similarity_metric'],
                'control_experiment': 'Within-accent comparison',
                'statistical_test': 't-test + Cohen\'s d',
                'measurement_points': ['encoder_tail (layers.31)', 'projector (multi_modal_projector)']
            },
            'probe_configuration': {
                'enabled': self.config['improvements']['probe_classifiers']['enabled'],
                'train_sample_size': self.config['improvements']['probe_classifiers']['train_sample_size'],
                'use_kfold': self.config['improvements']['probe_classifiers']['use_kfold'],
                'n_folds': self.config['improvements']['probe_classifiers']['n_folds'],
                'test_samples': 4000  # 2000 pairs x 2
            },
            'key_findings': {}
        }
        
        # Add analysis summary
        if analysis:
            # Encoder tail measurement results
            if 'encoder_tail_measurement' in analysis:
                report['key_findings']['encoder_tail_top_layers'] = analysis['encoder_tail_measurement'].get('top_10_layers', [])
                report['key_findings']['encoder_tail_summary'] = analysis['encoder_tail_measurement'].get('summary', {})
            
            # Projector measurement results
            if 'projector_measurement' in analysis:
                report['key_findings']['projector_top_layers'] = analysis['projector_measurement'].get('top_10_layers', [])
                report['key_findings']['projector_summary'] = analysis['projector_measurement'].get('summary', {})
            
            # Projector enhancement effect
            if 'projector_effect_analysis' in analysis:
                report['key_findings']['projector_enhancement'] = analysis['projector_effect_analysis'].get('summary', {})
                report['key_findings']['projector_interpretation'] = analysis['projector_effect_analysis'].get('interpretation', '')
            
            # Probe results
            if 'probe_analysis' in analysis:
                report['key_findings']['probe_top_layers'] = analysis['probe_analysis'].get('top_10_layers', [])
                report['key_findings']['probe_summary'] = analysis['probe_analysis'].get('summary', {})
        
        report_file = self.output_dir / "experiment_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Report: {report_file}")
    
    def run(self):
        """Run full experiment."""
        self.logger.info("=" * 80)
        self.logger.info(f"Alignment-based Locate Experiment: {self.config['experiment']['name']}")
        self.logger.info(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info("=" * 80)
        
        try:
            # Initialize
            start_time = datetime.now()
            self.initialize_components()
            self.logger.info(f"Initialization done ({(datetime.now()-start_time).total_seconds():.1f}s)")
            
            # Prepare data
            start_time = datetime.now()
            self.prepare_dataset()
            self.logger.info(f"Data preparation done ({(datetime.now()-start_time).total_seconds():.1f}s)")
            
            # Get layers to test (supports manual override)
            fine_config = self.config['patching']['layer_search']['fine']
            manual_override = fine_config.get('manual_override', False)
            
            if manual_override and 'target_layers' in fine_config:
                # Use manually specified layers
                target_layers = fine_config['target_layers']
                self.logger.info(f"Using manually specified layers: {target_layers}")
            else:
                # Get all audio_encoder layers
                target_layers = self.patcher.get_all_layer_names("audio_encoder")
            
            # [Optional] Train probes (only for target layers)
            start_time = datetime.now()
            self.train_probes_if_needed(target_layers)
            if self.probe_classifiers:
                self.logger.info(f"Probe training done ({(datetime.now()-start_time).total_seconds():.1f}s)")
            
            # Full layer sweep
            start_time = datetime.now()
            sweep_results = self.run_full_layer_sweep()
            self.logger.info(f"Full layer sweep done ({(datetime.now()-start_time).total_seconds()/3600:.1f}h)")
            
            # Analyze results
            start_time = datetime.now()
            analysis = self.analyze_results(sweep_results)
            self.logger.info(f"Result analysis done ({(datetime.now()-start_time).total_seconds():.1f}s)")
            
            # [Optional] Projector ablation
            if self.config['patching'].get('projector_ablation', {}).get('enabled', False):
                try:
                    start_time = datetime.now()
                    projector_results = self.run_projector_ablation()
                    self.logger.info(f"Projector ablation done ({(datetime.now()-start_time).total_seconds():.1f}s)")
                except Exception as e:
                    self.logger.warning(f"Projector ablation failed (non-fatal): {e}")
            
            # [Optional] Generation evaluation
            if self.config['improvements']['generation_evaluation']['enabled']:
                try:
                    start_time = datetime.now()
                    # Get top layers from projector measurement results
                    top_layers = analysis.get('projector_measurement', {}).get('top_10_layers', [])[:5]
                    if not top_layers:
                        # Fallback to encoder_tail
                        top_layers = analysis.get('encoder_tail_measurement', {}).get('top_10_layers', [])[:5]
                    
                    if top_layers:
                        gen_results = self.run_generation_evaluation_on_top_layers(top_layers)
                        self.logger.info(f"Generation evaluation done ({(datetime.now()-start_time).total_seconds():.1f}s)")
                    else:
                        self.logger.warning("Generation evaluation skipped: no top layers found")
                except Exception as e:
                    self.logger.warning(f"Generation evaluation failed (non-fatal): {e}")
            
            # Generate report
            self.generate_report()
            
            # Clean accent cache (keep standard for reuse across experiments)
            cleanup_config = self.config.get('cache', {}).get('cleanup_accent_after_experiment', False)
            if cleanup_config:
                self.logger.info("=" * 80)
                self.logger.info("Cleaning accent cache (keeping standard)")
                self.logger.info("=" * 80)
                if self.activation_cache:
                    self.activation_cache.clear_accent_cache()
                if self.audio_cache:
                    self.audio_cache.clear_accent_cache()
            
            self.logger.info("\n" + "=" * 80)
            self.logger.info("Experiment complete!")
            self.logger.info("=" * 80)
        
        except Exception as e:
            self.logger.error(f"Experiment failed: {e}", exc_info=True)
            raise


def main():
    parser = argparse.ArgumentParser(description="Run Alignment-based Locate experiment")
    parser.add_argument(
        '--config',
        type=str,
        default='config/locate_config_enhanced.yaml',
        help='Path to config file'
    )
    
    args = parser.parse_args()
    
    experiment = AlignmentLocateExperiment(args.config)
    experiment.run()


if __name__ == "__main__":
    main()


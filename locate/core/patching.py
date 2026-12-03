"""
Activation patching module.
Implements activation patching and forward hooks with probe-based subspace steering.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Callable, Any, Tuple, Union
import logging
from collections import defaultdict
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Import model I/O utilities
try:
    from .model_io import Qwen2AudioIO
except ImportError:
    logger.warning("Failed to import model_io module, some features may be unavailable")
    Qwen2AudioIO = None


class ActivationPatcher:
    """
    Activation Patching manager.
    
    Supports three patching modes:
    1. 'probe': Probe-based Subspace Steering (recommended)
    2. 'residual': Residual mixing (H_patched = H_target + alpha * (H_source - H_target))
    3. 'full': Full replacement (deprecated, for comparison only)
    """
    
    def __init__(self, config: dict, model: nn.Module):
        self.config = config
        self.model = model
        self.hooks = []
        self.activations = {}
        self.patch_activations = {}
        
        self.accent_directions = {}  # {layer_name: np.ndarray}
        self.mean_shifts = {}  # {layer_name: np.ndarray}
        
        # Read defaults from config
        steering_config = config.get('patching', {}).get('subspace_steering', {})
        self.default_method = steering_config.get('method', 'probe')
        self.default_alpha = steering_config.get('alpha', 1.0)
        
        self.patching_configs = {}  # {layer_name: {'method': ..., 'alpha': ..., 'v_acc': ...}}
        
        # mean_shifts always stores the A_to_B direction vector;
        # B_to_A is handled by negation at hook time
        self.current_direction = "A_to_B"
        
        logger.info(f"Initialized ActivationPatcher (method={self.default_method}, alpha={self.default_alpha})")
    
    def set_accent_direction(self, layer_name: str, v_acc: np.ndarray):
        """Set the accent direction vector for a given layer."""
        v_acc = v_acc / np.linalg.norm(v_acc)
        self.accent_directions[layer_name] = v_acc
        logger.debug(f"Set accent direction: {layer_name}, dim={len(v_acc)}")
    
    def set_accent_directions_from_probes(self, probe_classifiers: Dict):
        """Batch-extract and set accent directions from probe classifiers."""
        for layer_name, probe in probe_classifiers.items():
            if hasattr(probe, 'classifier') and hasattr(probe.classifier, 'coef_'):
                if probe.is_fitted:
                    w = probe.classifier.coef_[0]  # (hidden_dim,)
                    v_acc = w / np.linalg.norm(w)
                    self.accent_directions[layer_name] = v_acc
        
        logger.info(f"Loaded accent directions from {len(self.accent_directions)} layers' probes")
    
    def set_mean_shift(self, layer_name: str, mean_shift: np.ndarray):
        """Set the mean shift vector for a given layer."""
        self.mean_shifts[layer_name] = mean_shift
        logger.debug(f"Set mean shift: {layer_name}, dim={len(mean_shift)}, norm={np.linalg.norm(mean_shift):.4f}")
    
    def set_direction(self, direction: str):
        """Set current patching direction. 'B_to_A' auto-negates mean_shifts."""
        assert direction in ("A_to_B", "B_to_A"), f"Invalid direction: {direction}"
        self.current_direction = direction
    
    def compute_and_set_mean_shifts(
        self, 
        layer_names: List[str],
        accent_a_paths: List[str],
        accent_b_paths: List[str],
        direction: str = "A_to_B"
    ):
        """Compute and set per-layer mean shift vectors from data."""
        from tqdm import tqdm
        
        logger.info(f"Computing mean shift vectors for {len(layer_names)} layers...")
        logger.info(f"  Accent A samples: {len(accent_a_paths)}")
        logger.info(f"  Accent B samples: {len(accent_b_paths)}")
        logger.info(f"  Direction: {direction}")
        
        # Collect per-layer activations
        layer_acts_a = {layer: [] for layer in layer_names}
        layer_acts_b = {layer: [] for layer in layer_names}
        
        max_samples = min(200, len(accent_a_paths), len(accent_b_paths))
        sample_a = accent_a_paths[:max_samples]
        sample_b = accent_b_paths[:max_samples]
        
        logger.info(f"  Capturing Accent A activations...")
        for audio_path in tqdm(sample_a, desc="Accent A", leave=False):
            try:
                acts = self.capture_activations(layer_names, self._prepare_inputs(audio_path))
                for layer in layer_names:
                    if layer in acts and acts[layer] is not None:
                        # Mean pool over sequence
                        act = acts[layer]
                        if act.ndim == 3:
                            act = act.mean(dim=1).squeeze(0)
                        elif act.ndim == 2:
                            act = act.mean(dim=0)
                        layer_acts_a[layer].append(act.cpu().numpy())
            except Exception as e:
                logger.debug(f"Skipping {audio_path}: {e}")
        
        logger.info(f"  Capturing Accent B activations...")
        for audio_path in tqdm(sample_b, desc="Accent B", leave=False):
            try:
                acts = self.capture_activations(layer_names, self._prepare_inputs(audio_path))
                for layer in layer_names:
                    if layer in acts and acts[layer] is not None:
                        act = acts[layer]
                        if act.ndim == 3:
                            act = act.mean(dim=1).squeeze(0)
                        elif act.ndim == 2:
                            act = act.mean(dim=0)
                        layer_acts_b[layer].append(act.cpu().numpy())
            except Exception as e:
                logger.debug(f"Skipping {audio_path}: {e}")
        
        # Compute per-layer mean and shift
        for layer in layer_names:
            if len(layer_acts_a[layer]) > 0 and len(layer_acts_b[layer]) > 0:
                mean_a = np.mean(layer_acts_a[layer], axis=0)
                mean_b = np.mean(layer_acts_b[layer], axis=0)
                
                if direction == "A_to_B":
                    mean_shift = mean_b - mean_a
                else:
                    mean_shift = mean_a - mean_b
                
                self.mean_shifts[layer] = mean_shift
                logger.debug(f"  {layer}: mean_shift norm = {np.linalg.norm(mean_shift):.4f}")
        
        logger.info(f"Computed mean shift vectors for {len(self.mean_shifts)} layers")
        return self.mean_shifts
    
    def _prepare_inputs(self, audio_path: str) -> Dict[str, torch.Tensor]:
        """Placeholder for input preparation; should be called via PatchingExperiment."""
        raise NotImplementedError("_prepare_inputs should be called via PatchingExperiment")
    
    def set_patching_config(
        self,
        layer_name: str,
        method: Optional[str] = None,
        alpha: Optional[float] = None,
        v_acc: Optional[np.ndarray] = None
    ):
        """Set per-layer patching config."""
        config = {}
        if method is not None:
            config['method'] = method
        if alpha is not None:
            config['alpha'] = alpha
        if v_acc is not None:
            config['v_acc'] = v_acc
        
        if config:
            self.patching_configs[layer_name] = config
    
    def get_module_by_name(self, module_name: str) -> Optional[nn.Module]:
        """Get a submodule by dot-separated name."""
        try:
            parts = module_name.split('.')
            module = self.model
            for part in parts:
                module = getattr(module, part)
            return module
        except AttributeError:
            logger.error(f"Module not found: {module_name}")
            return None
    
    def get_all_layer_names(self, module_type: str = "audio_encoder") -> List[str]:
        """Get all layer names for a given module type."""
        layer_names = []
        
        if module_type == "audio_encoder":
            try:
                possible_paths = [
                    "audio_tower.layers",
                    "audio_tower.model.encoder.layers",
                    "audio_tower.encoder.layers", 
                    "audio_encoder.layers"
                ]
                
                for path in possible_paths:
                    try:
                        layers = self.get_module_by_name(path)
                        if layers is not None and len(layers) > 0:
                            num_layers = len(layers)
                            layer_names = [f"{path}.{i}" for i in range(num_layers)]
                            logger.info(f"Found audio encoder layers: {path} ({num_layers} layers)")
                            break
                    except:
                        continue
                
                if not layer_names:
                    logger.warning(f"No audio_encoder layers found, tried: {possible_paths}")
                
            except Exception as e:
                logger.error(f"Failed to get {module_type} layer names: {e}")
        
        elif module_type == "projector":
            try:
                possible_paths = [
                    "multi_modal_projector",
                    "projector"
                ]
                
                for path in possible_paths:
                    try:
                        projector = self.get_module_by_name(path)
                        if projector is not None:
                            if isinstance(projector, nn.Sequential):
                                layer_names = [f"{path}.{i}" for i in range(len(projector))]
                            else:
                                layer_names = [path]
                            logger.info(f"Found projector: {path}")
                            break
                    except:
                        continue
                
            except Exception as e:
                logger.error(f"Failed to get {module_type} layer names: {e}")
        
        elif module_type == "llm":
            try:
                possible_paths = [
                    "language_model.model.layers",
                    "language_model.layers",
                    "model.layers"
                ]
                
                for path in possible_paths:
                    try:
                        parts = path.split('.')
                        module = self.model
                        for part in parts[:-1]:
                            module = getattr(module, part)
                        layers = getattr(module, parts[-1])
                        
                        num_layers = len(layers)
                        layer_names = [f"{path}.{i}" for i in range(num_layers)]
                        logger.info(f"Found LLM layers: {path} ({num_layers} layers)")
                        break
                    except:
                        continue
            
            except Exception as e:
                logger.error(f"Failed to get {module_type} layer names: {e}")
        
        logger.info(f"Found {len(layer_names)} {module_type} layers")
        return layer_names
    
    def get_key_layers(self, module_type: str) -> List[str]:
        """Get key layers for coarse sweep based on config."""
        all_layers = self.get_all_layer_names(module_type)
        
        if not all_layers:
            return []
        
        coarse_config = self.config['patching']['layer_search']['coarse']
        
        if module_type == "audio_encoder":
            key_layer_indices = coarse_config['audio_encoder_key_layers']
            key_layer_indices = [idx for idx in key_layer_indices if idx < len(all_layers)]
            return [all_layers[idx] for idx in key_layer_indices]
        
        elif module_type == "projector":
            key_layers_config = coarse_config['projector_key_layers']
            if key_layers_config == "all":
                return all_layers
            else:
                return [all_layers[idx] for idx in key_layers_config if idx < len(all_layers)]
        
        return all_layers
    
    def register_forward_hook(self, module_name: str, hook_fn: Callable) -> Optional[Any]:
        """Register a forward hook on a named module."""
        module = self.get_module_by_name(module_name)
        if module is None:
            logger.error(f"Cannot register hook on nonexistent module: {module_name}")
            return None
        
        handle = module.register_forward_hook(hook_fn)
        self.hooks.append(handle)
        
        logger.debug(f"Registered forward hook: {module_name}")
        return handle
    
    def remove_all_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        logger.debug("Removed all hooks")
    
    def create_capture_hook(self, layer_name: str) -> Callable:
        """Create a hook that captures activations."""
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
            
            # Save tensor
            self.activations[layer_name] = hidden_states.detach().clone()
            return output
        
        return hook_fn
    
    def _compute_subspace_injection(
        self,
        H_target: torch.Tensor,
        H_source: torch.Tensor,
        v_acc: np.ndarray,
        alpha: float = 1.0
    ) -> torch.Tensor:
        """Probe-based subspace injection: only replace the accent component."""
        original_dtype = H_target.dtype
        original_device = H_target.device
        
        # Compute in float32 to avoid bfloat16 precision issues
        H_target_f = H_target.float()
        H_source_f = H_source.float()
        v_acc_t = torch.from_numpy(v_acc).float().to(original_device)
        
        target_shape = H_target_f.shape
        source_shape = H_source_f.shape
        
        if target_shape[:-1] != source_shape[:-1]:
            # seq_len mismatch: use mean-pooled projections
            if H_source_f.ndim == 3:
                H_source_pooled = H_source_f.mean(dim=1).squeeze(0)  # (hidden,)
            elif H_source_f.ndim == 2:
                H_source_pooled = H_source_f.mean(dim=0)
            else:
                H_source_pooled = H_source_f
            
            if H_target_f.ndim == 3:
                H_target_pooled = H_target_f.mean(dim=1).squeeze(0)  # (hidden,)
            elif H_target_f.ndim == 2:
                H_target_pooled = H_target_f.mean(dim=0)
            else:
                H_target_pooled = H_target_f
            
            # Compute pooled projection onto accent direction
            proj_source = torch.dot(H_source_pooled, v_acc_t)  # scalar
            proj_target = torch.dot(H_target_pooled, v_acc_t)  # scalar
            
            # Accent component difference (scalar)
            accent_diff = alpha * (proj_source - proj_target)
            
            # Broadcast to all positions
            H_patched = H_target_f + accent_diff * v_acc_t
        
        else:
            # seq_len matches: per-position computation
            # proj = H @ v_acc (dot product along last dim)
            proj_source = torch.matmul(H_source_f, v_acc_t)  # (..., seq)
            proj_target = torch.matmul(H_target_f, v_acc_t)  # (..., seq)
            
            # accent_diff: (..., seq) -> (..., seq, 1)
            accent_diff = alpha * (proj_source - proj_target).unsqueeze(-1)
            
            # H_patched = H_target + accent_diff * v_acc
            H_patched = H_target_f + accent_diff * v_acc_t
        
        # Convert back to original dtype
        return H_patched.to(dtype=original_dtype)
    
    def _compute_mean_shift_injection(
        self,
        H_target: torch.Tensor,
        mean_shift: np.ndarray,
        alpha: float = 1.0
    ) -> torch.Tensor:
        """Mean shift injection: H_patched = H_target + alpha * mean_shift."""
        original_dtype = H_target.dtype
        original_device = H_target.device
        
        # Compute in float32
        H_target_f = H_target.float()
        mean_shift_t = torch.from_numpy(mean_shift).float().to(original_device)
        
        # Add scaled mean shift (broadcast to all positions)
        H_patched = H_target_f + alpha * mean_shift_t
        
        return H_patched.to(dtype=original_dtype)
    
    def _compute_residual_mixing(
        self,
        H_target: torch.Tensor,
        H_source: torch.Tensor,
        alpha: float = 0.5
    ) -> torch.Tensor:
        """Residual mixing: H_patched = (1-alpha)*H_target + alpha*H_source."""
        original_dtype = H_target.dtype
        
        H_target_f = H_target.float()
        H_source_f = H_source.float()
        
        # Check seq_len match
        if H_target_f.shape[:-1] != H_source_f.shape[:-1]:
            # Interpolate to align
            if H_source_f.ndim == 3:
                target_seq_len = H_target_f.shape[1]
                source_transposed = H_source_f.transpose(1, 2)  # (batch, hidden, seq)
                source_interp = torch.nn.functional.interpolate(
                    source_transposed,
                    size=target_seq_len,
                    mode='linear',
                    align_corners=False
                )
                H_source_aligned = source_interp.transpose(1, 2)  # (batch, seq, hidden)
            elif H_source_f.ndim == 2:
                target_seq_len = H_target_f.shape[0]
                source_transposed = H_source_f.unsqueeze(0).transpose(1, 2)
                source_interp = torch.nn.functional.interpolate(
                    source_transposed,
                    size=target_seq_len,
                    mode='linear',
                    align_corners=False
                )
                H_source_aligned = source_interp.transpose(1, 2).squeeze(0)
            else:
                H_source_aligned = H_source_f
        else:
            H_source_aligned = H_source_f
        
        H_patched = H_target_f + alpha * (H_source_aligned - H_target_f)
        
        return H_patched.to(dtype=original_dtype)
    
    def create_patching_hook(self, layer_name: str) -> Callable:
        """Create a patching hook that applies the configured steering method."""
        def hook_fn(module, input, output):
            if layer_name not in self.patch_activations:
                return output
            
            source_activation = self.patch_activations[layer_name]
            
            # Get original output
            if isinstance(output, tuple):
                H_target = output[0]
            else:
                H_target = output
            
            # Get per-layer patching config
            layer_config = self.patching_configs.get(layer_name, {})
            method = layer_config.get('method', self.default_method)
            alpha = layer_config.get('alpha', self.default_alpha)
            
            # Ensure source is on correct device/dtype
            if isinstance(source_activation, torch.Tensor):
                if source_activation.dtype != H_target.dtype:
                    source_activation = source_activation.to(dtype=H_target.dtype)
                if source_activation.device != H_target.device:
                    source_activation = source_activation.to(device=H_target.device)
            
            # Apply patching method
            if method == 'probe':
                # Probe-based Subspace Steering
                v_acc = layer_config.get('v_acc', self.accent_directions.get(layer_name))
                
                if v_acc is None:
                    logger.warning(f"Layer {layer_name} has no accent direction, falling back to residual")
                    H_patched = self._compute_residual_mixing(H_target, source_activation, alpha)
                else:
                    H_patched = self._compute_subspace_injection(H_target, source_activation, v_acc, alpha)
            
            elif method == 'mean_shift':
                mean_shift = self.mean_shifts.get(layer_name)
                
                if mean_shift is None:
                    logger.warning(f"Layer {layer_name} has no mean_shift vector, falling back to residual")
                    H_patched = self._compute_residual_mixing(H_target, source_activation, alpha)
                else:
                    # mean_shifts stores A_to_B direction; negate for B_to_A
                    if self.current_direction == "B_to_A":
                        mean_shift = -mean_shift
                    H_patched = self._compute_mean_shift_injection(H_target, mean_shift, alpha)
            
            elif method == 'residual':
                H_patched = self._compute_residual_mixing(H_target, source_activation, alpha)
            
            elif method == 'full':
                logger.warning(f"Using deprecated 'full' method; consider 'probe' or 'residual'")
                
                if source_activation.shape != H_target.shape:
                    # Interpolate to match shapes
                    if source_activation.ndim == 3 and H_target.ndim == 3:
                        target_seq_len = H_target.shape[1]
                        source_transposed = source_activation.transpose(1, 2)
                        source_interp = torch.nn.functional.interpolate(
                            source_transposed.float(),
                            size=target_seq_len,
                            mode='linear',
                            align_corners=False
                        )
                        H_patched = source_interp.transpose(1, 2).to(dtype=H_target.dtype)
                    else:
                        logger.error(f"Shape mismatch and cannot interpolate: {source_activation.shape} vs {H_target.shape}")
                        return output
                else:
                    H_patched = source_activation
            
            else:
                raise ValueError(f"Unknown patching method: {method}")
            
            # Return modified output
            if isinstance(output, tuple):
                output_list = list(output)
                output_list[0] = H_patched
                return tuple(output_list)
            else:
                return H_patched
        
        return hook_fn
    
    def capture_activations(
        self,
        layer_names: List[str],
        model_inputs: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Capture activations from specified layers."""
        self.activations = {}
        
        for layer_name in layer_names:
            hook_fn = self.create_capture_hook(layer_name)
            self.register_forward_hook(layer_name, hook_fn)
        
        with torch.no_grad():
            _ = self.model(**model_inputs)
        
        self.remove_all_hooks()
        
        captured = self.activations.copy()
        logger.debug(f"Captured activations from {len(captured)} layers")
        
        return captured
    
    def patch_and_capture(
        self,
        patch_layer: str,
        patch_activation: torch.Tensor,
        capture_layer: str,
        model_inputs: Dict[str, torch.Tensor],
        method: Optional[str] = None,
        alpha: Optional[float] = None,
        v_acc: Optional[np.ndarray] = None
    ) -> Optional[torch.Tensor]:
        """Patch a layer and capture activation from another layer."""
        try:
            # Set temporary config
            if method is not None or alpha is not None or v_acc is not None:
                self.set_patching_config(patch_layer, method=method, alpha=alpha, v_acc=v_acc)
            
            # Ensure patch_activation is on correct device/dtype
            if isinstance(patch_activation, torch.Tensor):
                target_device = next(self.model.parameters()).device
                target_dtype = next(self.model.parameters()).dtype
                
                if patch_activation.dtype != target_dtype:
                    patch_activation = patch_activation.to(dtype=target_dtype)
                if patch_activation.device != target_device:
                    patch_activation = patch_activation.to(device=target_device)
            
            # Clear previous state
            self.activations = {}
            self.patch_activations = {patch_layer: patch_activation}
            
            # Register hooks
            patch_hook = self.create_patching_hook(patch_layer)
            self.register_forward_hook(patch_layer, patch_hook)
            
            capture_hook = self.create_capture_hook(capture_layer)
            self.register_forward_hook(capture_layer, capture_hook)
            
            # Forward pass
            with torch.no_grad():
                _ = self.model(**model_inputs)
            
            # Cleanup
            self.remove_all_hooks()
            
            return self.activations.get(capture_layer)
        
        except Exception as e:
            logger.error(f"patch_and_capture failed (patch_layer={patch_layer}): {e}", exc_info=True)
            self.remove_all_hooks()
            return None
    
    def run_with_patched_activation(
        self,
        layer_name: str,
        patch_activation: torch.Tensor,
        model_inputs: Dict[str, torch.Tensor],
        method: Optional[str] = None,
        alpha: Optional[float] = None,
        v_acc: Optional[np.ndarray] = None
    ) -> Any:
        """Run model with patching applied at the specified layer."""
        # Set temporary config
        if method is not None or alpha is not None or v_acc is not None:
            self.set_patching_config(layer_name, method=method, alpha=alpha, v_acc=v_acc)
        
        self.patch_activations = {layer_name: patch_activation}
        
        hook_fn = self.create_patching_hook(layer_name)
        self.register_forward_hook(layer_name, hook_fn)
        
        with torch.no_grad():
            outputs = self.model(**model_inputs)
        
        self.remove_all_hooks()
        self.patch_activations = {}
        
        return outputs
    
    def tail_forward_from_layer(
        self,
        start_layer_name: str,
        start_activation: torch.Tensor,
        model_inputs: Dict[str, torch.Tensor],
        all_layer_names: List[str]
    ) -> Any:
        """Forward pass starting from a specified layer."""
        try:
            start_idx = all_layer_names.index(start_layer_name)
        except ValueError:
            logger.error(f"Layer {start_layer_name} not in layer list")
            return None
        
        return self.run_with_patched_activation(
            start_layer_name,
            start_activation,
            model_inputs
        )


class PatchingExperiment:
    """Patching experiment manager."""
    
    def __init__(
        self,
        config: dict,
        model: nn.Module,
        patcher: ActivationPatcher,
        metrics_calculator,
        cache_manager,
        model_io=None
    ):
        self.config = config
        self.model = model
        self.patcher = patcher
        self.metrics_calculator = metrics_calculator
        self.cache_manager = cache_manager
        self.model_io = model_io
        
        logger.info("Initialized PatchingExperiment")
    
    def set_probes(self, probe_classifiers: Dict):
        """Set probe classifiers for subspace steering."""
        self.patcher.set_accent_directions_from_probes(probe_classifiers)
    
    def run_single_pair_experiment(
        self,
        pair: Dict[str, Any],
        layer_name: str,
        direction: str = "A_to_B"
    ) -> Dict[str, float]:
        """Run patching experiment on a single pair."""
        if direction == "A_to_B":
            source_data = pair['accent']
            target_data = pair['standard']
        else:
            source_data = pair['standard']
            target_data = pair['accent']
        
        source_path = source_data['audio_path']
        target_path = target_data['audio_path']
        transcription = pair['text']
        
        # 1. Compute/load baseline metrics
        baseline_metrics = self.cache_manager.load_baseline_metrics(target_path)
        
        if baseline_metrics is None:
            baseline_metrics = self._compute_baseline(target_path, transcription)
            if baseline_metrics is not None:
                self.cache_manager.save_baseline_metrics(target_path, baseline_metrics)
        
        if baseline_metrics is None:
            logger.error(f"Cannot compute baseline: {target_path}")
            return self._create_failed_result(pair, layer_name, direction)
        
        # 2. Get source activations
        source_activation = self.cache_manager.load_activation(
            source_path,
            layer_name,
            device=self.config['experiment']['device']
        )
        
        if source_activation is None:
            source_activation = self._capture_activation(source_path, layer_name)
            if source_activation is not None:
                self.cache_manager.save_activation(source_path, layer_name, source_activation)
        
        if source_activation is None:
            logger.error(f"Cannot capture activation: {source_path}, {layer_name}")
            return self._create_failed_result(pair, layer_name, direction)
        
        # 3. Run patched forward pass
        patched_metrics = self._compute_patched_metrics(
            target_path,
            transcription,
            layer_name,
            source_activation
        )
        
        if patched_metrics is None:
            logger.error(f"Cannot compute patched metrics")
            return self._create_failed_result(pair, layer_name, direction)
        
        # 4. Compute CE
        ce = self.metrics_calculator.compute_counterfactual_effect(
            baseline_metrics['log_likelihood'],
            patched_metrics['log_likelihood']
        )
        
        return {
            'baseline_ll': baseline_metrics['log_likelihood'],
            'patched_ll': patched_metrics['log_likelihood'],
            'counterfactual_effect': ce,
            'layer_name': layer_name,
            'direction': direction,
            'pair_id': pair.get('pair_id', 'unknown'),
            'baseline_perplexity': baseline_metrics.get('perplexity', 0.0),
            'patched_perplexity': patched_metrics.get('perplexity', 0.0)
        }
    
    def _compute_baseline(self, audio_path: str, transcription: str) -> Optional[Dict[str, float]]:
        """Compute baseline metrics."""
        if self.model_io is None:
            logger.error("model_io not initialized, cannot compute baseline")
            return None
        
        try:
            logits, target_ids = self.model_io.compute_logits_for_text(
                audio_path,
                transcription
            )
            
            metrics = self.metrics_calculator.compute_log_likelihood(
                logits,
                target_ids,
                already_aligned=True
            )
            
            logger.debug(f"Computed baseline: LL={metrics['log_likelihood']:.4f}")
            return metrics
        
        except Exception as e:
            logger.error(f"Failed to compute baseline: {e}")
            return None
    
    def _capture_activation(self, audio_path: str, layer_name: str) -> Optional[torch.Tensor]:
        """Capture activation at specified layer, returns tensor or None."""
        if self.model_io is None:
            logger.error("model_io not initialized, cannot capture activation")
            return None
        
        try:
            # Try loading from cache
            cached_act = self.cache_manager.load_activation(
                audio_path, layer_name, device=self.config['experiment']['device']
            )
            if cached_act is not None:
                logger.debug(f"Loaded activation from cache: {layer_name}")
                return cached_act
            
            logger.debug(f"Cache miss, recomputing activation: {layer_name}")
            inputs = self.model_io.prepare_inputs(audio_path, include_labels=False)
            inputs.pop('target_ids', None)
            inputs.pop('prompt_length', None)
            
            activations = self.patcher.capture_activations([layer_name], inputs)
            
            if layer_name in activations:
                act = activations[layer_name]
                if act is not None and isinstance(act, torch.Tensor):
                    logger.debug(f"Captured activation: {layer_name}, shape={act.shape}, dtype={act.dtype}")
                    self.cache_manager.save_activation(audio_path, layer_name, act)
                    return act
            
            logger.warning(f"Layer activation not found: {layer_name}")
            return None
        
        except Exception as e:
            logger.error(f"Failed to capture activation: {e}")
            return None
    
    def _patch_and_capture(
        self,
        audio_path: str,
        patch_layer: str,
        source_activation: torch.Tensor,
        capture_layer: str
    ) -> Optional[torch.Tensor]:
        """Patch a layer and capture another layer's activation, returns tensor or None."""
        if self.model_io is None:
            logger.error("model_io not initialized")
            return None
        
        try:
            inputs = self.model_io.prepare_inputs(audio_path, include_labels=False)
            inputs.pop('target_ids', None)
            inputs.pop('prompt_length', None)
            
            patched_act = self.patcher.patch_and_capture(
                patch_layer,
                source_activation,
                capture_layer,
                inputs
            )
            
            return patched_act
        
        except Exception as e:
            logger.error(f"Patch and capture failed (layer={patch_layer}): {e}", exc_info=False)
            return None
    
    def _compute_patched_metrics(
        self,
        audio_path: str,
        transcription: str,
        layer_name: str,
        patch_activation: torch.Tensor
    ) -> Optional[Dict[str, float]]:
        """Compute metrics after patching."""
        if self.model_io is None:
            logger.error("model_io not initialized, cannot compute patched metrics")
            return None
        
        try:
            inputs = self.model_io.prepare_inputs(audio_path, transcription, include_labels=True)
            
            target_ids = inputs.pop('target_ids', None)
            prompt_length = inputs.pop('prompt_length', None)
            
            outputs = self.patcher.run_with_patched_activation(
                layer_name,
                patch_activation,
                inputs
            )
            
            logits = outputs.logits
            
            if prompt_length is not None:
                logits = logits[:, prompt_length-1:prompt_length-1+target_ids.shape[1], :]
            
            metrics = self.metrics_calculator.compute_log_likelihood(
                logits,
                target_ids,
                already_aligned=True
            )
            
            logger.debug(f"Computed patched metrics: LL={metrics['log_likelihood']:.4f}")
            return metrics
        
        except Exception as e:
            logger.error(f"Failed to compute patched metrics: {e}")
            return None
    
    def _create_failed_result(self, pair: Dict, layer_name: str, direction: str) -> Dict[str, float]:
        """Create a failed result entry."""
        return {
            'baseline_ll': 0.0,
            'patched_ll': 0.0,
            'counterfactual_effect': 0.0,
            'layer_name': layer_name,
            'direction': direction,
            'pair_id': pair.get('pair_id', 'unknown'),
            'failed': True
        }
    
    def run_layer_sweep(
        self,
        pairs: List[Dict[str, Any]],
        layer_names: List[str],
        direction: str = "A_to_B",
        return_full_results: bool = False
    ) -> Dict[str, List]:
        """Run sweep experiment across multiple layers."""
        layer_results = defaultdict(list)
        
        total_experiments = len(pairs) * len(layer_names)
        logger.info(f"Starting layer sweep: {len(layer_names)} layers x {len(pairs)} pairs = {total_experiments} experiments")
        
        for layer_name in tqdm(layer_names, desc="Layer sweep", position=0):
            for pair in tqdm(pairs, desc=f"  {layer_name}", position=1, leave=False):
                result = self.run_single_pair_experiment(pair, layer_name, direction)
                if return_full_results:
                    layer_results[layer_name].append(result)
                else:
                    layer_results[layer_name].append(result['counterfactual_effect'])
        
        logger.info("Layer sweep complete")
        return dict(layer_results)
    
    def run_bidirectional_experiment(
        self,
        pairs: List[Dict[str, Any]],
        layer_name: str
    ) -> Dict[str, Any]:
        """Run bidirectional patching experiment."""
        logger.info(f"Running bidirectional experiment: {layer_name}")
        
        results_a_to_b = self.run_layer_sweep(pairs, [layer_name], direction="A_to_B")
        results_b_to_a = self.run_layer_sweep(pairs, [layer_name], direction="B_to_A")
        
        return {
            'layer_name': layer_name,
            'A_to_B': results_a_to_b[layer_name],
            'B_to_A': results_b_to_a[layer_name]
        }

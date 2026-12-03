"""
Cache management module.
Manages activation cache and audio feature cache with standard/accent separation.
"""

import os
import torch
import hashlib
from pathlib import Path
from typing import Dict, Optional, Any, List
import logging
import pickle
import shutil

logger = logging.getLogger(__name__)


class ActivationCache:
    """Activation cache manager with standard/accent separation."""
    
    def __init__(self, config: dict, project_root: Path = None):
        self.config = config
        cache_config = config['cache']['activation_cache']
        
        if project_root is None:
            project_root = Path(__file__).parent.parent.parent
        
        self.standard_cache_dir = self._resolve_path(cache_config['standard_cache_dir'], project_root)
        self.accent_cache_dir = self._resolve_path(cache_config['accent_cache_dir'], project_root)
        
        self.standard_cache_dir.mkdir(parents=True, exist_ok=True)
        self.accent_cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Standard audio path identification pattern
        self.standard_path_pattern = cache_config.get('standard_path_pattern', 'cmu_arctic')
        
        self.dtype = getattr(torch, cache_config['dtype'])
        self.enabled = cache_config['enabled']
        self.overwrite = cache_config['overwrite']
        self.cache_baseline = cache_config['cache_baseline_metrics']
        
        logger.info(f"Initialized ActivationCache:")
        logger.info(f"  Standard: {self.standard_cache_dir}")
        logger.info(f"  Accent:   {self.accent_cache_dir}")
        logger.info(f"  Pattern:  '{self.standard_path_pattern}'")
    
    @staticmethod
    def _resolve_path(path_str: str, project_root: Path) -> Path:
        """Resolve path (relative paths are based on project root)."""
        p = Path(path_str)
        if not p.is_absolute():
            p = (project_root / p).resolve()
        return p
    
    def _is_standard_audio(self, audio_path: str) -> bool:
        """Check if audio belongs to standard accent."""
        return self.standard_path_pattern in audio_path
    
    def _get_cache_dir_for(self, audio_path: str) -> Path:
        """Return the appropriate cache directory for the audio path."""
        if self._is_standard_audio(audio_path):
            return self.standard_cache_dir
        return self.accent_cache_dir
    
    def _get_cache_key(
        self, 
        audio_path: str, 
        layer_name: str, 
        module_name: str = "output"
    ) -> str:
        """Generate cache key."""
        key_string = f"{audio_path}_{layer_name}_{module_name}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str, cache_dir: Path) -> Path:
        """Get cache file path."""
        subdir = cache_key[:2]
        cache_path = cache_dir / subdir / f"{cache_key}.pt"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        return cache_path
    
    def save_activation(
        self,
        audio_path: str,
        layer_name: str,
        activation: torch.Tensor,
        module_name: str = "output",
        metadata: Optional[Dict] = None
    ):
        """Save activation to cache."""
        if not self.enabled:
            return
        
        cache_key = self._get_cache_key(audio_path, layer_name, module_name)
        cache_dir = self._get_cache_dir_for(audio_path)
        cache_path = self._get_cache_path(cache_key, cache_dir)
        
        if cache_path.exists() and not self.overwrite:
            logger.debug(f"Cache exists, skipping: {cache_key}")
            return
        
        # Convert dtype to save space
        activation = activation.to(self.dtype).cpu()
        
        cache_data = {
            'activation': activation,
            'audio_path': audio_path,
            'layer_name': layer_name,
            'module_name': module_name,
            'metadata': metadata or {}
        }
        
        torch.save(cache_data, cache_path)
        logger.debug(f"Saved activation cache: {cache_key}")
    
    def load_activation(
        self,
        audio_path: str,
        layer_name: str,
        module_name: str = "output",
        device: str = "cuda"
    ) -> Optional[torch.Tensor]:
        """Load activation from cache."""
        if not self.enabled:
            return None
        
        cache_key = self._get_cache_key(audio_path, layer_name, module_name)
        cache_dir = self._get_cache_dir_for(audio_path)
        cache_path = self._get_cache_path(cache_key, cache_dir)
        
        if not cache_path.exists():
            logger.debug(f"Cache not found: {cache_key}")
            return None
        
        try:
            cache_data = torch.load(cache_path, map_location=device, weights_only=False)
            activation = cache_data['activation']
            logger.debug(f"Loaded activation cache: {cache_key}")
            return activation
        except Exception as e:
            logger.error(f"Failed to load cache {cache_key}: {e}")
            return None
    
    def save_baseline_metrics(
        self,
        audio_path: str,
        metrics: Dict[str, Any]
    ):
        """Save baseline metrics to cache."""
        if not self.enabled or not self.cache_baseline:
            return
        
        cache_key = self._get_cache_key(audio_path, "baseline", "metrics")
        cache_dir = self._get_cache_dir_for(audio_path)
        cache_path = self._get_cache_path(cache_key, cache_dir)
        
        torch.save(metrics, cache_path)
        logger.debug(f"Saved baseline metrics: {cache_key}")
    
    def load_baseline_metrics(
        self,
        audio_path: str
    ) -> Optional[Dict[str, Any]]:
        """Load baseline metrics from cache."""
        if not self.enabled or not self.cache_baseline:
            return None
        
        cache_key = self._get_cache_key(audio_path, "baseline", "metrics")
        cache_dir = self._get_cache_dir_for(audio_path)
        cache_path = self._get_cache_path(cache_key, cache_dir)
        
        if not cache_path.exists():
            return None
        
        try:
            metrics = torch.load(cache_path, weights_only=False)
            logger.debug(f"Loaded baseline metrics: {cache_key}")
            return metrics
        except Exception as e:
            logger.error(f"Failed to load baseline metrics: {e}")
            return None
    
    def clear_accent_cache(self):
        """Clear only accent cache (preserve standard)."""
        if self.accent_cache_dir.exists():
            size_mb = self._dir_size_mb(self.accent_cache_dir)
            shutil.rmtree(self.accent_cache_dir)
            self.accent_cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Cleared accent cache: {self.accent_cache_dir} (freed {size_mb:.0f} MB)")
    
    def clear_cache(self):
        """Clear all caches (standard + accent)."""
        for cache_dir in [self.standard_cache_dir, self.accent_cache_dir]:
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
                cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Cleared all activation caches")
    
    def get_cache_size(self) -> float:
        """Get total cache size in MB."""
        total = 0.0
        for cache_dir in set([self.standard_cache_dir, self.accent_cache_dir]):
            total += self._dir_size_mb(cache_dir)
        return total
    
    def get_cache_size_detail(self) -> Dict[str, float]:
        """Get per-category cache sizes in MB."""
        return {
            'standard_mb': self._dir_size_mb(self.standard_cache_dir),
            'accent_mb': self._dir_size_mb(self.accent_cache_dir),
        }
    
    @staticmethod
    def _dir_size_mb(dir_path: Path) -> float:
        """Calculate directory size in MB."""
        total = 0
        if dir_path.exists():
            for f in dir_path.rglob("*.pt"):
                total += f.stat().st_size
        return total / (1024 * 1024)


class AudioFeatureCache:
    """Audio feature cache manager with standard/accent separation."""
    
    def __init__(self, config: dict, project_root: Path = None):
        self.config = config
        audio_config = config['dataset']['audio']
        
        if project_root is None:
            project_root = Path(__file__).parent.parent.parent
        
        self.standard_cache_dir = ActivationCache._resolve_path(audio_config['standard_audio_cache_dir'], project_root)
        self.accent_cache_dir = ActivationCache._resolve_path(audio_config['accent_audio_cache_dir'], project_root)
        
        self.standard_cache_dir.mkdir(parents=True, exist_ok=True)
        self.accent_cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Standard audio path identification pattern (shared with ActivationCache)
        self.standard_path_pattern = config.get('cache', {}).get('activation_cache', {}).get(
            'standard_path_pattern', 'cmu_arctic')
        
        self.enabled = audio_config['cache_audio_features']
        
        logger.info(f"Initialized AudioFeatureCache:")
        logger.info(f"  Standard: {self.standard_cache_dir}")
        logger.info(f"  Accent:   {self.accent_cache_dir}")
    
    def _is_standard_audio(self, audio_path: str) -> bool:
        """Check if audio belongs to standard accent."""
        return self.standard_path_pattern in audio_path
    
    def _get_cache_dir_for(self, audio_path: str) -> Path:
        """Return the appropriate cache directory for the audio path."""
        if self._is_standard_audio(audio_path):
            return self.standard_cache_dir
        return self.accent_cache_dir
    
    def _get_cache_key(self, audio_path: str, extra_key: str = "") -> str:
        """Generate cache key."""
        combined = f"{audio_path}||{extra_key}"
        return hashlib.md5(combined.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str, cache_dir: Path) -> Path:
        """Get cache file path."""
        subdir = cache_key[:2]
        cache_path = cache_dir / subdir / f"{cache_key}.pt"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        return cache_path
    
    def save_processor_outputs(
        self,
        audio_path: str,
        processor_outputs: Dict[str, torch.Tensor],
        metadata: Optional[Dict] = None,
        prompt_mode: str = ""
    ):
        """Save processor outputs to cache."""
        if not self.enabled:
            return
        
        cache_key = self._get_cache_key(audio_path, prompt_mode)
        cache_dir = self._get_cache_dir_for(audio_path)
        cache_path = self._get_cache_path(cache_key, cache_dir)
        
        if cache_path.exists():
            logger.debug(f"Audio feature cache exists, skipping: {cache_key}")
            return
        
        cache_data = {
            'processor_outputs': {k: v.cpu() if isinstance(v, torch.Tensor) else v 
                                  for k, v in processor_outputs.items()},
            'audio_path': audio_path,
            'metadata': metadata or {}
        }
        
        torch.save(cache_data, cache_path)
        logger.debug(f"Saved processor output cache: {cache_key}")
    
    def load_processor_outputs(
        self,
        audio_path: str,
        device: str = "cuda",
        prompt_mode: str = ""
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Load processor outputs from cache."""
        if not self.enabled:
            return None
        
        cache_key = self._get_cache_key(audio_path, prompt_mode)
        cache_dir = self._get_cache_dir_for(audio_path)
        cache_path = self._get_cache_path(cache_key, cache_dir)
        
        if not cache_path.exists():
            logger.debug(f"Audio feature cache not found: {cache_key}")
            return None
        
        try:
            cache_data = torch.load(cache_path, map_location=device, weights_only=False)
            outputs = cache_data['processor_outputs']
            logger.debug(f"Loaded processor output cache: {cache_key}")
            return outputs
        except Exception as e:
            logger.error(f"Failed to load audio feature cache: {e}")
            return None
    
    def clear_accent_cache(self):
        """Clear only accent cache (preserve standard)."""
        if self.accent_cache_dir.exists():
            size_mb = ActivationCache._dir_size_mb(self.accent_cache_dir)
            shutil.rmtree(self.accent_cache_dir)
            self.accent_cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Cleared accent audio feature cache: {self.accent_cache_dir} (freed {size_mb:.0f} MB)")
    
    def clear_cache(self):
        """Clear all caches."""
        for cache_dir in [self.standard_cache_dir, self.accent_cache_dir]:
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
                cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Cleared all audio feature caches")
    
    def get_cache_size(self) -> float:
        """Get total cache size in MB."""
        total = 0.0
        for cache_dir in set([self.standard_cache_dir, self.accent_cache_dir]):
            total += ActivationCache._dir_size_mb(cache_dir)
        return total

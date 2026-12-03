"""
Locate experiment utilities.

- data_loader: Dataset loading (VCTK, L2-ARCTIC, etc.)
- cache_utils: Activation and audio feature cache management
- eval_utils: Evaluation metrics

Core components (model_io and patching) are in core/.
"""

__version__ = "1.0.0"

from .data_loader import DatasetLoader, VCTKDatasetLoader, load_config
from .cache_utils import ActivationCache, AudioFeatureCache
from .eval_utils import MetricsCalculator, WERCalculator, LayerSensitivityAnalyzer

__all__ = [
    'DatasetLoader',
    'VCTKDatasetLoader',  # backward-compatible alias
    'load_config',
    'ActivationCache',
    'AudioFeatureCache',
    'MetricsCalculator',
    'WERCalculator',
    'LayerSensitivityAnalyzer',
]


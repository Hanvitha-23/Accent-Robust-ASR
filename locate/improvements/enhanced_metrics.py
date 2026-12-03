"""
Enhanced evaluation metrics.
Includes normalized CE, probe classifiers, statistical significance tests, etc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import logging
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

logger = logging.getLogger(__name__)


class EnhancedMetricsCalculator:
    """Enhanced metrics calculator with normalization and statistical analysis"""
    
    def __init__(self, config: dict, base_calculator):
        """
        Args:
            config: config dict
            base_calculator: base MetricsCalculator instance
        """
        self.config = config
        self.base_calculator = base_calculator
        
        logger.info("Initialized EnhancedMetricsCalculator")
    
    def compute_normalized_ce(
        self,
        ce: float,
        baseline_ll: float,
        normalization_method: str = 'absolute'
    ) -> float:
        """
        Compute normalized counterfactual effect.
        
        Args:
            ce: raw CE value
            baseline_ll: baseline log-likelihood
            normalization_method:
                - 'absolute': CE / |baseline_ll|
                - 'relative': CE / baseline_ll (preserves sign)
                - 'percent': (CE / |baseline_ll|) * 100
        
        Returns:
            Normalized CE
        """
        if baseline_ll == 0:
            logger.warning("baseline_ll is 0, cannot normalize")
            return 0.0
        
        if normalization_method == 'absolute':
            return ce / abs(baseline_ll)
        elif normalization_method == 'relative':
            return ce / baseline_ll
        elif normalization_method == 'percent':
            return (ce / abs(baseline_ll)) * 100
        else:
            raise ValueError(f"Unknown normalization method: {normalization_method}")
    
    def compute_batch_normalized_ce(
        self,
        ce_values: List[float],
        baseline_ll_values: List[float],
        normalization_method: str = 'absolute'
    ) -> List[float]:
        """
        Batch compute normalized CE.
        
        Args:
            ce_values: list of CE values
            baseline_ll_values: list of baseline LL values
            normalization_method: normalization method
        
        Returns:
            List of normalized CE values
        """
        normalized_ces = []
        for ce, baseline_ll in zip(ce_values, baseline_ll_values):
            norm_ce = self.compute_normalized_ce(ce, baseline_ll, normalization_method)
            normalized_ces.append(norm_ce)
        
        return normalized_ces
    
    def compute_layer_sensitivity_with_normalization(
        self,
        layer_results: Dict[str, List[Dict]],
        include_normalized: bool = True
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute layer sensitivity with normalization metrics.
        
        Args:
            layer_results: {layer_name: [result_dicts]}
                Each result_dict contains: {'ce', 'baseline_ll', 'patched_ll', ...}
            include_normalized: whether to include normalized metrics
        
        Returns:
            Per-layer statistics
        """
        sensitivity_stats = {}
        
        for layer_name, results_list in layer_results.items():
            if not results_list:
                continue
            
            ce_values = [r['counterfactual_effect'] for r in results_list]
            ce_array = np.array(ce_values)
            
            stats = {
                'mean_ce': float(np.mean(ce_array)),
                'std_ce': float(np.std(ce_array)),
                'median_ce': float(np.median(ce_array)),
                'max_ce': float(np.max(ce_array)),
                'min_ce': float(np.min(ce_array)),
                'abs_mean_ce': float(np.mean(np.abs(ce_array))),
                'num_samples': len(ce_values)
            }
            
            # Add normalized metrics
            if include_normalized:
                baseline_ll_values = [r['baseline_ll'] for r in results_list]
                normalized_ces = self.compute_batch_normalized_ce(
                    ce_values, 
                    baseline_ll_values,
                    normalization_method='absolute'
                )
                norm_array = np.array(normalized_ces)
                
                stats.update({
                    'mean_normalized_ce': float(np.mean(norm_array)),
                    'std_normalized_ce': float(np.std(norm_array)),
                    'median_normalized_ce': float(np.median(norm_array)),
                    'abs_mean_normalized_ce': float(np.mean(np.abs(norm_array)))
                })
            
            sensitivity_stats[layer_name] = stats
        
        return sensitivity_stats


class ProbeClassifier:
    """
    Probe classifier.
    Trains a linear classifier to determine whether an activation comes from the target accent.
    
    Supports PCA dimensionality reduction: when speaker count is small (e.g. 4+4)
    but feature dimension is high (1280), logistic regression trivially reaches 100%.
    PCA reduction to low-dimensional space makes probe accuracy reflect how concentrated
    accent information is in the principal components, providing differentiation across layers.
    """
    
    def __init__(
        self,
        input_dim: Optional[int] = None,
        n_classes: int = 2,
        method: str = 'logistic',
        random_state: int = 42,
        pca_components: Optional[int] = None
    ):
        """
        Args:
            input_dim: input dimension (activation hidden_dim)
            n_classes: number of classes
            method: classification method ('logistic')
            random_state: random seed
            pca_components: PCA target dimensions, None for no reduction
        """
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.method = method
        self.pca_components = pca_components
        self.pca = None
        
        if method == 'logistic':
            self.classifier = LogisticRegression(
                max_iter=1000,
                random_state=random_state,
                solver='lbfgs'
            )
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        self.is_fitted = False
        pca_info = f", pca={pca_components}" if pca_components else ""
        logger.info(f"Initialized ProbeClassifier (method={method}, n_classes={n_classes}{pca_info})")
    
    def prepare_features(
        self,
        activations: torch.Tensor,
        pooling: str = 'mean'
    ) -> np.ndarray:
        """
        Prepare features (pool activation into a fixed-dim feature vector).
        
        Args:
            activations: possible shapes:
                - (batch=1, seq_len, hidden_dim): direct model output
                - (seq_len, hidden_dim): squeezed
                - (hidden_dim,): already a vector
            pooling: pooling method ('mean', 'max', 'first', 'last')
        
        Returns:
            Feature vector (hidden_dim,) - always 1D for classifier
        """
        # Handle list input (take first element)
        if isinstance(activations, list):
            activations = activations[0]
        
        # Convert to numpy (handle bfloat16)
        if isinstance(activations, torch.Tensor):
            if activations.dtype == torch.bfloat16:
                activations = activations.detach().cpu().float().numpy()
            else:
                activations = activations.detach().cpu().numpy()
        
        # Handle batch=1: (1, seq, hidden) -> (seq, hidden)
        if activations.ndim == 3 and activations.shape[0] == 1:
            activations = activations.squeeze(0)
        
        # Now handle 2D or 1D
        if activations.ndim == 2:
            if pooling == 'mean':
                features = np.mean(activations, axis=0)
            elif pooling == 'max':
                features = np.max(activations, axis=0)
            elif pooling == 'first':
                features = activations[0, :]
            elif pooling == 'last':
                features = activations[-1, :]
            else:
                raise ValueError(f"Unknown pooling method: {pooling}")
        elif activations.ndim == 1:
            features = activations
        elif activations.ndim == 3:
            raise ValueError(f"Unexpected activation shape: {activations.shape}, batch_size should be 1")
        else:
            raise ValueError(f"Unsupported activation ndim: {activations.ndim}, shape={activations.shape}")
        
        assert features.ndim == 1, f"prepare_features should return 1D vector, got {features.ndim}D"
        
        return features
    
    def _apply_pca(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Apply PCA reduction (if configured)"""
        if self.pca_components is None:
            return X
        
        from sklearn.decomposition import PCA
        
        if fit:
            n_components = min(self.pca_components, X.shape[0], X.shape[1])
            self.pca = PCA(n_components=n_components)
            X_reduced = self.pca.fit_transform(X)
            explained = sum(self.pca.explained_variance_ratio_) * 100
            logger.info(f"PCA: {X.shape[1]}d -> {n_components}d (explained variance: {explained:.1f}%)")
            return X_reduced
        else:
            if self.pca is None:
                raise RuntimeError("PCA not fitted, call fit() first")
            return self.pca.transform(X)
    
    def fit(
        self,
        activations_list: List[torch.Tensor],
        labels: List[int],
        pooling: str = 'mean'
    ):
        """
        Train probe.
        
        Args:
            activations_list: list of activations
            labels: label list (0=standard, 1=accent)
            pooling: pooling method
        """
        features_list = [
            self.prepare_features(act, pooling=pooling)
            for act in activations_list
        ]
        X = np.stack(features_list)  # (n_samples, hidden_dim)
        y = np.array(labels)
        
        logger.info(f"Training Probe: X.shape={X.shape}, y.shape={y.shape}")
        assert X.ndim == 2, f"X should be 2D (n_samples, n_features), got {X.ndim}D"
        
        # PCA reduction (if configured)
        X = self._apply_pca(X, fit=True)
        
        # Train
        self.classifier.fit(X, y)
        self.is_fitted = True
        
        # Training accuracy
        train_acc = self.classifier.score(X, y)
        logger.info(f"Probe training complete, train accuracy: {train_acc:.4f}")
    
    def predict(
        self,
        activations: torch.Tensor,
        pooling: str = 'mean'
    ) -> int:
        """
        Predict a single sample.
        
        Args:
            activations: activation tensor
            pooling: pooling method
        
        Returns:
            Predicted label
        """
        if not self.is_fitted:
            raise RuntimeError("Probe not fitted, call fit() first")
        
        features = self.prepare_features(activations, pooling=pooling)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        features = self._apply_pca(features, fit=False)
        
        return self.classifier.predict(features)[0]
    
    def evaluate(
        self,
        activations_list: List[torch.Tensor],
        labels: List[int],
        pooling: str = 'mean'
    ) -> Dict[str, float]:
        """
        Evaluate probe.
        
        Args:
            activations_list: list of activations
            labels: label list
            pooling: pooling method
        
        Returns:
            Evaluation metrics
        """
        if not self.is_fitted:
            raise RuntimeError("Probe not fitted, call fit() first")
        
        # Prepare features
        features_list = [
            self.prepare_features(act, pooling=pooling)
            for act in activations_list
        ]
        X = np.stack(features_list)  # (n_samples, hidden_dim)
        y_true = np.array(labels)
        
        # PCA reduction
        X = self._apply_pca(X, fit=False)
        
        # Predict
        y_pred = self.classifier.predict(X)
        
        # Compute metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0)
        }
    
    def predict_batch(
        self,
        activations_list: List[torch.Tensor],
        pooling: str = 'mean'
    ) -> List[int]:
        """
        Batch prediction.
        
        Args:
            activations_list: list of activations
            pooling: pooling method
        
        Returns:
            List of predicted labels
        """
        if not self.is_fitted:
            raise RuntimeError("Probe not fitted, call fit() first")
        
        features_list = [
            self.prepare_features(act, pooling=pooling)
            for act in activations_list
        ]
        X = np.stack(features_list)  # (n_samples, hidden_dim)
        
        X = self._apply_pca(X, fit=False)
        
        return self.classifier.predict(X).tolist()
    
    def get_decision_boundary_confidence(
        self,
        activations: torch.Tensor,
        pooling: str = 'mean'
    ) -> float:
        """
        Get decision boundary confidence (distance).
        
        Args:
            activations: activation tensor
            pooling: pooling method
        
        Returns:
            Confidence score (higher = more confident)
        """
        if not self.is_fitted:
            raise RuntimeError("Probe not fitted")
        
        features = self.prepare_features(activations, pooling=pooling)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        features = self._apply_pca(features, fit=False)
        
        # Get decision function value (distance to hyperplane)
        if hasattr(self.classifier, 'decision_function'):
            confidence = abs(self.classifier.decision_function(features)[0])
        else:
            # Fall back to probability if no decision_function
            probs = self.classifier.predict_proba(features)[0]
            confidence = max(probs)
        
        return float(confidence)


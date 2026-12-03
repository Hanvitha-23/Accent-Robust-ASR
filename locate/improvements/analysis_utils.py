"""
Statistical analysis utilities.
Includes confidence intervals, significance tests, effect size calculations, etc.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy import stats
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SignificanceTestResult:
    """Significance test result"""
    statistic: float
    p_value: float
    is_significant: bool
    effect_size: float
    test_name: str
    interpretation: str


class StatisticalAnalyzer:
    """Statistical analyzer"""
    
    def __init__(self, alpha: float = 0.05, random_state: int = 42):
        """
        Args:
            alpha: significance level (default 0.05)
            random_state: random seed
        """
        self.alpha = alpha
        self.random_state = random_state
        logger.info(f"Initialized StatisticalAnalyzer (alpha={alpha}, random_state={random_state})")
    
    def bootstrap_confidence_interval(
        self,
        data: List[float],
        statistic_fn=np.mean,
        confidence_level: float = 0.95,
        n_bootstrap: int = 10000
    ) -> Tuple[float, float, float]:
        """
        Bootstrap confidence interval.
        
        Args:
            data: data list
            statistic_fn: statistic function (default: mean)
            confidence_level: confidence level
            n_bootstrap: number of bootstrap iterations
        
        Returns:
            (statistic, lower_bound, upper_bound)
        """
        data_array = np.array(data)
        n = len(data_array)
        
        # Compute original statistic
        original_stat = statistic_fn(data_array)
        
        # Bootstrap sampling
        bootstrap_stats = []
        rng = np.random.RandomState(self.random_state)
        for _ in range(n_bootstrap):
            sample = rng.choice(data_array, size=n, replace=True)
            bootstrap_stats.append(statistic_fn(sample))
        
        bootstrap_stats = np.array(bootstrap_stats)
        
        # Compute confidence interval
        alpha = 1 - confidence_level
        lower = np.percentile(bootstrap_stats, alpha / 2 * 100)
        upper = np.percentile(bootstrap_stats, (1 - alpha / 2) * 100)
        
        logger.debug(
            f"Bootstrap CI: {original_stat:.4f} "
            f"[{lower:.4f}, {upper:.4f}]"
        )
        
        return original_stat, lower, upper
    
    def compute_cohens_d(
        self,
        group1: List[float],
        group2: List[float]
    ) -> float:
        """
        Compute Cohen's d effect size.
        
        Args:
            group1: first group data
            group2: second group data
        
        Returns:
            Cohen's d value
        """
        array1 = np.array(group1)
        array2 = np.array(group2)
        
        mean1 = np.mean(array1)
        mean2 = np.mean(array2)
        
        std1 = np.std(array1, ddof=1)
        std2 = np.std(array2, ddof=1)
        
        n1 = len(array1)
        n2 = len(array2)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))
        
        if pooled_std == 0:
            return 0.0
        
        cohens_d = (mean1 - mean2) / pooled_std
        
        return cohens_d
    
    def interpret_cohens_d(self, d: float) -> str:
        """
        Interpret Cohen's d effect size.
        
        Args:
            d: Cohen's d value
        
        Returns:
            Interpretation string
        """
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"
    
    def t_test_independent(
        self,
        group1: List[float],
        group2: List[float],
        alternative: str = 'two-sided'
    ) -> SignificanceTestResult:
        """
        Independent samples t-test.
        
        Args:
            group1: first group data
            group2: second group data
            alternative: alternative hypothesis ('two-sided', 'less', 'greater')
        
        Returns:
            Test result
        """
        array1 = np.array(group1)
        array2 = np.array(group2)
        
        # Run t-test
        statistic, p_value = stats.ttest_ind(array1, array2, alternative=alternative)
        
        # Effect size
        cohens_d = self.compute_cohens_d(group1, group2)
        
        # Significance
        is_significant = p_value < self.alpha
        
        # Interpretation
        interpretation = f"p={p_value:.4f}, Cohen's d={cohens_d:.4f} ({self.interpret_cohens_d(cohens_d)})"
        if is_significant:
            interpretation += " -> significant"
        else:
            interpretation += " -> not significant"
        
        return SignificanceTestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            is_significant=is_significant,
            effect_size=float(cohens_d),
            test_name='Independent t-test',
            interpretation=interpretation
        )
    
    def paired_t_test(
        self,
        group1: List[float],
        group2: List[float],
        alternative: str = 'two-sided'
    ) -> SignificanceTestResult:
        """
        Paired samples t-test.
        
        Args:
            group1: first group data
            group2: second group data (must be paired with group1)
            alternative: alternative hypothesis
        
        Returns:
            Test result
        """
        array1 = np.array(group1)
        array2 = np.array(group2)
        
        if len(array1) != len(array2):
            raise ValueError("Paired t-test requires equal-length groups")
        
        # Run paired t-test
        statistic, p_value = stats.ttest_rel(array1, array2, alternative=alternative)
        
        # Effect size (standardized mean difference for paired data)
        differences = array1 - array2
        mean_diff = np.mean(differences)
        std_diff = np.std(differences, ddof=1)
        cohens_d = mean_diff / std_diff if std_diff != 0 else 0.0
        
        # Significance
        is_significant = p_value < self.alpha
        
        # Interpretation
        interpretation = f"p={p_value:.4f}, Cohen's d={cohens_d:.4f} ({self.interpret_cohens_d(cohens_d)})"
        if is_significant:
            interpretation += " -> significant"
        else:
            interpretation += " -> not significant"
        
        return SignificanceTestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            is_significant=is_significant,
            effect_size=float(cohens_d),
            test_name='Paired t-test',
            interpretation=interpretation
        )
    
    def mann_whitney_u_test(
        self,
        group1: List[float],
        group2: List[float],
        alternative: str = 'two-sided'
    ) -> SignificanceTestResult:
        """
        Mann-Whitney U test (non-parametric).
        
        Args:
            group1: first group data
            group2: second group data
            alternative: alternative hypothesis
        
        Returns:
            Test result
        """
        array1 = np.array(group1)
        array2 = np.array(group2)
        
        # Run Mann-Whitney U test
        statistic, p_value = stats.mannwhitneyu(
            array1, array2, 
            alternative=alternative
        )
        
        # Effect size (rank-biserial correlation)
        n1 = len(array1)
        n2 = len(array2)
        r = 1 - (2 * statistic) / (n1 * n2)  # rank-biserial correlation
        
        # Significance
        is_significant = p_value < self.alpha
        
        # Interpretation
        interpretation = f"p={p_value:.4f}, r={r:.4f}"
        if is_significant:
            interpretation += " -> significant"
        else:
            interpretation += " -> not significant"
        
        return SignificanceTestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            is_significant=is_significant,
            effect_size=float(r),
            test_name='Mann-Whitney U test',
            interpretation=interpretation
        )
    
    def compare_layers(
        self,
        layer1_data: List[float],
        layer2_data: List[float],
        layer1_name: str = "Layer1",
        layer2_name: str = "Layer2",
        test_type: str = 'auto'
    ) -> Dict:
        """
        Compare CE distributions of two layers.
        
        Args:
            layer1_data: CE values for layer 1
            layer2_data: CE values for layer 2
            layer1_name: layer 1 name
            layer2_name: layer 2 name
            test_type: test type ('auto', 't-test', 'mann-whitney')
        
        Returns:
            Comparison result dict
        """
        array1 = np.array(layer1_data)
        array2 = np.array(layer2_data)
        
        # Basic statistics
        stats_layer1 = {
            'mean': float(np.mean(array1)),
            'std': float(np.std(array1)),
            'median': float(np.median(array1))
        }
        
        stats_layer2 = {
            'mean': float(np.mean(array2)),
            'std': float(np.std(array2)),
            'median': float(np.median(array2))
        }
        
        # Relative difference
        relative_diff = abs(stats_layer1['mean'] - stats_layer2['mean']) / max(
            abs(stats_layer1['mean']), 
            abs(stats_layer2['mean'])
        ) if max(abs(stats_layer1['mean']), abs(stats_layer2['mean'])) != 0 else 0.0
        
        # Choose test method
        if test_type == 'auto':
            # Heuristic: use t-test for large, approximately normal samples; otherwise Mann-Whitney
            n1, n2 = len(array1), len(array2)
            if n1 > 30 and n2 > 30:
                test_result = self.t_test_independent(layer1_data, layer2_data)
            else:
                test_result = self.mann_whitney_u_test(layer1_data, layer2_data)
        elif test_type == 't-test':
            test_result = self.t_test_independent(layer1_data, layer2_data)
        elif test_type == 'mann-whitney':
            test_result = self.mann_whitney_u_test(layer1_data, layer2_data)
        else:
            raise ValueError(f"Unknown test type: {test_type}")
        
        logger.info(
            f"Comparing {layer1_name} vs {layer2_name}: "
            f"{test_result.interpretation}, relative_diff={relative_diff:.2%}"
        )
        
        return {
            'layer1_name': layer1_name,
            'layer2_name': layer2_name,
            'layer1_stats': stats_layer1,
            'layer2_stats': stats_layer2,
            'relative_difference': relative_diff,
            'significance_test': {
                'test_name': test_result.test_name,
                'statistic': test_result.statistic,
                'p_value': test_result.p_value,
                'is_significant': test_result.is_significant,
                'effect_size': test_result.effect_size,
                'interpretation': test_result.interpretation
            }
        }
    
    def analyze_all_layers(
        self,
        layer_results: Dict[str, List[float]],
        top_k: int = 3
    ) -> Dict:
        """
        Analyze all layers and perform pairwise comparison on top layers.
        
        Args:
            layer_results: {layer_name: [ce_values]}
            top_k: number of top layers to compare
        
        Returns:
            Analysis results
        """
        # Compute abs_mean_ce per layer and sort
        layer_scores = {}
        for layer_name, ce_values in layer_results.items():
            abs_mean = np.mean(np.abs(ce_values))
            layer_scores[layer_name] = abs_mean
        
        # Sort
        sorted_layers = sorted(
            layer_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        top_layers = sorted_layers[:top_k]
        
        logger.info(f"Top {top_k} layers:")
        for i, (layer, score) in enumerate(top_layers, 1):
            logger.info(f"  {i}. {layer}: {score:.6f}")
        
        # Pairwise comparison of top layers
        comparisons = []
        for i in range(len(top_layers)):
            for j in range(i + 1, len(top_layers)):
                layer1_name, _ = top_layers[i]
                layer2_name, _ = top_layers[j]
                
                comparison = self.compare_layers(
                    layer_results[layer1_name],
                    layer_results[layer2_name],
                    layer1_name,
                    layer2_name
                )
                comparisons.append(comparison)
        
        return {
            'top_layers': [
                {'layer_name': name, 'abs_mean_ce': score}
                for name, score in top_layers
            ],
            'pairwise_comparisons': comparisons
        }


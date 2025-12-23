#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistical Analysis Tools (Publication-Grade)

Complete implementation of:
- Bootstrap confidence intervals
- Multiple comparison correction (Bonferroni/FDR)
- Effect size calculation (Cohen's d)
- Statistical significance tests

Design principles:
- Closed-loop: Input validation → Processing → Output → Verification
- Robustness: Error handling, edge cases
- Publication-grade: Rigorous statistics, proper interpretation
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@dataclass
class BootstrapCI:
    """Bootstrap confidence interval result."""
    mean: float
    lower: float
    upper: float
    confidence: float
    n_bootstrap: int


@dataclass
class EffectSize:
    """Effect size result."""
    cohens_d: float
    interpretation: str
    magnitude: str  # "negligible", "small", "medium", "large"


@dataclass
class StatisticalTest:
    """Statistical test result."""
    test_name: str
    statistic: float
    pvalue: float
    significant: bool
    effect_size: Optional[EffectSize] = None


def bootstrap_confidence_interval(
    values: np.ndarray,
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
    method: str = "percentile"
) -> BootstrapCI:
    """
    Compute bootstrap confidence interval.
    
    Args:
        values: Sample values
        confidence: Confidence level (default: 0.95)
        n_bootstrap: Number of bootstrap samples
        method: "percentile" or "bca" (bias-corrected accelerated)
    
    Returns:
        BootstrapCI with mean, lower, upper bounds
    """
    if len(values) == 0:
        return BootstrapCI(
            mean=float("nan"),
            lower=float("nan"),
            upper=float("nan"),
            confidence=confidence,
            n_bootstrap=n_bootstrap
        )
    
    values = np.asarray(values).flatten()
    n = len(values)
    alpha = 1.0 - confidence
    
    if method == "percentile":
        bootstrap_means = []
        for _ in range(n_bootstrap):
            sample = np.random.choice(values, size=n, replace=True)
            bootstrap_means.append(np.mean(sample))
        
        bootstrap_means = np.array(bootstrap_means)
        lower_percentile = (alpha / 2.0) * 100
        upper_percentile = (1.0 - alpha / 2.0) * 100
        
        return BootstrapCI(
            mean=float(np.mean(values)),
            lower=float(np.percentile(bootstrap_means, lower_percentile)),
            upper=float(np.percentile(bootstrap_means, upper_percentile)),
            confidence=confidence,
            n_bootstrap=n_bootstrap
        )
    
    elif method == "bca":
        # Bias-corrected accelerated bootstrap
        # Simplified version - full BCA requires more complex computation
        bootstrap_means = []
        for _ in range(n_bootstrap):
            sample = np.random.choice(values, size=n, replace=True)
            bootstrap_means.append(np.mean(sample))
        
        bootstrap_means = np.array(bootstrap_means)
        original_mean = np.mean(values)
        
        # Bias correction
        num_less = np.sum(bootstrap_means < original_mean)
        bias = stats.norm.ppf(num_less / n_bootstrap)
        
        # Acceleration (simplified)
        jackknife_means = []
        for i in range(n):
            jackknife_sample = np.delete(values, i)
            jackknife_means.append(np.mean(jackknife_sample))
        jackknife_means = np.array(jackknife_means)
        acceleration = np.sum((np.mean(jackknife_means) - jackknife_means) ** 3) / (
            6.0 * (np.sum((np.mean(jackknife_means) - jackknife_means) ** 2)) ** 1.5
        )
        
        # Adjusted percentiles
        z_lower = stats.norm.ppf(alpha / 2.0)
        z_upper = stats.norm.ppf(1.0 - alpha / 2.0)
        
        adj_lower = stats.norm.cdf(bias + (bias + z_lower) / (1.0 - acceleration * (bias + z_lower)))
        adj_upper = stats.norm.cdf(bias + (bias + z_upper) / (1.0 - acceleration * (bias + z_upper)))
        
        return BootstrapCI(
            mean=float(original_mean),
            lower=float(np.percentile(bootstrap_means, adj_lower * 100)),
            upper=float(np.percentile(bootstrap_means, adj_upper * 100)),
            confidence=confidence,
            n_bootstrap=n_bootstrap
        )
    
    else:
        raise ValueError(f"Unknown method: {method}")


def cohens_d(values1: np.ndarray, values2: np.ndarray) -> EffectSize:
    """
    Calculate Cohen's d effect size.
    
    Interpretation:
    - |d| < 0.2: negligible
    - 0.2 <= |d| < 0.5: small
    - 0.5 <= |d| < 0.8: medium
    - |d| >= 0.8: large
    """
    if len(values1) == 0 or len(values2) == 0:
        return EffectSize(
            cohens_d=float("nan"),
            interpretation="Cannot compute (empty samples)",
            magnitude="unknown"
        )
    
    values1 = np.asarray(values1).flatten()
    values2 = np.asarray(values2).flatten()
    
    n1, n2 = len(values1), len(values2)
    mean1, mean2 = np.mean(values1), np.mean(values2)
    var1, var2 = np.var(values1, ddof=1), np.var(values2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return EffectSize(
            cohens_d=float("nan"),
            interpretation="Cannot compute (zero variance)",
            magnitude="unknown"
        )
    
    d = (mean1 - mean2) / pooled_std
    
    abs_d = abs(d)
    if abs_d < 0.2:
        magnitude = "negligible"
    elif abs_d < 0.5:
        magnitude = "small"
    elif abs_d < 0.8:
        magnitude = "medium"
    else:
        magnitude = "large"
    
    direction = "positive" if d > 0 else "negative"
    interpretation = f"{magnitude.title()} effect ({direction}, |d|={abs_d:.3f})"
    
    return EffectSize(
        cohens_d=float(d),
        interpretation=interpretation,
        magnitude=magnitude
    )


def multiple_comparison_correction(
    pvalues: List[float],
    method: str = "bonferroni",
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Apply multiple comparison correction.
    
    Methods:
    - "bonferroni": Bonferroni correction (conservative)
    - "fdr": Benjamini-Hochberg FDR correction (less conservative)
    - "holm": Holm-Bonferroni (step-down)
    """
    pvalues = np.asarray(pvalues)
    n = len(pvalues)
    
    if method == "bonferroni":
        # Bonferroni: p_adjusted = p * n
        p_adjusted = pvalues * n
        p_adjusted = np.clip(p_adjusted, 0, 1)
        significant = p_adjusted < alpha
    
    elif method == "fdr":
        # Benjamini-Hochberg FDR
        sorted_indices = np.argsort(pvalues)
        sorted_p = pvalues[sorted_indices]
        
        p_adjusted = np.zeros_like(pvalues)
        for i, idx in enumerate(sorted_indices):
            rank = i + 1
            p_adjusted[idx] = sorted_p[i] * n / rank
        
        # Ensure monotonicity
        for i in range(len(p_adjusted) - 2, -1, -1):
            if p_adjusted[i] > p_adjusted[i + 1]:
                p_adjusted[i] = p_adjusted[i + 1]
        
        p_adjusted = np.clip(p_adjusted, 0, 1)
        significant = p_adjusted < alpha
    
    elif method == "holm":
        # Holm-Bonferroni (step-down)
        sorted_indices = np.argsort(pvalues)
        sorted_p = pvalues[sorted_indices]
        
        p_adjusted = np.zeros_like(pvalues)
        for i, idx in enumerate(sorted_indices):
            rank = n - i
            p_adjusted[idx] = sorted_p[i] * rank
        
        # Ensure monotonicity (step-down)
        for i in range(len(p_adjusted) - 1):
            if p_adjusted[sorted_indices[i]] > p_adjusted[sorted_indices[i + 1]]:
                p_adjusted[sorted_indices[i]] = p_adjusted[sorted_indices[i + 1]]
        
        p_adjusted = np.clip(p_adjusted, 0, 1)
        significant = p_adjusted < alpha
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return {
        "method": method,
        "alpha": alpha,
        "n_comparisons": n,
        "pvalues_original": pvalues.tolist(),
        "pvalues_adjusted": p_adjusted.tolist(),
        "significant": significant.tolist(),
        "n_significant": int(np.sum(significant)),
    }


def statistical_test(
    values1: np.ndarray,
    values2: np.ndarray,
    test_type: str = "mannwhitney",
    alpha: float = 0.05
) -> StatisticalTest:
    """
    Perform statistical test between two groups.
    
    Test types:
    - "mannwhitney": Mann-Whitney U test (non-parametric)
    - "ttest": Independent t-test (parametric)
    - "welch": Welch's t-test (unequal variances)
    """
    values1 = np.asarray(values1).flatten()
    values2 = np.asarray(values2).flatten()
    
    if len(values1) == 0 or len(values2) == 0:
        return StatisticalTest(
            test_name=test_type,
            statistic=float("nan"),
            pvalue=float("nan"),
            significant=False,
        )
    
    try:
        if test_type == "mannwhitney":
            stat, pval = stats.mannwhitneyu(values1, values2, alternative="two-sided")
        elif test_type == "ttest":
            stat, pval = stats.ttest_ind(values1, values2)
        elif test_type == "welch":
            stat, pval = stats.ttest_ind(values1, values2, equal_var=False)
        else:
            raise ValueError(f"Unknown test type: {test_type}")
        
        # Calculate effect size
        effect = cohens_d(values1, values2)
        
        return StatisticalTest(
            test_name=test_type,
            statistic=float(stat),
            pvalue=float(pval),
            significant=float(pval) < alpha,
            effect_size=effect,
        )
    except Exception as e:
        return StatisticalTest(
            test_name=test_type,
            statistic=float("nan"),
            pvalue=float("nan"),
            significant=False,
        )


def pairwise_comparisons(
    method_results: Dict[str, np.ndarray],
    test_type: str = "mannwhitney",
    correction: Optional[str] = "bonferroni",
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Perform pairwise comparisons between multiple methods.
    
    Args:
        method_results: Dict mapping method names to value arrays
        test_type: Statistical test to use
        correction: Multiple comparison correction method
        alpha: Significance level
    
    Returns:
        Dictionary with pairwise test results and correction
    """
    method_names = list(method_results.keys())
    n_methods = len(method_names)
    
    if n_methods < 2:
        return {"error": "Need at least 2 methods for comparison"}
    
    # Pairwise tests
    pairwise_tests = {}
    pvalues = []
    
    for i in range(n_methods):
        for j in range(i + 1, n_methods):
            m1, m2 = method_names[i], method_names[j]
            test_result = statistical_test(
                method_results[m1],
                method_results[m2],
                test_type=test_type,
                alpha=alpha
            )
            
            pairwise_tests[f"{m1}_vs_{m2}"] = {
                "method1": m1,
                "method2": m2,
                "test": test_result.test_name,
                "statistic": test_result.statistic,
                "pvalue": test_result.pvalue,
                "significant": test_result.significant,
                "effect_size": {
                    "cohens_d": test_result.effect_size.cohens_d if test_result.effect_size else None,
                    "magnitude": test_result.effect_size.magnitude if test_result.effect_size else None,
                    "interpretation": test_result.effect_size.interpretation if test_result.effect_size else None,
                } if test_result.effect_size else None,
            }
            
            pvalues.append(test_result.pvalue)
    
    # Apply multiple comparison correction
    correction_result = None
    if correction and len(pvalues) > 1:
        correction_result = multiple_comparison_correction(
            pvalues,
            method=correction,
            alpha=alpha
        )
    
    return {
        "n_methods": n_methods,
        "n_comparisons": len(pairwise_tests),
        "test_type": test_type,
        "alpha": alpha,
        "pairwise_tests": pairwise_tests,
        "multiple_comparison_correction": correction_result,
    }


if __name__ == "__main__":
    # Example usage
    print("Statistical Analysis Tools - Example Usage")
    
    # Bootstrap CI
    values = np.random.normal(0.5, 0.1, 100)
    ci = bootstrap_confidence_interval(values, confidence=0.95, n_bootstrap=10000)
    print(f"\nBootstrap CI: {ci.mean:.4f} [{ci.lower:.4f}, {ci.upper:.4f}]")
    
    # Effect size
    values1 = np.random.normal(0.5, 0.1, 100)
    values2 = np.random.normal(0.6, 0.1, 100)
    effect = cohens_d(values1, values2)
    print(f"\nEffect Size: d={effect.cohens_d:.4f}, {effect.interpretation}")
    
    # Statistical test
    test = statistical_test(values1, values2, test_type="mannwhitney")
    print(f"\nStatistical Test: {test.test_name}, p={test.pvalue:.4f}, significant={test.significant}")
    
    # Multiple comparison
    pvals = [0.01, 0.02, 0.03, 0.04, 0.05]
    corrected = multiple_comparison_correction(pvals, method="bonferroni")
    print(f"\nMultiple Comparison: {corrected['n_significant']} significant after correction")


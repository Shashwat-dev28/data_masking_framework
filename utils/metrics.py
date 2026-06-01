"""
Data Utility Metrics Module
Quantifies how much statistical information is preserved after masking.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import LabelEncoder


@dataclass
class UtilityReport:
    masker_name: str
    dataset_name: str
    mutual_info_scores: Dict[str, float]       # per-feature MI (vs original)
    chi_square_p_values: Dict[str, float]      # for categorical features
    ks_statistics: Dict[str, float]            # KS test per numeric feature
    correlation_delta: float                   # mean absolute Δ in correlation matrix
    mean_absolute_error: Dict[str, float]      # per-feature MAE
    overall_utility_score: float               # composite [0, 1]

    def to_dict(self) -> dict:
        return {
            "masker": self.masker_name,
            "dataset": self.dataset_name,
            "avg_mutual_info": round(np.mean(list(self.mutual_info_scores.values())), 4),
            "avg_ks_statistic": round(np.mean(list(self.ks_statistics.values()))
                                      if self.ks_statistics else 0.0, 4),
            "correlation_delta": round(self.correlation_delta, 4),
            "overall_utility_score": round(self.overall_utility_score, 4),
        }


def _encode_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode all object/category columns for numeric operations."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        out[col] = le.fit_transform(out[col].astype(str))
    return out.astype(float)


def compute_mutual_information(original: pd.DataFrame,
                               masked: pd.DataFrame,
                               target_col: Optional[str] = None
                               ) -> Dict[str, float]:
    """
    Compute the MI between each feature in `original` and its
    counterpart in `masked` (treating original feature as the 'label').
    Returns a dict {column: MI_score}.
    """
    orig_enc = _encode_dataframe(original)
    mask_enc = _encode_dataframe(masked)
    scores = {}
    for col in orig_enc.columns:
        if col == target_col:
            continue
        y = orig_enc[col].values
        X = mask_enc[col].values.reshape(-1, 1)
        # Use regression MI (continuous) for all encoded features
        mi = mutual_info_regression(X, y, random_state=42)[0]
        scores[col] = float(mi)
    return scores


def compute_chi_square(original: pd.DataFrame,
                       masked: pd.DataFrame) -> Dict[str, float]:
    """
    Chi-square test for each categorical column.
    High p-value → distributions are similar (good utility).
    Returns {col: p_value}.
    """
    cat_cols = original.select_dtypes(include=["object", "category"]).columns
    p_values = {}
    for col in cat_cols:
        orig_counts = original[col].value_counts().sort_index()
        mask_counts = masked[col].value_counts().reindex(orig_counts.index,
                                                         fill_value=0)
        # Add small constant to avoid zero-frequency cells
        _, p = stats.chisquare(mask_counts.values + 1e-9,
                               f_exp=orig_counts.values + 1e-9)
        p_values[col] = float(p)
    return p_values


def compute_ks_statistics(original: pd.DataFrame,
                           masked: pd.DataFrame) -> Dict[str, float]:
    """
    Kolmogorov-Smirnov test statistic for each numeric column.
    Lower D → distributions are closer (better utility).
    """
    num_cols = original.select_dtypes(include=np.number).columns
    ks_stats = {}
    for col in num_cols:
        stat, _ = stats.ks_2samp(original[col].dropna(), masked[col].dropna())
        ks_stats[col] = float(stat)
    return ks_stats


def compute_correlation_delta(original: pd.DataFrame,
                              masked: pd.DataFrame) -> float:
    """
    Mean absolute difference in Pearson correlation matrices.
    Lower → better structural utility preservation.
    """
    orig_enc = _encode_dataframe(original)
    mask_enc = _encode_dataframe(masked)
    corr_orig = orig_enc.corr().fillna(0).values
    corr_mask = mask_enc.corr().fillna(0).values
    return float(np.mean(np.abs(corr_orig - corr_mask)))


def compute_mae_per_feature(original: pd.DataFrame,
                             masked: pd.DataFrame) -> Dict[str, float]:
    """Per-feature mean absolute error (numeric columns only)."""
    orig_enc = _encode_dataframe(original)
    mask_enc = _encode_dataframe(masked)
    mae = {}
    for col in orig_enc.columns:
        mae[col] = float(np.mean(np.abs(orig_enc[col] - mask_enc[col])))
    return mae


def compute_utility_report(original: pd.DataFrame,
                            masked: pd.DataFrame,
                            masker_name: str = "",
                            dataset_name: str = "") -> UtilityReport:
    """
    Full utility analysis pipeline. Returns a UtilityReport.
    """
    mi_scores = compute_mutual_information(original, masked)
    chi_sq    = compute_chi_square(original, masked)
    ks_stats  = compute_ks_statistics(original, masked)
    corr_d    = compute_correlation_delta(original, masked)
    mae       = compute_mae_per_feature(original, masked)

    # --- Composite utility score [0, 1] ---
    # MI component: avg normalised MI (capped at 1)
    avg_mi = np.mean(list(mi_scores.values())) if mi_scores else 0.0
    mi_score = min(avg_mi, 1.0)

    # KS component: 1 - avg KS (closer to 1 → better)
    avg_ks = np.mean(list(ks_stats.values())) if ks_stats else 0.0
    ks_score = 1.0 - min(avg_ks, 1.0)

    # Correlation component: 1 - corr_delta (capped)
    corr_score = 1.0 - min(corr_d, 1.0)

    # Equal weighting
    overall = (mi_score + ks_score + corr_score) / 3.0

    return UtilityReport(
        masker_name=masker_name,
        dataset_name=dataset_name,
        mutual_info_scores=mi_scores,
        chi_square_p_values=chi_sq,
        ks_statistics=ks_stats,
        correlation_delta=corr_d,
        mean_absolute_error=mae,
        overall_utility_score=float(overall),
    )

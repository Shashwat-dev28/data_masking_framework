"""
Data Masking Techniques Module
Implements multiple masking strategies for tabular data.
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Optional, Union
from sklearn.preprocessing import LabelEncoder


class BaseMasker(ABC):
    """Abstract base class for all masking techniques."""

    def __init__(self, name: str):
        self.name = name
        self._fitted = False

    @abstractmethod
    def fit(self, data: pd.DataFrame) -> "BaseMasker":
        pass

    @abstractmethod
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        pass

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.fit(data).transform(data)

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}')"


class NullMasker(BaseMasker):
    """Baseline: no masking applied (identity transform)."""

    def __init__(self):
        super().__init__("No Masking")

    def fit(self, data: pd.DataFrame) -> "NullMasker":
        self._fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        return data.copy()


class RandomNoiseMasker(BaseMasker):
    """
    Adds Gaussian noise to numeric features.
    noise_scale: fraction of std-dev to use as noise std.
    """

    def __init__(self, noise_scale: float = 0.1, seed: int = 42):
        super().__init__(f"Random Noise (σ={noise_scale})")
        self.noise_scale = noise_scale
        self.seed = seed
        self._stds: dict = {}
        self._numeric_cols: list = []

    def fit(self, data: pd.DataFrame) -> "RandomNoiseMasker":
        self._numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
        self._stds = {col: data[col].std() for col in self._numeric_cols}
        self._fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        out = data.copy()
        for col in self._numeric_cols:
            noise = rng.normal(0, self.noise_scale * self._stds[col], size=len(out))
            out[col] = out[col] + noise
        return out


class GeneralizationMasker(BaseMasker):
    """
    Bins numeric features into k equal-width buckets and replaces
    each value with its bucket mid-point.
    """

    def __init__(self, n_bins: int = 5):
        super().__init__(f"Generalization (bins={n_bins})")
        self.n_bins = n_bins
        self._bin_edges: dict = {}
        self._numeric_cols: list = []

    def fit(self, data: pd.DataFrame) -> "GeneralizationMasker":
        self._numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
        for col in self._numeric_cols:
            _, edges = pd.cut(data[col], bins=self.n_bins, retbins=True)
            self._bin_edges[col] = edges
        self._fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        out = data.copy()
        for col in self._numeric_cols:
            edges = self._bin_edges[col]
            edges[0] -= 1e-9  # include the minimum
            indices = np.digitize(out[col], edges) - 1
            indices = np.clip(indices, 0, self.n_bins - 1)
            midpoints = (edges[:-1] + edges[1:]) / 2
            out[col] = midpoints[indices]
        return out


class SuppressionMasker(BaseMasker):
    """
    Randomly suppresses (sets to NaN, then fills with column mean/mode)
    a fraction of cells in each feature column.
    """

    def __init__(self, suppression_rate: float = 0.2, seed: int = 42):
        super().__init__(f"Suppression (rate={suppression_rate})")
        self.suppression_rate = suppression_rate
        self.seed = seed
        self._fill_values: dict = {}

    def fit(self, data: pd.DataFrame) -> "SuppressionMasker":
        for col in data.columns:
            if pd.api.types.is_numeric_dtype(data[col]):
                self._fill_values[col] = data[col].mean()
            else:
                self._fill_values[col] = data[col].mode().iloc[0]
        self._fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        out = data.copy()
        for col in out.columns:
            mask = rng.random(len(out)) < self.suppression_rate
            out.loc[mask, col] = np.nan
            out[col] = out[col].fillna(self._fill_values[col])
        return out


class PseudonymizationMasker(BaseMasker):
    """
    Replaces categorical column values with opaque integer IDs.
    Numeric columns are untouched.
    """

    def __init__(self, seed: int = 42):
        super().__init__("Pseudonymization")
        self.seed = seed
        self._encoders: dict = {}
        self._cat_cols: list = []

    def fit(self, data: pd.DataFrame) -> "PseudonymizationMasker":
        self._cat_cols = data.select_dtypes(exclude=np.number).columns.tolist()
        for col in self._cat_cols:
            le = LabelEncoder()
            le.fit(data[col].astype(str))
            self._encoders[col] = le
        self._fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        out = data.copy()
        for col in self._cat_cols:
            le = self._encoders[col]
            encoded = le.transform(out[col].astype(str))
            # shuffle the mapping to break any ordinal relationship
            perm = rng.permutation(len(le.classes_))
            shuffled = perm[encoded]
            out[col] = shuffled
        return out


class DataSwappingMasker(BaseMasker):
    """
    Randomly swaps values within each column while preserving
    the marginal distribution of each column.
    """

    def __init__(self, swap_fraction: float = 0.3, seed: int = 42):
        super().__init__(f"Data Swapping (frac={swap_fraction})")
        self.swap_fraction = swap_fraction
        self.seed = seed

    def fit(self, data: pd.DataFrame) -> "DataSwappingMasker":
        self._fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        out = data.copy()
        n = len(out)
        n_swap = int(n * self.swap_fraction)
        for col in out.columns:
            idx_a = rng.choice(n, size=n_swap, replace=False)
            idx_b = rng.choice(n, size=n_swap, replace=False)
            vals = out[col].values.copy()
            vals[idx_a], vals[idx_b] = vals[idx_b].copy(), vals[idx_a].copy()
            out[col] = vals
        return out


# Registry for easy access
MASKERS = {
    "none":            NullMasker,
    "noise_low":       lambda: RandomNoiseMasker(noise_scale=0.05),
    "noise_high":      lambda: RandomNoiseMasker(noise_scale=0.3),
    "generalization":  lambda: GeneralizationMasker(n_bins=5),
    "suppression":     lambda: SuppressionMasker(suppression_rate=0.2),
    "pseudonymization": PseudonymizationMasker,
    "swapping":        lambda: DataSwappingMasker(swap_fraction=0.3),
}


def get_masker(name: str) -> BaseMasker:
    if name not in MASKERS:
        raise ValueError(f"Unknown masker '{name}'. Available: {list(MASKERS.keys())}")
    factory = MASKERS[name]
    return factory() if callable(factory) else factory

# Data Masking Impact Evaluation Framework

A Python framework for rigorously evaluating the effect of privacy-preserving
data masking techniques on machine learning model performance and data utility.

---

## Architecture

```
masking_framework/
├── core/
│   └── masking.py          # 6 masking strategies (+ null baseline)
├── models/
│   └── classifiers.py      # LR, Random Forest, SVM with unified API
├── utils/
│   ├── datasets.py         # 4 benchmark datasets (Iris, Breast Cancer, Wine, Synthetic)
│   └── metrics.py          # MI, Chi-Square, KS, correlation-delta utility metrics
├── experiments/
│   └── runner.py           # Automated multi-run experiment orchestrator
├── reports/
│   └── visualizer.py       # 5 publication-quality plots + CSV export
└── main.py                 # CLI entry-point
```

---

## Masking Techniques

| Name | Description | Key Parameter |
|------|-------------|---------------|
| **No Masking** | Baseline – identity transform | — |
| **Random Noise (low)** | Gaussian noise added to numeric features | σ = 5% of std-dev |
| **Random Noise (high)** | Same, but higher perturbation | σ = 30% of std-dev |
| **Generalization** | Bins numeric values into equal-width buckets, replaces with midpoint | 5 bins |
| **Suppression** | Randomly sets cells to NaN, then imputes with column mean/mode | 20% rate |
| **Pseudonymization** | Shuffled integer mapping for categorical columns | — |
| **Data Swapping** | Randomly swaps values within each column (preserves marginals) | 30% fraction |

---

## Models

- **Logistic Regression** — with `StandardScaler` preprocessing
- **Random Forest** — 100 estimators, no depth limit
- **SVM (RBF kernel)** — with `StandardScaler` preprocessing; probability estimates enabled

---

## Utility Metrics

| Metric | What it Measures |
|--------|-----------------|
| **Mutual Information** | Information shared between original and masked feature distributions |
| **Chi-Square p-value** | Whether masked categorical distributions differ significantly from originals |
| **KS Statistic** | Maximum distance between original and masked CDFs (numeric features) |
| **Correlation Δ** | Mean absolute change in the pairwise Pearson correlation matrix |
| **Overall Utility Score** | Composite score [0–1] combining MI, KS, and correlation components |

---

## Usage

```bash
# Full experiment (4 datasets × 7 maskers × 3 models = 84 combos, 3 runs each)
python main.py

# Quick demo (~2 s)
python main.py --quick

# Specific dataset and maskers
python main.py --dataset iris wine --masker none noise_low generalization

# Custom output directory
python main.py --output my_results

# More repeated runs for stability
python main.py --runs 5
```

---

## Outputs

| File | Content |
|------|---------|
| `1_accuracy_heatmap.png` | Heatmap of accuracy by masker × model |
| `2_performance_degradation.png` | Line chart: Δ accuracy vs. no-masking baseline |
| `3_utility_vs_performance.png` | Scatter: data utility score vs. model accuracy |
| `4_per_dataset_f1.png` | Grouped bar chart: F1 per dataset for each masker |
| `5_utility_breakdown.png` | Utility component breakdown (MI, KS, composite) |
| `summary_table.csv` | Full results table (tidy format) |
| `raw_results.json` | Raw per-run results for reproducibility |

---

## Key Findings (Full Run)

| Masking Technique | Avg Accuracy | Utility Score | Verdict |
|-------------------|:---:|:---:|---------|
| No Masking | 0.946 | 1.000 | Baseline |
| Pseudonymization | 0.946 | 1.000 | No impact on numeric models |
| Random Noise (σ=0.05) | 0.934 | 0.986 | Negligible degradation |
| Random Noise (σ=0.3) | 0.897 | 0.966 | Moderate degradation |
| Suppression (20%) | 0.888 | 0.934 | Moderate; RF most robust |
| Generalization (5 bins) | 0.900 | 0.889 | Hurts LR most |
| Data Swapping (30%) | 0.689 | 0.899 | Severe degradation |

---

## Extending the Framework

### Add a custom masker
```python
from core.masking import BaseMasker
import pandas as pd

class MyMasker(BaseMasker):
    def __init__(self):
        super().__init__("My Custom Masker")

    def fit(self, data: pd.DataFrame) -> "MyMasker":
        # learn parameters from training data
        self._fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        out = data.copy()
        # apply your masking logic
        return out
```

### Add a custom model
```python
from models.classifiers import ModelWrapper
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

def build_knn(k=5) -> ModelWrapper:
    pipeline = Pipeline([("clf", KNeighborsClassifier(n_neighbors=k))])
    return ModelWrapper("KNN", pipeline)
```

### Run with custom components
```python
from experiments.runner import ExperimentRunner, ExperimentConfig

cfg = ExperimentConfig(
    masker_names=["none", "noise_low"],
    models=[build_knn()],
    n_runs=5,
)
result = ExperimentRunner(cfg).run()
print(result.eval_df())
```

---

## Dependencies

```
scikit-learn >= 1.4
scipy >= 1.12
numpy >= 1.26
pandas >= 2.2
matplotlib >= 3.8
seaborn >= 0.13
```

Install: `pip install scikit-learn scipy numpy pandas matplotlib seaborn`

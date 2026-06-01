"""
Experiment Runner
Orchestrates the full evaluation pipeline across datasets, maskers, and models.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import numpy as np
import pandas as pd
from copy import deepcopy

from core.masking import BaseMasker, get_masker, MASKERS
from models.classifiers import ModelWrapper, EvaluationResult, get_default_models
from utils.datasets import Dataset, get_all_datasets
from utils.metrics import compute_utility_report, UtilityReport

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    masker_names: List[str] = field(
        default_factory=lambda: list(MASKERS.keys()))
    datasets: Optional[List[Dataset]] = None   # None → use all built-in
    models: Optional[List[ModelWrapper]] = None  # None → use defaults
    n_runs: int = 3                             # repeated runs for stability
    test_size: float = 0.25
    seed: int = 42


@dataclass
class ExperimentResult:
    eval_results:    List[Dict]
    utility_reports: List[Dict]
    run_time_sec:    float
    config:          ExperimentConfig

    def eval_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.eval_results)

    def utility_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.utility_reports)


class ExperimentRunner:
    """
    End-to-end experiment orchestrator.

    Usage
    -----
    runner = ExperimentRunner(config)
    result = runner.run()
    print(result.eval_df())
    """

    def __init__(self, config: Optional[ExperimentConfig] = None):
        self.config = config or ExperimentConfig()

    def run(self) -> ExperimentResult:
        cfg = self.config
        datasets  = cfg.datasets if cfg.datasets else get_all_datasets()
        models    = cfg.models   if cfg.models   else get_default_models()

        all_evals   : List[Dict] = []
        all_utility : List[Dict] = []

        t0 = time.time()
        total = len(datasets) * len(cfg.masker_names) * len(models)
        done  = 0

        log.info("=" * 60)
        log.info(f"Starting experiment: {len(datasets)} datasets × "
                 f"{len(cfg.masker_names)} maskers × {len(models)} models = "
                 f"{total} combos")
        log.info("=" * 60)

        for ds in datasets:
            log.info(f"\n📂 Dataset: {ds.name}  [{ds.description}]")

            for masker_name in cfg.masker_names:
                masker = get_masker(masker_name)
                log.info(f"  🔒 Masker: {masker.name}")

                # Fit masker on training data only
                masker.fit(ds.X_train)
                X_train_masked = masker.transform(ds.X_train)
                X_test_masked  = masker.transform(ds.X_test)

                # ---- Utility analysis (train split only) ----
                utility = compute_utility_report(
                    original=ds.X_train,
                    masked=X_train_masked,
                    masker_name=masker.name,
                    dataset_name=ds.name,
                )
                all_utility.append(utility.to_dict())

                # ---- Model evaluation ----
                for model_template in models:
                    # Deep-copy so each run gets a fresh unfitted model
                    model = deepcopy(model_template)

                    run_accs: List[float] = []
                    run_f1s:  List[float] = []
                    final_result: Optional[EvaluationResult] = None

                    for run_idx in range(cfg.n_runs):
                        # Re-seed masker for noise-based maskers
                        run_masker = get_masker(masker_name)
                        run_masker.seed = cfg.seed + run_idx \
                            if hasattr(run_masker, "seed") else None
                        run_masker.fit(ds.X_train)
                        Xtr = run_masker.transform(ds.X_train)
                        Xte = run_masker.transform(ds.X_test)

                        m = deepcopy(model_template)
                        m.fit(Xtr, ds.y_train)
                        res = m.evaluate(
                            Xte, ds.y_test,
                            masker_name=masker.name,
                            dataset_name=ds.name,
                        )
                        run_accs.append(res.accuracy)
                        run_f1s.append(res.f1)
                        final_result = res

                    # Average over runs
                    avg = final_result.to_dict()
                    avg["accuracy"] = round(float(np.mean(run_accs)), 4)
                    avg["f1"]       = round(float(np.mean(run_f1s)),  4)
                    avg["accuracy_std"] = round(float(np.std(run_accs)), 4)
                    avg["f1_std"]       = round(float(np.std(run_f1s)),  4)

                    all_evals.append(avg)
                    done += 1

                    log.info(f"    ✔ [{done:>3}/{total}] {model.name:22s} "
                             f"acc={avg['accuracy']:.4f} ± {avg['accuracy_std']:.4f}  "
                             f"f1={avg['f1']:.4f}")

        elapsed = time.time() - t0
        log.info(f"\n{'='*60}")
        log.info(f"Experiment complete in {elapsed:.1f}s")
        log.info(f"{'='*60}")

        return ExperimentResult(
            eval_results=all_evals,
            utility_reports=all_utility,
            run_time_sec=elapsed,
            config=cfg,
        )

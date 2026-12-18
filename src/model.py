"""Isolation Forest training, threshold calibration, and persistence module.

Why no `StandardScaler` / `MinMaxScaler` is used:
- Isolation Trees partition feature space by uniformly sampling a cut-point between the
  node's `[min, max]` along a randomly selected column. Monotonic affine transformations
  (`a * x + b`) preserve split probabilities and path lengths `h(x)` identically.
- Training is performed EXCLUSIVELY on `normalTrafficTraining.txt` (semi-supervised
  novelty detection setup) so no test distribution leaks into tree splits or thresholds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve

from src.features import FEATURE_COLUMNS, HTTPFeatureExtractor
from src.parser import HTTPRequestRecord


@dataclass(slots=True)
class ModelConfig:
    """Hyperparameters for Isolation Forest training and threshold calibration."""

    n_estimators: int = 200
    max_samples: int | float | str = 2048
    contamination: float = 0.05
    random_state: int = 42
    n_jobs: int = -1
    url_decode_passes: int = 3
    window_seconds: float = 10.0
    val_fraction: float = 0.15


class HTTPAnomalyDetector:
    """End-to-end Isolation Forest detector bundling feature extractor, forest, and threshold.

    Convention on scores and predictions:
    - `anomaly_score(X)` returns `-model.decision_function(X)` so **higher values mean MORE
      anomalous** (easier for analysts and alert logs to interpret).
    - An event is flagged as an anomaly (`-1` in sklearn convention, `1` in binary alert label)
      whenever `anomaly_score >= self.threshold`.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self.extractor = HTTPFeatureExtractor(
            url_decode_passes=self.config.url_decode_passes,
            window_seconds=self.config.window_seconds,
        )
        self.forest: IsolationForest | None = None
        self.threshold: float = 0.0
        self.train_summary: dict[str, float | int] = {}

    def fit_on_normal_records(
        self,
        normal_records: Sequence[HTTPRequestRecord],
        calibrate_on_holdout: bool = True,
    ) -> dict[str, float | int]:
        """Train feature extractor and Isolation Forest strictly on normal HTTP traffic.

        Threshold Optimization without Data Leakage:
        - When `calibrate_on_holdout=True`, holds out `val_fraction` (default 15%) of
          `normalTrafficTraining.txt` using a fixed random permutation, fits the feature
          statistics and Isolation Forest on the remaining 85% normal subset, chooses the
          anomaly-score quantile matching `target_fpr = contamination` on the unseen 15%
          normal holdout, and then refits on 100% of normal training records while adjusting
          the calibrated quantile consistently. This prevents underestimating unseen-normal
          variance (a common cause of high False Positive Rates) without ever touching test files.
        """
        n_total = len(normal_records)
        if n_total < 20:
            raise ValueError(f"Eğitim için yeterli normal kayıt yok ({n_total} < 20).")

        cfg = self.config
        if not (0.0 < float(cfg.contamination) <= 0.5):
            raise ValueError("contamination (0.0, 0.5] aralığında olmalıdır.")

        target_fpr = float(cfg.contamination)

        holdout_gap = 0.0
        if calibrate_on_holdout and n_total >= 200 and 0.05 <= cfg.val_fraction <= 0.3:
            rng = np.random.default_rng(cfg.random_state)
            indices = rng.permutation(n_total)
            n_val = int(n_total * cfg.val_fraction)
            val_idx = set(indices[:n_val].tolist())

            sub_train = [rec for i, rec in enumerate(normal_records) if i not in val_idx]
            sub_val = [rec for i, rec in enumerate(normal_records) if i in val_idx]

            temp_ext = HTTPFeatureExtractor(
                url_decode_passes=cfg.url_decode_passes,
                window_seconds=cfg.window_seconds,
            )
            X_sub_tr = temp_ext.fit_transform(sub_train, use_window_tracker=True)
            X_sub_val = temp_ext.transform(sub_val, use_window_tracker=True)

            eff_max_samples = (
                min(cfg.max_samples, len(X_sub_tr))
                if isinstance(cfg.max_samples, int)
                else cfg.max_samples
            )
            temp_forest = IsolationForest(
                n_estimators=cfg.n_estimators,
                max_samples=eff_max_samples,
                contamination=target_fpr,
                random_state=cfg.random_state,
                n_jobs=cfg.n_jobs,
            )
            temp_forest.fit(X_sub_tr)

            sub_tr_scores = -temp_forest.decision_function(X_sub_tr)
            sub_val_scores = -temp_forest.decision_function(X_sub_val)
            q_level = 100.0 * (1.0 - target_fpr)
            holdout_gap = max(
                0.0,
                float(np.percentile(sub_val_scores, q_level) - np.percentile(sub_tr_scores, q_level)),
            )

        # Final fit on 100% of normalTrafficTraining.txt
        X_train = self.extractor.fit_transform(normal_records, use_window_tracker=True)
        final_max_samples = (
            min(cfg.max_samples, len(X_train))
            if isinstance(cfg.max_samples, int)
            else cfg.max_samples
        )
        self.forest = IsolationForest(
            n_estimators=cfg.n_estimators,
            max_samples=final_max_samples,
            contamination=target_fpr,
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )
        self.forest.fit(X_train)

        train_anom_scores = -self.forest.decision_function(X_train)
        base_q = float(np.percentile(train_anom_scores, 100.0 * (1.0 - target_fpr)))
        self.threshold = base_q + holdout_gap

        self.train_summary = {
            "n_train_records": n_total,
            "n_features": len(FEATURE_COLUMNS),
            "n_estimators": cfg.n_estimators,
            "max_samples": int(final_max_samples) if isinstance(final_max_samples, int) else -1,
            "target_contamination": target_fpr,
            "calibrated_threshold": float(self.threshold),
            "holdout_margin": float(holdout_gap),
            "train_score_mean": float(np.mean(train_anom_scores)),
            "train_score_p95": float(np.percentile(train_anom_scores, 95.0)),
            "train_score_p99": float(np.percentile(train_anom_scores, 99.0)),
        }
        return dict(self.train_summary)

    def anomaly_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Compute continuous anomaly scores where higher values denote stronger anomalies."""
        if self.forest is None:
            raise RuntimeError("Model henüz eğitilmedi veya yüklenmedi.")
        return -self.forest.decision_function(X[FEATURE_COLUMNS])

    def predict_sklearn(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """Predict in scikit-learn IsolationForest convention: `1` = normal, `-1` = anomaly."""
        scores = self.anomaly_scores(X)
        active_th = self.threshold if threshold is None else threshold
        return np.where(scores >= active_th, -1, 1)

    def predict_binary_anomaly(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """Predict binary labels for IDS evaluation: `0` = normal, `1` = anomaly/attack."""
        scores = self.anomaly_scores(X)
        active_th = self.threshold if threshold is None else threshold
        return (scores >= active_th).astype(np.int32)

    @staticmethod
    def find_optimal_f1_threshold(
        y_true: np.ndarray,
        anom_scores: np.ndarray,
        max_fpr: float | None = None,
    ) -> dict[str, float]:
        """Compute the F1-maximizing threshold on a labeled validation slice (analysis helper).

        Note: Never invoked automatically during `fit_on_normal_records` so test labels
        remain strictly untouched. Useful in post-hoc threshold sensitivity analysis.
        """
        precisions, recalls, thresholds = precision_recall_curve(y_true, anom_scores)
        # precision_recall_curve appends precision=1, recall=0 at index -1 without a threshold
        p = precisions[:-1]
        r = recalls[:-1]
        denom = np.maximum(p + r, 1e-12)
        f1s = 2.0 * p * r / denom

        if max_fpr is not None:
            neg_scores = anom_scores[y_true == 0]
            if len(neg_scores) > 0:
                min_allowed_th = float(np.percentile(neg_scores, 100.0 * (1.0 - max_fpr)))
                valid_mask = thresholds >= min_allowed_th
                if np.any(valid_mask):
                    f1s = np.where(valid_mask, f1s, -1.0)

        best_idx = int(np.argmax(f1s))
        return {
            "optimal_threshold": float(thresholds[best_idx]),
            "best_f1": float(f1s[best_idx]),
            "precision_at_best": float(p[best_idx]),
            "recall_at_best": float(r[best_idx]),
        }

    def save(self, model_path: str | Path) -> Path:
        """Persist trained detector, feature extractor statistics, and calibrated threshold."""
        if self.forest is None or not self.extractor.is_fitted:
            raise RuntimeError("Kaydedilecek eğitilmiş bir model bulunamadı.")
        target = Path(model_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0.0",
            "config": asdict(self.config),
            "feature_columns": FEATURE_COLUMNS,
            "extractor": self.extractor,
            "forest": self.forest,
            "threshold": self.threshold,
            "train_summary": self.train_summary,
        }
        joblib.dump(payload, target, compress=3)
        return target

    @classmethod
    def load(cls, model_path: str | Path) -> HTTPAnomalyDetector:
        """Load a persisted `HTTPAnomalyDetector` bundle from disk."""
        source = Path(model_path)
        if not source.exists():
            raise FileNotFoundError(f"Model dosyası bulunamadı: {source}")
        payload = joblib.load(source)
        cfg = ModelConfig(**payload["config"])
        detector = cls(config=cfg)
        detector.extractor = payload["extractor"]
        detector.forest = payload["forest"]
        detector.threshold = float(payload["threshold"])
        detector.train_summary = dict(payload.get("train_summary", {}))
        return detector

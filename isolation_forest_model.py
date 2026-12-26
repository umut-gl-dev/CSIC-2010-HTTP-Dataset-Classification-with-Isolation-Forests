from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest


def _to_dataframe(features) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        return features
    return pd.DataFrame(features)


def build_isolation_forest(
    n_estimators: int = 300,  # karar ağacı sayısı
    max_samples: str | int | float = 16384,  # her ağacın eğitimi için kullanılacak örnek sayısı
    max_features: int | float = 0.25,  # her ağaçta kullanılacak özellik oranı
    contamination: str | float = 0.24,  # veri içerisinde beklenen anomali oranı
    random_state: int = 123,  # rastgele bölmeler için seed
    n_jobs: int = -1,  # işlem için mevcut tüm CPU çekirdeklerini kullan
) -> IsolationForest:
    """Create a scikit-learn IsolationForest model with given hyperparameters."""
    return IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        max_features=max_features,
        contamination=contamination,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def train_isolation_forest(
    features: list[dict] | pd.DataFrame,
    **model_kwargs,
) -> IsolationForest:
    """Train an IsolationForest model on extracted HTTP features."""
    df = _to_dataframe(features)
    if df.empty:
        raise ValueError("features must not be empty")

    model = build_isolation_forest(**model_kwargs)
    model.fit(df)
    return model


def predict_anomalies(
    model: IsolationForest,
    features: list[dict] | pd.DataFrame,
):
    """Predict labels (1: normal, -1: anomaly) and anomaly scores."""
    df = _to_dataframe(features)
    if df.empty:
        raise ValueError("features must not be empty")

    predictions = model.predict(df)
    scores = model.decision_function(df)
    return predictions, scores


def save_model(
    model: IsolationForest,
    path: str | Path = "models/isolation_forest.joblib",
    context: dict | None = None,
) -> Path:
    """Eğitilmiş IsolationForest modelini ve bağlamsal referansı joblib ile kaydeder."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "context": context}, target)
    return target


def load_model(
    path: str | Path = "models/isolation_forest.joblib",
) -> dict:
    """Kaydedilmiş model ve bağlamsal referans sözlüğünü yükler."""
    return joblib.load(Path(path))

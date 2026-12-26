from pathlib import Path

import joblib

from extract_http_features import extract_http_features, fit_context_reference
from http_request_parser import parse_http_request
from isolation_forest_model import train_isolation_forest

DEFAULT_MODEL_PATH = Path("model") / "isolation_forest_bundle.joblib"
DEFAULT_TRAIN_DATA_PATH = Path("data") / "normalTrafficTraining.txt"


def train_and_save_bundle(
    train_data_path: str | Path = DEFAULT_TRAIN_DATA_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict:
    """Normal eğitim verisiyle modeli ve bağlamsal referansı eğitip diske kaydeder."""
    train_requests = parse_http_request(str(train_data_path))
    context = fit_context_reference(train_requests)
    train_features = extract_http_features(train_requests, context=context)
    model = train_isolation_forest(train_features)

    bundle = {
        "model": model,
        "context": context,
        "feature_names": list(train_features[0].keys()),
    }
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load_or_train_bundle(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    train_data_path: str | Path = DEFAULT_TRAIN_DATA_PATH,
) -> dict:
    """Kayıtlı model paketi varsa yükler, yoksa eğitip kaydeder."""
    path = Path(model_path)
    if path.exists():
        return joblib.load(path)
    return train_and_save_bundle(train_data_path=train_data_path, model_path=path)

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from http_request_parser import parse_http_request
from extract_http_features import extract_http_features, fit_context_reference
from isolation_forest_model import (
    train_isolation_forest,
    predict_anomalies,
    save_model,
)
from rule_detector import predict_rule_anomalies


def _print_metrics(title: str, y_true_binary, y_pred_binary, scores):
    tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred_binary).ravel()
    print(f"\n--- {title} ---")
    print("accuracy: ", accuracy_score(y_true_binary, y_pred_binary))
    print("f1:       ", f1_score(y_true_binary, y_pred_binary, zero_division=0))
    print("precision:", precision_score(y_true_binary, y_pred_binary, zero_division=0))
    print("recall:   ", recall_score(y_true_binary, y_pred_binary, zero_division=0))
    print("roc_auc:  ", roc_auc_score(y_true_binary, scores))
    print(f"matrix:   TN={tn}, FP={fp}, FN={fn}, TP={tp}")


def main():
    train_requests = parse_http_request('data/normalTrafficTraining.txt')
    normal_test_requests = parse_http_request('data/normalTrafficTest.txt')
    anomalous_test_requests = parse_http_request('data/anomalousTrafficTest.txt')

    # Bağlamsal referans yalnızca normal eğitim verisinden öğrenilir (veri sızıntısı yok)
    context = fit_context_reference(train_requests)

    train_features = extract_http_features(train_requests, context=context)
    normal_test_features = extract_http_features(normal_test_requests, context=context)
    anomalous_test_features = extract_http_features(anomalous_test_requests, context=context)

    model = train_isolation_forest(train_features)
    saved_path = save_model(model, "models/isolation_forest.joblib", context=context)
    print(f"Model kaydedildi: {saved_path}")

    normal_predictions, normal_scores = predict_anomalies(
        model, normal_test_features
    )
    anomalous_predictions, anomalous_scores = predict_anomalies(
        model, anomalous_test_features
    )

    # Kural tabanlı katman (normal trafikte hiç görülmeyen kesin saldırı sinyalleri)
    normal_rule_preds, normal_rule_counts = predict_rule_anomalies(normal_test_requests)
    anomalous_rule_preds, anomalous_rule_counts = predict_rule_anomalies(anomalous_test_requests)

    y_true = np.concatenate(
        [
            np.ones(len(normal_predictions), dtype=int),
            -np.ones(len(anomalous_predictions), dtype=int)
        ]
    )
    y_prediction = np.concatenate([normal_predictions, anomalous_predictions])
    rule_prediction = np.concatenate([normal_rule_preds, anomalous_rule_preds])
    all_scores = np.concatenate([normal_scores, anomalous_scores])

    y_true_binary = (y_true == -1).astype(int)
    y_prediction_binary = (y_prediction == -1).astype(int)
    rule_flagged_binary = (rule_prediction == -1).astype(int)
    anomaly_scores = -all_scores

    # Hibrit karar: model VEYA kural katmanı anomali derse anomali olarak işaretle
    hybrid_prediction_binary = np.logical_or(
        y_prediction_binary, rule_flagged_binary
    ).astype(int)

    # Kural yakaladığı isteklerin anomali skorunu en yüksek model skorunun üstüne taşı
    hybrid_scores = anomaly_scores.copy()
    max_score = float(anomaly_scores.max())
    hybrid_scores[rule_flagged_binary == 1] = max_score + 1.0

    _print_metrics("Isolation Forest", y_true_binary, y_prediction_binary, anomaly_scores)
    _print_metrics("Hibrit (IF + Kurallar)", y_true_binary, hybrid_prediction_binary, hybrid_scores)

    print("\n--- Kural Tetiklenme Sayıları ---")
    print("normal_test:   ", normal_rule_counts)
    print("anomalous_test:", anomalous_rule_counts)

    return

if __name__ == '__main__':
    main()
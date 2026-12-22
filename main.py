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
from extract_http_features import extract_http_features
from isolation_forest_model import (
    train_isolation_forest,
    predict_anomalies
)

def main():
    train_requests = parse_http_request('data/normalTrafficTraining.txt')
    normal_test_requests = parse_http_request('data/normalTrafficTest.txt')
    anomalous_test_requests = parse_http_request('data/anomalousTrafficTest.txt')

    train_features = extract_http_features(train_requests)
    normal_test_features = extract_http_features(normal_test_requests)
    anomalous_test_features = extract_http_features(anomalous_test_requests)

    model = train_isolation_forest(train_features)

    normal_predictions, normal_scores = predict_anomalies(
        model, normal_test_features
    )
    anomalous_predictions, anomalous_scores = predict_anomalies(
        model, anomalous_test_features
    )

    y_true = np.concatenate(
        [
            np.ones(len(normal_predictions), dtype=int),
            -np.ones(len(anomalous_predictions), dtype=int)
        ]
    )
    y_prediction =np.concatenate([normal_predictions, anomalous_predictions])
    all_scores = np.concatenate([normal_scores, anomalous_scores])

    y_true_binary = (y_true == -1).astype(int)
    y_prediction_binary = (y_prediction == -1).astype(int)
    anomaly_scores = -all_scores

    tn, fp, fn, tp =confusion_matrix(y_true_binary, y_prediction_binary).ravel()

    accuracy = accuracy_score(y_true_binary, y_prediction_binary)
    f1 = f1_score(y_true_binary, y_prediction_binary, zero_division=0)
    precision = precision_score(y_true_binary, y_prediction_binary, zero_division=0)
    recall = recall_score(y_true_binary, y_prediction_binary, zero_division=0)
    roc_auc = roc_auc_score(y_true_binary, anomaly_scores)

    print("accuracy: ", accuracy)
    print("f1: ", f1)
    print("precision: ", precision)
    print("recall: ", recall)
    print("roc_auc: ", roc_auc)

    return

if __name__ == '__main__':
    main()
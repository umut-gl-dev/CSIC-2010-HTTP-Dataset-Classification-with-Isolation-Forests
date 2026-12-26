import argparse
import json
from collections import defaultdict
from urllib.parse import parse_qs

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from extract_http_features import extract_http_features
from isolation_forest_model import predict_anomalies
from log_db import DEFAULT_DB_PATH, fetch_logs
from model_store import DEFAULT_MODEL_PATH, load_or_train_bundle
from rule_detector import check_request_rules


def log_row_to_request_dict(row: dict) -> dict:
    """SQLite erişim log satırını öznitelik çıkarımına uygun sözlüğe dönüştürür."""
    query = row.get("query") or ""
    body = row.get("body") or ""
    headers = json.loads(row.get("headers_json") or "{}")
    query_params = parse_qs(query, keep_blank_values=True)
    body_params = parse_qs(body, keep_blank_values=True)
    all_params = {**query_params, **body_params}

    header_lines = [f"{k}: {v}" for k, v in headers.items()]
    raw_request = f"{row['method']} {row['url']} {row.get('protocol') or 'HTTP/1.1'}\n" + "\n".join(header_lines)
    if body:
        raw_request += f"\n\n{body}"

    return {
        "method": row["method"],
        "url": row["url"],
        "path": row["path"],
        "query": query,
        "protocol": row.get("protocol") or "HTTP/1.1",
        "host": headers.get("Host"),
        "user_agent": headers.get("User-Agent"),
        "cookie": headers.get("Cookie"),
        "content_type": row.get("content_type"),
        "content_length": row.get("content_length"),
        "header_count": int(row.get("header_count") or len(headers)),
        "body": body,
        "body_length": int(row.get("body_length") or len(body)),
        "query_params": query_params,
        "body_params": body_params,
        "all_params": all_params,
        "parameter_count": len(query_params) + len(body_params),
        "raw_request": raw_request,
    }


def _compute_metrics(title: str, y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    roc_auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.0
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    print(f"\n--- {title} ---")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-Score : {metrics['f1']:.4f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"Matrix   : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    return metrics


def evaluate_from_db(
    db_path=DEFAULT_DB_PATH,
    model_path=DEFAULT_MODEL_PATH,
) -> dict:
    rows = fetch_logs(only_labeled=True, db_path=db_path)
    if not rows:
        raise ValueError(f"Veritabaninda etiketli log bulunamadi: {db_path}")

    bundle = load_or_train_bundle(model_path=model_path)
    requests_list = [log_row_to_request_dict(r) for r in rows]

    # Log kayıtlarından öznitelik çıkarımı ve yeniden doğrulama
    features = extract_http_features(requests_list, context=bundle["context"])
    if_preds, if_scores = predict_anomalies(bundle["model"], features)
    rule_flags = np.array([1 if check_request_rules(r) else 0 for r in requests_list], dtype=int)

    y_true = np.array([int(r["true_label"]) for r in rows], dtype=int)
    if_pred_bin = (if_preds == -1).astype(int)
    hybrid_pred_bin = np.logical_or(if_pred_bin, rule_flags).astype(int)

    anomaly_scores = -if_scores
    hybrid_scores = anomaly_scores.copy()
    hybrid_scores[rule_flags == 1] = float(anomaly_scores.max()) + 1.0

    print(f"SQLite log sayisi (etiketli): {len(rows)}")
    if_metrics = _compute_metrics("Isolation Forest (SQLite Loglarindan)", y_true, if_pred_bin, anomaly_scores)
    hybrid_metrics = _compute_metrics("Hibrit: IF + Kurallar (SQLite Loglarindan)", y_true, hybrid_pred_bin, hybrid_scores)

    by_scenario: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0, "detected_anomaly": 0})
    for row, pred in zip(rows, hybrid_pred_bin):
        sc = row.get("scenario") or "unknown"
        by_scenario[sc]["total"] += 1
        if int(pred) == int(row["true_label"]):
            by_scenario[sc]["correct"] += 1
        if int(pred) == 1:
            by_scenario[sc]["detected_anomaly"] += 1

    print("\n--- Senaryo Bazli Tespit Oranlari (Hibrit) ---")
    for sc, stats in by_scenario.items():
        acc_sc = stats["correct"] / stats["total"] if stats["total"] else 0.0
        print(
            f"{sc:14s}: toplam={stats['total']:2d}, "
            f"dogru={stats['correct']:2d} (%{acc_sc * 100:.1f}), "
            f"anomali_etiketlenen={stats['detected_anomaly']:2d}"
        )

    return {
        "total_logs": len(rows),
        "isolation_forest": if_metrics,
        "hybrid": hybrid_metrics,
        "by_scenario": dict(by_scenario),
    }


def main():
    parser = argparse.ArgumentParser(description="SQLite erisim loglarindan performans raporu")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()
    evaluate_from_db(db_path=args.db, model_path=args.model)


if __name__ == "__main__":
    main()

# Proje Mimarisi — UML Diyagramları

## 1. Bileşen ve Veri Akış Diyagramı

```mermaid
flowchart TD
    subgraph Veri["Veri Katmanı (data/)"]
        TR["normalTrafficTraining.txt"]
        NT["normalTrafficTest.txt"]
        AT["anomalousTrafficTest.txt"]
    end

    subgraph Parser["http_request_parser.py"]
        P["parse_http_request(file_path)"]
    end

    subgraph Features["extract_http_features.py"]
        FIT["fit_context_reference(train_requests)"]
        EXT["extract_http_features(requests, context)"]
    end

    subgraph Model["isolation_forest_model.py"]
        BUILD["build_isolation_forest(...)"]
        TRAIN["train_isolation_forest(train_features)"]
        PRED["predict_anomalies(model, test_features)"]
    end

    subgraph Rules["rule_detector.py"]
        RCHECK["check_request_rules(request)"]
        RPRED["predict_rule_anomalies(requests)"]
    end

    subgraph Entry["main.py (Hibrit Karar & Değerlendirme)"]
        HYB["Hibrit Birleştirme (IF OR Kurallar)"]
        MET["_print_metrics(...)"]
    end

    TR --> P
    NT --> P
    AT --> P

    P -->|"train_requests"| FIT
    FIT -->|"context (yalnızca normal eğitim)"| EXT
    P -->|"train / test requests"| EXT

    EXT -->|"27 aktif özellik"| TRAIN
    BUILD --> TRAIN
    TRAIN -->|"IsolationForest"| PRED
    EXT -->|"test features"| PRED

    P -->|"test requests"| RPRED
    RCHECK --> RPRED

    PRED -->|"model tahmin & skor"| HYB
    RPRED -->|"kural tahmin (FP=0)"| HYB
    HYB --> MET
```

## 2. Çalışma Sırası Diyagramı (Sequence Diagram)

```mermaid
sequenceDiagram
    participant M as main.py
    participant P as http_request_parser
    participant F as extract_http_features
    participant IF as isolation_forest_model
    participant R as rule_detector

    M->>P: parse_http_request("data/normalTrafficTraining.txt")
    P-->>M: train_requests
    M->>P: parse_http_request("data/normalTrafficTest.txt")
    P-->>M: normal_test_requests
    M->>P: parse_http_request("data/anomalousTrafficTest.txt")
    P-->>M: anomalous_test_requests

    M->>F: fit_context_reference(train_requests)
    F-->>M: context (path frekansı & uzunluk istatistikleri)

    M->>F: extract_http_features(train_requests, context)
    F-->>M: train_features (27 özellik)
    M->>F: extract_http_features(normal_test_requests, context)
    F-->>M: normal_test_features
    M->>F: extract_http_features(anomalous_test_requests, context)
    F-->>M: anomalous_test_features

    M->>IF: train_isolation_forest(train_features)
    IF-->>M: model (n_estimators=300, max_samples=16384, contamination=0.20)

    M->>IF: predict_anomalies(model, normal_test_features)
    IF-->>M: normal_preds, normal_scores
    M->>IF: predict_anomalies(model, anomalous_test_features)
    IF-->>M: anomalous_preds, anomalous_scores

    M->>R: predict_rule_anomalies(normal_test_requests)
    R-->>M: normal_rule_preds, normal_rule_counts
    M->>R: predict_rule_anomalies(anomalous_test_requests)
    R-->>M: anomalous_rule_preds, anomalous_rule_counts

    M->>M: Hibrit karar (model_pred OR rule_pred) & skor güncelleme
    M->>M: _print_metrics() (Accuracy, F1, Precision, Recall, ROC-AUC, Matrix)
```

## 3. Modül Sorumluluk Özeti

| Modül | Görevi |
| :--- | :--- |
| `http_request_parser.py` | Ham CSIC 2010 HTTP metinlerini istek sözlüklerine (`method`, `url`, `path`, `query`, `headers`, `body`, `params`) ayrıştırır. |
| `extract_http_features.py` | Yalnızca eğitim verisinden referans (`fit_context_reference`) öğrenir ve her istekten **27 sayısal özellik** çıkarır. |
| `isolation_forest_model.py` | `scikit-learn` `IsolationForest` modelini oluşturur, eğitir ve tahmin/skor döndürür. |
| `rule_detector.py` | Eğitimde görülmeyen kesin saldırı kalıplarını (`double_encoding`, `xss_pattern`, `null_byte`, `crlf`) kontrol eder. |
| `main.py` | Boru hattını orkestre eder, IF ve kural katmanlarını hibrit olarak birleştirip metrikleri raporlar. |

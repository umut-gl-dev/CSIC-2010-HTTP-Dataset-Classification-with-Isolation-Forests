# Isolation Forest HTTP Anomali Tespiti — Değerlendirme Özeti

## 1. CSIC 2010 Test Veri Seti Performansı

- **Normal Test İstek Sayısı:** `36000`
- **Anormal Test İstek Sayısı:** `25065`
- **Kalibre Edilmiş Eşik (Threshold):** `0.000000`
- **ROC-AUC:** `0.9621` | **PR-AUC:** `0.9451`

| Metrik | Değer |
| :--- | :---: |
| **Precision (Kesinlik)** | `0.9005` |
| **Recall (Duyarlılık / Yakalama)** | `0.7890` |
| **F1-Score** | `0.8411` |
| **False Positive Rate (Yanlış Alarm Oranı)** | `0.0607` |
| **Specificity (Özgüllük)** | `0.9393` |
| **Accuracy (Doğruluk)** | `0.8776` |

### Karışıklık Matrisi (Confusion Matrix)

| Gerçek \ Tahmin | Normal (0) | Anomali / Saldırı (1) |
| :--- | :---: | :---: |
| **Normal (0)** | TN = `33815` | FP = `2185` |
| **Anomali (1)** | FN = `5289` | TP = `19776` |

## 2. Saldırı Senaryoları Test Sonuçları (SQLi, Dirb, XSS)

| Senaryo | Saldırı Sayısı | Yakalanan | Yakalama Oranı (Recall) | Normal Baseline FP | Ort. Anomali Skoru |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A. SQL Injection (SQLi) | `10` | `10` | `100.0%` | `0/20` | `+0.1627` |
| B. Directory Brute-Forcing (Dirb / 404 Burst) | `20` | `20` | `100.0%` | `1/20` | `+0.1655` |
| C. Cross-Site Scripting (XSS) | `10` | `10` | `100.0%` | `0/20` | `+0.1759` |

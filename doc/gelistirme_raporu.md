# Geliştirme ve İyileştirme Raporu

`kaldirilan_ozellikler.md` raporundan sonra yapılan değişiklikler ve ölçüm sonuçları aşağıda özetlenmiştir.

## Yapılan Değişiklikler

1. **`roc_auc` Hata Düzeltmesi (`main.py`)**
   - `roc_auc_score` çağrısına ikili tahmin (`y_prediction_binary`) yerine sürekli anomali skoru (`anomaly_scores`) verildi (`0.7262` → `0.8102`).

2. **Hibrit Kural Katmanı (`rule_detector.py`, `main.py`)**
   - Eğitimdeki normal trafikte hiç görülmeyen 4 kesin saldırı kalıbı (`double_encoding`, `xss_pattern`, `null_byte`, `crlf`) ayrı bir kural katmanına alındı.
   - Normal testte **0 yanlış alarm** üreterek model kararının üstüne eklendi.
   - Anormal test kural tetiklenmeleri: `double_encoding: 1574`, `xss_pattern: 1640`, `null_byte: 180`, `crlf: 466`.

3. **Bağlamsal Referans Özellikleri (`extract_http_features.py`, `main.py`)**
   - Yalnızca `normalTrafficTraining.txt` üzerinden öğrenilen `fit_context_reference()` eklendi (veri sızıntısı yok).
   - 3 yeni sürekli özellik eklendi (24 → **27 aktif özellik**):
     - `path_log_freq`: `path`'in eğitimdeki log frekansı (bilinmeyen `path` → `0.0`)
     - `url_len_zscore`: URL uzunluğunun o `path`'in normal dağılımından sapması
     - `body_len_zscore`: Body uzunluğunun o `path`'in normal dağılımından sapması

4. **Hiperparametre Optimizasyonu (`isolation_forest_model.py`)**
   - Grid taraması sonunda en iyi F1 dengesini veren ayarlar uygulandı:
     - `n_estimators = 300`
     - `max_samples = 16384`
     - `max_features = 1.0`
     - `contamination = 0.20`
     - `random_state = 42`

## Metrik Gelişimi

| Aşama | Accuracy | F1 | Precision | Recall | ROC-AUC | FP | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Önce (24 özellik, düzeltme sonrası) | `0.7319` | `0.6801` | `0.6664` | `0.6944` | `0.8102` | `8714` | `17405` |
| + Hibrit Kurallar | `0.7322` | `0.6806` | `0.6666` | `0.6951` | `0.8132` | `8714` | `17423` |
| + Bağlamsal Referans (27 özellik) | `0.7496` | `0.7071` | `0.6801` | `0.7362` | `0.8412` | `8678` | `18453` |
| **+ Hiperparametre Opt. (Hibrit)** | **`0.8008`** | **`0.7683`** | **`0.7351`** | **`0.8047`** | **`0.8650`** | **`7269`** | **`20169`** |

**Toplam kazanç:** `F1` `+0.0882`, `ROC-AUC` `+0.0548`, `TP` `+2.764`, `FP` `-1.445`.

## İlgili Commit'ler

- `3537bae` — `Ölü özellikler kaldırıldı, roc_auc düzeltildi, README sıfırlandı ve rapor eklendi`
- `5c4e3b6` — `Hibrit kural katmanı, bağlamsal özellikler ve hiperparametre optimizasyonu eklendi`

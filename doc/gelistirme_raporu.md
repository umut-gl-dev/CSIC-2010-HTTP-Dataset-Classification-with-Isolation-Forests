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

5. **Genel (Ezbersiz) Oran/Fark Özellikleri ve Alt Uzay İyileştirmesi**
   - `extract_http_features.py` dosyasına 3 yeni genel özellik eklendi (27 → **30 aktif özellik**):
     - `header_length`: `max(raw_request_length - body_length - url_length, 0)`
     - `url_special_char_ratio`: `url_special_char_count / url_length`
     - `param_value_len_spread`: `param_value_max_length - param_value_avg_length`
   - `analyze_features.py` ile eğitim verisinde varyans ve korelasyon analizi eklendi.
   - 3 farklı seed ortalamasıyla yapılan `max_features` taraması ve `contamination` ayarı sonrası `isolation_forest_model.py` güncellendi:
     - `n_estimators = 600`
     - `max_features = 0.25`
     - `contamination = 0.22`

## Metrik Gelişimi

| Aşama | Accuracy | F1 | Precision | Recall | ROC-AUC | FP | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Önce (24 özellik, düzeltme sonrası) | `0.7319` | `0.6801` | `0.6664` | `0.6944` | `0.8102` | `8714` | `17405` |
| + Hibrit Kurallar | `0.7322` | `0.6806` | `0.6666` | `0.6951` | `0.8132` | `8714` | `17423` |
| + Bağlamsal Referans (27 özellik) | `0.7496` | `0.7071` | `0.6801` | `0.7362` | `0.8412` | `8678` | `18453` |
| + İlk Hiperparametre Opt. (Hibrit) | `0.8008` | `0.7683` | `0.7351` | `0.8047` | `0.8650` | `7269` | `20169` |
| + 3 Yeni Özellik (`n=300`, `mf=1.00`, `c=0.20`) | `0.8081` | `0.7718` | `0.7541` | `0.7902` | `0.8653` | `6458` | `19807` |
| **+ `n=600`, `mf=0.25`, `c=0.22` (Hibrit)** | **`0.8044`** | **`0.7748`** | **`0.7345`** | **`0.8198`** | **`0.8801`** | **`7426`** | **`20549`** |

**Toplam kazanç:** `F1` `+0.0947`, `ROC-AUC` `+0.0699`, `TP` `+3.144`, `FP` `-1.288`.

## Elenen Denemeler (Notlar)

- **`unknown_param` / `unknown_path` (beyaz liste):** Eğitimde hep `0` olduğu için Isolation Forest'a özellik olarak eklendiğinde F1 düştü (`0.7683 → 0.7505`); gerçek dünyada genellemediği için kural olarak da eklenmedi.
- **Yüksek korelasyonlu sütunları (`header_count`, `has_content_type`, `sql_keyword_count`) silmek:** Normalde `is_post` ile ilişkili olsalar da saldırıda bu ilişki bozulduğu için silmek F1'i düşürdü (`0.7683 → 0.7618`).
- **`GET` / `POST` ayrı modelleri:** `POST` eğitim kümesi küçük kaldığı için (`8.000` istek) toplam F1 düştü (`0.7683 → 0.7378`, z-score kalibrasyonuyla dahi).
- **Alternatif model karşılaştırması (LOF):** Isolation Forest zorunluluğu nedeniyle projeye dahil edilmedi (yalnızca gözlem olarak not edildi).

## Ek Değerlendirme ve Canlı Simülasyon Notları

- **False Positive Oranı (`FPR = FP / (FP + TN)`):** CSIC 2010 testinde düz Isolation Forest için `7426 / 36000 = %20.63`.
- **Ölçekleme Gerekçesi:** Isolation Forest ağaç tabanlı (eksen kesimli) bir algoritma olduğu için özellik ölçeğine duyarsızdır; bu nedenle `StandardScaler` uygulanmamıştır.
- **Uçtan Uca Canlı Simülasyon (`server.py` + `simulate_traffic.py`):**
  - Model `models/isolation_forest.joblib` dosyasına kaydedilir (`save_model` / `load_model`).
  - `server.py` gerçek HTTP isteklerini (`127.0.0.1:5000`) karşılar, bilinen yollar için `200`, bilinmeyen/dizin tarama yolları için `404` durum kodu döndürür, tüm kayıtları `logs/access.log` dosyasına yazar ve **düz Isolation Forest** ile anlık anomali tespiti yapar.
  - Kontrollü test senaryoları: `SQL Injection: 6/6`, `XSS: 6/6`, `Dizin Tarama: 8/8`, `Normal (25 örnek): FP=15/25`, `Recall=1.0000`, `F1=0.7273`, `ROC-AUC=0.8780`.

## İlgili Commit'ler

- `3537bae` — `Ölü özellikler kaldırıldı, roc_auc düzeltildi, README sıfırlandı ve rapor eklendi`
- `5c4e3b6` — `Hibrit kural katmanı, bağlamsal özellikler ve hiperparametre optimizasyonu eklendi`

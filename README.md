# CSIC 2010 HTTP Anomali Tespiti (Isolation Forest + Hibrit Kurallar)

**CSIC 2010 HTTP Dataset** üzerindeki ham HTTP isteklerini ayrıştırarak **yalnızca normal trafikle eğitilen Isolation Forest** modeli ve **kural tabanlı hibrit katman** ile anomali tespiti yapan Python projesi.

## Proje Yapısı

```text
CSIC-2010-HTTP-Dataset-Classification-with-Isolation-Forests/
├── data/
│   ├── normalTrafficTraining.txt    # Eğitim: 36.000 normal HTTP isteği
│   ├── normalTrafficTest.txt        # Test: 36.000 normal HTTP isteği
│   └── anomalousTrafficTest.txt     # Test: 25.065 anormal/saldırı isteği
├── doc/
│   ├── kaldirilan_ozellikler.md     # Eğitimde sabit (ölü) sütunların raporu
│   ├── gelistirme_raporu.md         # İyileştirme adımları ve metrik gelişimi
│   └── proje_mimarisi_uml.md        # Bileşen ve çalışma sırası UML diyagramları
├── http_request_parser.py           # Ham HTTP blok ayrıştırıcı
├── extract_http_features.py         # Bağlamsal referans + 30 aktif sayısal özellik
├── isolation_forest_model.py        # IsolationForest oluşturma, eğitim ve tahmin
├── rule_detector.py                 # Kesin saldırı kalıpları için kural katmanı
├── analyze_features.py              # Eğitim özelliklerinde varyans ve korelasyon analizi
├── main.py                          # Eğitim, hibrit değerlendirme ve metrik çıktısı
├── experiment.ipynb                 # Veri/özellik keşif not defteri
└── requirements.txt
```

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## Çalıştırma

```powershell
.\.venv\Scripts\python.exe main.py
```

Çıktıda hem tek başına **Isolation Forest** hem de **Hibrit (IF + Kurallar)** metrikleri ve kural tetiklenme sayıları yazdırılır.

## Mimari Özeti

1. **Ayrıştırma (`http_request_parser.py`)**: Ham HTTP metinlerinden metot, URL, path, query, header, body ve parametreler çıkarılır.
2. **Özellik Çıkarımı (`extract_http_features.py`)**:
   - Yalnızca `normalTrafficTraining.txt` üzerinden `fit_context_reference()` ile path frekansları ve uzunluk istatistikleri öğrenilir (veri sızıntısı yoktur).
   - Her istekten **30 aktif sayısal özellik** üretilir (`is_post`, uzunluklar, `header_length`, entropiler, karakter oranları, `url_special_char_ratio`, `param_value_len_spread`, SQL anahtar kelimeleri, `path_log_freq`, `url_len_zscore`, `body_len_zscore` vb.).
   - Eğitimde varyansı sıfır olan 7 ölü sütun modelden çıkarılmıştır (ayrıntılar: [doc/kaldirilan_ozellikler.md](doc/kaldirilan_ozellikler.md)).
3. **Model (`isolation_forest_model.py`)**: `IsolationForest(n_estimators=600, max_samples=16384, max_features=0.25, contamination=0.22, random_state=42, n_jobs=-1)`.
4. **Hibrit Kural Katmanı (`rule_detector.py`)**: Normal trafikte hiç görülmeyen 4 kesin kalıbı kontrol eder: `double_encoding`, `xss_pattern`, `null_byte`, `crlf`.

## Güncel Test Sonuçları

Test seti: `36.000` normal + `25.065` anormal = `61.065` HTTP isteği.

| Yöntem | Accuracy | F1 | Precision | Recall | ROC-AUC | Karışıklık Matrisi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Isolation Forest | `0.8032` | `0.7731` | `0.7338` | `0.8168` | `0.8779` | `TN=28574, FP=7426, FN=4593, TP=20472` |
| **Hibrit (IF + Kurallar)** | **`0.8044`** | **`0.7748`** | **`0.7345`** | **`0.8198`** | **`0.8801`** | `TN=28574, FP=7426, FN=4516, TP=20549` |

Kural katmanı normal testte **0 yanlış alarm** üreterek anormal testte şu tetiklenmeleri yakalamıştır: `double_encoding: 1574`, `xss_pattern: 1640`, `null_byte: 180`, `crlf: 466`.

## Belgeler

- [doc/kaldirilan_ozellikler.md](doc/kaldirilan_ozellikler.md)
- [doc/gelistirme_raporu.md](doc/gelistirme_raporu.md)
- [doc/proje_mimarisi_uml.md](doc/proje_mimarisi_uml.md)

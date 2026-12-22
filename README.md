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
├── extract_http_features.py         # Bağlamsal referans + 27 aktif sayısal özellik
├── isolation_forest_model.py        # IsolationForest oluşturma, eğitim ve tahmin
├── rule_detector.py                 # Kesin saldırı kalıpları için kural katmanı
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
   - Her istekten **27 aktif sayısal özellik** üretilir (`is_post`, uzunluklar, entropiler, karakter oranları, SQL anahtar kelimeleri, `path_log_freq`, `url_len_zscore`, `body_len_zscore` vb.).
   - Eğitimde varyansı sıfır olan 7 ölü sütun modelden çıkarılmıştır (ayrıntılar: [doc/kaldirilan_ozellikler.md](doc/kaldirilan_ozellikler.md)).
3. **Model (`isolation_forest_model.py`)**: `IsolationForest(n_estimators=300, max_samples=16384, max_features=1.0, contamination=0.20, random_state=42, n_jobs=-1)`.
4. **Hibrit Kural Katmanı (`rule_detector.py`)**: Normal trafikte hiç görülmeyen 4 kesin kalıbı kontrol eder: `double_encoding`, `xss_pattern`, `null_byte`, `crlf`.

## Güncel Test Sonuçları

Test seti: `36.000` normal + `25.065` anormal = `61.065` HTTP isteği.

| Yöntem | Accuracy | F1 | Precision | Recall | ROC-AUC | Karışıklık Matrisi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Isolation Forest | `0.7984` | `0.7649` | `0.7337` | `0.7988` | `0.8614` | `TN=28731, FP=7269, FN=5042, TP=20023` |
| **Hibrit (IF + Kurallar)** | **`0.8008`** | **`0.7683`** | **`0.7351`** | **`0.8047`** | **`0.8650`** | `TN=28731, FP=7269, FN=4896, TP=20169` |

Kural katmanı normal testte **0 yanlış alarm** üreterek anormal testte şu tetiklenmeleri yakalamıştır: `double_encoding: 1574`, `xss_pattern: 1640`, `null_byte: 180`, `crlf: 466`.

## Belgeler

- [doc/kaldirilan_ozellikler.md](doc/kaldirilan_ozellikler.md)
- [doc/gelistirme_raporu.md](doc/gelistirme_raporu.md)
- [doc/proje_mimarisi_uml.md](doc/proje_mimarisi_uml.md)

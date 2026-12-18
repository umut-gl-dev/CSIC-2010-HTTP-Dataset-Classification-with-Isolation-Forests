# Uygulama Katmanı HTTP Log Analizi ve Isolation Forest ile Anomali Tespiti

Bu proje, **Yazılım Güvenliği** dönem projesi kapsamında web uygulaması HTTP trafiğini (`CSIC 2010 HTTP Dataset` ham HTTP blokları ve Apache/Nginx erişim logları) ayrıştırarak **Isolation Forest (İzolasyon Ormanı)** algoritmasıyla sıfır etiketli / yarı-denetimli (**yalnızca normal trafikle eğitim**) anomali tespiti yapan modüler bir Python uygulamasıdır.

---

## 📂 Proje Mimarisi

```text
CSIC-2010-HTTP-Dataset-Classification-with-Isolation-Forests/
├── data/
│   ├── normalTrafficTraining.txt    # Eğitim: 36.000 normal HTTP isteği
│   ├── normalTrafficTest.txt        # Test: 36.000 normal HTTP isteği
│   └── anomalousTrafficTest.txt     # Test: 25.065 saldırı/anomali HTTP isteği
├── models/
│   └── isolation_forest.joblib      # Eğitilmiş model + özellik istatistikleri + eşik
├── outputs/
│   ├── alerts.log                   # Akış/batch modunda eşiği aşan alarmlar
│   ├── metrics.json                 # Gerçek test ve senaryo metrikleri (JSON)
│   └── evaluation_summary.md        # Okunabilir değerlendirme tablosu
├── src/
│   ├── __init__.py
│   ├── parser.py                    # Ham CSIC 2010 HTTP blok ve Apache/Nginx log ayrıştırıcı
│   ├── features.py                  # Çoklu URL-decode + TF-IDF'siz 19 sütunluk özellik çıkarıcı
│   ├── model.py                     # StandardScaler'sız IsolationForest + eşik kalibrasyonu
│   ├── stream.py                    # Canlı/simüle akış ve toplu (batch) izleme & alarm motoru
│   └── evaluate.py                  # CSIC 2010 metrikleri + SQLi, Dirb (404), XSS senaryoları
├── tests/
│   └── test_pipeline.py             # Bozuk Content-Length, çift encoding, sızıntı ve duman testleri
├── main.py                          # CLI giriş noktası (train, eval, stream, scenarios)
├── PROJE_RAPORU_TASLAGI.md          # Akademik proje raporu taslağı ve metrik yorumları
└── requirements.txt
```

---

## ⚙️ Kurulum

Windows PowerShell üzerinden proje kök dizininde:

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

Veri dosyalarının `data/` klasörü altında bulunduğundan emin olun:
- `data/normalTrafficTraining.txt`
- `data/normalTrafficTest.txt`
- `data/anomalousTrafficTest.txt`

---

## 🚀 Kullanım ve CLI Komutları

Tüm boru hattı `main.py` üzerinden dört ana alt komutla yönetilir:

### 1. Model Eğitimi (`train`)
Yalnızca `data/normalTrafficTraining.txt` üzerinde özellik istatistiklerini ve `IsolationForest` modelini eğitir:
```powershell
.\.venv\Scripts\python.exe main.py train --n-estimators 200 --max-samples 2048 --contamination 0.06 --random-state 42
```

### 2. CSIC 2010 Test Değerlendirmesi (`eval`)
`normalTrafficTest.txt` (`36.000`) ve `anomalousTrafficTest.txt` (`25.065`) üzerinde Precision, Recall, F1, FPR, ROC-AUC, PR-AUC ve karışıklık matrisi üretir:
```powershell
.\.venv\Scripts\python.exe main.py eval
```

### 3. Saldırı Senaryoları Testi (`scenarios`)
**SQL Injection (SQLi)**, **Dizin Tarama (Dirb / 404 Patlaması)** ve **Cross-Site Scripting (XSS)** senaryolarını ayrı ayrı koşar ve sonuçları `outputs/metrics.json` ile `outputs/evaluation_summary.md` dosyalarına ekler:
```powershell
.\.venv\Scripts\python.exe main.py scenarios
```

### 4. Canlı Simülasyon veya Toplu Akış İzleme (`stream`)
- **Karma canlı trafik simülasyonu** (normal trafik + SQLi + XSS + Dirb 404 taraması):
  ```powershell
  .\.venv\Scripts\python.exe main.py stream --delay-ms 20
  ```
- **Belirli bir HTTP/log dosyasını toplu (batch) veya akış modunda skorlama:**
  ```powershell
  .\.venv\Scripts\python.exe main.py stream --input-file data/anomalousTrafficTest.txt --batch --limit 100
  ```
  Eşiği aşan tüm istekler hem konsola hem de `outputs/alerts.log` dosyasına yazılır.

### 5. Birim ve Duman Testleri
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 🛡️ Veri Sızıntısı (Data Leakage) Önlemleri ve Mühendislik Kararları

1. **Yalnızca Normal Trafikle Eğitim:** `HTTPFeatureExtractor.fit()` ve `IsolationForest.fit()` yalnızca `normalTrafficTraining.txt` (`36.000` istek) üzerinde çalışır. Test dosyalarından hiçbir frekans, dağılım veya etiket bilgisi eğitim aşamasına sızmaz.
2. **Bilinmeyen Path ve Parametre İşleme:** Eğitimde görülmeyen URI path'leri test/akış anında sabit `-1.0` sentinel kodu alır ve sözlüğe eklenmez.
3. **Neden TF-IDF Yok?** TF-IDF binlerce seyrek (sıfır dolu) sütun üretir. Rastgele sütun seçerek bölme yapan Isolation Forest yüksek boyutta (Curse of Dimensionality) sıfır sütunlarda boşa bölme yaparak körleşir. Bunun yerine **19 yoğun istatistiksel ve davranışsal özellik** çıkarılmıştır.
4. **Neden `StandardScaler` Yok?** Isolation Forest her düğümde seçilen özelliğin `[min, max]` aralığında tekdüze (uniform) rastgele kesme yapar. Doğrusal ölçeklendirme (`a*x + b`) ağaç bölme olasılıklarını ve izolasyon derinliğini matematiksel olarak değiştirmez.
5. **Eğitim İçi Eşik Kalibrasyonu:** Eşik değeri (`threshold`), test verisine bakılmadan yalnızca eğitim verisinin ayrılmış (`%15`) normal doğrulama alt kümesi üzerinden hedef yanlış alarm oranına (`contamination`) göre kalibre edilir.
6. **Dosya Sırası Yanlılığını Engelleme:** CSIC 2010 toplu test değerlendirmesinde `anomalousTrafficTest.txt` içindeki ardışık saldırıların yapay 404 penceresi biriktirmemesi için toplu değerlendirmede `known_paths` tabanlı yapay 404 enjeksiyonu kapatılmış, her istek adil biçimde değerlendirilmiştir.

---

## 📊 Gerçek Çalıştırma Sonuçları Özeti

### CSIC 2010 Test Seti (`36.000` Normal + `25.065` Anormal = `61.065` İstek)

| Metrik | Değer |
| :--- | :---: |
| **ROC-AUC** | `0.9621` |
| **PR-AUC** | `0.9451` |
| **Precision (Kesinlik)** | `0.9005` |
| **Recall (Yakalama Oranı)** | `0.7890` |
| **F1-Score** | `0.8411` |
| **False Positive Rate (Yanlış Alarm Oranı)** | `0.0607` |
| **Karışıklık Matrisi** | `TN=33.815`, `FP=2.185`, `FN=5.289`, `TP=19.776` |

### Saldırı Senaryoları (`scenarios`)

| Senaryo | Saldırı Sayısı | Yakalanan | Yakalama Oranı | Normal Baseline FP |
| :--- | :---: | :---: | :---: | :---: |
| **A. SQL Injection (SQLi)** | `10` | `10` | `%100.0` | `0 / 20` |
| **B. Directory Brute-Forcing (Dirb / 404)** | `20` | `20` | `%100.0` | `1 / 20` |
| **C. Cross-Site Scripting (XSS)** | `10` | `10` | `%100.0` | `0 / 20` |

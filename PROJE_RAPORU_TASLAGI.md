# Proje Raporu Taslağı: Uygulama Katmanı HTTP Log Analizi ve Isolation Forest ile Anomali Tespiti

## 1. Giriş ve Problem Tanımı

Geleneksel ağ katmanı (L3/L4) saldırı tespit sistemleri IP başlıkları ve port taramalarına odaklanırken, modern web saldırılarının büyük bölümü (`SQL Injection`, `Cross-Site Scripting (XSS)`, `CRLF Response Splitting`, `Parametre Manipülasyonu` ve `Dizin Tarama / Dirb`) standart HTTP/HTTPS (Port 80/443) trafiği içerisinden uygulama katmanını (L7) hedef almaktadır. İmza tabanlı WAF kuralları bilinen saldırı kalıplarını yakalayabilse de sıfırıncı gün (zero-day) veya çift kodlanmış (double URL-encoded) varyasyonlar karşısında yetersiz kalabilmektedir.

Bu projede, **hiçbir saldırı örneğini eğitim aşamasında görmeden**, yalnızca web uygulamasının normal kullanım trafiğini (`normalTrafficTraining.txt`) matematiksel olarak modelleyen **Isolation Forest (İzolasyon Ormanı)** tabanlı modüler bir anomali tespit sistemi geliştirilmiştir.

---

## 2. Veri Seti Analizi ve Ayrıştırma (`src/parser.py`)

Projede açık kaynaklı **CSIC 2010 HTTP Dataset** kullanılmıştır:
- **`normalTrafficTraining.txt`:** `36.000` normal HTTP isteği (`28.000` GET, `8.000` POST)
- **`normalTrafficTest.txt`:** `36.000` normal HTTP isteği (`28.000` GET, `8.000` POST)
- **`anomalousTrafficTest.txt`:** `25.065` anormal/saldırı isteği (`15.088` GET, `9.580` POST, `397` PUT)

### Ayrıştırma (Parsing) Zorlukları ve Çözümler
1. **Ham Çok Satırlı Format:** CSIC 2010 tek satırlık Apache/Nginx logu değil; istek satırı, çoklu başlıklar (headers), boş satır ve mesaj gövdesinden (body) oluşan ham HTTP bloklarından meydana gelir. `src/parser.py` durum makinesi (state machine) ve düzenli ifadeler (`regex`) ile hem çok satırlı CSIC 2010 bloklarını hem de tek satırlık Apache/Nginx Combined Log formatını aynı `HTTPRequestRecord` şemasına dönüştürür.
2. **Bozuk `Content-Length` ve Satır Sonu Dayanıklılığı:** Saldırganların gönderdiği negatif veya metin içeren `Content-Length` başlıklarına güvenilerek bellek dilimleme yapılmaz; bunun yerine gerçek gövde uzunluğu ile beyan edilen değer uyuşmadığında `content_length_mismatch=True` sinyali üretilir. `\r\n` ve `\n` farklılıkları normalize edilir.
3. **Akış Metaverisi Simülasyonu:** CSIC 2010 ham isteklerinde istemci IP adresi, zaman damgası ve HTTP yanıt kodu yer almadığından, akış simülasyonunda üstel varış süreleri (Poisson akışı), istemci IP havuzu ve durum kodları (`200`, `403`, `404`) etiket sızıntısı olmaksızın üretilir.

---

## 3. Özellik Mühendisliği ve Boyut Seçimi (`src/features.py`)

### 3.1. Çok Geçişli URL Çözme (Multi-Pass URL Decoding)
Veri setinde özellikle HTTP Response Splitting ve XSS saldırılarında çift URL kodlama (ör. `%253F%250D%250ASet-cookie%253A...` → `?\r\nSet-cookie:...`) bulunduğu tespit edilmiştir. `multi_url_decode` fonksiyonu en fazla 3 geçişe kadar `latin-1` bayt korumalı çözme uygulayarak gizlenmiş özel karakterleri ve kontrol baytlarını açığa çıkarır.

### 3.2. Neden TF-IDF Kullanılmadı?
Isolation Forest algoritması her düğümde rastgele bir sütun ve o sütunun `[min, max]` aralığında rastgele bir kesme noktası seçer. TF-IDF gibi binlerce seyrek (çoğu 0 olan) sütun üretildiğinde ağaçlar bilgi taşımayan sıfır sütunlarında bölme yaparak derinlik kaybeder (**Boyut Laneti / Curse of Dimensionality**). Bu nedenle anlam yoğunluğu yüksek **19 sayısal özellik** tasarlanmıştır:

| # | Özellik Adı | Kategori | Güvenlik Anlamı |
| :-: | :--- | :--- | :--- |
| 1 | `method_code` | Yapısal | `GET=0`, `POST=1`, beklenmeyen metodlar (`PUT/DELETE/TRACE=2`) |
| 2 | `raw_len` | Boyut | Ham HTTP bloğunun toplam bayt uzunluğu (Buffer Overflow tespiti) |
| 3 | `path_len` | Boyut | Çözülmüş URI path karakter uzunluğu |
| 4 | `header_count` | Başlık | Toplam HTTP başlık sayısı ve bozuk başlık cezası |
| 5 | `has_cookie` | Başlık | `Cookie` başlığının varlığı (`1.0` / `0.0`) |
| 6 | `has_user_agent` | Başlık | `User-Agent` başlığının varlığı (otomatik scriptlerde eksik olabilir) |
| 7 | `has_content_length` | Başlık | Geçerli `Content-Length` (`1.0`), yok (`0.0`), uyuşmaz/bozuk (`-1.0`) |
| 8 | `param_count` | Parametre | URL sorgusu ve POST gövdesindeki toplam parametre sayısı |
| 9 | `param_avg_len` | Parametre | Parametre değerlerinin ortalama uzunluğu |
| 10 | `param_max_len` | Parametre | En uzun parametre değerinin uzunluğu (SQLi / XSS / Overflow) |
| 11 | `special_char_count` | İçerik | Çözülmüş path ve parametrelerdeki saldırı meta-karakter sayısı (`' " < > ; ( ) % \r \n` vb.) |
| 12 | `max_consecutive_special` | İçerik | Ardışık özel karakter dizisi uzunluğu (`'--`, `../`, `"><`) |
| 13 | `payload_entropy` | İstatistiksel | Çözülmüş yükün Shannon entropisi ($H(X) = -\sum p_i \log_2 p_i$) |
| 14 | `non_ascii_ratio` | İstatistiksel | ASCII dışı (`>127`) ve kontrol karakterlerinin (`<32`) oranı |
| 15 | `path_freq` | Şema (Eğitim) | Eğitim setindeki path frekansı (bilinmeyen path için sabit `-1.0`) |
| 16 | `max_bigram_nll` | İstatistiksel | Eğitim setinden öğrenilen karakter ikilisi (2-gram) maksimum negatif log-olabilirliği |
| 17 | `param_profile_deviation` | Şema (Eğitim) | `(path, parametre)` çiftinin normal eğitim uzunluk ve rakam oranından sapma skoru |
| 18 | `window_req_rate` | Davranışsal | 10 saniyelik kayan pencerede istemci IP başına saniyedeki istek hızı |
| 19 | `window_404_count` | Davranışsal | 10 saniyelik kayan pencerede istemci IP başına `403/404` hata sayısı |

### 3.3. Önemli Matematiksel Bulgu: Sürekli Kuyruk Özelliklerinin Ağaç Bölmelerine Etkisi
Sadece normal veriyle eğitilen bir Isolation Forest ağacı yalnızca eğitim verisinde gözlenen `[min, max]` aralığında bölme noktası seçebilir. Eğitim verisinde ayrık ve yığılmalı olan özelliklerin yanında, normal trafikte de doğal bir sağ kuyruğa sahip olan `max_bigram_nll` (eğitim medyanı `11.36`, p99 `19.75`; anomali medyanı `21.33`) ve `param_profile_deviation` (eğitim medyanı `0.00`, p99 `3.50`; anomali medyanı `7.44`) özellikleri sayesinde izolasyon ağaçları üst kuyrukta ince bölmeler oluşturabilmiş ve ROC-AUC değerini `0.9621` seviyesine taşımıştır.

---

## 4. Model Eğitimi, Ölçeklendirme Kararı ve Veri Sızıntısı Önlemleri (`src/model.py`)

1. **Neden `StandardScaler` Kullanılmadı?** Ağaç tabanlı izolasyon algoritmaları özelliğin mutlak büyüklüğüne veya Öklid mesafesine değil, sıralamaya ve `[min, max]` içindeki göreli konuma bakar. Doğrusal ölçeklendirme kesme olasılıklarını değiştirmediği için gereksiz işlem yükü oluşturmaması adına çıkarılmıştır.
2. **Sıfır Veri Sızıntısı (Zero Data Leakage):**
   - `path_freq_map`, `bigram_nll_map` ve `param_profiles` tabloları **yalnızca** `normalTrafficTraining.txt` üzerinde hesaplanır.
   - Eşik değeri (`threshold`), test verisine hiç dokunulmadan eğitim setinin `%15`'lik ayrılmış normal doğrulama bölümünde hedef yanlış alarm oranına (`contamination = 0.06`) karşılık gelen yüzdelik dilimle kalibre edilir.

---

## 5. Deneysel Sonuçlar ve Metrik Yorumu (`src/evaluate.py`)

### 5.1. CSIC 2010 Test Veri Seti (`61.065` İstek)

Eğitim süresi `36.000` istek için **6.44 saniye**, test değerlendirme süresi `61.065` istek için **4.54 saniye** sürmüştür:

- **ROC-AUC:** `0.9621`
- **PR-AUC:** `0.9451`
- **Precision:** `0.9005` (`%90.05` — üretilen her 10 alarmdan 9'u gerçek saldırıdır)
- **Recall:** `0.7890` (`25.065` anomalinin `19.776` tanesi hiçbir saldırı etiketi görülmeden yakalanmıştır)
- **F1-Score:** `0.8411`
- **False Positive Rate (FPR):** `0.0607` (`%6.07` — hedef `0.06` kalibrasyonu ile birebir uyumlu)
- **Karışıklık Matrisi:** `TN = 33.815`, `FP = 2.185`, `FN = 5.289`, `TP = 19.776`

#### Eşik Duyarlılık Analizi (Precision vs. FPR Dengesi)
SOC (Güvenlik Operasyon Merkezi) ekiplerinde alarm yorgunluğunu azaltmak için eşik yükseltildiğinde (`%3 FPR` çalışma noktası) **Precision `%94.27`**'ye çıkmakta, daha agresif yakalama istendiğinde (`%10 FPR` çalışma noktası) **Recall `%85.80`** ve **F1 `%85.73`** seviyesine ulaşmaktadır.

### 5.2. Saldırı Senaryosu Testleri

1. **A. SQL Injection (SQLi):** Tek/çift URL kodlu `UNION SELECT`, `' OR '1'='1`, `DROP TABLE`, `WAITFOR DELAY` içeren 10 saldırının **10'u da (`%100`)** yakalanmıştır (Normal FP: `0/20`, Ort. Skor: `+0.1627`).
2. **B. Dizin Tarama (Dirb / 404 Patlaması):** Kısa sürede `/admin/`, `.bak`, `.inc`, `.env`, `web.xml` yollarını tarayan 20 isteğin **20'si de (`%100`)** hem `unseen_path` hem de `window_404_count` / `window_req_rate` sinyalleriyle yakalanmıştır (Ort. Skor: `+0.1655`).
3. **C. Cross-Site Scripting (XSS):** GET ve POST alanlarındaki `<script>`, `onerror=`, `<svg/onload=>` ve çift kodlu XSS yüklerinin **10'u da (`%100`)** tespit edilmiştir (Normal FP: `0/20`, Ort. Skor: `+0.1759`).

---

## 6. Sonuç

Geliştirilen sistem, yüksek boyutlu metin vektörleştirmeye (TF-IDF) veya etiketli saldırı verisine ihtiyaç duymadan, yalnızca 19 alan-özel istatistiksel ve davranışsal özellikle hem statik içerik saldırılarını (SQLi, XSS, CRLF) hem de akış tabanlı tarama saldırılarını (Dirb / 404 patlaması) yüksek doğruluk ve düşük gecikmeyle yakalayabilmektedir.

# Kaldırılan Özellikler Raporu

Isolation Forest yalnızca `normalTrafficTraining.txt` (normal trafik) ile eğitildiği için, eğitim verisinde **varyansı sıfır (tek değerli)** olan sütunlar ağaçlarda bölme (split) üretemez ve yalnızca gürültü oluşturur. Aşağıdaki ölü sütunlar `extract_http_features.py` içinden kaldırılmıştır:

| Özellik | Eğitimdeki Değer | Normal Test (>0) | Anormal Test (>0) | Kaldırılma Nedeni |
| :--- | :---: | :---: | :---: | :--- |
| `cookie_length` | Sabit `43` | `36.000` | `25.065` | Tüm isteklerde aynı uzunlukta olduğu için ayırt edici değil. |
| `content_length_diff` | Sabit `0` | `0` | `0` | CSIC 2010'da hiç uyuşmazlık yok; tamamen sıfır. |
| `has_path_traversal` | Sabit `0` | `0` | `0` | Veri setinde hiç eşleşme yok; tamamen sıfır. |
| `has_double_encoding` | Sabit `0` | `0` | `1.574` | Eğitimde hep `0` olduğu için Isolation Forest bölme yapamıyor. |
| `xss_pattern_count` | Sabit `0` | `0` | `1.640` | Eğitimde hep `0` olduğu için Isolation Forest bölme yapamıyor. |
| `has_null_byte` | Sabit `0` | `0` | `180` | Eğitimde hep `0` olduğu için Isolation Forest bölme yapamıyor. |
| `has_crlf` | Sabit `0` | `0` | `466` | Eğitimde hep `0` olduğu için Isolation Forest bölme yapamıyor. |

> **Not:** `has_double_encoding`, `xss_pattern_count`, `has_null_byte` ve `has_crlf` anormal testte sinyal taşıyor olsa da, yalnızca normal veriyle eğitilen denetimsiz Isolation Forest bu sütunlarda eşik öğrenemez. İleride kural tabanlı (hybrid) bir katman eklenirse doğrudan alarm kuralı olarak yeniden kullanılabilir.

from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from extract_http_features import extract_http_features
from isolation_forest_model import load_model, predict_anomalies

# 1 Temel ayarlar
HOST = "127.0.0.1"
PORT = 5000
MODEL_PATH = Path("models/isolation_forest.joblib")
LOG_PATH = Path("logs/access.log") # log dosyamız

#  Eğitilmiş modeli ve bağlamsal referansı sunucu açılırken bir kez yükle
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
BUNDLE = load_model(MODEL_PATH)
MODEL = BUNDLE["model"]
CONTEXT = BUNDLE["context"]


#  Gelen HTTP isteğini extract_http_features() ile uyumlu sözlüğe çevir
def build_request_dict(method: str, raw_path: str, headers, body: str) -> dict: # gelecek olan anlı htpps isteği
    host = headers.get("Host") or f"{HOST}:{PORT}"
    # Eğitim verisindeki (CSIC 2010) tam URL formatıyla uyumlu olsun
    full_url = f"http://{host}{raw_path}"
    parsed = urlparse(full_url)

    query_params = parse_qs(parsed.query, keep_blank_values=True)
    body_params = parse_qs(body, keep_blank_values=True)
    all_params = {**query_params, **body_params}

    header_lines = "\n".join(f"{k}: {v}" for k, v in headers.items())
    raw_request = f"{method} {full_url} HTTP/1.1\n{header_lines}"
    if body:
        raw_request = f"{raw_request}\n\n{body}"

    return {
        "method": method,
        "url": full_url,
        "path": parsed.path,
        "query": parsed.query,
        "content_type": headers.get("Content-Type"),
        "header_count": len(headers),
        "body": body,
        "query_params": query_params,
        "body_params": body_params,
        "all_params": all_params,
        "raw_request": raw_request,
    }


# İsteği logs/access.log dosyasına yaz (durum kodu dahil)
def log_request(
    client_ip: str,
    method: str,
    raw_path: str,
    status_code: int,
    result: dict,
) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S") # isteği tarih ve saatini al
    label = "ANOMALI" if result["is_anomaly"] else "NORMAL" # isteğin anomali olup olmadığını kontrol et
    line = (
        f"[{timestamp}] {client_ip} {method} {raw_path} {status_code} "
        f"-> {label} | score={result['anomaly_score']:.4f}\n"
    )
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line)


# İsteği yalnızca Isolation Forest modeli ile anında puanla
def inspect_request(req: dict) -> dict:
    features = extract_http_features([req], context=CONTEXT) # isteği özelliklere ayır
    preds, scores = predict_anomalies(MODEL, features) # isteğin anomali olup olmadığını tahmin et

    is_anomaly = int(preds[0]) == -1
    anomaly_score = float(-scores[0])

    return {
        "method": req["method"],
        "path": req["path"],
        "is_anomaly": is_anomaly,
        "anomaly_score": round(anomaly_score, 4),
    }


# Gerçek HTTP isteklerini karşılayan sunucu sınıfı
class AnomalyHandler(BaseHTTPRequestHandler):
    def _handle(self) -> None:
        content_length = int(self.headers.get("Content-Length", 0) or 0)
        body = (
            self.rfile.read(content_length).decode("latin-1", errors="replace")
            if content_length > 0
            else ""
        )

        req = build_request_dict(self.command, self.path, self.headers, body)
        result = inspect_request(req)
        client_ip = self.client_address[0]

        # Eğitimde görülen bilinen path'ler için 200, bilinmeyen/tarama path'leri için 404 döndür
        status_code = 200 if req["path"] in CONTEXT["path_counts"] else 404
        result["status_code"] = status_code

        log_request(client_ip, self.command, self.path, status_code, result)

        label = "ANOMALİ" if result["is_anomaly"] else "NORMAL"
        print(
            f"[{label}] {self.command} {self.path} ({status_code}) "
            f"| skor={result['anomaly_score']:.4f}"
        )

        payload = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def do_PUT(self) -> None:
        self._handle()

    def do_DELETE(self) -> None:
        self._handle()

    # Varsayılan stderr log çıktısını kapat (kendi düzenli çıktımızı basıyoruz)
    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    server = HTTPServer((HOST, PORT), AnomalyHandler)
    print(f"Sunucu çalışıyor: http://{HOST}:{PORT}")
    print(f"Erişim logu:      {LOG_PATH}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatıldı.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

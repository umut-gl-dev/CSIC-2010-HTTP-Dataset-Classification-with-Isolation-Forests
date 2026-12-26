from http.client import HTTPConnection
import json
import random
from urllib.parse import urlparse

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from http_request_parser import parse_http_request

HOST = "127.0.0.1"
PORT = 5000
NORMAL_SAMPLE_COUNT = 1000


# Kontrollü yerel test senaryoları (yalnızca 127.0.0.1:5000 sunucusuna gider)
SQLI_SCENARIOS = [
    ("GET", "/tienda1/publico/caracteristicas.jsp?id=2%27+OR+1%3D1--", ""),
    ("GET", "/tienda1/publico/caracteristicas.jsp?id=2+UNION+SELECT+username,password+FROM+users--", ""),
    ("GET", "/tienda1/publico/anadir.jsp?id=1%27+AND+SLEEP(5)--", ""),
    ("GET", "/tienda1/publico/entrar.jsp?errorMsg=admin%27+OR+%271%27=%271", ""),
    ("POST", "/tienda1/publico/autenticar.jsp", "modo=entrar&login=admin%27--&pwd=123&remember=on"),
    ("GET", "/tienda1/publico/caracteristicas.jsp?id=1;DROP+TABLE+users;--", ""),
]

XSS_SCENARIOS = [
    ("GET", "/tienda1/publico/entrar.jsp?errorMsg=<script>alert(1)</script>", ""),
    ("GET", "/tienda1/publico/entrar.jsp?errorMsg=%3Cscript%3Ealert(document.cookie)%3C/script%3E", ""),
    ("GET", "/tienda1/publico/caracteristicas.jsp?id=<img+src=x+onerror=alert(1)>", ""),
    ("GET", "/tienda1/publico/entrar.jsp?errorMsg=<svg/onload=alert(1)>", ""),
    ("GET", "/tienda1/publico/caracteristicas.jsp?id=javascript:alert(1)", ""),
    ("POST", "/tienda1/publico/registro.jsp", "nombre=<script>alert(1)</script>&email=test@test.com&modo=registro"),
]

DIR_SCAN_SCENARIOS = [
    ("GET", "/../../etc/passwd", ""),
    ("GET", "/tienda1/publico/../../../../etc/shadow", ""),
    ("GET", "/tienda1/publico/caracteristicas.jsp?id=..%2F..%2F..%2Fetc%2Fpasswd", ""),
    ("GET", "/admin/login.php", ""),
    ("GET", "/.env", ""),
    ("GET", "/backup/database.sql", ""),
    ("GET", "/wp-admin/config.php", ""),
    ("GET", "/server-status", ""),
]


# Tarayıcı benzeri standart başlıklar (CSIC 2010 normal trafik yapısıyla uyumlu)
DEFAULT_BROWSER_HEADERS = {
    "Host": "localhost:8080",
    "User-Agent": "Mozilla/5.0 (compatible; Konqueror/3.5; Linux) KHTML/3.5.8 (like Gecko)",
    "Pragma": "no-cache",
    "Cache-control": "no-cache",
    "Accept": "text/xml,application/xml,application/xhtml+xml,text/html;q=0.9,text/plain;q=0.8,image/png,*/*;q=0.5",
    "Accept-Encoding": "x-gzip, x-deflate, gzip, deflate",
    "Accept-Charset": "utf-8, utf-8;q=0.5, *;q=0.5",
    "Accept-Language": "en",
    "Cookie": "JSESSIONID=0123456789ABCDEF0123456789ABCDEF",
    "Connection": "close",
}


def _build_sample(req: dict) -> tuple[str, str, str, dict]:
    parsed = urlparse(req["url"])
    raw_path = parsed.path
    if parsed.query:
        raw_path = f"{raw_path}?{parsed.query}"
    headers = dict(DEFAULT_BROWSER_HEADERS)
    if req.get("user_agent"):
        headers["User-Agent"] = req["user_agent"]
    if req.get("cookie"):
        headers["Cookie"] = req["cookie"]
    if req.get("content_type"):
        headers["Content-Type"] = req["content_type"]
    return (req["method"], raw_path, req.get("body") or "", headers)


def load_normal_samples(
    count: int = NORMAL_SAMPLE_COUNT,
) -> tuple[list[tuple[str, str, str, dict]], list[tuple[str, str, str, dict]]]:
    """normalTrafficTest.txt ve anomalousTrafficTest.txt içindeki tüm test verilerini yükler."""
    normal_requests = parse_http_request("data/normalTrafficTest.txt")
    anomalous_requests = parse_http_request("data/anomalousTrafficTest.txt")

    normal_samples = [_build_sample(req) for req in normal_requests]
    anomalous_samples = [_build_sample(req) for req in anomalous_requests]
    return normal_samples, anomalous_samples


def send_http_request(
    method: str,
    raw_path: str,
    body: str = "",
    custom_headers: dict | None = None,
) -> dict:
    """Yerel sunucuya gerçek TCP/HTTP isteği gönderir ve JSON yanıtını döndürür."""
    conn = HTTPConnection(HOST, PORT, timeout=10)
    headers = dict(custom_headers) if custom_headers is not None else dict(DEFAULT_BROWSER_HEADERS)
    if body:
        headers.setdefault("Content-Type", "application/x-www-form-urlencoded")
        headers["Content-Length"] = str(len(body.encode("latin-1")))
    try:
        conn.request(method, raw_path, body=body.encode("latin-1") if body else None, headers=headers)
        response = conn.getresponse()
        data = response.read().decode("utf-8")
        return json.loads(data)
    finally:
        conn.close()


def main() -> None:
    normal_samples, anomalous_samples = load_normal_samples()

    scenario_groups = [
        ("Normal", 0, normal_samples),
        ("Anomalous", 1, anomalous_samples),
        #("SQL Injection", 1, [(m, p, b, None) for m, p, b in SQLI_SCENARIOS]),
        #("XSS", 1, [(m, p, b, None) for m, p, b in XSS_SCENARIOS]),
        #("Dizin Tarama", 1, [(m, p, b, None) for m, p, b in DIR_SCAN_SCENARIOS]),
    ]

    y_true = []
    y_pred = []
    scores = []

    print(f"Simülasyon başlıyor -> http://{HOST}:{PORT}\n")

    for group_name, true_label, requests in scenario_groups:
        group_flagged = 0
        for method, raw_path, body, headers in requests:
            result = send_http_request(method, raw_path, body, custom_headers=headers)
            pred_label = 1 if result["is_anomaly"] else 0
            group_flagged += pred_label

            y_true.append(true_label)
            y_pred.append(pred_label)
            scores.append(result["anomaly_score"])

        total = len(requests)
        if true_label == 1:
            print(f"[{group_name:14s}] Yakalanan: {group_flagged}/{total}")
        else:
            print(f"[{group_name:14s}] Yanlış alarm (FP): {group_flagged}/{total}")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print("\n--- Canlı Simülasyon Performansı (Düz Isolation Forest) ---")
    print(f"accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"f1:        {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"roc_auc:   {roc_auc_score(y_true, scores):.4f}")
    print(f"matrix:    TN={tn}, FP={fp}, FN={fn}, TP={tp}")


if __name__ == "__main__":
    main()

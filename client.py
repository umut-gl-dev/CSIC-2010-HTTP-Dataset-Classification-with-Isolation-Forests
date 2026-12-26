import argparse
from collections import defaultdict

import requests

# CSIC 2010 normal trafik başlık profiline yakın standart istemci başlıkları
BASE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; Konqueror/3.5; Linux) KHTML/3.5.8 (like Gecko)",
    "Pragma": "no-cache",
    "Cache-control": "no-cache",
    "Accept": "text/xml,application/xml,application/xhtml+xml,text/html;q=0.9,text/plain;q=0.8",
    "Accept-Encoding": "x-gzip, x-deflate, gzip, deflate",
    "Accept-Charset": "utf-8, utf-8;q=0.5, *;q=0.5",
    "Accept-Language": "en",
    "Cookie": "JSESSIONID=1234567890ABCDEF1234567890ABCDEF",
}


def build_test_scenarios() -> list[dict]:
    """Kontrollü yerel test için normal ve saldırı HTTP senaryolarını oluşturur."""
    return [
        # --- NORMAL SENARYOLAR (true_label=0) ---
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/index.jsp"},
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/publico/carrito.jsp"},
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/publico/miembros.jsp"},
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/publico/pagar.jsp"},
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/publico/anadir.jsp?id=2&nombre=Vino+Rioja&precio=12&cantidad=1"},
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/publico/anadir.jsp?id=3&nombre=Jamon+Serrano&precio=39&cantidad=2"},
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/publico/caracteristicas.jsp?id=1"},
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/publico/autenticar.jsp?modo=entrar&login=ana&pwd=abc123"},
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/publico/entrar.jsp?errorMsg=Credenciales+incorrectas"},
        {"scenario": "normal", "true_label": 0, "method": "GET", "path": "/tienda1/publico/anadir.jsp?id=4&nombre=Queso+Manchego&precio=18&cantidad=1"},
        {"scenario": "normal", "true_label": 0, "method": "POST", "path": "/tienda1/publico/autenticar.jsp", "data": "modo=entrar&login=carlos&pwd=pass456&remember=on"},
        {"scenario": "normal", "true_label": 0, "method": "POST", "path": "/tienda1/publico/anadir.jsp", "data": "id=2&nombre=Vino+Rioja&precio=12&cantidad=3&B1=Anadir"},
        {"scenario": "normal", "true_label": 0, "method": "POST", "path": "/tienda1/publico/caracteristicas.jsp", "data": "id=3&modo=ver"},
        {"scenario": "normal", "true_label": 0, "method": "POST", "path": "/tienda1/publico/entrar.jsp", "data": "modo=entrar&login=maria&pwd=secret78"},
        {"scenario": "normal", "true_label": 0, "method": "POST", "path": "/tienda1/publico/anadir.jsp", "data": "id=5&nombre=Aceite+Oliva&precio=15&cantidad=2&B1=Anadir"},

        # --- SQL INJECTION (true_label=1) ---
        {"scenario": "sqli", "true_label": 1, "method": "GET", "path": "/tienda1/publico/anadir.jsp?id=2%27+OR+1=1--"},
        {"scenario": "sqli", "true_label": 1, "method": "GET", "path": "/tienda1/publico/caracteristicas.jsp?id=1+UNION+SELECT+user,password+FROM+users--"},
        {"scenario": "sqli", "true_label": 1, "method": "GET", "path": "/tienda1/publico/autenticar.jsp?modo=entrar&login=admin%27+OR+1=1/*&pwd=x"},
        {"scenario": "sqli", "true_label": 1, "method": "GET", "path": "/tienda1/publico/anadir.jsp?id=1;DROP+TABLE+pedidos;--"},
        {"scenario": "sqli", "true_label": 1, "method": "POST", "path": "/tienda1/publico/autenticar.jsp", "data": "modo=entrar&login=admin%27+OR+1=1--&pwd=123456"},
        {"scenario": "sqli", "true_label": 1, "method": "POST", "path": "/tienda1/publico/caracteristicas.jsp", "data": "id=1+AND+SLEEP(5)--&modo=ver"},

        # --- XSS (true_label=1) ---
        {"scenario": "xss", "true_label": 1, "method": "GET", "path": "/tienda1/publico/entrar.jsp?errorMsg=%3Cscript%3Ealert(1)%3C/script%3E"},
        {"scenario": "xss", "true_label": 1, "method": "GET", "path": "/tienda1/publico/anadir.jsp?id=2&nombre=%3Cimg+src=x+onerror=alert(1)%3E"},
        {"scenario": "xss", "true_label": 1, "method": "GET", "path": "/tienda1/publico/autenticar.jsp?modo=entrar&login=javascript:alert(document.cookie)"},
        {"scenario": "xss", "true_label": 1, "method": "GET", "path": "/tienda1/publico/entrar.jsp?errorMsg=%3Csvg/onload=alert(1)%3E"},
        {"scenario": "xss", "true_label": 1, "method": "POST", "path": "/tienda1/publico/anadir.jsp", "data": "id=2&nombre=<script>alert('xss')</script>&precio=12&cantidad=1"},
        {"scenario": "xss", "true_label": 1, "method": "POST", "path": "/tienda1/publico/entrar.jsp", "data": "errorMsg=<iframe src='javascript:alert(1)'></iframe>"},

        # --- DİZİN TARAMA / PATH TRAVERSAL (true_label=1) ---
        {"scenario": "directory_scan", "true_label": 1, "method": "GET", "path": "/tienda1/publico/anadir.jsp?file=../../../etc/passwd"},
        {"scenario": "directory_scan", "true_label": 1, "method": "GET", "path": "/tienda1/publico/caracteristicas.jsp?page=%252e%252e%252f%252e%252e%252fetc%252fpasswd"},
        {"scenario": "directory_scan", "true_label": 1, "method": "GET", "path": "/admin/config.php"},
        {"scenario": "directory_scan", "true_label": 1, "method": "GET", "path": "/.env"},
        {"scenario": "directory_scan", "true_label": 1, "method": "GET", "path": "/wp-admin/install.php"},
        {"scenario": "directory_scan", "true_label": 1, "method": "GET", "path": "/backup/database.sql.bak"},
        {"scenario": "directory_scan", "true_label": 1, "method": "GET", "path": "/tienda1/WEB-INF/web.xml%00.jsp"},
    ]


def run_client(base_url: str, timeout: int = 10) -> dict[str, dict[str, int]]:
    base_url = base_url.rstrip("/")
    session = requests.Session()
    summary: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "detected_anomaly": 0, "detected_normal": 0})

    for item in build_test_scenarios():
        url = f"{base_url}{item['path']}"
        headers = {
            **BASE_HEADERS,
            "X-Test-Scenario": item["scenario"],
            "X-True-Label": str(item["true_label"]),
        }
        data = item.get("data")
        if item["method"] == "POST" and data is not None:
            headers["Content-Type"] = "application/x-www-form-urlencoded"

        resp = session.request(
            method=item["method"],
            url=url,
            headers=headers,
            data=data,
            timeout=timeout,
            allow_redirects=False,
        )
        payload = resp.json()
        pred_label = payload["prediction"]
        sc = item["scenario"]
        summary[sc]["total"] += 1
        if pred_label == "anomaly":
            summary[sc]["detected_anomaly"] += 1
        else:
            summary[sc]["detected_normal"] += 1

        print(
            f"[{sc:14s}] {item['method']:4s} {resp.status_code} -> {pred_label:7s} "
            f"(if_score={payload['if_score']:+.4f}, rules={payload['rules_triggered']}) "
            f"{item['path']}"
        )

    print("\n--- Senaryo Ozeti ---")
    for sc, stats in summary.items():
        print(
            f"{sc:14s}: toplam={stats['total']:2d}, "
            f"anomali={stats['detected_anomaly']:2d}, normal={stats['detected_normal']:2d}"
        )
    return dict(summary)


def main():
    parser = argparse.ArgumentParser(description="HTTP Anomali Tespit Test Istemcisi")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    run_client(args.url)


if __name__ == "__main__":
    main()

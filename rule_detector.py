import re
import numpy as np

from extract_http_features import _fully_unquote

# Eğitim verisinde (normal trafikte) hiç görülmeyen kesin saldırı kalıpları
_XSS_PATTERN_RE = re.compile(
    r"(?:<\s*script|javascript:|on\w+\s*=|alert\s*\(|eval\s*\("
    r"|document\.cookie|<\s*img|<\s*svg|<\s*iframe)",
    re.IGNORECASE,
)


def check_request_rules(request: dict) -> list[str]:
    """Tek bir HTTP isteğini kesin kural setiyle kontrol eder, tetiklenen kuralları döndürür."""
    url = request.get("url") or ""
    body = request.get("body") or ""

    decoded_url = _fully_unquote(url)
    decoded_body = _fully_unquote(body)
    combined_decoded = f"{decoded_url} {decoded_body}"

    triggered = []

    # Çift URL encoding (%25xx) kontrolü
    if "%25" in url:
        triggered.append("double_encoding")

    # XSS kalıp kontrolü
    if _XSS_PATTERN_RE.search(combined_decoded):
        triggered.append("xss_pattern")

    # Null byte (%00 veya \x00) enjeksiyonu kontrolü
    if "\x00" in combined_decoded or "%00" in url.lower():
        triggered.append("null_byte")

    # CRLF (satır sonu) enjeksiyonu kontrolü
    if "\r" in decoded_url or "\n" in decoded_url:
        triggered.append("crlf")

    return triggered


def predict_rule_anomalies(requests: list[dict]) -> tuple[np.ndarray, dict[str, int]]:
    """
    İstek listesini kural tabanlı katmandan geçirir.
    Isolation Forest ile uyumlu olacak şekilde 1 (normal), -1 (anomali) döndürür.
    """
    predictions = np.ones(len(requests), dtype=int)
    rule_counts: dict[str, int] = {
        "double_encoding": 0,
        "xss_pattern": 0,
        "null_byte": 0,
        "crlf": 0,
    }

    for i, req in enumerate(requests):
        triggered = check_request_rules(req)
        if triggered:
            predictions[i] = -1
            for rule in triggered:
                rule_counts[rule] += 1

    return predictions, rule_counts

import math
import re
from collections import Counter
from urllib.parse import unquote, urlparse

_PERCENT_ENCODING_RE = re.compile(r"%[0-9a-fA-F]{2}")
_SPECIAL_CHARS = set("'\"<>;()={}[\\]|&$#`~^*!@:")
_URL_SPECIAL_CHAR_RE = re.compile(r"[^a-zA-Z0-9/]")
_SQL_KEYWORD_RE = re.compile(
    r"(?:\b(?:select|union|insert|update|delete|drop|alter|exec|where|from|sleep|benchmark)\b"
    r"|or\s+1\s*=\s*1|--|/\*)",
    re.IGNORECASE,
)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def _safe_int(value) -> int:
    if value is None:
        return 0
    try:
        return int(value)
    except (ValueError, TypeError):
        return 0


def _fully_unquote(text: str, max_passes: int = 2) -> str:
    result = text
    for _ in range(max_passes):
        decoded = unquote(result)
        if decoded == result:
            break
        result = decoded
    return result


def _extract_single_request_features(request: dict) -> dict:
    method = (request.get("method") or "").upper()
    url = request.get("url") or ""
    path = request.get("path") or ""
    content_type = request.get("content_type") or ""
    body = request.get("body") or ""
    raw_request = request.get("raw_request") or ""

    query_params = request.get("query_params") or {}
    body_params = request.get("body_params") or {}
    all_params = request.get("all_params") or {}

    # Parser'dan gelen query bilgisini kullan, yoksa geriye dönük uyum için urlparse() çalıştır
    query = request.get("query")
    if query is None:
        query = urlparse(url).query

    decoded_url = _fully_unquote(url)
    decoded_body = _fully_unquote(body)
    combined_decoded = f"{decoded_url} {decoded_body}"

    param_keys = list(all_params.keys())
    param_values = [
        str(val)
        for values in all_params.values()
        for val in (values if isinstance(values, list) else [values])
    ]
    concatenated_param_values = "".join(param_values)

    url_length = len(url)
    body_length = len(body)
    digit_count = sum(ch.isdigit() for ch in url)
    path_segments = [seg for seg in path.split("/") if seg]
    special_char_count = sum(ch in _SPECIAL_CHARS for ch in combined_decoded)
    combined_decoded_len = len(combined_decoded)

    return {
        # Metot özelliği: method_get ve method_post birbirinin tersi olduğu için tek sütun yeterli
        "is_post": int(method == "POST"),
        # Yapı ve başlık (header) özellikleri
        "header_count": _safe_int(request.get("header_count")),
        "has_content_type": int(bool(content_type)),
        "body_length": body_length,
        "raw_request_length": len(raw_request),
        # URL ve path özellikleri
        "url_length": url_length,
        "path_length": len(path),
        "path_depth": len(path_segments),
        "query_length": len(query),
        "url_entropy": _shannon_entropy(url),
        "url_digit_ratio": (digit_count / url_length) if url_length else 0.0,
        "url_special_char_count": len(_URL_SPECIAL_CHAR_RE.findall(url)),
        "url_encoded_char_count": len(_PERCENT_ENCODING_RE.findall(url)),
        # Parametre özellikleri (toplam sayı doğrusal tekrarlı olduğu için çıkarıldı)
        "query_param_count": len(query_params),
        "body_param_count": len(body_params),
        "param_key_max_length": max((len(k) for k in param_keys), default=0),
        "param_value_max_length": max((len(v) for v in param_values), default=0),
        "param_value_avg_length": (
            sum(len(v) for v in param_values) / len(param_values)
            if param_values
            else 0.0
        ),
        "param_values_entropy": _shannon_entropy(concatenated_param_values),
        # Payload ve anomali göstergesi özellikleri
        "special_char_count": special_char_count,
        # Uzunluktan bağımsız karşılaştırma için özel karakter oranı
        "special_char_ratio": (
            special_char_count / combined_decoded_len
            if combined_decoded_len
            else 0.0
        ),
        "sql_keyword_count": len(_SQL_KEYWORD_RE.findall(combined_decoded)),
        "non_ascii_char_count": sum(ord(ch) > 127 for ch in combined_decoded),
        "body_entropy": _shannon_entropy(body),
    }


def extract_http_features(requests: list[dict]) -> list[dict]:
    """Extract numerical features from parse_http_request output."""
    return [_extract_single_request_features(req) for req in requests]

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


def fit_context_reference(requests: list[dict]) -> dict:
    """
    Yalnızca eğitim verisinden (normal trafik) path ve parametre referans
    istatistiklerini öğrenir. Test verisinden hiçbir bilgi alınmaz.
    """
    path_counts: Counter[str] = Counter()
    path_url_lens: dict[str, list[int]] = {}
    path_body_lens: dict[str, list[int]] = {}
    path_params: dict[str, set[str]] = {}
    all_url_lens: list[int] = []
    all_body_lens: list[int] = []

    for req in requests:
        path = req.get("path") or ""
        url_len = len(req.get("url") or "")
        body_len = len(req.get("body") or "")
        req_params = (req.get("all_params") or {}).keys()

        path_counts[path] += 1
        path_url_lens.setdefault(path, []).append(url_len)
        path_body_lens.setdefault(path, []).append(body_len)
        path_params.setdefault(path, set()).update(req_params)
        all_url_lens.append(url_len)
        all_body_lens.append(body_len)

    def _mean_std(values: list[int]) -> tuple[float, float]:
        if not values:
            return 0.0, 1.0
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / len(values)
        return mean, math.sqrt(var)

    global_url_mean, global_url_std = _mean_std(all_url_lens)
    global_body_mean, global_body_std = _mean_std(all_body_lens)

    path_url_stats = {p: _mean_std(vals) for p, vals in path_url_lens.items()}
    path_body_stats = {p: _mean_std(vals) for p, vals in path_body_lens.items()}

    return {
        "path_counts": path_counts,
        "path_url_stats": path_url_stats,
        "path_body_stats": path_body_stats,
        "path_params": path_params,
        "global_url_stats": (global_url_mean, global_url_std),
        "global_body_stats": (global_body_mean, global_body_std),
    }


def _extract_single_request_features(
    request: dict,
    context: dict | None = None,
) -> dict:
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
    raw_request_length = len(raw_request)
    digit_count = sum(ch.isdigit() for ch in url)
    path_segments = [seg for seg in path.split("/") if seg]
    url_special_char_count = len(_URL_SPECIAL_CHAR_RE.findall(url))
    param_value_max_length = max((len(v) for v in param_values), default=0)
    param_value_avg_length = (
        sum(len(v) for v in param_values) / len(param_values)
        if param_values
        else 0.0
    )
    special_char_count = sum(ch in _SPECIAL_CHARS for ch in combined_decoded)
    combined_decoded_len = len(combined_decoded)

    features = {
        # Metot özelliği: method_get ve method_post birbirinin tersi olduğu için tek sütun yeterli
        "is_post": int(method == "POST"),
        # Yapı ve başlık (header) özellikleri
        "header_count": _safe_int(request.get("header_count")),
        "has_content_type": int(bool(content_type)),
        "body_length": body_length,
        "raw_request_length": raw_request_length,
        "header_length": max(raw_request_length - body_length - url_length, 0),
        # URL ve path özellikleri
        "url_length": url_length,
        "path_length": len(path),
        "path_depth": len(path_segments),
        "query_length": len(query),
        "url_entropy": _shannon_entropy(url),
        "url_digit_ratio": (digit_count / url_length) if url_length else 0.0,
        "url_special_char_count": url_special_char_count,
        "url_special_char_ratio": (
            url_special_char_count / url_length if url_length else 0.0
        ),
        "url_encoded_char_count": len(_PERCENT_ENCODING_RE.findall(url)),
        # Parametre özellikleri (toplam sayı doğrusal tekrarlı olduğu için çıkarıldı)
        "query_param_count": len(query_params),
        "body_param_count": len(body_params),
        "param_key_max_length": max((len(k) for k in param_keys), default=0),
        "param_value_max_length": param_value_max_length,
        "param_value_avg_length": param_value_avg_length,
        "param_value_len_spread": param_value_max_length - param_value_avg_length,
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

    # Bağlamsal referans özellikleri (yalnızca normal eğitim verisinden öğrenilir)
    if context is not None:
        path_count = context["path_counts"].get(path, 0)
        url_mean, url_std = context["path_url_stats"].get(
            path, context["global_url_stats"]
        )
        body_mean, body_std = context["path_body_stats"].get(
            path, context["global_body_stats"]
        )

        # Bilinmeyen path için frekans 0 olur; nadir ve yeni path'leri Isolation Forest ayırabilir
        features["path_log_freq"] = math.log1p(path_count)
        # Path'in normal uzunluk dağılımından ne kadar saptığı (z-score)
        features["url_len_zscore"] = abs(url_length - url_mean) / max(url_std, 1.0)
        features["body_len_zscore"] = abs(body_length - body_mean) / max(body_std, 1.0)

    return features


def extract_http_features(
    requests: list[dict],
    context: dict | None = None,
) -> list[dict]:
    """Extract numerical features from parse_http_request output."""
    return [_extract_single_request_features(req, context=context) for req in requests]

"""Low-dimensional, leakage-free HTTP feature engineering for Isolation Forest.

Design principles (Why we avoid TF-IDF & prevent Data Leakage):
1. Isolation Forest partitions space by randomly picking a feature and a uniform split
   between [min, max] in each tree node. High-dimensional sparse matrices (such as TF-IDF
   with thousands of zero columns) blind random splits due to the Curse of Dimensionality.
2. Furthermore, discrete binary flags that are nearly constant on normal training data have
   zero/low variance during `fit(X_train)`, preventing Isolation Trees from placing splits
   in the tail. Combining structural counts with continuous statistical surprise metrics
   fitted ONLY on normal traffic (`max_bigram_nll`, `param_profile_deviation`) creates a
   natural sparse upper tail in `X_train` so Isolation Trees isolate anomalies in very few splits.
3. Multi-pass URL decoding (up to 3 passes) uncovers single- and double-encoded SQLi, XSS,
   and CRLF response-splitting payloads (e.g. `%250D%250ASet-cookie%253A...`) before
   measuring special characters, Shannon entropy, and non-ASCII/control ratios.
4. All statistical tables (`path_freq_map`, `bigram_nll_map`, `param_profiles`) are fitted
   EXCLUSIVELY on `normalTrafficTraining.txt`. Test data is never inspected during `fit()`.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import math
from typing import Iterable, Sequence
from urllib.parse import parse_qsl, unquote_plus

import numpy as np
import pandas as pd

from src.parser import HTTPRequestRecord

SUSPICIOUS_SPECIAL_CHARS = frozenset("'\"<>;(){}[]$|`\\~^%\r\n\x00@!*")
UNSEEN_PATH_CODE = -1.0

# 19 dense, interpretable features (strictly within the 10-20 column target; no TF-IDF)
FEATURE_COLUMNS: list[str] = [
    "method_code",
    "raw_len",
    "path_len",
    "header_count",
    "has_cookie",
    "has_user_agent",
    "has_content_length",
    "param_count",
    "param_avg_len",
    "param_max_len",
    "special_char_count",
    "max_consecutive_special",
    "payload_entropy",
    "non_ascii_ratio",
    "path_freq",
    "max_bigram_nll",
    "param_profile_deviation",
    "window_req_rate",
    "window_404_count",
]


def multi_url_decode(text: str, max_passes: int = 3) -> str:
    """Iteratively URL-decode `text` (up to `max_passes`) to uncover nested percent-encoding.

    Uses `latin-1` byte-preserving mapping so ISO-8859-1 octets (e.g. `%F1` in Spanish text
    or raw overflow bytes `%80`-`%FF`) retain distinct character values instead of collapsing
    into identical replacement characters (`\\ufffd`).
    """
    if not text:
        return ""
    current = text
    for _ in range(max(1, max_passes)):
        if "%" not in current and "+" not in current:
            break
        decoded = unquote_plus(current, encoding="latin-1")
        if decoded == current:
            break
        current = decoded
    return current


def shannon_entropy(text: str) -> float:
    """Compute Shannon character entropy H(X) = -sum(p_i * log2(p_i)) in bits per symbol."""
    length = len(text)
    if length == 0:
        return 0.0
    counts = Counter(text)
    log2 = math.log2
    return -sum((cnt / length) * log2(cnt / length) for cnt in counts.values())


def max_consecutive_special_chars(text: str) -> int:
    """Return the longest contiguous run of non-alphanumeric, non-whitespace characters."""
    if not text:
        return 0
    max_run = 0
    cur_run = 0
    for ch in text:
        if not ch.isalnum() and not ch.isspace():
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return max_run


def non_ascii_or_control_ratio(text: str) -> float:
    """Compute fraction of characters that are non-ASCII (>127) or control chars (<32, excl. tab)."""
    length = len(text)
    if length == 0:
        return 0.0
    flagged = sum(1 for ch in text if ord(ch) > 127 or (ord(ch) < 32 and ch != "\t"))
    return flagged / length


def extract_raw_parameters(record: HTTPRequestRecord) -> list[tuple[str, str]]:
    """Extract (key, value) pairs from URL query string and URL-encoded form body."""
    pairs: list[tuple[str, str]] = []
    if record.query:
        pairs.extend(parse_qsl(record.query, keep_blank_values=True))

    if record.body:
        content_type = record.headers.get("content-type", "").lower()
        if "urlencoded" in content_type or "=" in record.body or "&" in record.body:
            body_pairs = parse_qsl(record.body, keep_blank_values=True)
            if body_pairs:
                pairs.extend(body_pairs)
            else:
                pairs.append(("__raw_body__", record.body))
        else:
            pairs.append(("__raw_body__", record.body))
    return pairs


class SlidingWindowTracker:
    """Per-IP sliding time window tracker for request rate and HTTP 403/404 burst counting."""

    def __init__(self, window_seconds: float = 10.0) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds pozitif bir sayı olmalıdır.")
        self.window_seconds = float(window_seconds)
        self._events_by_ip: dict[str, deque[tuple[float, int]]] = {}

    def reset(self) -> None:
        """Clear all per-IP window queues."""
        self._events_by_ip.clear()

    def update_and_query(self, ip: str, timestamp: float, status_code: int) -> tuple[float, float]:
        """Insert `(timestamp, status_code)` for `ip` and return `(req_rate, count_404_403)`."""
        q = self._events_by_ip.setdefault(ip, deque())
        if q and timestamp < q[-1][0]:
            q.clear()
        cutoff = timestamp - self.window_seconds
        while q and q[0][0] < cutoff:
            q.popleft()
        q.append((timestamp, status_code))

        req_rate = len(q) / self.window_seconds
        err_count = float(sum(1 for _, code in q if code in {403, 404}))
        return req_rate, err_count


class HTTPFeatureExtractor:
    """Leakage-free 19-feature extractor fitted strictly on `normalTrafficTraining.txt`."""

    def __init__(
        self,
        url_decode_passes: int = 3,
        window_seconds: float = 10.0,
    ) -> None:
        self.url_decode_passes = url_decode_passes
        self.window_seconds = window_seconds
        self.path_freq_map: dict[str, float] = {}
        self.known_paths: set[str] = set()
        self.bigram_nll_map: dict[str, float] = {}
        self.unseen_bigram_nll: float = 20.0
        # Maps (decoded_path, decoded_param_key) -> (mean_len, std_len, mean_digit_ratio)
        self.param_profiles: dict[tuple[str, str], tuple[float, float, float]] = {}
        self.is_fitted: bool = False

    def fit(self, normal_train_records: Sequence[HTTPRequestRecord]) -> HTTPFeatureExtractor:
        """Fit path frequencies, character 2-gram NLL, and parameter profiles on normal data only."""
        total = len(normal_train_records)
        if total == 0:
            raise ValueError("Eğitim veri seti boş olamaz.")

        path_counts: Counter[str] = Counter()
        bigram_counts: Counter[str] = Counter()
        total_bigrams = 0
        param_accum: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])

        passes = self.url_decode_passes
        for rec in normal_train_records:
            dec_path = multi_url_decode(rec.path, passes)
            dec_query = multi_url_decode(rec.query, passes)
            dec_body = multi_url_decode(rec.body, passes)

            path_counts[dec_path] += 1

            sig = f"{rec.method.upper()} {dec_path}?{dec_query}&{dec_body}"
            for i in range(len(sig) - 1):
                bigram_counts[sig[i : i + 2]] += 1
            total_bigrams += max(0, len(sig) - 1)

            for raw_k, raw_v in extract_raw_parameters(rec):
                dk = multi_url_decode(raw_k, passes)
                dv = multi_url_decode(raw_v, passes)
                vlen = float(len(dv))
                digit_ratio = sum(1 for c in dv if c.isdigit()) / vlen if vlen > 0 else 0.0
                acc = param_accum[(dec_path, dk)]
                acc[0] += 1.0
                acc[1] += vlen
                acc[2] += vlen * vlen
                acc[3] += digit_ratio

        self.path_freq_map = {p: cnt / total for p, cnt in path_counts.items()}
        self.known_paths = set(self.path_freq_map.keys())

        vocab_size = len(bigram_counts) + 1
        denom = float(total_bigrams + vocab_size)
        self.unseen_bigram_nll = -math.log2(1.0 / denom)
        self.bigram_nll_map = {
            bg: -math.log2((cnt + 1.0) / denom) for bg, cnt in bigram_counts.items()
        }

        self.param_profiles = {}
        for key, (n, sum_l, sum_l2, sum_dr) in param_accum.items():
            mean_l = sum_l / n
            variance = max(0.0, (sum_l2 / n) - (mean_l * mean_l))
            std_l = max(1.0, math.sqrt(variance))
            mean_dr = sum_dr / n
            self.param_profiles[key] = (mean_l, std_l, mean_dr)

        self.is_fitted = True
        return self

    def _extract_row_tuple(
        self,
        rec: HTTPRequestRecord,
        tracker: SlidingWindowTracker | None,
    ) -> tuple[float, ...]:
        """Fast internal tuple builder for DataFrame construction."""
        passes = self.url_decode_passes
        method_upper = rec.method.upper()
        if method_upper == "GET":
            method_code = 0.0
        elif method_upper == "POST":
            method_code = 1.0
        else:
            method_code = 2.0

        dec_path = multi_url_decode(rec.path, passes)
        dec_query = multi_url_decode(rec.query, passes)
        dec_body = multi_url_decode(rec.body, passes)

        hdrs = rec.headers
        has_cookie = 1.0 if "cookie" in hdrs else 0.0
        has_ua = 1.0 if "user-agent" in hdrs else 0.0
        if rec.content_length_mismatch:
            has_cl = -1.0
        elif "content-length" in hdrs:
            has_cl = 1.0
        else:
            has_cl = 0.0

        raw_params = extract_raw_parameters(rec)
        decoded_params = [
            (multi_url_decode(k, passes), multi_url_decode(v, passes))
            for k, v in raw_params
        ]
        param_count = float(len(decoded_params))
        if decoded_params:
            val_lens = [len(v) for _, v in decoded_params]
            param_avg_len = float(sum(val_lens) / len(val_lens))
            param_max_len = float(max(val_lens))
        else:
            param_avg_len = 0.0
            param_max_len = 0.0

        inspected_parts = [dec_path]
        max_param_dev = 0.0
        profiles = self.param_profiles
        for dk, dv in decoded_params:
            inspected_parts.append(dk)
            inspected_parts.append(dv)
            prof = profiles.get((dec_path, dk))
            if prof is None:
                # Unseen (path, param_key) combination relative to normal training schema
                if 15.0 > max_param_dev:
                    max_param_dev = 15.0
            else:
                vlen = float(len(dv))
                dr = sum(1 for c in dv if c.isdigit()) / vlen if vlen > 0 else 0.0
                dev = abs(vlen - prof[0]) / prof[1] + 5.0 * abs(dr - prof[2])
                if dev > max_param_dev:
                    max_param_dev = dev

        if not decoded_params and dec_path not in self.path_freq_map:
            max_param_dev = 10.0

        if not decoded_params and (dec_query or dec_body):
            inspected_parts.append(dec_query)
            inspected_parts.append(dec_body)

        joined_segments = " ".join(s for s in inspected_parts if s)
        special_cnt = float(sum(1 for ch in joined_segments if ch in SUSPICIOUS_SPECIAL_CHARS))
        if "../" in dec_path or "..\\" in dec_path or "~" in dec_path:
            special_cnt += 3.0

        full_payload = (
            f"{dec_path}?{dec_query}\n{dec_body}" if (dec_query or dec_body) else dec_path
        )
        max_consec_special = float(max_consecutive_special_chars(joined_segments))
        entropy_val = float(shannon_entropy(full_payload))
        non_ascii_val = float(non_ascii_or_control_ratio(full_payload))

        path_freq = self.path_freq_map.get(dec_path, UNSEEN_PATH_CODE)

        sig = f"{method_upper} {dec_path}?{dec_query}&{dec_body}"
        bg_map = self.bigram_nll_map
        unseen_nll = self.unseen_bigram_nll
        if len(sig) > 1:
            max_bg_nll = max(bg_map.get(sig[i : i + 2], unseen_nll) for i in range(len(sig) - 1))
        else:
            max_bg_nll = unseen_nll

        if tracker is not None:
            req_rate, err_404_cnt = tracker.update_and_query(
                ip=rec.ip,
                timestamp=rec.timestamp,
                status_code=rec.status_code,
            )
        else:
            req_rate, err_404_cnt = 0.1, 0.0

        return (
            method_code,
            float(rec.raw_len),
            float(len(dec_path)),
            float(rec.header_count + rec.malformed_header_count),
            has_cookie,
            has_ua,
            has_cl,
            param_count,
            param_avg_len,
            param_max_len,
            special_cnt,
            max_consec_special,
            entropy_val,
            non_ascii_val,
            float(path_freq),
            float(max_bg_nll),
            float(max_param_dev),
            float(req_rate),
            float(err_404_cnt),
        )

    def transform_one(
        self,
        rec: HTTPRequestRecord,
        tracker: SlidingWindowTracker | None = None,
    ) -> dict[str, float]:
        """Transform a single `HTTPRequestRecord` into a 19-feature dictionary."""
        if not self.is_fitted:
            raise RuntimeError("HTTPFeatureExtractor kullanılmadan önce fit() çağrılmalıdır.")
        vals = self._extract_row_tuple(rec, tracker)
        return dict(zip(FEATURE_COLUMNS, vals))

    def transform(
        self,
        records: Iterable[HTTPRequestRecord],
        use_window_tracker: bool = True,
        tracker: SlidingWindowTracker | None = None,
    ) -> pd.DataFrame:
        """Transform an iterable of HTTP records into a 19-column Pandas DataFrame."""
        if not self.is_fitted:
            raise RuntimeError("HTTPFeatureExtractor kullanılmadan önce fit() çağrılmalıdır.")

        if not use_window_tracker:
            active_tracker = None
        else:
            active_tracker = (
                tracker if tracker is not None else SlidingWindowTracker(self.window_seconds)
            )

        rows = [self._extract_row_tuple(rec, active_tracker) for rec in records]
        if not rows:
            return pd.DataFrame(columns=FEATURE_COLUMNS, dtype=np.float64)
        return pd.DataFrame.from_records(rows, columns=FEATURE_COLUMNS)

    def fit_transform(
        self,
        normal_train_records: Sequence[HTTPRequestRecord],
        use_window_tracker: bool = True,
    ) -> pd.DataFrame:
        """Fit strictly on `normal_train_records` and return its 19-column feature DataFrame."""
        self.fit(normal_train_records)
        return self.transform(normal_train_records, use_window_tracker=use_window_tracker)

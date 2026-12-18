"""Resilient parser for raw CSIC 2010 HTTP request blocks and single-line access logs.

Why this module matters:
- CSIC 2010 stores multi-line raw HTTP requests (Request-Line, Headers, blank line, Body)
  rather than single-line Apache/Nginx access logs, and lacks IP, timestamp, and HTTP status codes.
- In production WAF / log monitoring, incoming events may arrive either as raw HTTP payloads
  or as Apache/Nginx combined access log lines, and attackers intentionally send malformed
  Content-Length headers, mixed CRLF/LF line endings, or non-UTF8 bytes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
import re
from typing import Iterable, Iterator
from urllib.parse import urlsplit
import numpy as np

# Matches standard and unusual HTTP request start lines: e.g. "GET http://localhost:8080/a.jsp?x=1 HTTP/1.1"
REQUEST_LINE_RE = re.compile(
    r"^(GET|POST|PUT|DELETE|HEAD|OPTIONS|TRACE|CONNECT|PATCH)\s+(\S+)\s+(HTTP/\d\.\d)\s*$",
    re.IGNORECASE,
)

# Matches Apache/Nginx Combined or Common Log Format lines for live/simulated log streams:
# e.g. 192.168.1.10 - - [18/Dec/2026:20:15:02 +0300] "GET /login.jsp?u=admin HTTP/1.1" 200 412 "-" "Mozilla/5.0"
APACHE_LOG_RE = re.compile(
    r'^(?P<ip>\S+)\s+\S+\s+\S+\s+\[(?P<ts>[^\]]+)\]\s+'
    r'"(?P<method>[A-Z]+)\s+(?P<url>\S+)\s+(?P<proto>HTTP/\d\.\d)"\s+'
    r'(?P<status>\d{3})\s+(?P<size>\S+)'
    r'(?:\s+"(?P<referer>[^"]*)"\s+"(?P<ua>[^"]*)")?'
)

FORBIDDEN_EXTENSIONS = (".bak", ".inc", ".old", ".sql", ".conf", ".ini", ".cfg", ".env", "~")


@dataclass(slots=True)
class HTTPRequestRecord:
    """Normalized representation of a single HTTP request/log event."""

    method: str
    url: str
    path: str
    query: str
    protocol: str
    headers: dict[str, str] = field(default_factory=dict)
    header_count: int = 0
    malformed_header_count: int = 0
    body: str = ""
    raw_len: int = 0
    content_length_mismatch: bool = False
    timestamp: float = 0.0
    ip: str = "127.0.0.1"
    status_code: int = 200

    def to_dict(self) -> dict[str, object]:
        """Convert record to a plain dictionary suitable for DataFrame construction."""
        return asdict(self)


def _split_url_safe(raw_url: str) -> tuple[str, str]:
    """Extract path and query string without crashing on malformed brackets or schemes."""
    try:
        parsed = urlsplit(raw_url)
        path = parsed.path or "/"
        query = parsed.query or ""
        return path, query
    except ValueError:
        # Fallback for malformed IPv6 brackets like http://[::1/foo?bar=1
        if "?" in raw_url:
            left, query = raw_url.split("?", 1)
        else:
            left, query = raw_url, ""
        # Strip scheme + netloc if present
        if "://" in left:
            after_scheme = left.split("://", 1)[1]
            slash_idx = after_scheme.find("/")
            path = after_scheme[slash_idx:] if slash_idx != -1 else "/"
        else:
            path = left or "/"
        return path, query


def _simulate_event_metadata(
    method: str,
    path: str,
    rng: np.random.Generator,
    current_ts: float,
    ip_pool: list[str],
    known_paths: set[str] | None = None,
    base_error_prob: float = 0.02,
) -> tuple[float, str, int]:
    """Generate realistic (timestamp, ip, status_code) metadata for raw HTTP blocks.

    Note on zero data leakage:
    - Never inspects dataset filenames or ground-truth anomaly labels.
    - If `known_paths` (learned solely from normalTrafficTraining.txt) is supplied during
      stream simulation, requests targeting unknown endpoints yield realistic 404/403 codes;
      otherwise only a small background 404 noise (`base_error_prob`) is emitted.
    """
    # Exponential inter-arrival time (~1.2s average between normal requests across pool)
    next_ts = current_ts + float(rng.exponential(scale=1.2))
    ip = ip_pool[int(rng.integers(0, len(ip_pool)))]

    lower_path = path.lower()
    if method.upper() in {"PUT", "DELETE", "TRACE", "CONNECT"}:
        status_code = 403 if rng.random() < 0.85 else 405
    elif lower_path.endswith(FORBIDDEN_EXTENSIONS):
        status_code = 403 if rng.random() < 0.5 else 404
    elif known_paths is not None and path not in known_paths:
        status_code = 404 if rng.random() < 0.92 else 403
    else:
        status_code = 404 if rng.random() < base_error_prob else 200

    return next_ts, ip, status_code


def parse_apache_log_line(line: str) -> HTTPRequestRecord | None:
    """Parse a single Apache/Nginx Combined or Common access log line if it matches."""
    match = APACHE_LOG_RE.match(line.strip())
    if not match:
        return None

    gd = match.groupdict()
    method = gd["method"].upper()
    raw_url = gd["url"]
    path, query = _split_url_safe(raw_url)

    try:
        dt = datetime.strptime(gd["ts"], "%d/%b/%Y:%H:%M:%S %z")
        ts = dt.timestamp()
    except ValueError:
        ts = 0.0

    headers: dict[str, str] = {"host": "localhost"}
    header_count = 1
    if gd.get("ua") and gd["ua"] != "-":
        headers["user-agent"] = gd["ua"]
        header_count += 1
    if gd.get("referer") and gd["referer"] != "-":
        headers["referer"] = gd["referer"]
        header_count += 1

    try:
        resp_size = int(gd["size"]) if gd["size"].isdigit() else 0
    except ValueError:
        resp_size = 0

    return HTTPRequestRecord(
        method=method,
        url=raw_url,
        path=path,
        query=query,
        protocol=gd["proto"].upper(),
        headers=headers,
        header_count=header_count,
        malformed_header_count=0,
        body="",
        raw_len=max(len(line), resp_size),
        content_length_mismatch=False,
        timestamp=ts,
        ip=gd["ip"],
        status_code=int(gd["status"]),
    )


def iter_parse_http_stream(
    lines: Iterable[str],
    simulate_metadata: bool = True,
    seed: int = 42,
    start_timestamp: float = 1_700_000_000.0,
    known_paths: set[str] | None = None,
) -> Iterator[HTTPRequestRecord]:
    """Stream-parse mixed or raw CSIC 2010 multi-line HTTP blocks (or Apache log lines).

    Resilience guarantees:
    - Normalizes arbitrary `\\r\\n` / `\\r` / `\\n` line endings.
    - Does NOT slice using `Content-Length` (so forged negative/huge values never crash or truncate).
    - Records `content_length_mismatch=True` whenever `Content-Length` disagrees with actual body bytes.
    """
    rng = np.random.default_rng(seed)
    ip_pool = [f"10.0.0.{i}" for i in range(10, 50)]
    current_ts = start_timestamp

    state = "SEEK_REQ"
    req_method = ""
    req_url = ""
    req_proto = ""
    headers: dict[str, str] = {}
    header_count = 0
    malformed_headers = 0
    body_lines: list[str] = []
    raw_lines: list[str] = []

    def _flush_current() -> HTTPRequestRecord:
        nonlocal current_ts
        # Strip trailing blank lines that merely separate consecutive CSIC 2010 blocks
        while body_lines and body_lines[-1] == "":
            body_lines.pop()
        body = "\n".join(body_lines)
        raw_block = "\r\n".join(raw_lines)
        raw_len = len(raw_block.encode("utf-8", errors="replace"))

        cl_mismatch = False
        if "content-length" in headers:
            cl_raw = headers["content-length"].strip()
            try:
                cl_val = int(cl_raw)
                body_utf8_len = len(body.encode("utf-8", errors="replace"))
                body_char_len = len(body)
                if cl_val < 0 or (cl_val != body_utf8_len and cl_val != body_char_len):
                    cl_mismatch = True
            except ValueError:
                cl_mismatch = True
        elif body and req_method in {"POST", "PUT"}:
            # Body sent without Content-Length header
            cl_mismatch = True

        path, query = _split_url_safe(req_url)

        if simulate_metadata:
            current_ts, ip, status = _simulate_event_metadata(
                method=req_method,
                path=path,
                rng=rng,
                current_ts=current_ts,
                ip_pool=ip_pool,
                known_paths=known_paths,
            )
        else:
            ip, status = "127.0.0.1", 200

        return HTTPRequestRecord(
            method=req_method,
            url=req_url,
            path=path,
            query=query,
            protocol=req_proto,
            headers=dict(headers),
            header_count=header_count,
            malformed_header_count=malformed_headers,
            body=body,
            raw_len=raw_len,
            content_length_mismatch=cl_mismatch,
            timestamp=current_ts,
            ip=ip,
            status_code=status,
        )

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")

        # Support single-line Apache/Nginx access logs transparently when not mid-headers
        if state == "SEEK_REQ" and not line:
            continue

        req_match = REQUEST_LINE_RE.match(line)
        if req_match:
            if state != "SEEK_REQ":
                yield _flush_current()
            req_method = req_match.group(1).upper()
            req_url = req_match.group(2)
            req_proto = req_match.group(3).upper()
            headers = {}
            header_count = 0
            malformed_headers = 0
            body_lines = []
            raw_lines = [line]
            state = "HEADERS"
            continue

        if state == "SEEK_REQ":
            apache_rec = parse_apache_log_line(line)
            if apache_rec is not None:
                if apache_rec.timestamp > 0:
                    current_ts = apache_rec.timestamp
                yield apache_rec
            continue

        if state == "HEADERS":
            raw_lines.append(line)
            if line.strip() == "":
                state = "BODY"
            else:
                if ":" in line:
                    k, v = line.split(":", 1)
                    key = k.strip().lower()
                    val = v.strip()
                    headers[key] = f"{headers[key]}, {val}" if key in headers else val
                    header_count += 1
                else:
                    malformed_headers += 1
                    header_count += 1
            continue

        if state == "BODY":
            # Check if a single-line Apache log arrived right after a block
            apache_rec = parse_apache_log_line(line)
            if apache_rec is not None:
                yield _flush_current()
                state = "SEEK_REQ"
                if apache_rec.timestamp > 0:
                    current_ts = apache_rec.timestamp
                yield apache_rec
                continue

            if line != "" or body_lines:
                body_lines.append(line)
                raw_lines.append(line)

    if state != "SEEK_REQ":
        yield _flush_current()


def parse_http_file(
    file_path: str | Path,
    simulate_metadata: bool = True,
    seed: int = 42,
    known_paths: set[str] | None = None,
    limit: int | None = None,
) -> list[HTTPRequestRecord]:
    """Read and parse an HTTP block file or access log file safely with UTF-8/Latin-1 fallback."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"HTTP veri dosyası bulunamadı: {path}")

    records: list[HTTPRequestRecord] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for idx, rec in enumerate(
            iter_parse_http_stream(
                fh,
                simulate_metadata=simulate_metadata,
                seed=seed,
                known_paths=known_paths,
            )
        ):
            records.append(rec)
            if limit is not None and idx + 1 >= limit:
                break
    return records


def parse_raw_http_text(
    raw_text: str,
    simulate_metadata: bool = True,
    seed: int = 42,
    known_paths: set[str] | None = None,
) -> list[HTTPRequestRecord]:
    """Convenience helper to parse an in-memory string of one or more HTTP requests/logs."""
    return list(
        iter_parse_http_stream(
            raw_text.splitlines(),
            simulate_metadata=simulate_metadata,
            seed=seed,
            known_paths=known_paths,
        )
    )

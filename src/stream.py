"""Batch and simulated real-time HTTP log stream scoring and alerting engine.

Reads either raw CSIC 2010 multi-line HTTP blocks or single-line Apache/Nginx access logs
incrementally, converts each incoming request (or batch) into a 19-column Pandas DataFrame,
scores it with the trained `HTTPAnomalyDetector`, and writes alerts exceeding the threshold
to both the console and `outputs/alerts.log`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Iterable

import pandas as pd

from src.features import FEATURE_COLUMNS, SlidingWindowTracker
from src.model import HTTPAnomalyDetector
from src.parser import HTTPRequestRecord, iter_parse_http_stream


def _explain_reasons(feat_row: dict[str, float]) -> str:
    """Summarize top human-readable reasons why an event triggered an anomaly alert."""
    reasons: list[str] = []
    if feat_row["path_freq"] < 0:
        reasons.append("unseen_path")
    if feat_row["window_404_count"] >= 4.0:
        reasons.append(f"4xx_burst({int(feat_row['window_404_count'])})")
    if feat_row["window_req_rate"] >= 1.2:
        reasons.append(f"high_rate({feat_row['window_req_rate']:.1f}/s)")
    if feat_row["special_char_count"] >= 4.0:
        reasons.append(f"special_chars({int(feat_row['special_char_count'])})")
    if feat_row["max_consecutive_special"] >= 3.0:
        reasons.append(f"consec_symbols({int(feat_row['max_consecutive_special'])})")
    if feat_row["param_profile_deviation"] >= 5.0:
        reasons.append(f"param_dev({feat_row['param_profile_deviation']:.1f})")
    if feat_row["max_bigram_nll"] >= 19.8:
        reasons.append(f"rare_bigram({feat_row['max_bigram_nll']:.1f})")
    if feat_row["has_content_length"] < 0:
        reasons.append("bad_content_len")
    if feat_row["method_code"] >= 2.0:
        reasons.append("unusual_method")
    return ",".join(reasons[:4]) if reasons else "multivariate_outlier"


def format_alert_line(
    rec: HTTPRequestRecord,
    score: float,
    threshold: float,
    feat_row: dict[str, float],
) -> str:
    """Format a structured single-line IDS alert record for console and `alerts.log`."""
    ts_iso = (
        datetime.fromtimestamp(rec.timestamp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if rec.timestamp > 0
        else datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    target = f"{rec.path}?{rec.query}" if rec.query else rec.path
    if len(target) > 95:
        target = target[:92] + "..."
    reasons = _explain_reasons(feat_row)
    return (
        f"[ALERT] {ts_iso} | ip={rec.ip:<15} | status={rec.status_code} | "
        f"{rec.method:<4} {target:<95} | score={score:+.4f} (th={threshold:+.4f}) | "
        f"signals={reasons}"
    )


def build_mixed_demo_stream(
    normal_file: str | Path,
    n_normal: int = 30,
    seed: int = 42,
) -> list[HTTPRequestRecord]:
    """Build a realistic mixed stream combining normal traffic with SQLi, XSS, and Dirb bursts."""
    from src.parser import parse_http_file, parse_raw_http_text

    base_normals = parse_http_file(normal_file, simulate_metadata=True, seed=seed, limit=n_normal)
    base_ts = base_normals[-1].timestamp + 2.0 if base_normals else 1_700_000_100.0

    injected_blocks = """GET http://localhost:8080/tienda1/publico/caracteristicas.jsp?id=1%27+OR+%271%27%3D%271%27--+ HTTP/1.1
User-Agent: sqlmap/1.8
Host: localhost:8080
Connection: close

POST http://localhost:8080/tienda1/publico/registro.jsp HTTP/1.1
User-Agent: Mozilla/5.0
Host: localhost:8080
Content-Type: application/x-www-form-urlencoded
Content-Length: 92

modo=registro&login=attacker&nombre=%3Cscript%3Ealert%28document.cookie%29%3C%2Fscript%3E&B1=Registrar

POST http://localhost:8080/tienda1/publico/vaciar.jsp HTTP/1.1
User-Agent: Mozilla/5.0
Host: localhost:8080
Content-Type: application/x-www-form-urlencoded
Content-Length: 85

B2=Vaciar+carrito%253F%250D%250ASet-cookie%253A%2BTamper%253D1041264011025374727
"""
    injected_recs = parse_raw_http_text(injected_blocks, simulate_metadata=False)
    for offset, irec in enumerate(injected_recs):
        irec.timestamp = base_ts + offset * 0.8
        irec.ip = "203.0.113.55"
        irec.status_code = 200

    # Add a rapid Dirb / 404 directory scan burst from a single scanner IP
    dirb_paths = [
        "/tienda1/admin/login.jsp",
        "/tienda1/config.inc",
        "/tienda1/backup.sql",
        "/tienda1/.env",
        "/tienda1/publico/anadir.jsp.bak",
        "/phpmyadmin/index.php",
        "/tienda1/WEB-INF/web.xml",
        "/tienda1/miembros/passwd.old",
    ]
    dirb_start = base_ts + 5.0
    dirb_recs: list[HTTPRequestRecord] = []
    for idx, dpath in enumerate(dirb_paths):
        dirb_recs.append(
            HTTPRequestRecord(
                method="GET",
                url=f"http://localhost:8080{dpath}",
                path=dpath,
                query="",
                protocol="HTTP/1.1",
                headers={"host": "localhost:8080", "user-agent": "gobuster/3.6"},
                header_count=2,
                body="",
                raw_len=145 + len(dpath),
                timestamp=dirb_start + idx * 0.15,
                ip="198.51.100.99",
                status_code=404,
            )
        )

    stream = list(base_normals[:15]) + injected_recs + list(base_normals[15:22]) + dirb_recs + list(base_normals[22:])
    # Ensure monotonic timestamps across interleaved demo events
    cur_t = 1_700_000_000.0
    for idx, rec in enumerate(stream):
        if rec.ip == "198.51.100.99":
            cur_t += 0.12
        else:
            cur_t += 0.85
        rec.timestamp = cur_t
    return stream


def monitor_records_stream(
    records: Iterable[HTTPRequestRecord],
    detector: HTTPAnomalyDetector,
    alert_log_path: str | Path = "outputs/alerts.log",
    realtime_delay_ms: float = 0.0,
    max_console_alerts: int = 25,
    append_log: bool = False,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Score an incoming stream of HTTP records row-by-row via DataFrame and log alerts.

    Each event updates the stateful `SlidingWindowTracker`, builds a single-row 19-feature
    `pd.DataFrame`, computes the Isolation Forest anomaly score, and writes an alert if
    `score >= detector.threshold`.
    """
    log_path = Path(alert_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append_log else "w"

    tracker = SlidingWindowTracker(window_seconds=detector.config.window_seconds)
    threshold = detector.threshold

    all_rows: list[dict[str, object]] = []
    alert_count = 0
    total_count = 0

    with log_path.open(mode, encoding="utf-8") as alert_fh:
        for rec in records:
            total_count += 1
            feat_dict = detector.extractor.transform_one(rec, tracker=tracker)
            row_df = pd.DataFrame([feat_dict], columns=FEATURE_COLUMNS)
            score = float(detector.anomaly_scores(row_df)[0])
            is_anom = score >= threshold

            if is_anom:
                alert_count += 1
                alert_line = format_alert_line(rec, score, threshold, feat_dict)
                alert_fh.write(alert_line + "\n")
                alert_fh.flush()
                if alert_count <= max_console_alerts:
                    print(alert_line)

            out_row: dict[str, object] = {
                "timestamp": rec.timestamp,
                "ip": rec.ip,
                "method": rec.method,
                "path": rec.path,
                "status_code": rec.status_code,
                **feat_dict,
                "anomaly_score": score,
                "is_anomaly": int(is_anom),
            }
            all_rows.append(out_row)

            if realtime_delay_ms > 0:
                time.sleep(realtime_delay_ms / 1000.0)

    if alert_count > max_console_alerts:
        print(
            f"... ({alert_count - max_console_alerts} ek alarm konsol özeti için gizlendi; "
            f"tamamı '{log_path}' dosyasına yazıldı.)"
        )

    result_df = pd.DataFrame(all_rows)
    summary: dict[str, int | float] = {
        "total_processed": total_count,
        "alerts_triggered": alert_count,
        "alert_rate": (alert_count / total_count) if total_count > 0 else 0.0,
        "threshold": float(threshold),
    }
    return result_df, summary


def monitor_file_batch_or_stream(
    input_file: str | Path,
    detector: HTTPAnomalyDetector,
    alert_log_path: str | Path = "outputs/alerts.log",
    stream_mode: bool = False,
    realtime_delay_ms: float = 0.0,
    limit: int | None = None,
    max_console_alerts: int = 25,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Process a log/HTTP file either incrementally (`stream_mode=True`) or in fast batch mode."""
    path = Path(input_file)
    if not path.exists():
        raise FileNotFoundError(f"İzlenecek log dosyası bulunamadı: {path}")

    known_paths = detector.extractor.known_paths or None

    if stream_mode:
        def _limited_iter() -> Iterable[HTTPRequestRecord]:
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                for idx, rec in enumerate(
                    iter_parse_http_stream(fh, simulate_metadata=True, known_paths=known_paths)
                ):
                    yield rec
                    if limit is not None and idx + 1 >= limit:
                        break

        return monitor_records_stream(
            records=_limited_iter(),
            detector=detector,
            alert_log_path=alert_log_path,
            realtime_delay_ms=realtime_delay_ms,
            max_console_alerts=max_console_alerts,
        )

    # Fast vectorized batch mode
    from src.parser import parse_http_file

    recs = parse_http_file(path, simulate_metadata=True, known_paths=known_paths, limit=limit)
    feat_df = detector.extractor.transform(recs, use_window_tracker=True)
    scores = detector.anomaly_scores(feat_df) if len(feat_df) > 0 else []
    threshold = detector.threshold

    log_path = Path(alert_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    alert_count = 0
    with log_path.open("w", encoding="utf-8") as alert_fh:
        for idx, rec in enumerate(recs):
            sc = float(scores[idx])
            if sc >= threshold:
                alert_count += 1
                feat_dict = feat_df.iloc[idx].to_dict()
                alert_line = format_alert_line(rec, sc, threshold, feat_dict)
                alert_fh.write(alert_line + "\n")
                if alert_count <= max_console_alerts:
                    print(alert_line)

    if alert_count > max_console_alerts:
        print(
            f"... ({alert_count - max_console_alerts} ek alarm konsol özeti için gizlendi; "
            f"tamamı '{log_path}' dosyasına yazıldı.)"
        )

    result_df = feat_df.copy()
    result_df.insert(0, "status_code", [r.status_code for r in recs])
    result_df.insert(0, "path", [r.path for r in recs])
    result_df.insert(0, "method", [r.method for r in recs])
    result_df.insert(0, "ip", [r.ip for r in recs])
    result_df.insert(0, "timestamp", [r.timestamp for r in recs])
    result_df["anomaly_score"] = scores
    result_df["is_anomaly"] = (result_df["anomaly_score"] >= threshold).astype(int)

    summary: dict[str, int | float] = {
        "total_processed": len(recs),
        "alerts_triggered": alert_count,
        "alert_rate": (alert_count / len(recs)) if recs else 0.0,
        "threshold": float(threshold),
    }
    return result_df, summary

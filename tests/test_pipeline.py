"""Synthetic smoke and unit tests verifying parser resilience, zero leakage, and alerting."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.features import FEATURE_COLUMNS, HTTPFeatureExtractor, multi_url_decode
from src.model import HTTPAnomalyDetector, ModelConfig
from src.parser import parse_apache_log_line, parse_raw_http_text
from src.stream import monitor_records_stream


class TestHTTPAnomalyPipeline(unittest.TestCase):
    """Unit and synthetic smoke tests for all pipeline components."""

    def test_corrupt_content_length_and_mixed_newlines(self) -> None:
        raw = (
            "POST http://localhost:8080/tienda1/publico/anadir.jsp HTTP/1.1\r\n"
            "Host: localhost:8080\n"
            "Content-Length: -99999_corrupt\r\n"
            "MalformedHeaderWithoutColon\r\n"
            "\r\n"
            "id=3&nombre=Vino\n\n"
            "GET http://localhost:8080/tienda1/index.jsp HTTP/1.1\n"
            "Host: localhost:8080\n\n"
        )
        recs = parse_raw_http_text(raw, simulate_metadata=True)
        self.assertEqual(len(recs), 2)
        self.assertTrue(recs[0].content_length_mismatch)
        self.assertEqual(recs[0].malformed_header_count, 1)
        self.assertEqual(recs[0].method, "POST")
        self.assertEqual(recs[1].method, "GET")

    def test_apache_log_line_parsing(self) -> None:
        line = (
            '192.168.1.50 - - [18/Dec/2026:20:15:02 +0300] '
            '"GET /tienda1/admin.bak?x=1 HTTP/1.1" 404 312 "-" "DirBuster-1.0"'
        )
        rec = parse_apache_log_line(line)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec.ip, "192.168.1.50")
        self.assertEqual(rec.status_code, 404)
        self.assertEqual(rec.path, "/tienda1/admin.bak")
        self.assertEqual(rec.query, "x=1")

    def test_multi_pass_url_decoding_and_leakage_free_sentinel(self) -> None:
        double_encoded = "%253Cscript%253Ealert%25281%2529%253C%252Fscript%253E"
        self.assertEqual(multi_url_decode(double_encoded, max_passes=3), "<script>alert(1)</script>")

        normal_block = "\n\n".join(
            [
                f"GET http://localhost:8080/tienda1/index.jsp?id={i} HTTP/1.1\n"
                "Host: localhost:8080\nUser-Agent: Mozilla/5.0\nCookie: JSESSIONID=ABC\n"
                for i in range(30)
            ]
        )
        train_recs = parse_raw_http_text(normal_block, simulate_metadata=True)
        ext = HTTPFeatureExtractor()
        X_train = ext.fit_transform(train_recs)
        self.assertTrue(10 <= X_train.shape[1] <= 20)
        self.assertEqual(list(X_train.columns), FEATURE_COLUMNS)

        unseen_rec = parse_raw_http_text(
            "GET http://localhost:8080/secret/backup.sql HTTP/1.1\nHost: localhost\n\n"
        )
        X_test = ext.transform(unseen_rec)
        self.assertEqual(float(X_test.iloc[0]["path_freq"]), -1.0)
        # Ensure test path did NOT leak into extractor's known_paths
        self.assertNotIn("/secret/backup.sql", ext.known_paths)

    def test_end_to_end_synthetic_smoke(self) -> None:
        normal_templates = []
        sample_names = ["Juan", "Maria+Jose", "Carlos", "Ana", "Pedro+Luis", "Lucia", "Alvaro", "Sofia+Elena"]
        for i in range(150):
            if i % 3 == 0:
                normal_templates.append(
                    f"GET http://localhost:8080/app/item.jsp?id={1 + (i % 95)}&cat=books HTTP/1.1\r\n"
                    "Host: localhost:8080\r\nUser-Agent: Mozilla/5.0\r\nCookie: SID=12345\r\n"
                )
            elif i % 3 == 1:
                nm = sample_names[i % len(sample_names)]
                em = f"user{i}%40example.org" if i % 9 == 1 else f"u{i}_mail.org"
                body = f"id={i}&name={nm}&email={em}&qty={1 + (i % 5)}"
                normal_templates.append(
                    "POST http://localhost:8080/app/cart.jsp HTTP/1.1\r\n"
                    "Host: localhost:8080\r\nUser-Agent: Mozilla/5.0\r\nCookie: SID=12345\r\n"
                    f"Content-Type: application/x-www-form-urlencoded\r\nContent-Length: {len(body)}\r\n\r\n"
                    f"{body}"
                )
            else:
                normal_templates.append(
                    "GET http://localhost:8080/app/index.jsp HTTP/1.1\r\n"
                    "Host: localhost:8080\r\nUser-Agent: Mozilla/5.0\r\nCookie: SID=12345\r\n"
                )
        normals = "\n\n".join(normal_templates)
        train_recs = parse_raw_http_text(normals, simulate_metadata=True, seed=7)
        det = HTTPAnomalyDetector(
            ModelConfig(n_estimators=120, max_samples=96, contamination=0.10, random_state=42)
        )
        det.fit_on_normal_records(train_recs)

        # Attack combines SQLi payload, missing Cookie/User-Agent headers, and unseen endpoint/burst
        attack = parse_raw_http_text(
            "PUT http://localhost:8080/app/admin_shell.jsp?cmd=1%27%3B+DROP+TABLE+users%3B--%3Cscript%3Ealert%281%29%3C%2Fscript%3E HTTP/1.1\r\n"
            "Host: localhost:8080\r\nContent-Length: 999\r\n\r\npayload=exploit",
            simulate_metadata=False,
        )
        attack[0].status_code = 404
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "m.joblib"
            alert_file = Path(tmpdir) / "alerts.log"
            det.save(model_file)
            loaded = HTTPAnomalyDetector.load(model_file)
            df, summary = monitor_records_stream(
                attack, loaded, alert_log_path=alert_file, max_console_alerts=0
            )
            self.assertEqual(int(df.iloc[0]["is_anomaly"]), 1)
            self.assertEqual(summary["alerts_triggered"], 1)
            self.assertTrue(alert_file.exists())


if __name__ == "__main__":
    unittest.main()

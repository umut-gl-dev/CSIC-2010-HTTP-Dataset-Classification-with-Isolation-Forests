"""Command-line entrypoint for Application-Layer HTTP Log Anomaly Detection (Isolation Forest).

Supported subcommands:
- `train`: Fit leakage-free feature extractor + Isolation Forest strictly on `normalTrafficTraining.txt`.
- `eval`: Evaluate Precision, Recall, F1, FPR, ROC-AUC, and Confusion Matrix on CSIC 2010 test split.
- `stream`: Monitor batch or simulated live HTTP/Apache log streams and emit alerts to console & `outputs/alerts.log`.
- `scenarios`: Execute dedicated SQL Injection (SQLi), Directory Brute-Force (Dirb/404), and XSS test suites.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from src.evaluate import (
    evaluate_attack_scenarios,
    evaluate_csic_dataset,
    write_evaluation_outputs,
)
from src.model import HTTPAnomalyDetector, ModelConfig
from src.parser import parse_http_file
from src.stream import (
    build_mixed_demo_stream,
    monitor_file_batch_or_stream,
    monitor_records_stream,
)


def _parse_max_samples(raw_val: str) -> int | float | str:
    """Parse `--max-samples` argument as `'auto'`, integer count, or float fraction."""
    if raw_val.strip().lower() == "auto":
        return "auto"
    try:
        if "." in raw_val:
            return float(raw_val)
        return int(raw_val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Geçersiz max_samples değeri: '{raw_val}' ('auto', tamsayı veya ondalık bekleniyor)."
        ) from exc


def cmd_train(args: argparse.Namespace) -> int:
    """Execute `train` subcommand strictly on `normalTrafficTraining.txt`."""
    t0 = time.perf_counter()
    print(f"[1/3] Normal eğitim trafiği ayrıştırılıyor: {args.train_file}")
    normal_records = parse_http_file(args.train_file, simulate_metadata=True, seed=args.random_state)
    print(f"      Okunan toplam normal HTTP isteği: {len(normal_records)}")

    cfg = ModelConfig(
        n_estimators=args.n_estimators,
        max_samples=_parse_max_samples(args.max_samples),
        contamination=args.contamination,
        random_state=args.random_state,
        window_seconds=args.window_seconds,
    )
    detector = HTTPAnomalyDetector(config=cfg)

    print("[2/3] Özellik istatistikleri ve Isolation Forest eğitiliyor (StandardScaler YOK, Test sızıntısı YOK)...")
    summary = detector.fit_on_normal_records(normal_records, calibrate_on_holdout=True)

    saved_path = detector.save(args.model_path)
    elapsed = time.perf_counter() - t0
    print(f"[3/3] Model kaydedildi: {saved_path} ({elapsed:.2f} sn)")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    write_evaluation_outputs(
        csic_metrics=None,
        scenario_metrics=None,
        train_summary=summary,
        metrics_json_path=args.metrics_out,
        markdown_path=args.summary_out,
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Execute `eval` subcommand on `normalTrafficTest.txt` + `anomalousTrafficTest.txt`."""
    t0 = time.perf_counter()
    detector = HTTPAnomalyDetector.load(args.model_path)
    print(f"[1/2] Model yüklendi: {args.model_path} (eşik={detector.threshold:.6f})")
    print(f"[2/2] CSIC 2010 test dosyaları değerlendiriliyor:\n      - {args.normal_test}\n      - {args.anomalous_test}")

    csic_metrics = evaluate_csic_dataset(
        detector=detector,
        normal_test_path=args.normal_test,
        anomalous_test_path=args.anomalous_test,
    )
    json_p, md_p = write_evaluation_outputs(
        csic_metrics=csic_metrics,
        scenario_metrics=None,
        train_summary=detector.train_summary or None,
        metrics_json_path=args.metrics_out,
        markdown_path=args.summary_out,
    )
    elapsed = time.perf_counter() - t0
    cm = csic_metrics["confusion_matrix"]
    print(f"\n=== CSIC 2010 Test Sonuçları ({elapsed:.2f} sn) ===")
    print(f"Precision          : {csic_metrics['precision']:.4f}")
    print(f"Recall             : {csic_metrics['recall']:.4f}")
    print(f"F1-Score           : {csic_metrics['f1_score']:.4f}")
    print(f"False Positive Rate: {csic_metrics['false_positive_rate']:.4f}")
    print(f"ROC-AUC / PR-AUC   : {csic_metrics['roc_auc']:.4f} / {csic_metrics['pr_auc']:.4f}")
    print(f"Confusion Matrix   : TN={cm['tn']} | FP={cm['fp']} | FN={cm['fn']} | TP={cm['tp']}")
    print(f"Çıktılar kaydedildi : {json_p}, {md_p}")
    return 0


def cmd_scenarios(args: argparse.Namespace) -> int:
    """Execute `scenarios` subcommand for SQLi, Dirb (404 burst), and XSS attacks."""
    detector = HTTPAnomalyDetector.load(args.model_path)
    print(f"[1/2] Model yüklendi: {args.model_path} (eşik={detector.threshold:.6f})")
    print("[2/2] SQLi, Dizin Tarama (Dirb/404) ve XSS saldırı senaryoları koşuluyor...")

    scenario_metrics = evaluate_attack_scenarios(
        detector=detector,
        normal_test_path=args.normal_test,
    )
    json_p, md_p = write_evaluation_outputs(
        csic_metrics=None,
        scenario_metrics=scenario_metrics,
        train_summary=detector.train_summary or None,
        metrics_json_path=args.metrics_out,
        markdown_path=args.summary_out,
    )

    print("\n=== Saldırı Senaryoları Özeti ===")
    for key in ("sqli", "dirb", "xss"):
        s = scenario_metrics[key]
        print(
            f"- {s['scenario']:<45}: {s['detected_attacks']}/{s['attack_count']} yakalandı "
            f"({s['detection_rate'] * 100:.1f}%) | Normal FP: {s['normal_false_positives']}/{s['normal_baseline_count']} "
            f"| Ort. Skor: {s['mean_attack_score']:+.4f}"
        )
    print(f"Çıktılar güncellendi: {json_p}, {md_p}")
    return 0


def cmd_stream(args: argparse.Namespace) -> int:
    """Execute `stream` subcommand on either a mixed live demo stream or a target log/HTTP file."""
    detector = HTTPAnomalyDetector.load(args.model_path)
    print(f"[STREAM] Model yüklendi: {args.model_path} (eşik={detector.threshold:.6f})")

    if args.input_file:
        mode_label = "BATCH" if args.batch else "CANLI AKIŞ"
        print(f"[{mode_label}] Kaynak dosya izleniyor: {args.input_file}")
        _, summary = monitor_file_batch_or_stream(
            input_file=args.input_file,
            detector=detector,
            alert_log_path=args.alerts_out,
            stream_mode=not args.batch,
            realtime_delay_ms=args.delay_ms,
            limit=args.limit,
            max_console_alerts=args.max_console_alerts,
        )
    else:
        print(f"[CANLI SİMÜLASYON] Karma trafik akışı üretiliyor (normal + SQLi + XSS + Dirb 404 patlaması)...")
        demo_stream = build_mixed_demo_stream(
            normal_file=args.normal_source,
            n_normal=args.demo_normals,
        )
        _, summary = monitor_records_stream(
            records=demo_stream,
            detector=detector,
            alert_log_path=args.alerts_out,
            realtime_delay_ms=args.delay_ms,
            max_console_alerts=args.max_console_alerts,
        )

    print(
        f"\n[AKIŞ ÖZETİ] İşlenen İstek: {summary['total_processed']} | "
        f"Üretilen Alarm: {summary['alerts_triggered']} ({summary['alert_rate'] * 100:.1f}%) | "
        f"Alarm Dosyası: {Path(args.alerts_out)}"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with `train`, `eval`, `stream`, and `scenarios` commands."""
    parser = argparse.ArgumentParser(
        prog="http-iforest-ids",
        description="Uygulama Katmanı HTTP Log Analizi ve Isolation Forest ile Anomali Tespiti",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. train
    p_train = sub.add_parser("train", help="Yalnızca normalTrafficTraining.txt üzerinde modeli eğit")
    p_train.add_argument("--train-file", default="data/normalTrafficTraining.txt", help="Normal eğitim HTTP dosyası")
    p_train.add_argument("--model-path", default="models/isolation_forest.joblib", help="Kaydedilecek model yolu")
    p_train.add_argument("--n-estimators", type=int, default=200, help="İzolasyon ağacı sayısı")
    p_train.add_argument("--max-samples", default="2048", help="Ağaç başına alt örneklem sayısı ('auto' veya tamsayı)")
    p_train.add_argument("--contamination", type=float, default=0.06, help="Hedef yanlış alarm / contamination oranı")
    p_train.add_argument("--window-seconds", type=float, default=10.0, help="IP hız ve 404 kayan pencere süresi (sn)")
    p_train.add_argument("--random-state", type=int, default=42, help="Tekrarlanabilirlik için sabit tohum")
    p_train.add_argument("--metrics-out", default="outputs/metrics.json")
    p_train.add_argument("--summary-out", default="outputs/evaluation_summary.md")
    p_train.set_defaults(func=cmd_train)

    # 2. eval
    p_eval = sub.add_parser("eval", help="CSIC 2010 normal ve anormal test dosyalarında metrik üret")
    p_eval.add_argument("--model-path", default="models/isolation_forest.joblib")
    p_eval.add_argument("--normal-test", default="data/normalTrafficTest.txt")
    p_eval.add_argument("--anomalous-test", default="data/anomalousTrafficTest.txt")
    p_eval.add_argument("--metrics-out", default="outputs/metrics.json")
    p_eval.add_argument("--summary-out", default="outputs/evaluation_summary.md")
    p_eval.set_defaults(func=cmd_eval)

    # 3. stream
    p_stream = sub.add_parser("stream", help="Toplu (batch) veya canlı HTTP log akışını skorla ve alarm üret")
    p_stream.add_argument("--model-path", default="models/isolation_forest.joblib")
    p_stream.add_argument("--input-file", default=None, help="İzlenecek HTTP blok veya Apache/Nginx log dosyası (boşsa canlı karma simülasyon çalışır)")
    p_stream.add_argument("--normal-source", default="data/normalTrafficTest.txt", help="Simülasyon modunda normal trafik kaynağı")
    p_stream.add_argument("--demo-normals", type=int, default=30, help="Simülasyon modundaki normal istek sayısı")
    p_stream.add_argument("--batch", action="store_true", help="Dosyayı satır satır akış yerine toplu (batch) modda işle")
    p_stream.add_argument("--delay-ms", type=float, default=0.0, help="Simüle edilen canlı akışta istekler arası bekleme (ms)")
    p_stream.add_argument("--limit", type=int, default=None, help="İşlenecek maksimum istek sınırı")
    p_stream.add_argument("--max-console-alerts", type=int, default=25, help="Konsola basılacak maksimum alarm satırı")
    p_stream.add_argument("--alerts-out", default="outputs/alerts.log", help="Alarmların yazılacağı log dosyası")
    p_stream.set_defaults(func=cmd_stream)

    # 4. scenarios
    p_scen = sub.add_parser("scenarios", help="SQLi, Dirb (404 patlaması) ve XSS senaryo testlerini çalıştır")
    p_scen.add_argument("--model-path", default="models/isolation_forest.joblib")
    p_scen.add_argument("--normal-test", default="data/normalTrafficTest.txt")
    p_scen.add_argument("--metrics-out", default="outputs/metrics.json")
    p_scen.add_argument("--summary-out", default="outputs/evaluation_summary.md")
    p_scen.set_defaults(func=cmd_scenarios)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the selected pipeline action."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

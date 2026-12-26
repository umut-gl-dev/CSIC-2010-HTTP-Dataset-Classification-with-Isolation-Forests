import argparse
from urllib.parse import parse_qs

from flask import Flask, jsonify, request

from extract_http_features import extract_http_features
from isolation_forest_model import predict_anomalies
from log_db import DEFAULT_DB_PATH, fetch_logs, init_db, insert_access_log
from model_store import DEFAULT_MODEL_PATH, load_or_train_bundle
from rule_detector import check_request_rules

INTERNAL_PATHS = {"/health", "/api/logs"}
IGNORED_METADATA_HEADERS = {"x-test-scenario", "x-true-label"}


def build_request_dict(req) -> dict:
    """Flask request nesnesini extract_http_features ile uyumlu sözlüğe dönüştürür."""
    query = req.query_string.decode("latin-1", errors="replace")
    path = req.path
    full_path = f"{path}?{query}" if query else path
    # CSIC 2010 eğitim verisi http://host:port/path formatını kullandığı için tam URL oluşturulur
    full_url = f"{req.scheme}://{req.host}{full_path}"
    body_bytes = req.get_data(cache=True)
    body = body_bytes.decode("latin-1", errors="replace")

    protocol = req.environ.get("SERVER_PROTOCOL", "HTTP/1.1")
    clean_headers = {
        k: v
        for k, v in req.headers.items()
        if k.lower() not in IGNORED_METADATA_HEADERS
    }
    header_lines = [f"{k}: {v}" for k, v in clean_headers.items()]
    raw_request = f"{req.method} {full_url} {protocol}\n" + "\n".join(header_lines)
    if body:
        raw_request += f"\n\n{body}"

    query_params = parse_qs(query, keep_blank_values=True)
    body_params = parse_qs(body, keep_blank_values=True)
    all_params = {**query_params, **body_params}

    return {
        "method": req.method,
        "url": full_url,
        "path": path,
        "query": query,
        "protocol": protocol,
        "host": clean_headers.get("Host"),
        "user_agent": clean_headers.get("User-Agent"),
        "cookie": clean_headers.get("Cookie"),
        "content_type": clean_headers.get("Content-Type"),
        "content_length": clean_headers.get("Content-Length"),
        "header_count": len(clean_headers),
        "body": body,
        "body_length": len(body),
        "query_params": query_params,
        "body_params": body_params,
        "all_params": all_params,
        "parameter_count": len(query_params) + len(body_params),
        "raw_request": raw_request,
    }


def _parse_true_label(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
        return 1 if parsed == 1 else 0
    except ValueError:
        return None


def create_app(
    model_path=DEFAULT_MODEL_PATH,
    db_path=DEFAULT_DB_PATH,
) -> Flask:
    app = Flask(__name__)
    init_db(db_path)
    bundle = load_or_train_bundle(model_path=model_path)

    app.config["MODEL_BUNDLE"] = bundle
    app.config["DB_PATH"] = str(db_path)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model_loaded": True})

    @app.get("/api/logs")
    def api_logs():
        limit = request.args.get("limit", type=int)
        logs = fetch_logs(limit=limit, db_path=app.config["DB_PATH"])
        return jsonify({"count": len(logs), "logs": logs})

    @app.route(
        "/",
        defaults={"subpath": ""},
        methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"],
    )
    @app.route(
        "/<path:subpath>",
        methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"],
    )
    def handle_traffic(subpath: str):
        if request.path in INTERNAL_PATHS:
            return jsonify({"error": "not found"}), 404

        req_dict = build_request_dict(request)
        model_bundle = app.config["MODEL_BUNDLE"]
        features = extract_http_features([req_dict], context=model_bundle["context"])
        preds, scores = predict_anomalies(model_bundle["model"], features)

        if_pred = int(preds[0])  # 1: normal, -1: anomaly
        if_score = float(scores[0])
        triggered_rules = check_request_rules(req_dict)

        # Hibrit karar: model VEYA kesin kural katmanı anomali derse -1
        final_pred = -1 if (if_pred == -1 or triggered_rules) else 1
        status_code = 403 if final_pred == -1 else 200

        # Sadece değerlendirme/raporlama içindir, öznitelik veya modele girmez
        scenario = request.headers.get("X-Test-Scenario", "unknown")
        true_label = _parse_true_label(request.headers.get("X-True-Label"))

        log_id = insert_access_log(
            {
                "remote_addr": request.remote_addr,
                "method": req_dict["method"],
                "url": req_dict["url"],
                "path": req_dict["path"],
                "query": req_dict["query"],
                "protocol": req_dict["protocol"],
                "headers": {
                    k: v
                    for k, v in request.headers.items()
                    if k.lower() not in IGNORED_METADATA_HEADERS
                },
                "body": req_dict["body"],
                "body_length": req_dict["body_length"],
                "header_count": req_dict["header_count"],
                "content_type": req_dict["content_type"],
                "content_length": req_dict["content_length"],
                "scenario": scenario,
                "true_label": true_label,
                "if_pred": if_pred,
                "if_score": if_score,
                "rule_triggered": triggered_rules,
                "final_pred": final_pred,
                "status_code": status_code,
            },
            db_path=app.config["DB_PATH"],
        )

        return (
            jsonify(
                {
                    "log_id": log_id,
                    "path": req_dict["path"],
                    "prediction": "anomaly" if final_pred == -1 else "normal",
                    "if_pred": if_pred,
                    "if_score": round(if_score, 6),
                    "rules_triggered": triggered_rules,
                }
            ),
            status_code,
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="Flask HTTP Anomali Tespit Sunucusu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()

    app = create_app(model_path=args.model, db_path=args.db)
    print(f"Sunucu baslatiliyor: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()

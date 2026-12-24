import pandas as pd

from http_request_parser import parse_http_request
from extract_http_features import extract_http_features, fit_context_reference


def main():
    train_requests = parse_http_request("data/normalTrafficTraining.txt")
    context = fit_context_reference(train_requests)
    df = pd.DataFrame(extract_http_features(train_requests, context=context))

    # 1) Varyans, tekil değer sayısı ve sıfır olmayan oran
    stats = pd.DataFrame({
        "var": df.var(),
        "std": df.std(),
        "min": df.min(),
        "max": df.max(),
        "nunique": df.nunique(),
        "nonzero_%": (df != 0).mean() * 100,
    }).sort_values("nonzero_%")

    pd.set_option("display.max_rows", 100)
    pd.set_option("display.width", 140)
    print("\n--- Özellik Varyans Özeti (Eğitim Seti) ---")
    print(stats.to_string(float_format=lambda x: f"{x:.6f}"))

    # 2) Ölü veya neredeyse ölü sütunlar
    near_dead = stats[(stats["var"] == 0) | (stats["nonzero_%"] < 1.0)]
    print("\n--- Ölü (var == 0 veya nonzero_% < 1) ---")
    if near_dead.empty:
        print("Yok.")
    else:
        print(near_dead.to_string(float_format=lambda x: f"{x:.6f}"))

    # 3) Yüksek korelasyonlu (tekrarlı) sütun çiftleri
    corr = df.corr().abs()
    print("\n--- Yüksek Korelasyonlu Çiftler (|corr| > 0.99) ---")
    found = False
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.notna(val) and val > 0.99:
                print(f"{cols[i]} <-> {cols[j]}: {val:.4f}")
                found = True
    if not found:
        print("Yok.")


if __name__ == "__main__":
    main()

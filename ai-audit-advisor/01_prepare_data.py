"""Generate and clean a reproducible synthetic Kubernetes metrics export."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_PATH = DATA_DIR / "raw_k8s_metrics.csv"
CLEAN_PATH = DATA_DIR / "clean_k8s_metrics.csv"
RANDOM_SEED = 42
SAFETY_FACTOR = 1.25
MIN_RECOMMENDED_LIMIT_MB = 128.0
GB_IN_MB = 1000.0


def parse_memory_to_mb(value):
    """Convert Mi, Gi, and bare byte values to decimal megabytes."""
    if pd.isna(value):
        return np.nan

    value = str(value).strip()
    try:
        if value.endswith("Mi"):
            return float(value[:-2]) * 1024**2 / 1_000_000
        if value.endswith("Gi"):
            return float(value[:-2]) * 1024**3 / 1_000_000
        return float(value) / 1_000_000
    except ValueError:
        return np.nan


def generate_raw_data():
    rng = np.random.default_rng(RANDOM_SEED)
    namespaces = np.array(["payments", "catalog", "checkout", "platform", "search"])
    environments = np.array(["prod", "staging", "dev"])
    memory_specs = [
        ("256Mi", 256 * 1024**2),
        ("512Mi", 512 * 1024**2),
        ("1Gi", 1024**3),
        ("2Gi", 2 * 1024**3),
        ("1073741824", 1024**3),
        ("2147483648", 2 * 1024**3),
        ("4096Mi", 4 * 1024**3),
    ]

    rows = []
    for index in range(425):
        mem_limit_raw, limit_bytes = memory_specs[int(rng.integers(len(memory_specs)))]
        limit_mb = limit_bytes / 1_000_000
        rows.append(
            {
                "pod_name": f"{rng.choice(['api', 'worker', 'queue', 'gateway'])}-{index + 1:04d}",
                "namespace": str(rng.choice(namespaces)),
                "env": str(rng.choice(environments)),
                "cpu_request_m": int(rng.integers(50, 2001)),
                "mem_limit_raw": mem_limit_raw,
                "ebpf_peak_rss_mb": round(float(limit_mb * rng.uniform(0.15, 0.95)), 2),
                "oom_kills": int(rng.choice([0, 1, 2], p=[0.94, 0.05, 0.01])),
                "restart_count": int(
                    rng.choice([0, 1, 2, 3, 5], p=[0.64, 0.16, 0.1, 0.07, 0.03])
                ),
                "cost_per_gb_rub": round(float(rng.uniform(180, 1600)), 2),
            }
        )

    unique_rows = pd.DataFrame(rows)

    # Ten deliberate memory-leak spikes; preserve the observed values for auditability.
    for index in range(60, 70):
        limit_mb = parse_memory_to_mb(unique_rows.at[index, "mem_limit_raw"])
        unique_rows.at[index, "ebpf_peak_rss_mb"] = round(
            float(limit_mb * rng.uniform(4.0, 9.0)), 2
        )
        unique_rows.at[index, "oom_kills"] = int(index % 3 == 0)
        unique_rows.at[index, "restart_count"] = max(
            int(unique_rows.at[index, "restart_count"]), 2
        )

    # Include invalid limits alongside the requested namespace and cost gaps.
    unique_rows.loc[75:79, "mem_limit_raw"] = "0"
    unique_rows.loc[80:84, "mem_limit_raw"] = "-1048576"
    unique_rows.loc[100:109, "namespace"] = np.nan
    unique_rows.loc[120:129, "cost_per_gb_rub"] = np.nan

    # Append exact copies of 25 distinct pods to create 25 duplicate pod records.
    duplicate_rows = unique_rows.iloc[:25].copy()
    raw = pd.concat([unique_rows, duplicate_rows], ignore_index=True)
    return raw


def estimate_savings(limit_mb, peak_mb, cost_per_gb_rub, oom_kills, blocked=False):
    """Estimate read-only savings; never downsize a flagged or OOM-affected pod."""
    values = (limit_mb, peak_mb, cost_per_gb_rub, oom_kills)
    if blocked or any(pd.isna(value) for value in values) or oom_kills > 0:
        return 0.0

    recommended_limit_mb = max(MIN_RECOMMENDED_LIMIT_MB, peak_mb * SAFETY_FACTOR)
    reducible_mb = max(0.0, limit_mb - recommended_limit_mb)
    return reducible_mb / GB_IN_MB * cost_per_gb_rub


def print_statistics(title, frame, utilization_pct, savings_rub):
    duplicate_pods = int(frame.duplicated(subset=["pod_name"]).sum())
    print(f"\n--- {title} ---")
    print(f"Строк: {len(frame)}")
    print(f"Пропусков (ячеек): {int(frame.isna().sum().sum())}")
    print(f"Дубликатов pod_name: {duplicate_pods}")
    if pd.isna(utilization_pct):
        print("Средняя утилизация памяти: нет данных")
    else:
        print(f"Средняя утилизация памяти: {utilization_pct:.2f}%")
    print(f"Потенциальная экономия: {savings_rub:,.2f} руб.")


def clean_data(raw):
    clean = raw.drop_duplicates(subset=["pod_name"], keep="first").copy()

    parsed_limits = clean["mem_limit_raw"].map(parse_memory_to_mb)
    invalid_limits = parsed_limits.isna() | parsed_limits.le(0)
    valid_limit_median = parsed_limits.loc[~invalid_limits].median()
    if pd.isna(valid_limit_median):
        raise ValueError("Не найдено ни одного положительного значения mem_limit_raw")
    clean["memory_limit_imputed"] = invalid_limits.astype(bool)
    clean["mem_limit_mb"] = parsed_limits.mask(
        invalid_limits, valid_limit_median
    ).round(2)

    clean["namespace"] = clean["namespace"].fillna("unknown").astype(str)
    clean["env"] = clean["env"].fillna("unknown").astype(str)
    clean["cpu_request_m"] = pd.to_numeric(clean["cpu_request_m"], errors="coerce")
    clean["cpu_request_m"] = clean["cpu_request_m"].fillna(
        clean["cpu_request_m"].median()
    )
    clean["oom_kills"] = (
        pd.to_numeric(clean["oom_kills"], errors="coerce").fillna(0).astype(int)
    )
    clean["restart_count"] = (
        pd.to_numeric(clean["restart_count"], errors="coerce").fillna(0).astype(int)
    )
    clean["cost_per_gb_rub"] = pd.to_numeric(clean["cost_per_gb_rub"], errors="coerce")
    clean["cost_imputed"] = clean["cost_per_gb_rub"].isna()
    clean["cost_per_gb_rub"] = clean["cost_per_gb_rub"].fillna(
        clean["cost_per_gb_rub"].median()
    )

    clean["ebpf_peak_rss_observed_mb"] = pd.to_numeric(
        clean["ebpf_peak_rss_mb"], errors="coerce"
    )
    if clean["ebpf_peak_rss_observed_mb"].isna().any():
        clean["ebpf_peak_rss_observed_mb"] = clean["ebpf_peak_rss_observed_mb"].fillna(
            clean["ebpf_peak_rss_observed_mb"].median()
        )

    clean["memory_anomaly"] = (
        clean["ebpf_peak_rss_observed_mb"] > clean["mem_limit_mb"] * 2
    )
    # Cap leak spikes for aggregate calculations, retaining the uncapped measurement above.
    clean["ebpf_peak_rss_mb"] = (
        clean["ebpf_peak_rss_observed_mb"]
        .where(~clean["memory_anomaly"], clean["mem_limit_mb"] * 1.5)
        .round(2)
    )
    clean["utilization_pct"] = (
        clean["ebpf_peak_rss_mb"] / clean["mem_limit_mb"] * 100
    ).round(2)

    recommendations = []
    savings = []
    statuses = []
    for row in clean.itertuples(index=False):
        blocked = row.memory_anomaly or row.oom_kills > 0 or row.memory_limit_imputed
        if blocked:
            recommendation = row.mem_limit_mb
            status = "manual_review"
        else:
            recommendation = max(
                MIN_RECOMMENDED_LIMIT_MB,
                row.ebpf_peak_rss_observed_mb * SAFETY_FACTOR,
            )
            status = (
                "eligible_for_rightsizing"
                if recommendation < row.mem_limit_mb
                else "no_safe_reduction"
            )

        recommendations.append(round(float(recommendation), 2))
        savings.append(
            round(
                estimate_savings(
                    row.mem_limit_mb,
                    row.ebpf_peak_rss_observed_mb,
                    row.cost_per_gb_rub,
                    row.oom_kills,
                    blocked=blocked,
                ),
                2,
            )
        )
        statuses.append(status)

    clean["recommended_mem_limit_mb"] = recommendations
    clean["potential_savings_rub"] = savings
    clean["recommendation_status"] = statuses

    for column in ("namespace", "env"):
        categories = sorted(clean[column].unique())
        clean[f"{column}_encoded"] = pd.Categorical(
            clean[column], categories=categories, ordered=True
        ).codes

    return clean


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw = generate_raw_data()
    raw.to_csv(RAW_PATH, index=False)

    parsed_raw_limits = raw["mem_limit_raw"].map(parse_memory_to_mb)
    valid_raw_limits = parsed_raw_limits.gt(0)
    raw_utilization = (
        pd.to_numeric(raw.loc[valid_raw_limits, "ebpf_peak_rss_mb"], errors="coerce")
        / parsed_raw_limits.loc[valid_raw_limits]
        * 100
    ).mean()
    raw_savings = sum(
        estimate_savings(
            limit_mb,
            peak_mb,
            cost,
            oom,
            blocked=bool(
                pd.notna(limit_mb) and pd.notna(peak_mb) and peak_mb > limit_mb * 2
            ),
        )
        for limit_mb, peak_mb, cost, oom in zip(
            parsed_raw_limits,
            pd.to_numeric(raw["ebpf_peak_rss_mb"], errors="coerce"),
            raw["cost_per_gb_rub"],
            raw["oom_kills"],
        )
    )
    print_statistics("ДО ОЧИСТКИ", raw, raw_utilization, raw_savings)

    clean = clean_data(raw)
    clean.to_csv(CLEAN_PATH, index=False)
    print_statistics(
        "ПОСЛЕ ОЧИСТКИ",
        clean,
        clean["utilization_pct"].mean(),
        clean["potential_savings_rub"].sum(),
    )
    print(f"\nИсходный CSV: {RAW_PATH}")
    print(f"Очищенный CSV: {CLEAN_PATH}")
    print(
        f"Обработано экстремальных аномалий памяти: {int(clean['memory_anomaly'].sum())}"
    )


if __name__ == "__main__":
    main()

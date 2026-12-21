"""Read-only FinOps audit assistant backed by the GigaChat-2 API."""

import json
import os
import sys
import uuid
from pathlib import Path

import pandas as pd
import requests
import urllib3

import re


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "clean_k8s_metrics.csv"
ENV_PATH = BASE_DIR / ".env"
OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CHAT_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"


SYSTEM_PROMPT = """Ты - FinOps-архитектор Valve. Подготовь структурированный отчёт для CTO
по безопасному семидневному Read-Only аудиту Kubernetes. Данные синтетические или
обезличенные; не придумывай факты и суммы. Отрази критичные сервисы, риск OOMKilled,
перерасход, рассчитанную потенциальную экономию, рекомендации по лимитам памяти и
ограничения выборки. Не предлагай автоматически менять ресурсы: все рекомендации
требуют проверки инженером и применения через отдельный согласованный процесс.
Используй только теги <b>, <i> и <code>. Запрещены теги <ol>, <ul>, <li>, <p>, <br>,
<div>, <span>, <table> и любые другие HTML-теги. Не используй Markdown.
Топ-5 критичных сервисов оформи отдельными карточками строго по шаблону:
<b>1. Сервис-01</b>
• OOMKilled (7д): ... | Рестарты: ...
• Пиковый RSS: ... МБ | Лимит: ... -> ... МБ
• Аномалия: ... | Экономия: ... руб.
• Статус: ...
Для следующих карточек увеличивай номер сервиса. Не используй таблицы."""


def load_dotenv(env_path: Path = ENV_PATH) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def should_verify_ssl() -> bool:
    verify = os.getenv("GIGACHAT_VERIFY_SSL", "false").strip().lower() == "true"
    if not verify:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    return verify


def load_and_rank_services():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Не найден {DATA_PATH}. Сначала запустите 01_prepare_data.py."
        )

    data = pd.read_csv(DATA_PATH)
    required = {
        "pod_name",
        "namespace",
        "oom_kills",
        "restart_count",
        "utilization_pct",
        "ebpf_peak_rss_observed_mb",
        "mem_limit_mb",
        "recommended_mem_limit_mb",
        "potential_savings_rub",
        "memory_anomaly",
    }
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"В CSV отсутствуют столбцы: {', '.join(sorted(missing_columns))}"
        )

    data["memory_anomaly"] = data["memory_anomaly"].astype(str).str.lower().eq("true")
    max_savings = max(float(data["potential_savings_rub"].max()), 1.0)
    data["priority_score"] = (
        data["oom_kills"].fillna(0) * 100
        + data["memory_anomaly"].astype(int) * 80
        + data["restart_count"].fillna(0).clip(upper=20) * 3
        + (data["utilization_pct"].fillna(0) - 80).clip(lower=0) * 2
        + (70 - data["utilization_pct"].fillna(0)).clip(lower=0) * 0.25
        + data["potential_savings_rub"].fillna(0) / max_savings * 30
    )
    return data.sort_values(
        ["priority_score", "potential_savings_rub"], ascending=False
    ).head(5).reset_index(drop=True), data


def build_anonymized_summary(top_services, all_services):
    service_rows = []
    for index, row in top_services.iterrows():
        service_rows.append(
            {
                "service_ref": f"Сервис-{index + 1:02d}",
                "oom_kills_7d": int(row["oom_kills"]),
                "restarts_7d": int(row["restart_count"]),
                "peak_rss_observed_mb": round(
                    float(row["ebpf_peak_rss_observed_mb"]), 2
                ),
                "current_limit_mb": round(float(row["mem_limit_mb"]), 2),
                "recommended_limit_mb": round(
                    float(row["recommended_mem_limit_mb"]), 2
                ),
                "utilization_pct_cleaned": round(float(row["utilization_pct"]), 2),
                "memory_anomaly": bool(row["memory_anomaly"]),
                "potential_savings_rub": round(float(row["potential_savings_rub"]), 2),
                "recommendation_status": str(row["recommendation_status"]),
            }
        )

    return {
        "period_days": 7,
        "services_analyzed": int(len(all_services)),
        "top_5_critical_services": service_rows,
        "cluster_summary": {
            "mean_utilization_pct_cleaned": round(
                float(all_services["utilization_pct"].mean()), 2
            ),
            "total_potential_savings_rub": round(
                float(all_services["potential_savings_rub"].sum()), 2
            ),
            "oom_kills": int(all_services["oom_kills"].sum()),
            "memory_anomaly_count": int(all_services["memory_anomaly"].sum()),
        },
    }


def print_local_service_mapping(top_services):
    print("\n--- Топ-5 критичных сервисов (локально, имена не уходят в API) ---")
    for index, row in top_services.iterrows():
        print(
            f"Сервис-{index + 1:02d}: {row['namespace']}/{row['pod_name']} | "
            f"OOMKilled={int(row['oom_kills'])}, "
            f"утилизация={float(row['utilization_pct']):.2f}%, "
            f"аномалия={bool(row['memory_anomaly'])}"
        )


def get_gigachat_access_token(credentials: str, verify_ssl: bool) -> str:
    response = requests.post(
        OAUTH_URL,
        headers={
            "Authorization": f"Basic {credentials}",
            "RqUID": str(uuid.uuid4()),
            "Accept": "application/json",
        },
        data={"scope": "GIGACHAT_API_PERS"},
        timeout=30,
        verify=verify_ssl,
    )
    response.raise_for_status()
    token = response.json().get("access_token")
    if not token:
        raise RuntimeError("OAuth-ответ GigaChat не содержит access_token")
    return token


def request_audit_report(access_token: str, summary: dict, verify_ssl: bool) -> str:
    response = requests.post(
        CHAT_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        json={
            "model": "GigaChat-2",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Составь отчёт на основе этой обезличенной сводки:\n"
                    + json.dumps(summary, ensure_ascii=False),
                },
            ],
            "stream": False,
            "temperature": 0.2,
        },
        timeout=90,
        verify=verify_ssl,
    )
    response.raise_for_status()
    choices = response.json().get("choices", [])
    if not choices:
        raise RuntimeError("GigaChat вернул пустой список вариантов ответа")
    return choices[0]["message"]["content"]


def sanitize_telegram_html(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li\b[^>]*>", "• ", text, flags=re.IGNORECASE)
    text = re.sub(r"</li\s*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</?(?:ul|ol|p)\b[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<(?!/?(?:b|i|code)\s*>)[^>]*>", "", text, flags=re.IGNORECASE)
    return text


def send_telegram_message(
    bot_token: str,
    chat_id: str,
    text: str,
    thread_id: str | None = None,
) -> None:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    text = sanitize_telegram_html(text)
    chunks = [text[i : i + 4000] for i in range(0, len(text), 4000)] or [text]

    for chunk in chunks:
        payload: dict[str, object] = {
            "chat_id": chat_id,
            "text": chunk,
            "parse_mode": "HTML",
        }
        if thread_id is not None:
            payload["message_thread_id"] = int(thread_id)

        response = requests.post(url, json=payload, timeout=30)
        if not response.ok:
            raise RuntimeError(f"Telegram API {response.status_code}: {response.text}")
        result = response.json()
        if not result.get("ok"):
            raise RuntimeError(
                f"Telegram API вернул ошибку: {result.get('description', 'неизвестная ошибка')}"
            )


def send_report_to_telegram(report: str) -> None:
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    personal_chat_id = os.getenv("TELEGRAM_PERSONAL_CHAT_ID", "").strip()
    group_chat_id = os.getenv("TELEGRAM_GROUP_CHAT_ID", "").strip()
    thread_id = os.getenv("TELEGRAM_THREAD_ID", "").strip() or None

    if not bot_token:
        raise ValueError("Не задан TELEGRAM_BOT_TOKEN в ai-audit-advisor/.env")
    if not personal_chat_id and not group_chat_id:
        raise ValueError(
            "Не задан ни TELEGRAM_PERSONAL_CHAT_ID, ни TELEGRAM_GROUP_CHAT_ID в .env"
        )

    sent_targets = []

    if personal_chat_id:
        send_telegram_message(bot_token, personal_chat_id, report)
        sent_targets.append(f"личный чат ({personal_chat_id})")

    if group_chat_id:
        send_telegram_message(bot_token, group_chat_id, report, thread_id=thread_id)
        target_label = f"группа {group_chat_id}" + (
            f", ветка {thread_id}" if thread_id else ""
        )
        sent_targets.append(target_label)

    print(f"Отчёт успешно отправлен в Telegram: {', '.join(sent_targets)}.")


def main() -> int:
    load_dotenv()
    credentials = os.getenv("GIGACHAT_AUTH_KEY", "").strip()
    if not credentials or credentials == "ВСТАВЬ_СЮДА_КЛЮЧ":
        print("Не задан GIGACHAT_AUTH_KEY в ai-audit-advisor/.env", file=sys.stderr)
        return 1

    verify_ssl = should_verify_ssl()

    try:
        top_services, all_services = load_and_rank_services()
        summary = build_anonymized_summary(top_services, all_services)
    except (FileNotFoundError, ValueError) as error:
        print(f"Ошибка данных аудита: {error}", file=sys.stderr)
        return 1

    print("--- Локальная сводка аудита ---")
    print(
        f"Проверено сервисов: {summary['services_analyzed']}; "
        f"средняя утилизация: {summary['cluster_summary']['mean_utilization_pct_cleaned']:.2f}%; "
        f"потенциальная экономия: "
        f"{summary['cluster_summary']['total_potential_savings_rub']:,.2f} руб."
    )
    print_local_service_mapping(top_services)

    if (
        input("\nПередать обезличенную сводку в GigaChat-2? [y/n]: ").strip().lower()
        != "y"
    ):
        print("Передача в GigaChat отменена.")
        return 0

    try:
        token = get_gigachat_access_token(credentials, verify_ssl)
        report = request_audit_report(token, summary, verify_ssl)
    except requests.RequestException as error:
        print(f"Ошибка обращения к GigaChat API: {error}", file=sys.stderr)
        return 1

    print("\n--- Отчёт GigaChat ---\n")
    print(report)

    if input("\nОтправить отчёт в Telegram? [y/n]: ").strip().lower() == "y":
        try:
            send_report_to_telegram(report)
        except (ValueError, RuntimeError, requests.RequestException) as error:
            print(f"Ошибка отправки в Telegram: {error}", file=sys.stderr)
            return 1
    else:
        print("Отправка отменена пользователем.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

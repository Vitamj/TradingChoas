"""Local Ollama assistant for the TradingChoas pipeline."""

import argparse
import base64
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

SYSTEM = """Ты помощник учебного конвейера TradingChoas. Отвечай кратко по-русски.
Для вопросов о текущем состоянии вызови read_pipeline. 503 может означать
переполнение очереди или другую временную недоступность. Приводи измерения
из инструмента и отличай наблюдение от гипотезы. null означает отсутствие данных.
Если пользователь просит сохранить отчёт или сводку, вызови save_report.
Других действий с системой не выполняй. Не придумывай метрики или выполненные действия.
"""
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    }
    for name, description in (
        (
            "read_pipeline",
            "Прочитать текущие метрики RabbitMQ и число HTTP 503 за 5 минут",
        ),
        (
            "save_report",
            "Предложить сохранение локального отчёта, только если пользователь просит",
        ),
    )
]


def request_json(url, *, auth=None, body=None, timeout=5):
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if auth is not None:
        token = base64.b64encode(auth.encode()).decode()
        headers["Authorization"] = f"Basic {token}"
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(url, data=data, headers=headers), timeout=timeout) as response:
        return json.load(response)


def basic_auth(prefix, default_user, default_password):
    user = os.getenv(f"{prefix}_USER", default_user)
    password = os.getenv(f"{prefix}_PASSWORD", default_password)
    return f"{user}:{password}"


class Pipeline:
    def __init__(self):
        self.rabbit = "http://127.0.0.1:15672/api/queues/%2F/"
        self.queue = os.getenv("TASK_QUEUE", "tasks.bounded")
        self.rabbit_auth = basic_auth("RABBITMQ", "hw4", "hw4-rabbit-password")
        self.grafana_auth = basic_auth("GRAFANA", "admin", "hw5-grafana-password")

    def read(self):
        snapshot = {
            "observed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "queue": self.queue,
            "ready": None,
            "unacked": None,
            "consumers": None,
            "queue_limit": None,
            "dlq_messages": None,
            "http_503_last_5m": None,
        }
        errors = {}
        for name, suffix in (("rabbitmq", ""), ("dlq", ".dlq")):
            try:
                queue = request_json(
                    self.rabbit + quote(self.queue + suffix, safe=""),
                    auth=self.rabbit_auth,
                )
                if suffix:
                    snapshot["dlq_messages"] = queue.get("messages")
                else:
                    snapshot.update(
                        ready=queue.get("messages_ready"),
                        unacked=queue.get("messages_unacknowledged"),
                        consumers=queue.get("consumers"),
                        queue_limit=queue.get("arguments", {}).get("x-max-length"),
                    )
            except (OSError, ValueError) as exc:
                errors[name] = str(exc)
        try:
            query = (
                'sum(increase(pipeline_api_requests_total{route="/api/v1/tasks",'
                'method="POST",status="503"}[5m]))'
            )
            url = "http://127.0.0.1:3000/api/datasources/proxy/uid/prometheus/api/v1/query"
            response = request_json(
                f"{url}?{urlencode({'query': query})}", auth=self.grafana_auth
            )
            if response.get("status") != "success":
                raise ValueError("Prometheus не вернул результат")
            result = response["data"]["result"]
            if result:
                snapshot["http_503_last_5m"] = round(float(result[0]["value"][1]), 2)
        except (OSError, ValueError, KeyError) as exc:
            errors["prometheus"] = str(exc)
        if errors:
            snapshot["errors"] = errors
        return snapshot


def save_report(snapshot, directory):
    if all(
        snapshot[key] is None for key in ("ready", "dlq_messages", "http_503_last_5m")
    ):
        raise ValueError("Источники метрик не вернули данные для отчёта")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"pipeline-{time.time_ns()}.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(snapshot, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return path


class Agent:
    def __init__(self, model, directory):
        self.model = model
        self.directory = directory
        self.pipeline = Pipeline()
        self.messages = [{"role": "system", "content": SYSTEM}]

    def chat(self, tools):
        body = {
            "model": self.model,
            "messages": self.messages,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096},
        }
        if tools:
            body["tools"] = TOOLS
        return request_json("http://127.0.0.1:11434/api/chat", body=body, timeout=120)[
            "message"
        ]

    def answer(self, question):
        self.messages.append({"role": "user", "content": question})
        snapshot = None
        for _ in range(3):
            message = self.chat(tools=True)
            self.messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                return message["content"]
            for call in calls:
                name = call["function"]["name"]
                if name == "read_pipeline" or name == "save_report":
                    if snapshot is None:
                        snapshot = self.pipeline.read()
                    if name == "read_pipeline":
                        print(
                            "[RabbitMQ и Prometheus]",
                            json.dumps(snapshot, ensure_ascii=False),
                        )
                        result = snapshot
                    else:
                        result = self.confirm_report(snapshot)
                else:
                    result = {"error": "Неизвестный инструмент"}
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            if any(call["function"]["name"] == "save_report" for call in calls):
                return "Проверка действия завершена. Результат указан выше."
        message = self.chat(tools=False)
        self.messages.append(message)
        return message["content"]

    def confirm_report(self, snapshot):
        if (
            input(f"Сохранить текущие метрики в {self.directory}? [да/Нет] ")
            .strip()
            .lower()
            != "да"
        ):
            print("Сохранение отменено.")
            return {"status": "cancelled"}
        try:
            path = save_report(snapshot, self.directory)
        except (OSError, ValueError) as exc:
            print(f"Отчёт не сохранён: {exc}")
            return {"status": "failed", "error": str(exc)}
        print(f"Отчёт сохранён: {path.resolve()}")
        return {"status": "saved", "path": str(path)}


def main():
    parser = argparse.ArgumentParser(description="Агент мониторинга TradingChoas")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument(
        "--reports", type=Path, default=Path(__file__).parent / "reports"
    )
    args = parser.parse_args()
    agent = Agent(args.model, args.reports)
    print(f"Агент TradingChoas · {args.model} · /exit для выхода")
    while True:
        try:
            question = input("Ты: ").strip()
            if question == "/exit":
                return
            if question:
                print(f"Агент: {agent.answer(question)}")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as exc:
            agent.messages = agent.messages[:1]
            print(
                f"Не удалось получить ответ от Ollama: {exc}. "
                "Проверь, что модель запущена."
            )


if __name__ == "__main__":
    main()

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from typing import TypedDict
from urllib.parse import urlsplit

from graphrag_hype.transport import tls_context

BASE_URL = "https://ftii.llm.actcognitive.org/v1"
MODEL = "bonsai2-27b"


class Message(TypedDict):
    role: str
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None
    output_tokens: int | None


class GatewayError(RuntimeError):
    pass


def read_api_key() -> str:
    key = os.getenv("LLM_API_KEY", "").strip()
    if key:
        return key

    env_file = Path(".env")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "LLM_API_KEY":
                key = value.strip()
                if len(key) >= 2 and key[0] == key[-1] and key[0] in ("\"", "'"):
                    key = key[1:-1]
                if key:
                    return key

    raise GatewayError("Укажите LLM_API_KEY в файле .env в корне проекта.")


class Gateway:
    def __init__(self) -> None:
        self.api_key = read_api_key()

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
    ) -> Completion:
        payload = {"model": MODEL, "messages": list(messages), "max_tokens": max_tokens}

        url = urlsplit(BASE_URL)
        connection = HTTPSConnection(url.netloc, timeout=60, context=tls_context())
        try:
            connection.request(
                "POST",
                f"{url.path}/chat/completions",
                body=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            if response.status != 200:
                status_messages = {
                    401: "Шлюз отклонил ключ. Проверьте LLM_API_KEY.",
                    403: "Шлюз отказал в доступе. Проверьте права ключа.",
                    429: "Достигнут лимит шлюза. Повторите запрос позже.",
                }
                raise GatewayError(
                    status_messages.get(response.status, f"Шлюз вернул HTTP {response.status}.")
                )
            result = json.load(response)
            content = result["choices"][0]["message"]["content"]
            usage = result.get("usage") or {}
            completion = Completion(
                text=(content or "").strip(),
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
            )
        except (OSError, HTTPException) as error:
            raise GatewayError("Не удалось подключиться к учебному LLM-шлюзу.") from error
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise GatewayError("Шлюз вернул ответ в неожиданном формате.") from error
        finally:
            connection.close()

        if not completion.text:
            raise GatewayError("Шлюз вернул пустой текст ответа.")
        return completion

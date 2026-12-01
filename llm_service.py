import json
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI


logger = logging.getLogger("ai_assistant.llm")
DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_MAX_COMPLETION_TOKENS = 4000


class YandexServiceError(RuntimeError):
    """Ошибка настройки, запроса или ответа Yandex AI Studio."""


class TruncatedResponseError(YandexServiceError):
    """Модель исчерпала бюджет генерации."""

class InvalidJSONResponseError(YandexServiceError):
    """Ответ модели не удалось прочитать как объект JSON."""


def _empty_usage() -> dict[str, int | None]:
    return {
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "total_tokens": None,
    }


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


class YandexQwenService:
    def __init__(
        self,
        api_key: str | None = None,
        folder_id: str | None = None,
        model_name: str | None = None,
    ):
        load_dotenv(Path(__file__).with_name(".env"))
        key = (api_key or os.getenv("YANDEX_API_KEY") or "").strip()
        self.folder_id = (folder_id or os.getenv("YANDEX_FOLDER_ID") or "").strip()
        self.model_name = (model_name or os.getenv("YANDEX_MODEL_NAME") or "").strip() or DEFAULT_MODEL

        if not key or not self.folder_id:
            raise YandexServiceError("Укажите YANDEX_API_KEY и YANDEX_FOLDER_ID в файле .env рядом с app.py.")

        self.model_uri = f"gpt://{self.folder_id}/{self.model_name}"
        self.reasoning_effort = (
            "low" if self.model_name.split("/", 1)[0].casefold() == DEFAULT_MODEL else None
        )
        self.client = OpenAI(
            base_url="https://ai.api.cloud.yandex.net/v1",
            api_key=key,
            project=self.folder_id,
            timeout=180.0,
        )
        self.last_usage: dict[str, int | None] | None = None
        self.last_elapsed_seconds: float | None = None
        self._usage_totals = _empty_usage()
        self._usage_totals["requests"] = 0

    def reset_usage_totals(self) -> None:
        self._usage_totals = _empty_usage()
        self._usage_totals["requests"] = 0

    def usage_snapshot(self) -> dict[str, int | None]:
        return dict(self._usage_totals)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        *,
        max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
        task: str = "Текст",
    ) -> str:
        return self._request(system_prompt, user_prompt, temperature, max_completion_tokens, task)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
        task: str = "JSON",
        strict_keys: bool = False,
    ) -> dict[str, Any]:
        text = self._request(
            system_prompt,
            user_prompt + "\nВерни один объект JSON.",
            0.0,
            max_completion_tokens,
            task,
            json_object=True,
        )
        try:
            data = json.loads(text, object_pairs_hook=_unique_json_object if strict_keys else None)
        except ValueError:
            raise InvalidJSONResponseError(
                f"{task}. Модель вернула некорректный JSON."
            ) from None
        if not isinstance(data, dict):
            raise InvalidJSONResponseError(
                f"{task}. Модель должна вернуть объект JSON."
            )
        return data

    def generate_strict_json(
        self, system_prompt: str, user_prompt: str, *, max_completion_tokens: int, task: str,
    ) -> dict[str, Any]:
        return self.generate_json(
            system_prompt, user_prompt, max_completion_tokens=max_completion_tokens,
            task=task, strict_keys=True,
        )

    def _request(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_completion_tokens: int,
        task: str,
        *,
        json_object: bool = False,
    ) -> str:
        started = perf_counter()
        options = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        try:
            response = self.client.chat.completions.create(
                model=self.model_uri,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                response_format={"type": "json_object" if json_object else "text"},
                **options,
            )
        except APITimeoutError:
            raise YandexServiceError(f"{task}. Yandex AI Studio не ответил вовремя.") from None
        except APIConnectionError:
            raise YandexServiceError(f"{task}. Не удалось подключиться к Yandex AI Studio.") from None
        except APIStatusError as error:
            logger.warning("%s. HTTP %s.", task, error.status_code)
            if error.status_code == 401:
                detail = "Проверьте YANDEX_API_KEY."
            elif error.status_code in (403, 404):
                detail = "Проверьте YANDEX_FOLDER_ID, имя модели и права ключа."
            elif error.status_code == 429:
                detail = "Проверьте квоту или баланс Yandex AI Studio."
            else:
                detail = "Проверьте доступность модели и объём входных данных."
            raise YandexServiceError(f"{task}. Yandex AI Studio вернул HTTP {error.status_code}. {detail}") from None

        usage = response.usage
        choice = response.choices[0] if response.choices else None
        usage_values = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "reasoning_tokens": getattr(
                getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None,
            ),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
        self.last_usage = usage_values
        self.last_elapsed_seconds = perf_counter() - started
        self._usage_totals["requests"] = (self._usage_totals["requests"] or 0) + 1
        for name, value in usage_values.items():
            if isinstance(value, int):
                self._usage_totals[name] = (self._usage_totals[name] or 0) + value
        logger.info(
            "%s. limit=%d reasoning_effort=%s prompt_tokens=%s completion_tokens=%s reasoning_tokens=%s "
            "elapsed_s=%.2f",
            task,
            max_completion_tokens,
            self.reasoning_effort,
            usage_values["prompt_tokens"],
            usage_values["completion_tokens"],
            usage_values["reasoning_tokens"],
            self.last_elapsed_seconds,
        )

        if choice is None:
            raise YandexServiceError(f"{task}. Yandex AI Studio вернул ответ без вариантов.")
        if choice.finish_reason == "length":
            raise TruncatedResponseError(
                f"{task}. Ответ достиг лимита {max_completion_tokens} токенов."
            )
        if choice.finish_reason != "stop":
            raise YandexServiceError(f"{task}. Генерация завершилась со статусом {choice.finish_reason}.")

        content = (choice.message.content or "").strip()
        if not content:
            raise YandexServiceError(f"{task}. Модель вернула пустой ответ.")
        return content

import json
import logging
import os
import re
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


class UnsupportedJSONModeError(YandexServiceError):
    """The provider rejected the transport's JSON mode parameter."""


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


CONFIG_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*\Z")
JSON_FENCE = re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\Z", re.IGNORECASE | re.DOTALL)


def _provider_error_fields(error: APIStatusError) -> tuple[str, str, str]:
    body = error.body
    if isinstance(body, dict):
        body = body.get("error", body)
    if not isinstance(body, dict):
        return "", "", str(body or "").casefold()
    return tuple(str(body.get(key, "")).casefold() for key in ("code", "param", "message"))


def _provider_error(error: APIStatusError, *, json_object: bool) -> tuple[type[YandexServiceError], str]:
    status = error.status_code
    code, parameter, message = _provider_error_fields(error)
    explanation = f"{code} {message}"
    # Match known diagnostics and return authored text. Provider messages may
    # echo the prompt, account identifiers or request parameters.
    if re.search(r"moderation|content[_ -]filter|safety[_ -](?:policy|violation)", explanation):
        return YandexServiceError, "Yandex пометил запрос как отклонённый при проверке содержимого."
    if status == 401:
        return YandexServiceError, "Yandex отклонил авторизацию. Проверьте YANDEX_API_KEY."
    if status in (403, 404) or code in {"model_not_found", "permission_denied"}:
        return YandexServiceError, "Проверьте имя модели, YANDEX_FOLDER_ID и права ключа в этом каталоге."
    if status == 429:
        return YandexServiceError, "Проверьте квоту или баланс Yandex AI Studio."
    if status not in (400, 422):
        return YandexServiceError, "Запрос к Yandex не выполнен. Проверьте состояние сервиса."
    if "context_length_exceeded" in explanation or re.search(
        r"(?:maximum context length|context (?:is )?too long|input (?:is )?too long)", message,
    ):
        return YandexServiceError, "Yandex сообщил о превышении длины контекста."
    format_mentioned = parameter in {"response_format", "response_format.type"} or re.search(
        r"(?:\bjson[_ -](?:object|mode)\b|\bresponse[_ ]format\b)", message,
    )
    format_rejected = code in {"unsupported_parameter", "unsupported_value"} or re.search(
        r"(?:unsupported|not supported|does not support|not available|not allowed|unknown|only supported)", message,
    )
    if json_object and format_mentioned and format_rejected:
        return UnsupportedJSONModeError, "Yandex сообщил, что параметр режима JSON недоступен."
    for field in ("reasoning_effort", "max_completion_tokens", "temperature", "response_format"):
        if parameter == field or re.search(rf"\b{field}\b", message):
            return YandexServiceError, f"Yandex указал на параметр {field}."
    if parameter in {"model", "model_uri"} or "model not found" in message or "invalid model" in message:
        return YandexServiceError, "Yandex указал на имя модели. Сверьте YANDEX_MODEL_NAME."
    return YandexServiceError, "Причина не определена. Запустите «Проверить подключение к Yandex»."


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

        if not CONFIG_NAME.fullmatch(self.model_name):
            raise YandexServiceError(
                "В YANDEX_MODEL_NAME укажите короткое имя модели, например deepseek-v4.1-flash."
            )
        self.model_uri = f"gpt://{self.folder_id}/{self.model_name}"
        self._use_native_json = True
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
        prompt = user_prompt + "\nReturn a single JSON object with no surrounding text."
        try:
            text = self._request(
                system_prompt, prompt, 0.0, max_completion_tokens, task,
                json_object=getattr(self, "_use_native_json", True),
            )
        except UnsupportedJSONModeError:
            logger.info("%s. Повтор запроса без API-параметра response_format.", task)
            self._use_native_json = False
            text = self._request(system_prompt, prompt, 0.0, max_completion_tokens, task)
        fenced = JSON_FENCE.fullmatch(text)
        if fenced:
            text = fenced[1]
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
        if json_object:
            options["response_format"] = {"type": "json_object"}
        self._usage_totals["requests"] = (self._usage_totals["requests"] or 0) + 1
        try:
            response = self.client.chat.completions.create(
                model=self.model_uri,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                **options,
            )
        except APITimeoutError:
            raise YandexServiceError(f"{task}. Yandex AI Studio не ответил вовремя.") from None
        except APIConnectionError:
            raise YandexServiceError(f"{task}. Не удалось подключиться к Yandex AI Studio.") from None
        except APIStatusError as error:
            error_type, detail = _provider_error(error, json_object=json_object)
            logger.warning("%s. HTTP %s. %s", task, error.status_code, detail)
            raise error_type(f"{task}. Yandex AI Studio вернул HTTP {error.status_code}. {detail}") from None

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


def check_connection(service: YandexQwenService) -> None:
    service.complete(
        "Reply concisely.",
        "Reply with the word ready.",
        max_completion_tokens=1024,
        task="Проверка текстового запроса",
    )
    data = service.generate_strict_json(
        "Follow the requested output format.",
        'Return {"status": "ready"}.',
        max_completion_tokens=1024,
        task="Проверка JSON-запроса",
    )
    if data != {"status": "ready"}:
        raise InvalidJSONResponseError(
            "Текстовый запрос прошёл. В тесте JSON получен объект с неожиданным содержимым."
        )

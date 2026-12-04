import json
import logging
import os
import re
from pathlib import Path
from threading import RLock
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

    def __init__(self, message: str, partial: str = ""):
        super().__init__(message)
        self.partial = partial


class TransientYandexServiceError(YandexServiceError):
    """A timeout, connection failure, quota burst, or temporary server failure."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after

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
    def _ensure_telemetry(self) -> None:
        # Also supports local test doubles created without calling __init__.
        if not hasattr(self, "_usage_lock"):
            self._usage_lock = RLock()
        if not hasattr(self, "_events"):
            self._events = []
        if not hasattr(self, "_last_request_ended"):
            self._last_request_ended = None
        if not hasattr(self, "_usage_totals"):
            self._usage_totals = {**_empty_usage(), "requests": 0, "retries": 0}

    def __init__(
        self,
        api_key: str | None = None,
        folder_id: str | None = None,
        model_name: str | None = None,
        translation_model_name: str | None = None,
        request_timeout_seconds: float = 180.0,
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
        if translation_model_name and not CONFIG_NAME.fullmatch(translation_model_name):
            raise YandexServiceError("Неверное имя модели для перевода.")
        self.translation_model_name = translation_model_name or self.model_name
        if not 30.0 <= request_timeout_seconds <= 600.0:
            raise YandexServiceError("Тайм-аут запроса должен быть от 30 до 600 секунд.")
        self.request_timeout_seconds = request_timeout_seconds
        self._use_native_json = True
        self.reasoning_effort = (
            "low" if self.model_name.split("/", 1)[0].casefold() == DEFAULT_MODEL else None
        )
        self.client = OpenAI(
            base_url="https://ai.api.cloud.yandex.net/v1",
            api_key=key,
            project=self.folder_id,
            timeout=request_timeout_seconds,
        )
        self.last_usage: dict[str, int | None] | None = None
        self.last_elapsed_seconds: float | None = None
        self._usage_totals = _empty_usage()
        self._usage_totals["requests"] = 0
        self._usage_totals["retries"] = 0
        self._events: list[dict[str, object]] = []
        self._usage_lock = RLock()
        self._last_request_ended: float | None = None

    def fork(self, model_name: str | None = None):
        """Independent counters for a worker; share the configured HTTP client."""
        selected = model_name or self.model_name
        if not CONFIG_NAME.fullmatch(selected):
            raise YandexServiceError("Неверное имя модели для перевода.")
        child = object.__new__(type(self))
        child.folder_id = self.folder_id
        child.model_name = selected
        child.model_uri = f"gpt://{self.folder_id}/{selected}"
        child.translation_model_name = selected
        child.reasoning_effort = (self.reasoning_effort if selected == self.model_name
                                  else "low" if selected == DEFAULT_MODEL else None)
        child.client = self.client
        child._use_native_json = self._use_native_json
        child.request_timeout_seconds = getattr(self, "request_timeout_seconds", 180.0)
        child.last_usage = None
        child.last_elapsed_seconds = None
        child._usage_totals = {**_empty_usage(), "requests": 0, "retries": 0}
        child._events = []
        child._usage_lock = RLock()
        child._last_request_ended = None
        return child

    def for_translation(self):
        if getattr(self, "translation_model_name", None) in (None, getattr(self, "model_name", None)):
            return self
        return self.fork(self.translation_model_name)

    def merge_usage(self, other) -> None:
        self._ensure_telemetry()
        with self._usage_lock:
            if getattr(other, "_use_native_json", True) is False:
                self._use_native_json = False
            for name, value in other.usage_snapshot().items():
                if isinstance(value, int):
                    self._usage_totals[name] = (self._usage_totals.get(name) or 0) + value
            self._events.extend(other.request_events())

    def record_retry(self, reason: str, wait_seconds: float = 0.0) -> None:
        self._ensure_telemetry()
        with self._usage_lock:
            self._usage_totals["retries"] = (self._usage_totals.get("retries") or 0) + 1
            self._events.append({"type": "retry", "reason": reason,
                                 "wait_seconds": wait_seconds})

    def request_events(self) -> tuple[dict[str, object], ...]:
        self._ensure_telemetry()
        with self._usage_lock:
            return tuple(self._events)

    def reset_usage_totals(self) -> None:
        self._ensure_telemetry()
        with self._usage_lock:
            self._usage_totals = {**_empty_usage(), "requests": 0, "retries": 0}
            self._events = []
            self._last_request_ended = None

    def usage_snapshot(self) -> dict[str, int | None]:
        self._ensure_telemetry()
        with self._usage_lock:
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
        except TruncatedResponseError as error:
            if task != "Перевод документа на английский" or not error.partial:
                raise
            try:
                partial = json.loads(error.partial,
                                     object_pairs_hook=_unique_json_object if strict_keys else None)
            except ValueError:
                raise error from None
            if not isinstance(partial, dict) or not partial:
                raise error from None
            return partial
        except UnsupportedJSONModeError:
            logger.info("%s. Повтор запроса без API-параметра response_format.", task)
            self.record_retry("unsupported_json_mode")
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
        self._ensure_telemetry()
        started = perf_counter()
        options = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        if json_object:
            options["response_format"] = {"type": "json_object"}
        with self._usage_lock:
            self._usage_totals["requests"] = (self._usage_totals["requests"] or 0) + 1
            wait = None if self._last_request_ended is None else max(0.0, started - self._last_request_ended)

        def record(finish_reason: str, usage_values: dict | None = None) -> None:
            ended = perf_counter()
            with self._usage_lock:
                self._last_request_ended = ended
                self._events.append({"type": "request", "task": task,
                                     "model": getattr(self, "model_name", self.model_uri.rsplit("/", 1)[-1]),
                                     "elapsed_seconds": ended - started, "wait_seconds": wait,
                                     "finish_reason": finish_reason,
                                     "prompt_tokens": (usage_values or {}).get("prompt_tokens"),
                                     "completion_tokens": (usage_values or {}).get("completion_tokens"),
                                     "reasoning_tokens": (usage_values or {}).get("reasoning_tokens")})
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
            record("timeout")
            raise TransientYandexServiceError(f"{task}. Yandex AI Studio не ответил вовремя.") from None
        except APIConnectionError:
            record("connection_error")
            raise TransientYandexServiceError(f"{task}. Не удалось подключиться к Yandex AI Studio.") from None
        except APIStatusError as error:
            record(f"http_{error.status_code}")
            error_type, detail = _provider_error(error, json_object=json_object)
            logger.warning("%s. HTTP %s. %s", task, error.status_code, detail)
            if error.status_code == 429 or error.status_code >= 500:
                raw_wait = error.response.headers.get("Retry-After", "") if error.response else ""
                try:
                    retry_after = max(0.0, min(float(raw_wait), 30.0))
                except ValueError:
                    retry_after = None
                raise TransientYandexServiceError(
                    f"{task}. Yandex AI Studio вернул HTTP {error.status_code}. {detail}", retry_after,
                ) from None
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
        with self._usage_lock:
            for name, value in usage_values.items():
                if isinstance(value, int):
                    self._usage_totals[name] = (self._usage_totals[name] or 0) + value
        record(choice.finish_reason if choice else "no_choice", usage_values)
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
                f"{task}. Ответ достиг лимита {max_completion_tokens} токенов.",
                (choice.message.content or "").strip(),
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

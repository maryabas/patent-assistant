from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import pytest
from openai import OpenAI

from llm_service import InvalidJSONResponseError, YandexQwenService, YandexServiceError, check_connection


@pytest.fixture
def mock_yandex(monkeypatch):
    calls = []
    responses = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            value = responses[len(calls) - 1]
            if isinstance(value, tuple):
                status, details = value
                payload = {"error": details}
            else:
                status = 200
                payload = {
                    "id": "test", "object": "chat.completion", "created": 0, "model": "fixture",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": value},
                                 "finish_reason": "stop"}],
                }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        try:
            with OpenAI(api_key="fixture-key", project="fixture-folder", base_url=base_url,
                        max_retries=0, timeout=5) as client:
                monkeypatch.setattr("llm_service.OpenAI", lambda **_options: client)
                monkeypatch.setattr("llm_service.load_dotenv", lambda _path: None)

                def setup(*values):
                    responses.extend(values)
                    service = YandexQwenService("fixture-key", "fixture-folder", "deepseek-v4.1-flash")
                    return service, calls

                yield setup
        finally:
            server.shutdown()
            thread.join()


def test_connection_checks_text_and_json_and_can_use_validated_text_json(mock_yandex, caplog):
    service, calls = mock_yandex("ready", (400, {
        "param": "response_format",
        "message": "json_object is not supported. RAW_PROVIDER_DETAIL",
    }), '```json\n{"status":"ready"}\n```', '{"other":"value"}')

    check_connection(service)
    assert service.generate_json("system", "user") == {"other": "value"}
    assert ["response_format" in call for call in calls] == [False, True, False, False]
    assert calls[1]["messages"] == calls[2]["messages"]
    assert service.usage_snapshot()["requests"] == 4
    assert "RAW_PROVIDER_DETAIL" not in caplog.text


@pytest.mark.parametrize(
    ("status", "details", "hint"),
    [
        (400, {"message": "Bad request RAW_PROVIDER_DETAIL"}, "Причина не определена"),
        (400, {"code": "model_not_found"}, "YANDEX_FOLDER_ID"),
        (400, {"code": "context_length_exceeded"}, "длины контекста"),
        (400, {"param": "temperature"}, "temperature"),
        (400, {"code": "content_filter", "message": "json_object is not supported"}, "проверке содержимого"),
        (401, {"message": "Authorization refused RAW_PROVIDER_DETAIL"}, "YANDEX_API_KEY"),
    ],
)
def test_nonformat_errors_are_sanitized_and_not_retried(status, details, hint, mock_yandex, caplog):
    service, calls = mock_yandex((status, details))
    with pytest.raises(YandexServiceError, match=hint) as error:
        service.generate_json("private system", "private prompt")
    assert len(calls) == 1
    assert "RAW_PROVIDER_DETAIL" not in str(error.value)
    assert "RAW_PROVIDER_DETAIL" not in caplog.text
    assert "private prompt" not in caplog.text


def test_fallback_keeps_strict_key_validation(mock_yandex):
    service, calls = mock_yandex((400, {
        "param": "response_format.type", "code": "unsupported_value",
    }), '{"BACKGROUND":"one","BACKGROUND":"two"}')
    with pytest.raises(InvalidJSONResponseError):
        service.generate_strict_json("system", "user", task="FRONT MATTER", max_completion_tokens=1024)
    assert len(calls) == 2

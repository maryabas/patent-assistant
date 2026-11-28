from llm_service import YandexQwenService, YandexServiceError


def main() -> int:
    try:
        service = YandexQwenService()
        print(f"Проверка Yandex AI Studio. Модель: {service.model_name}")
        answer = service.complete(
            "Отвечай кратко.",
            "Напиши только слово «готово».",
            max_completion_tokens=1024,
            task="Проверка подключения",
        )
    except YandexServiceError as error:
        print(error)
        return 1

    print(f"Подключение работает. Ответ модели: {answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
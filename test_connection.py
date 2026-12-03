from llm_service import YandexQwenService, YandexServiceError, check_connection


def main() -> int:
    try:
        service = YandexQwenService()
        print(f"Проверка Yandex AI Studio. Модель: {service.model_name}")
        check_connection(service)
    except YandexServiceError as error:
        print(error)
        return 1

    print("Текстовый и JSON-запросы прошли. Патентные документы не отправлялись.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

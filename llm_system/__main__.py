import argparse
import json
from pathlib import Path

from .database import AnalyticsDatabase
from .memory import Conversation
from .provider import OpenAIProvider
from .service import AnalyticsService, REFERENCE_TIME, TIME_LIMIT
from .pricing import PRICES, load_prices
from .telemetry import Telemetry


def display(result, as_json):
    print(json.dumps(result, ensure_ascii=False, indent=2) if as_json else result["text"])
    if not as_json and result["status"] == "partial_answer" and result["data"]:
        print(json.dumps(result["data"], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Аналитический ассистент по таблицам и документам.")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--interactive", action="store_true", help="Диалог с сохранением контекста.")
    parser.add_argument("--as-of", default=REFERENCE_TIME, help="Опорное время ISO 8601 с часовым поясом.")
    parser.add_argument("--json", action="store_true", help="Показать результаты и журнал шагов.")
    parser.add_argument("--time-limit", type=float, default=TIME_LIMIT, help="Общий бюджет времени запроса в секундах.")
    parser.add_argument("--trace-langfuse", action="store_true", help="Отправлять журнал обработки в Langfuse.")
    parser.add_argument("--price-file", type=Path, default=PRICES, help="Файл тарифов для оценки стоимости.")
    args = parser.parse_args()
    if args.interactive == (args.question is not None):
        parser.error("Укажите вопрос или --interactive.")
    telemetry = Telemetry()
    try:
        telemetry = Telemetry.from_environment(args.trace_langfuse)
        provider = OpenAIProvider.from_environment()
        with AnalyticsDatabase() as db:
            service = AnalyticsService(db, provider, time_limit=args.time_limit, telemetry=telemetry, prices=load_prices(args.price_file))
            if not args.interactive:
                result = service.run(args.question, args.as_of)
                display(result, args.json)
                return int(result["status"].startswith("report_"))
            conversation = Conversation()
            print("Введите вопрос. /clear — новый диалог, /exit — выход.")
            while True:
                try:
                    question = input("Вы: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if question == "/exit":
                    break
                if question == "/clear":
                    conversation.clear()
                    print("История очищена.")
                    continue
                display(service.run(question, args.as_of, conversation=conversation), args.json)
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))
    finally:
        telemetry.flush()
        if telemetry.errors:
            print("Предупреждение: не все события Langfuse записаны.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

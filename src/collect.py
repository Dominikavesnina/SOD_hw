"""
Сборщик данных о товарах из DummyJSON API (ДЗ 2).

Результат: новый сырой снимок data/raw/products_<дата_время>.csv
и файл с параметрами сбора data/raw/products_<дата_время>_meta.json.

"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

# ---------- Настройки ----------

# Читаем переменные из .env 
load_dotenv()

BASE_URL = os.getenv("DUMMYJSON_BASE_URL", "https://dummyjson.com")
ENDPOINT = f"{BASE_URL}/products"

# Поля, которые запрашиваем у API 
FIELDS = ["id", "title", "category", "brand", "price",
          "discountPercentage", "rating", "stock"]
 
HEADERS = {"User-Agent": "student-bi-course/1.0 (SOD_hw, educational project)"}

TIMEOUT = 10                 
RETRY_STATUSES = {429, 500, 502, 503, 504}   
MAX_RETRIES = 3              # сколько раз повторяем запрос при временной ошибке

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


# ---------- Функции ----------

def get_json(url, params=None, request_log=None):
    """GET-запрос с timeout, проверкой ответа и повторами при временных ошибках.

    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, headers=HEADERS,
                                    timeout=TIMEOUT)
            if request_log is not None:
                request_log.append({"url": response.url,
                                    "status": response.status_code,
                                    "attempt": attempt})

            # 429 и 5xx — временные ошибки
            if response.status_code in RETRY_STATUSES:
                wait = 2 ** attempt
                print(f"Код {response.status_code}, повтор через {wait} с "
                      f"(попытка {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
                continue

            # Остальные 4xx (401, 403, 404) — ошибка сразу, без повторов
            response.raise_for_status()
            return response.json()

        except (requests.exceptions.Timeout,
                requests.exceptions.ConnectionError) as error:
            if request_log is not None:
                request_log.append({"url": url, "status": None,
                                    "attempt": attempt, "error": str(error)})
            wait = 2 ** attempt
            print(f"Сетевая ошибка: {error}. Повтор через {wait} с "
                  f"(попытка {attempt}/{MAX_RETRIES})")
            time.sleep(wait)

    raise RuntimeError(f"Не удалось получить данные с {url} "
                       f"за {MAX_RETRIES} попытки")


def collect_products(page_size=30, max_records=500, pause=1.0, request_log=None):
    """Собирает товары постранично через параметры limit и skip."""
    records = []
    skip = 0
    total = None

    while True:
        params = {"limit": page_size, "skip": skip, "select": ",".join(FIELDS)}
        data = get_json(ENDPOINT, params=params, request_log=request_log)

        if total is None:
            total = data.get("total", 0)
            print(f"Всего товаров в каталоге по данным API: {total}")

        batch = data.get("products", [])
        if not batch:          
            break

        records.extend(batch)
        skip += len(batch)
        print(f"Получено {len(records)} из {total}")

        # Останавливаемся, когда собрали всё или дошли до лимита
        if skip >= total or len(records) >= max_records:
            break

        time.sleep(pause)      

    return records[:max_records], total


def save_raw(df, meta):
    """Сохраняет снимок в CSV и параметры сбора в JSON.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    csv_path = RAW_DIR / f"products_{stamp}.csv"
    meta_path = RAW_DIR / f"products_{stamp}_meta.json"

    df.to_csv(csv_path, index=False, encoding="utf-8")
    meta["file"] = csv_path.name
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return csv_path, meta_path


def parse_args():
    parser = argparse.ArgumentParser(description="Сбор товаров из DummyJSON API")
    parser.add_argument("--page-size", type=int, default=30,
                        help="сколько товаров запрашивать за один запрос (limit)")
    parser.add_argument("--max-records", type=int, default=500,
                        help="максимальное число собираемых товаров")
    parser.add_argument("--pause", type=float, default=1.0,
                        help="пауза между запросами, секунд")
    return parser.parse_args()


def main():
    args = parse_args()
    started_at = datetime.now()
    request_log = []

    records, total = collect_products(page_size=args.page_size,
                                      max_records=args.max_records,
                                      pause=args.pause,
                                      request_log=request_log)

    # columns=FIELDS фиксирует порядок столбцов; если у товара нет поля,
    # в ячейке будет пропуск — это сырые данные, не чистим
    df = pd.DataFrame(records, columns=FIELDS)

    meta = {
        "source": ENDPOINT,
        "collected_at": started_at.isoformat(timespec="seconds"),
        "params": {"page_size": args.page_size,
                   "max_records": args.max_records,
                   "pause_sec": args.pause,
                   "fields": FIELDS,
                   "timeout_sec": TIMEOUT},
        "total_in_api": total,
        "rows_saved": len(df),
        "requests": request_log,
    }

    csv_path, meta_path = save_raw(df, meta)
    print(f"Сохранено {len(df)} строк в {csv_path}")
    print(f"Параметры сбора: {meta_path}")


if __name__ == "__main__":
    main()
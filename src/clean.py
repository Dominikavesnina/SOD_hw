from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Снимок указан явно, чтобы результат не менялся после нового запуска collect.py
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "products_2026-12-14_20-39-16.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

CRITICAL_COLUMNS = ["id", "discountPercentage", "rating"]
TEXT_COLUMNS = ["title", "category", "brand"]
FLOAT_COLUMNS = ["price", "discountPercentage", "rating"]
INTEGER_COLUMNS = ["id", "stock"]
EXPECTED_CATEGORIES = {
    "beauty",
    "fragrances",
    "furniture",
    "groceries",
    "home-decoration",
    "kitchen-accessories",
    "laptops",
    "mens-shirts",
    "mens-shoes",
    "mens-watches",
    "mobile-accessories",
    "motorcycle",
    "skin-care",
    "smartphones",
    "sports-accessories",
    "sunglasses",
    "tablets",
    "tops",
    "vehicle",
    "womens-bags",
    "womens-dresses",
    "womens-jewellery",
    "womens-shoes",
    "womens-watches",
}
MIN_SHARE_LEFT = 0.95  # обоснование - в docs/cleaning_decisions.md


def log_step(
    journal: list[dict],
    step: str,
    field: str,
    before: int,
    after: int,
    decision: str,
    reason: str,
    possible_loss: str,
) -> None:
    """Добавляет одну строку в журнал очистки."""
    journal.append(
        {
            "step": step,
            "field": field,
            "rows_before": before,
            "rows_after": after,
            "rows_removed": before - after,
            "decision": decision,
            "reason": reason,
            "possible_loss": possible_loss,
        }
    )


def convert_types(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Приводит текст и числа к нужным типам, не скрывая ошибки парсинга."""
    before = len(df)
    out = df.copy()

    for column in TEXT_COLUMNS:
        out[column] = out[column].astype("string").str.strip()

    for column in FLOAT_COLUMNS + INTEGER_COLUMNS:
        original = out[column].copy()
        parsed = pd.to_numeric(original, errors="coerce")
        bad_values = original.notna() & parsed.isna()
        if bad_values.any():
            examples = original.loc[bad_values].head(3).tolist()
            raise ValueError(f"Не удалось разобрать {column}: {examples}")
        # Int64 (с большой буквы) - целый тип, который допускает пропуски
        out[column] = parsed.astype("Int64" if column in INTEGER_COLUMNS else "float64")

    log_step(
        journal,
        "01_convert_types",
        "все поля",
        before,
        len(out),
        "Текст -> string без пробелов по краям; числа -> float/Int64; ошибки парсинга запрещены",
        "Расчёты возможны только с числами, а лишние пробелы создают ложные категории",
        "Ничего",
    )
    return out


def drop_exact_duplicates(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Удаляет только полные повторы строк, а не любой повтор id."""
    before = len(df)
    out = df.drop_duplicates().copy()
    log_step(
        journal,
        "02_drop_exact_duplicates",
        "все поля",
        before,
        len(out),
        "Удалены полные копии строк; разные версии одного id не скрываются",
        "Полная копия не несёт новой информации, а верную версию id нельзя выбрать наугад",
        "Ничего",
    )
    return out


def drop_missing_critical(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Удаляет строки, где нет id, скидки или рейтинга."""
    before = len(df)
    out = df.dropna(subset=CRITICAL_COLUMNS).copy()
    log_step(
        journal,
        "03_drop_missing_critical",
        ", ".join(CRITICAL_COLUMNS),
        before,
        len(out),
        "Удалены строки с пропуском в критическом поле",
        "Без скидки или рейтинга товар не помогает ответить на вопрос",
        "Товары без скидки или рейтинга",
    )
    return out


def drop_impossible_values(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Удаляет строки со значениями, невозможными по смыслу поля."""
    before = len(df)
    impossible = (
        ~df["discountPercentage"].between(0, 100)
        | ~df["rating"].between(0, 5)
        | (df["price"] <= 0)
        | (df["stock"] < 0).fillna(False)
    )
    out = df.loc[~impossible].copy()
    log_step(
        journal,
        "04_drop_impossible_values",
        "discountPercentage, rating, price, stock",
        before,
        len(out),
        "Удалены строки: скидка вне 0-100, рейтинг вне 0-5, цена <= 0, остаток < 0",
        "Такого не бывает; ошибка в одном поле ставит под сомнение всю запись",
        "Товары с ошибкой в одном поле и верными остальными",
    )
    return out


def handle_missing_brand(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Сохраняет товары без бренда и явно помечает пропуски."""
    before = len(df)
    out = df.copy()
    out["brand_missing"] = out["brand"].isna()

    out["brand"] = out["brand"].fillna("unknown")
    log_step(
        journal,
        "05_handle_missing_brand",
        "brand",
        before,
        len(out),
        "Строки сохранены; пропуск -> unknown, добавлен флаг brand_missing",
        "Бренда нет у целых категорий, а для вопроса он не нужен",
        "Ничего",
    )
    return out


def add_features(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Считает цену со скидкой и помечает (не удаляет) необычно высокие цены."""
    before = len(df)
    out = df.copy()
    out["discounted_price"] = (
        out["price"] * (1 - out["discountPercentage"] / 100)
    ).round(2)

    q1, q3 = out["price"].quantile([0.25, 0.75])
    out["is_price_outlier"] = out["price"] > q3 + 1.5 * (q3 - q1)
    log_step(
        journal,
        "06_add_features",
        "price",
        before,
        len(out),
        "Добавлена цена со скидкой; цены выше Q3 + 1.5*IQR помечены, но не удалены",
        "Высокие цены правдоподобны: это авто, мотоциклы, часы, ноутбуки",
        "Ничего",
    )
    return out


def validate(df: pd.DataFrame, journal: list[dict], rows_raw: int) -> pd.DataFrame:
    """Проверяет инварианты, без которых результат нельзя отдавать дальше."""
    before = len(df)

    assert before > 0, "Результат пуст"
    assert df[CRITICAL_COLUMNS].notna().all().all(), "Есть пропуски в критических полях"
    repeated = df.loc[df["id"].duplicated(keep=False), "id"].unique().tolist()
    assert not repeated, f"id не уникален, нужен разбор конфликтов: {repeated}"
    assert df["discountPercentage"].between(0, 100).all(), "Скидка вне 0-100"
    assert df["rating"].between(0, 5).all(), "Рейтинг вне 0-5"
    unknown = set(df["category"].dropna()) - EXPECTED_CATEGORIES
    assert not unknown, f"Неизвестные категории: {unknown}"

    with_price = df.dropna(subset=["price"])
    assert (with_price["discounted_price"] <= with_price["price"]).all(), (
        "Цена со скидкой выше исходной"
    )
    share = before / rows_raw
    assert share >= MIN_SHARE_LEFT, f"Осталось только {share:.1%} строк"

    log_step(
        journal,
        "07_validate",
        "все поля",
        before,
        len(df),
        "Пройдены assert: ключ, критические поля, диапазоны, категории, цена, доля строк",
        "Результат с нарушенными инвариантами нельзя отдавать дальше",
        "Ничего",
    )
    return df


def clean_dataframe(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Запускает весь конвейер и возвращает данные и журнал."""
    journal: list[dict] = []
    clean = (
        raw.copy()
        .pipe(convert_types, journal)
        .pipe(drop_exact_duplicates, journal)
        .pipe(drop_missing_critical, journal)
        .pipe(drop_impossible_values, journal)
        .pipe(handle_missing_brand, journal)
        .pipe(add_features, journal)
        .pipe(validate, journal, rows_raw=len(raw))
    )
    return clean, pd.DataFrame(journal)


def build_quality_report(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """Собирает короткий отчёт, который можно сравнить после повторного запуска."""
    return {
        "input_rows": int(len(raw)),
        "output_rows": int(len(clean)),
        "exact_duplicates_in_raw": int(raw.duplicated().sum()),
        "missing_values_in_raw": {
            column: int(count) for column, count in raw.isna().sum().items()
        },
        "id_unique": bool(clean["id"].is_unique),
        "critical_fields_complete": bool(clean[CRITICAL_COLUMNS].notna().all().all()),
        "categories": int(clean["category"].nunique()),
        "brand_missing_rows": int(clean["brand_missing"].sum()),
        "price_outliers": int(clean["is_price_outlier"].sum()),
        "discount_min": float(clean["discountPercentage"].min()),
        "discount_max": float(clean["discountPercentage"].max()),
        "rating_min": float(clean["rating"].min()),
        "rating_max": float(clean["rating"].max()),
        "checks": [
            "result_not_empty",
            "critical_fields_not_null",
            "id_unique",
            "discount_and_rating_in_range",
            "known_categories",
            "discounted_price_not_above_price",
            "share_of_rows_left",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Очистка снимка DummyJSON")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Нет входного файла: {args.input}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # dtype=str сохраняет исходные значения: типы задаёт convert_types
    raw = pd.read_csv(args.input, dtype=str)
    clean, journal = clean_dataframe(raw)
    report = build_quality_report(raw, clean)

    clean_path = args.output_dir / "clean.csv"
    journal_path = args.output_dir / "cleaning_journal.csv"
    report_path = args.output_dir / "quality_report.json"

    clean.to_csv(clean_path, index=False)
    # utf-8-sig - чтобы Excel правильно показал русский текст
    journal.to_csv(journal_path, index=False, encoding="utf-8-sig")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    columns = ["step", "rows_before", "rows_after", "rows_removed"]
    print(journal[columns].to_string(index=False))
    print("\nПроверки пройдены.")
    print(f"Строк: {len(raw)} -> {len(clean)}")
    print(f"Очищенные данные: {clean_path}")
    print(f"Журнал очистки:   {journal_path}")
    print(f"Отчёт о качестве: {report_path}")


if __name__ == "__main__":
    main()

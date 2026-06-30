"""
data_loader.py
==============
Загрузка реальных минутных OHLCV-данных через yfinance (Yahoo Finance).
Не требует API-ключа. Бесплатно.

Ограничение Yahoo Finance: минутные данные доступны только
за последние 7 дней. Для более длинной истории используем
часовые (interval="1h") или дневные (interval="1d") данные.

Запуск:
    python data_loader.py

Результат:
    data/BTCUSD_1h.csv   — часовые свечи BTC/USD
    data/BTCUSD_1m.csv   — минутные свечи (последние 7 дней)
    data/SPY_1d.csv      — дневные свечи S&P 500 ETF
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf


# ─────────────────────────────────────────────
# Конфиг: что скачиваем
# ─────────────────────────────────────────────

DOWNLOADS = [
    # (ticker,   interval, period,  filename)
    ("BTC-USD", "1h",     "730d",  "BTCUSD_1h.csv"),   # ~17 000 свечей
    ("BTC-USD", "1m",     "7d",    "BTCUSD_1m.csv"),   # ~10 000 свечей
    ("SPY",     "1d",     "10y",   "SPY_1d.csv"),      # ~2 500 свечей
    ("AAPL",    "1d",     "10y",   "AAPL_1d.csv"),     # ~2 500 свечей
]

OUTPUT_DIR = Path("data")


# ─────────────────────────────────────────────
# Загрузка и сохранение
# ─────────────────────────────────────────────

def download(ticker: str, interval: str, period: str) -> pd.DataFrame:
    """
    Скачивает OHLCV через yfinance и возвращает чистый датафрейм
    с колонками [open, high, low, close, volume].
    """
    print(f"  Скачиваю {ticker} | interval={interval} | period={period} ...")
    df = yf.download(
        tickers=ticker,
        interval=interval,
        period=period,
        auto_adjust=True,   # корректировка на сплиты/дивиденды
        progress=False,
    )

    if df.empty:
        raise ValueError(f"Данные не получены для {ticker}")

    # Приводим к единому формату
    df = df.rename(columns={
        "Open":   "open",
        "High":   "high",
        "Low":    "low",
        "Close":  "close",
        "Volume": "volume",
    })

    # Оставляем только нужные колонки
    df = df[["open", "high", "low", "close", "volume"]].copy()

    # Убираем строки с пропусками
    df = df.dropna()

    # Сбрасываем мультииндекс если есть
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    print(f"    ✓ {len(df):,} строк | "
          f"Close: [{df['close'].min():.2f} – {df['close'].max():.2f}]")

    return df


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    print("=" * 50)
    print("  Загрузка реальных OHLCV-данных (yfinance)")
    print("=" * 50 + "\n")

    saved = []

    for ticker, interval, period, filename in DOWNLOADS:
        try:
            df = download(ticker, interval, period)
            path = OUTPUT_DIR / filename
            df.to_csv(path)
            print(f"    Сохранено: {path}\n")
            saved.append((filename, len(df)))
        except Exception as e:
            print(f"    ⚠️  Ошибка для {ticker}: {e}\n")

    print("=" * 50)
    print("  Итог:")
    for fname, rows in saved:
        print(f"    {fname:<25} {rows:>7,} строк")
    print("=" * 50)
    print("\nТеперь запустите: python train.py --data data/BTCUSD_1h.csv")


if __name__ == "__main__":
    main()

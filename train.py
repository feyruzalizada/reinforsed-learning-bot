"""
train.py
========
Обучение PPO с curriculum:

  Фаза 1 (HOURLY_ONLY): награда только за часовые ставки (Buy/Sell 1h).
  Фаза 2 (UNIFIED):     +1 / -1 за любую угаданную ставку; агент сам выбирает 1m или 1h.

Запуск:
    python train.py --data data/BTCUSD_1m.csv

Пропустить curriculum (сразу обе награды):
    python train.py --data data/BTCUSD_1m.csv --reward-mode unified
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from curriculum import HourlyCurriculumCallback, save_curriculum_state
from reward_mode import RewardMode
from trading_env import TradingEnv, infer_bar_minutes

WINDOW_SIZE = 60
TOTAL_TIMESTEPS = 9_100_000
MODEL_PATH = "ppo_trading_model"
MODEL_PATH_HOURLY = "ppo_trading_model_hourly"

TRAIN_SPLIT = 0.8
EVAL_SPLIT = 0.15

CURRICULUM_CHECK_FREQ = 200_000
CURRICULUM_WIN_RATE = 52.0
CURRICULUM_MIN_TRADES = 40
CURRICULUM_PASSES = 2


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV не содержит колонки: {missing}")

    df = df[["open", "high", "low", "close", "volume"]].dropna()
    return df.sort_index()


def generate_fake_ohlcv(n_rows: int = 10_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.001, size=n_rows)
    close = 100.0 * np.exp(np.cumsum(returns))
    noise = np.abs(rng.normal(0.0, 0.0005, size=n_rows))
    high = close * (1.0 + noise)
    low = close * (1.0 - noise)
    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    volume = rng.uniform(1_000, 10_000, size=n_rows)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


def parse_reward_mode(value: str) -> RewardMode:
    mapping = {
        "hourly": RewardMode.HOURLY_ONLY,
        "hourly_only": RewardMode.HOURLY_ONLY,
        "unified": RewardMode.UNIFIED,
    }
    key = value.lower().strip()
    if key not in mapping:
        raise argparse.ArgumentTypeError(
            "reward-mode: hourly | unified | curriculum (по умолчанию curriculum)"
        )
    return mapping[key]


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение PPO (curriculum 1h → 1m+1h)")
    parser.add_argument("--data", type=str, default=None, help="CSV с OHLCV (лучше 1m)")
    parser.add_argument(
        "--reward-mode",
        type=str,
        default="curriculum",
        help="curriculum (фаза 1h, потом unified) | hourly | unified",
    )
    parser.add_argument(
        "--timesteps", type=int, default=TOTAL_TIMESTEPS, help="Всего шагов обучения"
    )
    args = parser.parse_args()

    use_curriculum = args.reward_mode.lower() == "curriculum"
    if use_curriculum:
        initial_mode = RewardMode.HOURLY_ONLY
    else:
        initial_mode = parse_reward_mode(args.reward_mode)

    print("=" * 60)
    print("  RL Trading — PPO + curriculum")
    print("=" * 60)

    if args.data:
        print(f"\n[1/4] Данные: {args.data}")
        df = load_csv(args.data)
    else:
        print("\n[1/4] Синтетика (10 000 строк)...")
        df = generate_fake_ohlcv()

    print(
        f"      {len(df):,} строк | Close [{df['close'].min():.2f} – {df['close'].max():.2f}]"
    )

    split_idx = int(len(df) * TRAIN_SPLIT)
    df_train = df.iloc[:split_idx].copy()
    df_test = df.iloc[split_idx:].copy()

    eval_len = max(int(len(df_train) * EVAL_SPLIT), WINDOW_SIZE + 100)
    df_eval = df_train.iloc[-eval_len:].copy()

    Path("data").mkdir(exist_ok=True)
    df_test.to_csv("data/test_split.csv")

    bar_minutes = infer_bar_minutes(df_train.index)
    hour_bars = max(1, round(60 / bar_minutes))

    print(f"\n      Train: {len(df_train):,} | Eval (curriculum): {len(df_eval):,} | Test: {len(df_test):,}")
    print(f"      Бар {bar_minutes} мин | экспирация 1h = {hour_bars} бар(ов)")

    print(f"\n[2/4] Среда | старт: {initial_mode.label}")
    if use_curriculum:
        print(
            f"      Curriculum: проверка 1h каждые {CURRICULUM_CHECK_FREQ:,} шагов, "
            f"порог WR≥{CURRICULUM_WIN_RATE}% (×{CURRICULUM_PASSES} подряд)"
        )
    print("      Действия: Hold | Buy/Sell 1m | Buy/Sell 1h (выбор за агентом)")

    def make_env():
        return TradingEnv(
            df=df_train.copy(),
            window_size=WINDOW_SIZE,
            bar_minutes=bar_minutes,
            reward_mode=initial_mode,
        )

    vec_env = DummyVecEnv([make_env])

    callbacks = []
    if use_curriculum:
        callbacks.append(
            HourlyCurriculumCallback(
                eval_df=df_eval,
                bar_minutes=bar_minutes,
                window_size=WINDOW_SIZE,
                check_freq=CURRICULUM_CHECK_FREQ,
                win_rate_threshold=CURRICULUM_WIN_RATE,
                min_hourly_trades=CURRICULUM_MIN_TRADES,
                consecutive_passes=CURRICULUM_PASSES,
                model_path_hourly=MODEL_PATH_HOURLY,
            )
        )
        save_curriculum_state(RewardMode.HOURLY_ONLY, timestep=0)
    else:
        save_curriculum_state(initial_mode, timestep=0)

    print("\n[3/4] PPO...")
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        policy_kwargs=dict(net_arch=[256, 256, 128]),
        learning_rate=1e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=20,
        gamma=0.999,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
    )

    print(f"\n[4/4] Обучение: {args.timesteps:,} шагов...\n")
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks if callbacks else None,
        progress_bar=True,
    )

    model.save(MODEL_PATH)
    final_mode = (
        RewardMode.UNIFIED
        if use_curriculum and callbacks and callbacks[0].switched
        else initial_mode
    )
    save_curriculum_state(final_mode, timestep=args.timesteps)

    print(f"\n✓ Модель: {MODEL_PATH}.zip")
    if use_curriculum and not callbacks[0].switched:
        print(
            "  ⚠ Curriculum не переключился — агент ещё не достиг порога по 1h. "
            "Продолжите обучение или снизьте CURRICULUM_WIN_RATE."
        )
    print("  Оценка: python evaluate.py")


if __name__ == "__main__":
    main()

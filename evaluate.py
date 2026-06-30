"""
evaluate.py
===========
Бэктест PPO-агента (ставки 1m и 1h).

Запуск:
    python evaluate.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

from reward_mode import RewardMode
from trading_env import (
    ACTION_HOLD,
    TradingEnv,
    infer_bar_minutes,
)
from curriculum import load_curriculum_state

MODEL_PATH = "ppo_trading_model"
TEST_CSV = "data/test_split.csv"
WINDOW_SIZE = 60


@dataclass
class HorizonStats:
    wins: int = 0
    losses: int = 0
    neutrals: int = 0
    total_reward: float = 0.0

    @property
    def trades(self) -> int:
        return self.wins + self.losses + self.neutrals

    @property
    def win_rate(self) -> float:
        return self.wins / self.trades * 100.0 if self.trades else 0.0


@dataclass
class EpisodeStats:
    skips: int = 0
    steps: int = 0
    total_reward: float = 0.0
    opened_1h: int = 0
    blocked_1h: int = 0
    m1: HorizonStats = field(default_factory=HorizonStats)
    h1: HorizonStats = field(default_factory=HorizonStats)

    @property
    def trades(self) -> int:
        return self.m1.trades + self.h1.trades

    @property
    def win_rate(self) -> float:
        w = self.m1.wins + self.h1.wins
        return w / self.trades * 100.0 if self.trades else 0.0

    @property
    def avg_reward_per_trade(self) -> float:
        return self.total_reward / max(self.trades, 1)


def _record_trade(bucket: HorizonStats, reward: float) -> None:
    bucket.total_reward += reward
    if reward > 0:
        bucket.wins += 1
    elif reward < 0:
        bucket.losses += 1
    else:
        bucket.neutrals += 1


def run_backtest(model: PPO, env: TradingEnv) -> EpisodeStats:
    stats = EpisodeStats()
    obs, _ = env.reset()

    while True:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        obs, reward, terminated, truncated, info = env.step(action)

        stats.steps += 1
        stats.total_reward += reward

        if action == ACTION_HOLD and reward == 0.0:
            stats.skips += 1

        if info.get("reward_1m", 0.0) != 0.0:
            _record_trade(stats.m1, info["reward_1m"])
        if info.get("reward_1h", 0.0) != 0.0:
            _record_trade(stats.h1, info["reward_1h"])
        if info.get("opened_1h"):
            stats.opened_1h += 1
        if info.get("blocked_1h"):
            stats.blocked_1h += 1

        if terminated or truncated:
            break

    return stats


def _print_horizon(name: str, h: HorizonStats) -> None:
    print(f"  [{name}]")
    print(f"    {'Сделок:':<26} {h.trades:>8,}")
    print(f"    {'Win / Loss / Neutral:':<26} {h.wins:>4} / {h.losses:<4} / {h.neutrals}")
    print(f"    {'Win Rate:':<26} {h.win_rate:>7.1f}%")
    print(f"    {'Суммарная награда:':<26} {h.total_reward:>8.4f}")


def print_report(stats: EpisodeStats, source: str, bar_minutes: int, hour_bars: int) -> None:
    sep = "─" * 48
    print(f"\n{'=' * 48}")
    print("  📊  Результаты бэктеста")
    print(f"  Данные: {source}")
    print(f"  Бар: {bar_minutes} мин | экспирация 1h: {hour_bars} бар(ов)")
    print(f"{'=' * 48}")
    print(f"  {'Шагов среды:':<30} {stats.steps:>8,}")
    print(f"  {'Hold (без ставки 1m/1h):':<30} {stats.skips:>8,}")
    print(sep)
    _print_horizon("1m — следующий бар", stats.m1)
    print(sep)
    _print_horizon("1h — экспирация через час", stats.h1)
    if stats.opened_1h or stats.blocked_1h:
        print(f"    {'Открыто ставок 1h:':<26} {stats.opened_1h:>8,}")
        print(f"    {'Заблокировано (уже в 1h):':<26} {stats.blocked_1h:>8,}")
    print(sep)
    print(f"  {'Всего закрытых ставок:':<30} {stats.trades:>8,}")
    print(f"  {'Общий Win Rate:':<30} {stats.win_rate:>7.1f}%")
    print(f"  {'Суммарная награда:':<30} {stats.total_reward:>8.4f}")
    print(f"  {'Средняя на сделку:':<30} {stats.avg_reward_per_trade:>8.6f}")
    print(sep)

    if stats.trades == 0:
        verdict = "😴  Нет закрытых ставок. Переобучите модель (action_space=5)."
    elif stats.avg_reward_per_trade > 0:
        verdict = "✅  В среднем положительная награда на сделку."
    elif stats.win_rate >= 50:
        verdict = "🟡  Win Rate ≥ 50%, но суммарная награда слабая."
    else:
        verdict = "❌  Ниже 50% Win Rate — нужны данные / обучение."

    print(f"  {verdict}")
    print(f"{'=' * 48}\n")


def main() -> None:
    print("=" * 48)
    print("  RL Trading — Бэктест (1m + 1h)")
    print("=" * 48)

    if Path(TEST_CSV).exists():
        print(f"\n[1/3] Загрузка тестовой выборки: {TEST_CSV}")
        df_test = pd.read_csv(TEST_CSV, index_col=0, parse_dates=True)
        source = TEST_CSV
    else:
        print(f"\n[1/3] {TEST_CSV} не найден — синтетика (seed=999)...")
        from train import generate_fake_ohlcv

        df_test = generate_fake_ohlcv(n_rows=5_000, seed=999)
        source = "синтетика (seed=999)"

    df_test.columns = [c.lower() for c in df_test.columns]
    if not isinstance(df_test.index, pd.DatetimeIndex):
        try:
            df_test.index = pd.to_datetime(df_test.index, utc=True)
        except Exception:
            pass
    df_test = df_test.sort_index()

    bar_minutes = infer_bar_minutes(df_test.index)
    hour_bars = max(1, round(60 / bar_minutes))

    print(
        f"      {len(df_test):,} строк | бар {bar_minutes} мин | "
        f"1h = {hour_bars} бар(ов)"
    )

    print(f"\n[2/3] Загрузка модели: {MODEL_PATH}.zip ...")
    if not Path(f"{MODEL_PATH}.zip").exists():
        print("❌  Сначала: python train.py --data data/BTCUSD_1m.csv")
        return
    model = PPO.load(MODEL_PATH)
    print("      Модель загружена.")

    state = load_curriculum_state()
    reward_mode = RewardMode.UNIFIED
    if state and state.get("phase") == RewardMode.HOURLY_ONLY.value:
        reward_mode = RewardMode.HOURLY_ONLY
        print(f"      Curriculum: фаза «hourly_only» (награда только за 1h)")
    elif state and state.get("phase") == RewardMode.UNIFIED.value:
        reward_mode = RewardMode.UNIFIED
        print(f"      Curriculum: фаза «unified»")
    else:
        print(f"      Curriculum: не задан — оценка в режиме unified")
    print(f"\n[3/3] Прогон | режим награды: {reward_mode.label}")

    env = TradingEnv(
        df=df_test,
        window_size=WINDOW_SIZE,
        bar_minutes=bar_minutes,
        reward_mode=reward_mode,
    )
    stats = run_backtest(model=model, env=env)
    env.close()

    print_report(stats, source, bar_minutes, env.hour_horizon_bars)


if __name__ == "__main__":
    main()

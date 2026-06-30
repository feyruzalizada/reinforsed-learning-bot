"""
curriculum.py
=============
Переход с обучения только на 1h к единой награде за 1m и 1h,
когда агент стабильно угадывает часовые ставки.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from reward_mode import RewardMode
from trading_env import TradingEnv

CURRICULUM_STATE_PATH = Path("data/curriculum_state.json")


def unwrap_trading_env(vec_env) -> TradingEnv:
    env = vec_env.envs[0]
    while hasattr(env, "env"):
        env = env.env
    return env


def evaluate_hourly_win_rate(
    model,
    env: TradingEnv,
    *,
    deterministic: bool = True,
) -> dict[str, float | int]:
    """Один эпизод: win rate только по закрытым часовым ставкам."""
    saved_mode = env.reward_mode
    env.set_reward_mode(RewardMode.HOURLY_ONLY)

    wins = losses = 0
    obs, _ = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _reward, terminated, truncated, info = env.step(int(action))
        if info.get("settled_1h") and info.get("reward_1h", 0.0) != 0.0:
            if info["reward_1h"] > 0:
                wins += 1
            else:
                losses += 1
        if terminated or truncated:
            break

    env.set_reward_mode(saved_mode)
    trades = wins + losses
    return {
        "wins": wins,
        "losses": losses,
        "trades": trades,
        "win_rate": (wins / trades * 100.0) if trades else 0.0,
    }


def save_curriculum_state(
    phase: RewardMode,
    *,
    win_rate: float | None = None,
    trades: int | None = None,
    timestep: int | None = None,
) -> None:
    CURRICULUM_STATE_PATH.parent.mkdir(exist_ok=True)
    payload = {
        "phase": phase.value,
        "win_rate_1h": win_rate,
        "trades_1h": trades,
        "timestep": timestep,
    }
    CURRICULUM_STATE_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_curriculum_state() -> dict | None:
    if not CURRICULUM_STATE_PATH.exists():
        return None
    return json.loads(CURRICULUM_STATE_PATH.read_text(encoding="utf-8"))


class HourlyCurriculumCallback(BaseCallback):
    """
    Пока режим HOURLY_ONLY — периодически проверяет Win Rate по 1h.
    При достижении порога переключает обучающую среду на UNIFIED.
    """

    def __init__(
        self,
        eval_df: pd.DataFrame,
        bar_minutes: int,
        window_size: int = 60,
        check_freq: int = 200_000,
        win_rate_threshold: float = 52.0,
        min_hourly_trades: int = 40,
        consecutive_passes: int = 2,
        model_path_hourly: str = "ppo_trading_model_hourly",
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.eval_df = eval_df
        self.bar_minutes = bar_minutes
        self.window_size = window_size
        self.check_freq = check_freq
        self.win_rate_threshold = win_rate_threshold
        self.min_hourly_trades = min_hourly_trades
        self.consecutive_passes = consecutive_passes
        self.model_path_hourly = model_path_hourly
        self._pass_streak = 0
        self.switched = False
        self._eval_env: TradingEnv | None = None

    def _init_callback(self) -> None:
        self._eval_env = TradingEnv(
            df=self.eval_df.copy(),
            window_size=self.window_size,
            bar_minutes=self.bar_minutes,
            reward_mode=RewardMode.HOURLY_ONLY,
        )

    def _switch_to_unified(self, stats: dict) -> None:
        train_env = unwrap_trading_env(self.training_env)
        train_env.set_reward_mode(RewardMode.UNIFIED)
        self.switched = True
        self.model.save(self.model_path_hourly)
        save_curriculum_state(
            RewardMode.UNIFIED,
            win_rate=float(stats["win_rate"]),
            trades=int(stats["trades"]),
            timestep=int(self.num_timesteps),
        )
        if self.verbose:
            print("\n" + "=" * 60)
            print("  CURRICULUM: фаза 2 — единая награда (+1 / -1)")
            print(f"  1h Win Rate: {stats['win_rate']:.1f}%  "
                  f"({stats['wins']}W / {stats['losses']}L, n={stats['trades']})")
            print(f"  Чекпоинт фазы 1: {self.model_path_hourly}.zip")
            print("  Агент сам выбирает 1m или 1h; награда за любую угаданную ставку.")
            print("=" * 60 + "\n")

    def _on_step(self) -> bool:
        if self.switched or self._eval_env is None:
            return True

        if self.num_timesteps > 0 and self.num_timesteps % self.check_freq == 0:
            stats = evaluate_hourly_win_rate(self.model, self._eval_env)
            if self.verbose:
                print(
                    f"\n[Curriculum @ {self.num_timesteps:,}] "
                    f"1h WR={stats['win_rate']:.1f}% "
                    f"({stats['wins']}W/{stats['losses']}L, n={stats['trades']})"
                )

            passed = (
                stats["trades"] >= self.min_hourly_trades
                and stats["win_rate"] >= self.win_rate_threshold
            )
            if passed:
                self._pass_streak += 1
            else:
                self._pass_streak = 0

            if self._pass_streak >= self.consecutive_passes:
                self._switch_to_unified(stats)

        return True

    def _on_training_end(self) -> None:
        if self._eval_env is not None:
            self._eval_env.close()

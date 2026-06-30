"""
trading_env.py
==============
Среда Gymnasium: бинарные ставки на направление следующей свечи (OlympTrade).

Действия (Discrete(5)):
    0 = Hold
    1 = Buy 1m  — ставка на рост на следующем баре (1 минута на 1m-данных)
    2 = Sell 1m — ставка на падение на следующем баре
    3 = Buy 1h  — ставка на рост через час (60 баров на 1m-данных, 1 бар на 1h)
    4 = Sell 1h — ставка на падение через час

Награда: +1 / -1 / 0 (без движения). Часовая ставка закрывается с задержкой.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from features import INDICATOR_COLUMNS, add_technical_indicators
from reward_mode import RewardMode

# Действия (экспорт для train / evaluate)
ACTION_HOLD = 0
ACTION_BUY_1M = 1
ACTION_SELL_1M = 2
ACTION_BUY_1H = 3
ACTION_SELL_1H = 4

ACTION_LABELS: dict[int, str] = {
    ACTION_HOLD: "Hold",
    ACTION_BUY_1M: "Buy 1m",
    ACTION_SELL_1M: "Sell 1m",
    ACTION_BUY_1H: "Buy 1h",
    ACTION_SELL_1H: "Sell 1h",
}


@dataclass
class _PendingHourBet:
    settle_step: int
    entry_close: float
    is_buy: bool


def infer_bar_minutes(index: pd.Index) -> int:
    """Оценка длительности одного бара в минутах по медиане разницы меток времени."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return 1
    deltas = pd.Series(index).diff().dropna()
    if deltas.empty:
        return 1
    median_seconds = float(deltas.median().total_seconds())
    return max(1, int(round(median_seconds / 60.0)))


def hourly_horizon_bars(bar_minutes: int, target_minutes: int = 60) -> int:
    """Сколько баров ждать до экспирации «часовой» ставки."""
    return max(1, int(round(target_minutes / bar_minutes)))


class TradingEnv(gym.Env):
    """
    Paper-trading на OHLCV; шаг = один бар (обычно 1 минута).

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV, строки по времени (старые → новые). Желателен DatetimeIndex.
    window_size : int
        Размер окна наблюдения.
    bar_minutes : int | None
        Длительность бара в минутах; если None — выводится из индекса.
    hour_target_minutes : int
        Экспирация ставки 1h в минутах (по умолчанию 60).
    """

    metadata = {"render_modes": []}

    _COL_OPEN = 0
    _COL_HIGH = 1
    _COL_LOW = 2
    _COL_CLOSE = 3
    _COL_VOLUME = 4

    def __init__(
        self,
        df: pd.DataFrame,
        window_size: int = 60,
        *,
        bar_minutes: int | None = None,
        hour_target_minutes: int = 60,
        reward_mode: RewardMode = RewardMode.HOURLY_ONLY,
    ) -> None:
        super().__init__()

        required_cols = {"open", "high", "low", "close", "volume"}
        if not required_cols.issubset({c.lower() for c in df.columns}):
            raise ValueError(f"DataFrame должен содержать колонки: {required_cols}")

        df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].copy()
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.sort_index()
        df = add_technical_indicators(df.reset_index(drop=True))

        if df.empty:
            raise ValueError(
                "Недостаточно данных после расчёта технических индикаторов."
            )

        missing_indicators = [c for c in INDICATOR_COLUMNS if c not in df.columns]
        if missing_indicators:
            raise ValueError(
                "Не удалось вычислить технические индикаторы: "
                f"{', '.join(missing_indicators)}"
            )

        self._column_names: list[str] = list(df.columns)
        self._data: np.ndarray = df.values.astype(np.float64)
        self._n_features: int = self._data.shape[1]

        self.window_size = window_size
        self._n_steps = len(self._data)

        if bar_minutes is None:
            bar_minutes = 1
        self.bar_minutes = bar_minutes
        self.hour_horizon_bars = hourly_horizon_bars(
            bar_minutes, target_minutes=hour_target_minutes
        )

        self._indicator_start_idx = self._COL_VOLUME + 1
        self._indicator_slice = slice(self._indicator_start_idx, self._n_features)
        self._indicator_columns = self._column_names[self._indicator_start_idx :]

        if self._n_steps < window_size + 1:
            raise ValueError(
                f"Датафрейм слишком короткий: нужно минимум {window_size + 1} строк, "
                f"получено {self._n_steps}."
            )

        self.action_space = spaces.Discrete(5)

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(window_size, self._n_features),
            dtype=np.float32,
        )

        self._current_step: int = 0
        self._pending_1h: _PendingHourBet | None = None
        self.reward_mode = reward_mode

    def set_reward_mode(self, mode: RewardMode) -> None:
        self.reward_mode = mode

    # ------------------------------------------------------------------
    # Награда
    # ------------------------------------------------------------------

    @staticmethod
    def _direction_reward(is_buy: bool, close_entry: float, close_exit: float) -> float:
        if close_exit == close_entry:
            return 0.0
        went_up = close_exit > close_entry
        if is_buy:
            return 1.0 if went_up else -1.0
        return 1.0 if not went_up else -1.0

    def _reward_for_bar(self, is_buy: bool, step: int, offset: int) -> float:
        """Ставка: направление между close[step] и close[step + offset]."""
        exit_step = step + offset
        if exit_step >= self._n_steps:
            return 0.0
        close_entry = self._data[step, self._COL_CLOSE]
        close_exit = self._data[exit_step, self._COL_CLOSE]
        return self._direction_reward(is_buy, close_entry, close_exit)

    def _settle_pending_1h(self, *, force: bool = False) -> float:
        if self._pending_1h is None:
            return 0.0
        bet = self._pending_1h
        if self._current_step < bet.settle_step:
            if force:
                self._pending_1h = None
            return 0.0
        if bet.settle_step >= self._n_steps:
            self._pending_1h = None
            return 0.0

        close_exit = self._data[bet.settle_step, self._COL_CLOSE]
        reward = self._direction_reward(bet.is_buy, bet.entry_close, close_exit)
        self._pending_1h = None
        return reward

    def _open_pending_1h(self, action: int, step: int) -> bool:
        """Открыть часовую ставку; False если до конца ряда не хватает баров."""
        settle_step = step + self.hour_horizon_bars
        if settle_step >= self._n_steps:
            return False

        is_buy = action == ACTION_BUY_1H
        self._pending_1h = _PendingHourBet(
            settle_step=settle_step,
            entry_close=float(self._data[step, self._COL_CLOSE]),
            is_buy=is_buy,
        )
        return True

    def _apply_reward_mode(self, reward: float, r1m: float, r1h: float) -> float:
        """
        HOURLY_ONLY: награда только за закрытие часовой ставки.
        UNIFIED: +1 / -1 за любую угаданную/проигранную ставку (1m или 1h).
        """
        if self.reward_mode == RewardMode.HOURLY_ONLY:
            return r1h
        return r1m + r1h

    def _compute_step_reward(self, action: int) -> tuple[float, dict]:
        info: dict = {
            "reward_1m": 0.0,
            "reward_1h": 0.0,
            "opened_1h": False,
            "settled_1h": False,
            "reward_mode": self.reward_mode.value,
        }
        r1m = 0.0
        r1h = 0.0

        r1h = self._settle_pending_1h()
        if r1h != 0.0:
            info["reward_1h"] = r1h
            info["settled_1h"] = True

        if action == ACTION_BUY_1M:
            r1m = self._reward_for_bar(is_buy=True, step=self._current_step, offset=1)
            info["reward_1m"] = r1m
        elif action == ACTION_SELL_1M:
            r1m = self._reward_for_bar(is_buy=False, step=self._current_step, offset=1)
            info["reward_1m"] = r1m
        elif action in (ACTION_BUY_1H, ACTION_SELL_1H):
            # Пока часовая ставка не закрылась — новую не открываем (иначе
            # агент «спамит» 1h и ни одна ставка не доживает до экспирации).
            if self._pending_1h is not None and self._current_step < self._pending_1h.settle_step:
                info["blocked_1h"] = True
            else:
                info["opened_1h"] = self._open_pending_1h(action, self._current_step)

        reward = self._apply_reward_mode(0.0, r1m, r1h)
        return reward, info

    # ------------------------------------------------------------------
    # Наблюдение
    # ------------------------------------------------------------------

    def _get_observation(self) -> np.ndarray:
        start = self._current_step - self.window_size + 1
        window = self._data[start : self._current_step + 1].copy()

        close_ref = window[-1, self._COL_CLOSE]
        if close_ref == 0:
            close_ref = 1e-8

        window[:, :4] /= close_ref

        vol_max = window[:, self._COL_VOLUME].max()
        if vol_max == 0:
            vol_max = 1e-8
        window[:, self._COL_VOLUME] /= vol_max

        if self._indicator_columns:
            np.nan_to_num(window[:, self._indicator_slice], copy=False)

        return window.astype(np.float32)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._current_step = self.window_size - 1
        self._pending_1h = None
        return self._get_observation(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if action not in ACTION_LABELS:
            raise ValueError(f"Неизвестное действие: {action}")

        reward, step_info = self._compute_step_reward(action)

        info = {
            "action": action,
            "action_label": ACTION_LABELS[action],
            "step": self._current_step,
            "close": float(self._data[self._current_step, self._COL_CLOSE]),
            "bar_minutes": self.bar_minutes,
            "hour_horizon_bars": self.hour_horizon_bars,
            "reward_mode": self.reward_mode.value,
            **step_info,
        }

        self._current_step += 1
        terminated = self._current_step >= self._n_steps - 1

        if terminated and self._pending_1h is not None:
            forced = self._settle_pending_1h(force=True)
            if forced != 0.0:
                reward = self._apply_reward_mode(reward, 0.0, forced)
                info["reward_1h"] = info.get("reward_1h", 0.0) + forced
                info["settled_1h"] = True
                info["settled_1h_forced"] = True

        return self._get_observation(), reward, terminated, False, info

    def render(self) -> None:
        pass

    def close(self) -> None:
        pass

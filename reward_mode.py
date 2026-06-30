"""Режимы награды для поэтапного обучения (curriculum)."""
from __future__ import annotations

from enum import Enum


class RewardMode(str, Enum):
    """Фаза 1: только часовые ставки. Фаза 2: одна награда +1/-1 за любую угаданную ставку."""

    HOURLY_ONLY = "hourly_only"
    UNIFIED = "unified"

    @property
    def label(self) -> str:
        return {
            RewardMode.HOURLY_ONLY: "только 1h (обучение часовым)",
            RewardMode.UNIFIED: "единая награда (1m и 1h)",
        }[self]

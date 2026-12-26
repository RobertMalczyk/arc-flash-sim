"""Przebieg mocy (Replay): wczytanie CSV t_s,P_W i całka energii bez ekstrapolacji."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


class PowerError(ValueError):
    pass


def load_power_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or [c.strip() for c in rows[0]] != ["t_s", "P_W"]:
        raise PowerError(f"{path}: nagłówek musi być 't_s,P_W' (jednostki SI), jest {rows[:1]}")
    data = np.array([[float(c) for c in r] for r in rows[1:] if r], dtype=float)
    if data.ndim != 2 or data.shape[0] < 2:
        raise PowerError(f"{path}: potrzebne co najmniej 2 próbki")
    t, p = data[:, 0], data[:, 1]
    if np.any(np.diff(t) <= 0):
        raise PowerError(f"{path}: czas musi rosnąć ściśle")
    return t, p


def energy_J(t: np.ndarray, p: np.ndarray, t0: float, t1: float) -> float:
    """Całka P dt na [t0, t1] przy interpolacji liniowej. Poza zakresem danych: błąd (bez ekstrapolacji)."""
    if t0 < t[0] or t1 > t[-1] or t1 < t0:
        raise PowerError(f"okno [{t0}, {t1}] s poza danymi [{t[0]}, {t[-1]}] s — ekstrapolacja zabroniona")
    from .czas import znajdz_luki  # K03.1: interpolacja przez lukę ukrywałaby ją (F04a)
    luki = [g for g in znajdz_luki(t, np.isfinite(p)) if g[0] < t1 and g[1] > t0]
    if luki or not np.all(np.isfinite(p)):
        raise PowerError(f"okno [{t0}, {t1}] s zawiera luki rejestracji {luki} — użyj arcflash.czas.calka_okna (E pokryte + pokrycie)")
    inner = (t > t0) & (t < t1)
    tt = np.concatenate([[t0], t[inner], [t1]])
    pp = np.interp(tt, t, p)
    return float(np.sum(0.5 * (pp[1:] + pp[:-1]) * np.diff(tt)))

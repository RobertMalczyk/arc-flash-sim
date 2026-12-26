"""Czas i interpolacja serii rejestratorów (T33, K03.1; F04a: całkowanie bez uzupełniania luk).

Zasady (raporty/K03_1_specyfikacja.md):
- t_s = t_lok − t_znacznik dla każdego rejestratora osobno; brak przesunięć z kształtu sygnału,
- luka: Δt między kolejnymi skończonymi próbkami > 1,5·mediana(Δt); NaN/inf = próbka brakująca,
- całka tylko trapezami bez luk; okno z luką → E_okno nieustalona + E_pokryte i pokrycie,
- okno lub przedział siatki poza danymi → odmowa E_EKSTRAPOLACJA lub flaga 'poza_danymi',
- siatka wspólna: średnia z całki na przedział, tylko dla przedziałów w pełni pokrytych danymi.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROG_LUKI = 1.5
JEDNOSTKI_SI = {"W", "Pa", "V", "A", "J", "K"}


class CzasError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


@dataclass
class Seria:
    t_s: np.ndarray            # czas od znacznika zapłonu, tylko próbki skończone
    v: np.ndarray
    kanal: str
    jednostka: str
    zegar: str
    port: str
    luki: list = field(default_factory=list)   # [(t_przed, t_po)] w t_s
    zrodlo: str = ""


def wczytaj(csv_path: Path, meta_path: Path | None = None) -> Seria:
    """Wczytuje CSV 't_lok_s,<kanal>' + metadane JSON (znacznik w czasie lokalnym). Zwraca serię w t_s."""
    csv_path = Path(csv_path)
    meta_path = Path(meta_path) if meta_path else csv_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r]
    head = [c.strip() for c in rows[0]]
    if len(head) != 2 or head[0] != "t_lok_s" or head[1] != meta["kanal"]:
        raise CzasError("E_FORMAT", f"{csv_path.name}: nagłówek {head}, oczekiwano ['t_lok_s', '{meta['kanal']}']")
    if meta["jednostka"] not in JEDNOSTKI_SI or not head[1].endswith("_" + meta["jednostka"]):
        raise CzasError("E_JEDNOSTKA", f"{csv_path.name}: kanał {head[1]} / jednostka {meta['jednostka']} spoza SI lub niezgodna")
    data = np.array([[float(a), float(b)] for a, b in rows[1:]], dtype=float)
    t_lok, v = data[:, 0], data[:, 1]
    if not np.all(np.isfinite(t_lok)) or np.any(np.diff(t_lok) <= 0):
        raise CzasError("E_CZAS", f"{csv_path.name}: czas lokalny musi być skończony i ściśle rosnący")
    t_s = t_lok - float(meta["t_znacznik_lok_s"])
    ok = np.isfinite(v)
    s = Seria(t_s[ok], v[ok], meta["kanal"], meta["jednostka"], meta["zegar"], meta["port"], zrodlo=csv_path.name)
    s.luki = znajdz_luki(t_s, ok)
    return s


def znajdz_luki(t: np.ndarray, ok: np.ndarray | None = None) -> list[tuple[float, float]]:
    """Luki między kolejnymi skończonymi próbkami. Krok nominalny = mediana Δt wszystkich próbek (także NaN)."""
    t = np.asarray(t, dtype=float)
    ok = np.ones(t.size, bool) if ok is None else np.asarray(ok, bool)
    if t.size < 2:
        return []
    nom = float(np.median(np.diff(t)))
    tf = t[ok]
    d = np.diff(tf)
    idx = np.nonzero(d > PROG_LUKI * nom)[0]
    return [(float(tf[i]), float(tf[i + 1])) for i in idx]


def _w_luce(a: float, b: float, luki) -> bool:
    """Czy przedział [a, b] nachodzi na którąś lukę (otwarty przedział luki)."""
    return any(a < g1 and b > g0 for g0, g1 in luki)


def _calka_trapezy(s: Seria, a: float, b: float) -> float:
    """Całka trapezów na [a, b] po przedziałach między kolejnymi próbkami, z pominięciem przedziałów-luk."""
    t, v = s.t_s, s.v
    inner = (t > a) & (t < b)
    tt = np.concatenate([[a], t[inner], [b]])
    vv = np.interp(tt, t, v)       # wewnątrz danych; brzegi a, b leżą w przedziale między próbkami
    seg_ok = np.array([not _w_luce(x0, x1, s.luki) for x0, x1 in zip(tt[:-1], tt[1:])], dtype=bool)
    return float(np.sum((0.5 * (vv[1:] + vv[:-1]) * np.diff(tt))[seg_ok]))


def sprawdz_zakres(s: Seria, a: float, b: float) -> None:
    if b < a or a < s.t_s[0] or b > s.t_s[-1]:
        raise CzasError("E_EKSTRAPOLACJA", f"okno [{a}, {b}] s poza danymi [{s.t_s[0]}, {s.t_s[-1]}] s ({s.zrodlo})")


def calka_okna(s: Seria, a: float, b: float) -> dict:
    """Całka w oknie bez uzupełniania luk. Okno poza danymi → CzasError E_EKSTRAPOLACJA."""
    sprawdz_zakres(s, a, b)
    luki = [(max(g0, a), min(g1, b)) for g0, g1 in s.luki if g0 < b and g1 > a]
    luka_s = sum(g1 - g0 for g0, g1 in luki)
    pokryte = _calka_trapezy(s, a, b)
    in_w = (s.t_s >= a) & (s.t_s <= b)
    return {"okno_s": [a, b], "calka_okno": None if luki else pokryte,
            "status_okna": "nieustalona (luka)" if luki else "pelna",
            "calka_pokryta": pokryte, "pokrycie": (b - a - luka_s) / (b - a) if b > a else 1.0,
            "luki_w_oknie_s": luki, "maks_probek": float(np.max(s.v[in_w])) if in_w.any() else None,
            "maks_niepewne_luka": bool(luki), "jednostka_calki": f"{s.jednostka}·s"}


def siatka_srednia(s: Seria, siatka: np.ndarray) -> list[dict]:
    """Średnia z całki na przedziałach siatki. Przedział nachodzący na lukę → 'luka', poza danymi → 'poza_danymi'."""
    out = []
    for a, b in zip(siatka[:-1], siatka[1:]):
        a, b = float(a), float(b)
        if a < s.t_s[0] or b > s.t_s[-1]:
            out.append({"t0_s": a, "t1_s": b, "srednia": math.nan, "calka": math.nan, "jakosc": "poza_danymi"})
        elif _w_luce(a, b, s.luki):
            out.append({"t0_s": a, "t1_s": b, "srednia": math.nan, "calka": math.nan, "jakosc": "luka"})
        else:
            c = _calka_trapezy(s, a, b)
            out.append({"t0_s": a, "t1_s": b, "srednia": c / (b - a), "calka": c, "jakosc": "ok"})
    return out

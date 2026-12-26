"""Ocena zbieżności osobno h i Δt (K06.2, T09; V1: pik i impuls Δp na panelu). Analiza wyników z dysku, bez solvera.

Kryteria: raporty/K06_2_specyfikacja.md. Definicje (plan, T22 i „Numeryka CFD/FEA”):
- Δp(t) = p_panelu(t) − p₀; p₀ = `internalField uniform` z `0/p` przypadku (pole niejednorodne → E_ODNIESIENIE),
- pik = max Δp po próbkach w (t₀; t₁]; impuls = ∫ max(Δp, 0) dt (trapezy, z punktem (t₀; 0)); seria krótsza niż okno → E_OKNO,
- trzy poziomy jednej osi (3 = najdrobniejszy): ε₂₃ = |f₂ − f₃|/|f₃|; uporządkowana, gdy |d₂₃| < |d₁₂| (albo obie różnice ≤ szum·|f₃|),
- werdykt osi: nieuporządkowana → BLOCKED (E_NIEUPORZADKOWANA, potrzebny 4. poziom); ε₂₃ > limit → FAIL; inaczej PASS,
- GCI (informacyjnie) tylko przy zbieżności monotonicznej; rząd z iteracji Celika i in. (2008) dla nierównych r,
- biegi jednej osi muszą mieć wspólną drugą oś (Δt z controlDict albo ta sama siatka) → inaczej E_OS.
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import numpy as np

from . import oss
from .wyniki_cfd import czytaj_postprocessing

PANEL_DAT = "postProcessing/panel_srednia/0/surfaceFieldValue.dat"
KOLUMNA = "areaAverage(p)"
SZUM = 1e-4          # względny próg szumu różnic (spec.)
TOL_OKNA = 1e-9      # s


class ZbieznoscError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _bez_komentarzy(s: str) -> str:
    return re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", s, flags=re.S))


# ---------------------------------------------------------------- odczyt z przypadku
def p0_przypadku(case: Path) -> float:
    """p₀ = wartość jednorodna `internalField` w 0/p. Pole niejednorodne lub brak → E_ODNIESIENIE (brak jednoznacznego odniesienia)."""
    f = Path(case) / "0" / "p"
    if not f.exists():
        raise ZbieznoscError("E_ODNIESIENIE", f"brak {f.name} w chwili 0 — p₀ nieznane")
    m = re.search(r"internalField\s+uniform\s+([^;\s]+)\s*;", _bez_komentarzy(f.read_text(encoding="utf-8")))
    if not m:
        raise ZbieznoscError("E_ODNIESIENIE", "0/p: pole początkowe niejednorodne — p₀ niejednoznaczne")
    return float(m.group(1))


def dt_przypadku(case: Path) -> float:
    s = _bez_komentarzy((Path(case) / "system" / "controlDict").read_text(encoding="utf-8"))
    return float(re.search(r"^\s*deltaT\s+([^;\s]+)\s*;", s, re.M).group(1))


def siatka_przypadku(case: Path) -> dict:
    """Tożsamość siatki: liczba komórek (0/V) i skrót pliku owner (polyMesh)."""
    V = oss.read_foam_scalar_field(Path(case) / "0" / "V")
    own = Path(case) / "constant" / "polyMesh" / "owner"
    return {"n_komorek": int(V.size), "V_m3": float(np.sum(V)),
            "owner_sha256": hashlib.sha256(own.read_bytes()).hexdigest() if own.exists() else None}


def seria_panelu(case: Path) -> tuple[np.ndarray, np.ndarray]:
    kol = czytaj_postprocessing(Path(case) / PANEL_DAT)
    if not kol or KOLUMNA not in kol:
        raise ZbieznoscError("E_OKNO", f"brak serii {KOLUMNA} w {PANEL_DAT}")
    return kol["Time"], kol[KOLUMNA]


# ---------------------------------------------------------------- metryki
def pik_impuls(t, dp, okno) -> dict:
    t, dp = np.asarray(t, float), np.asarray(dp, float)
    t0, t1 = float(okno[0]), float(okno[1])
    if t.size == 0 or t[-1] < t1 - TOL_OKNA:
        raise ZbieznoscError("E_OKNO", f"seria kończy się w {t[-1] if t.size else None} s, okno do {t1} s")
    if not np.all(np.isfinite(dp)):
        raise ZbieznoscError("E_OKNO", "seria zawiera wartości nieskończone")
    w = (t > t0) & (t <= t1 + TOL_OKNA)
    tt, pp = t[w], dp[w]
    i = int(np.argmax(pp))
    tc = np.concatenate([[t0], tt])
    pc = np.concatenate([[0.0], np.maximum(pp, 0.0)])
    return {"pik_Pa": float(pp[i]), "t_piku_s": float(tt[i]), "impuls_Pa_s": float(np.sum(0.5 * (pc[1:] + pc[:-1]) * np.diff(tc))),
            "n_probek": int(tt.size), "okno_s": [t0, t1]}


def metryki_biegu(case: Path, okno) -> dict:
    p0 = p0_przypadku(case)
    t, p = seria_panelu(case)
    return {"p0_Pa": p0, **pik_impuls(t, p - p0, okno), "seria": PANEL_DAT, "typ_cisnienia": "przyrost od zapłonu (średnia płata)"}


# ---------------------------------------------------------------- ocena osi
def _rzad_celik(phi: list[float], r21: float, r32: float) -> float | None:
    """Notacja Celika: phi = [φ₁ (najdrobniejszy), φ₂, φ₃]; r21 = h₂/h₁, r32 = h₃/h₂. Zwraca p albo None."""
    e32, e21 = phi[2] - phi[1], phi[1] - phi[0]
    if e21 == 0 or e32 == 0:
        return None
    s = math.copysign(1.0, e32 / e21)
    p = abs(math.log(abs(e32 / e21))) / math.log(r21)
    for _ in range(200):
        try:
            q = math.log((r21 ** p - s) / (r32 ** p - s))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
        p_n = abs(math.log(abs(e32 / e21)) + q) / math.log(r21)
        if abs(p_n - p) < 1e-12:
            return p_n
        p = p_n
    return p


def ocena_osi(f, limit: float, r21: float, r32: float, szum: float = SZUM) -> dict:
    """f = [f₁, f₂, f₃] od najgrubszego do najdrobniejszego; r21 = h₁/h₂, r32 = h₂/h₃ (moja numeracja: 3 najdrobniejszy)."""
    f1, f2, f3 = (float(x) for x in f)
    d12, d23 = f2 - f1, f3 - f2
    eps = abs(d23) / abs(f3)
    w_szumie = abs(d12) <= szum * abs(f3) and abs(d23) <= szum * abs(f3)
    upo = w_szumie or abs(d23) < abs(d12)
    mono = d12 * d23 > 0
    if not upo:
        werdykt, kod = "BLOCKED", "E_NIEUPORZADKOWANA"
    elif eps > limit:
        werdykt, kod = "FAIL", None
    else:
        werdykt, kod = "PASS", None
    p = gci = None
    if upo and mono and not w_szumie:
        p = _rzad_celik([f3, f2, f1], r32, r21)
        if p is not None and p > 0:
            gci = 1.25 * eps / (r32 ** p - 1.0)
    return {"f": [f1, f2, f3], "d12": d12, "d23": d23, "eps23": eps, "limit": limit, "uporzadkowana": bool(upo), "w_szumie": bool(w_szumie),
            "monotoniczna": bool(mono), "werdykt": werdykt, "kod": kod, "r21": r21, "r32": r32, "rzad_p": p, "GCI3": gci,
            "gci_uwaga": None if gci is not None else ("zbieżność niemonotoniczna lub w szumie — GCI nie liczę" if upo else "sekwencja nieuporządkowana")}


def ocena_biegow(os_: str, biegi: list[tuple[str, Path]], okno, limit: float) -> dict:
    """Trzy biegi jednej osi (od najgrubszego). os_ = 'h' (wspólny Δt) albo 'dt' (wspólna siatka). Zwraca ocenę piku i impulsu."""
    if len(biegi) != 3:
        raise ZbieznoscError("E_OS", f"oś {os_}: {len(biegi)} biegów zamiast 3")
    opis = [{"id": b, "dt_s": dt_przypadku(c), **siatka_przypadku(c)} for b, c in biegi]
    if os_ == "h":
        if len({o["dt_s"] for o in opis}) != 1:
            raise ZbieznoscError("E_OS", f"oś h: różne Δt {[o['dt_s'] for o in opis]} — zmieniono dwie osie naraz")
        n = [o["n_komorek"] for o in opis]
        if not n[0] < n[1] < n[2]:
            raise ZbieznoscError("E_OS", f"oś h: liczby komórek {n} nie rosną")
        r21, r32 = (n[1] / n[0]) ** (1 / 3), (n[2] / n[1]) ** (1 / 3)
    elif os_ == "dt":
        if len({(o["n_komorek"], o["owner_sha256"]) for o in opis}) != 1:
            raise ZbieznoscError("E_OS", "oś Δt: różne siatki — zmieniono dwie osie naraz")
        d = [o["dt_s"] for o in opis]
        if not d[0] > d[1] > d[2]:
            raise ZbieznoscError("E_OS", f"oś Δt: kroki {d} nie maleją")
        r21, r32 = d[0] / d[1], d[1] / d[2]
    else:
        raise ZbieznoscError("E_OS", f"nieznana oś {os_!r}")
    m = [metryki_biegu(c, okno) for _, c in biegi]
    return {"os": os_, "biegi": opis, "metryki": m, "r21": r21, "r32": r32,
            "pik": ocena_osi([x["pik_Pa"] for x in m], limit, r21, r32),
            "impuls": ocena_osi([x["impuls_Pa_s"] for x in m], limit, r21, r32)}


# ---------------------------------------------------------------- stabilność i reszty z logu solvera
def reszty_logu(log: Path) -> dict:
    """Maksymalne końcowe reszty (Final residual) każdego pola po wszystkich krokach, liczba kroków, End, wartości nieskończone."""
    s = Path(log).read_text(encoding="utf-8", errors="replace") if Path(log).exists() else ""
    mx: dict[str, float] = {}
    for pole, fin in re.findall(r"Solving for (\w+), Initial residual = \S+, Final residual = ([^,\s]+),", s):
        v = float(fin)
        mx[pole] = max(mx.get(pole, 0.0), v) if math.isfinite(v) else float("inf")
    return {"max_final": mx, "n_krokow": len(re.findall(r"^Time = ", s, re.M)), "zakonczony": bool(re.search(r"^End\s*$", s, re.M)),
            "nan": bool(re.search(r"\b(nan|NaN|inf)\b", s)) }

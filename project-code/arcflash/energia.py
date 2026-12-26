"""M08 Energy Transfer Model — część 0D (K04.2; F05): rozdział mocy łuku na gaz i straty, Q̇gaz(t) na region, rejestr energii.

Kryteria: raporty/K04_2_specyfikacja.md. Zasady:
- wejście wyłącznie przez luk.przebieg_czasowy (samo E bez P(t) → E_BRAK_PT), luka w P(t) → E_LUKA (solver nie interpoluje przez lukę),
- kₚ jawny, liczbowy, w [0, 1] — bez wartości domyślnej (E_PARAMETR),
- Q̇gaz(t) = kₚ·P(t), interpolacja liniowa między próbkami; poza danymi → E_EKSTRAPOLACJA,
- rejestr: E_łuk, Q_gaz, E_straty = (1 − kₚ)·E_łuk — każda pozycja raz; siatka tylko dla CFD (tu jej nie ma).
"""
from __future__ import annotations

import math

import numpy as np

from . import luk
from .czas import CzasError


class Zrodlo:
    """Q̇gaz(t) [W] na region; wywołanie poza dziedziną [t0, t1] → CzasError E_EKSTRAPOLACJA."""

    def __init__(self, t_s: np.ndarray, Q_W: np.ndarray, region: str):
        self.t_s, self.Q_W, self.region = np.asarray(t_s, float), np.asarray(Q_W, float), region
        self.dziedzina_s = (float(self.t_s[0]), float(self.t_s[-1]))

    def __call__(self, t: float) -> float:
        a, b = self.dziedzina_s
        if t < a - 1e-15 or t > b + 1e-15:
            raise CzasError("E_EKSTRAPOLACJA", f"Q̇gaz({t} s) poza danymi [{a}, {b}] s — ekstrapolacja zabroniona")
        return float(np.interp(t, self.t_s, self.Q_W))


def _trapz(t, q) -> float:
    return float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(t)))


def rozdziel(m07: dict, kp, region: str, zrodlo_kp: str) -> dict:
    """Rozdział mocy z rekordu M07 na gaz (kₚ) i straty (1 − kₚ). Zwraca serię, funkcję Q̇gaz(t) i rejestr energii."""
    pc = luk.przebieg_czasowy(m07)            # tylko E → E_BRAK_PT
    if pc["luki_s"]:
        raise CzasError("E_LUKA", f"P(t) z lukami {pc['luki_s']} — M08 nie zasila solvera przez lukę rejestracji")
    if isinstance(kp, bool) or not isinstance(kp, (int, float)) or not math.isfinite(kp) or not 0.0 <= kp <= 1.0:
        raise CzasError("E_PARAMETR", f"kₚ = {kp!r} — wymagany jawny kₚ w [0, 1] (brak wartości domyślnej)")
    if not region:
        raise CzasError("E_PARAMETR", "brak regionu źródła")
    t, P = pc["t_s"], pc["P_W"]
    Q = kp * P
    E_luk, Q_gaz = _trapz(t, P), _trapz(t, Q)
    rejestr = {"E_luk_J": E_luk, "Q_gaz_J": Q_gaz, "E_straty_J": E_luk - Q_gaz, "kp": float(kp), "zrodlo_kp": zrodlo_kp,
               "region": region, "okno_s": [float(t[0]), float(t[-1])], "tryb": pc["tryb"], "port": pc["port"],
               "pozycje": ["E_luk_J = Q_gaz_J + E_straty_J; E_straty_J poza gazem (raz)"]}
    return {"t_s": t, "P_luk_W": P, "Q_gaz_W": Q, "zrodlo": Zrodlo(t, Q, region), "rejestr": rejestr}


# ---------- gałąź CFD (K05.1, T41; F05): normalizacja źródła na strefę z siatki po imporcie ----------
JEDN_QV = "W/m3"
ZRODLO_V = "siatka_po_imporcie"     # jedyne dopuszczalne źródło objętości strefy (F05: bez objętości domyślnej i z karty)


def normalizuj(rozdzial: dict, strefa: dict) -> dict:
    """q̇ᵥ(t) = Q̇gaz(t) / V_strefy [W/m³]. strefa: {nazwa, n_komorek, V_m3, zrodlo_objetosci} z M04/M10 po imporcie.
    Pusta lub nieobecna strefa → E_PUSTA_STREFA; objętość spoza siatki po imporcie → E_OBJETOSC; inny region → E_PARAMETR."""
    nazwa, n, V = strefa.get("nazwa"), strefa.get("n_komorek"), strefa.get("V_m3")
    if not nazwa or not isinstance(n, int) or n <= 0:
        raise CzasError("E_PUSTA_STREFA", f"strefa {nazwa!r}: {n!r} komórek po imporcie — CFD zablokowane (strefy w siatce: "
                                          f"{strefa.get('strefy_w_siatce')})")
    if not str(strefa.get("zrodlo_objetosci", "")).startswith(ZRODLO_V):
        raise CzasError("E_OBJETOSC", f"objętość strefy ze źródła {strefa.get('zrodlo_objetosci')!r} — wymagana objętość z siatki po imporcie")
    if isinstance(V, bool) or not isinstance(V, (int, float)) or not math.isfinite(V) or V <= 0:
        raise CzasError("E_PUSTA_STREFA", f"strefa {nazwa!r}: objętość {V!r} m³ — CFD zablokowane")
    if nazwa != rozdzial["rejestr"]["region"]:
        raise CzasError("E_PARAMETR", f"region rozdziału {rozdzial['rejestr']['region']!r} ≠ strefa siatki {nazwa!r}")
    q = rozdzial["Q_gaz_W"] / V
    return {"t_s": rozdzial["t_s"], "q_v": q, "jednostka": JEDN_QV, "strefa": nazwa, "V_strefy_m3": float(V), "n_komorek": n,
            "zrodlo_objetosci": strefa["zrodlo_objetosci"], "Q_gaz_W": rozdzial["Q_gaz_W"], "rejestr": rozdzial["rejestr"]}


def tabela_mocy(rozdzial: dict, zrodlo_cfd: dict | None = None) -> list[dict]:
    """Tabela mocy i energii (T41): łuk, gaz (kₚ), straty (1 − kₚ) — każda raz; dla CFD dodatkowo źródła komórek (= gaz, nie nowa energia)."""
    t, P, Q = rozdzial["t_s"], rozdzial["P_luk_W"], rozdzial["Q_gaz_W"]
    dt_ = float(t[-1] - t[0])
    r = rozdzial["rejestr"]
    wiersze = [{"pozycja": "luk", "P_W": float(np.mean(P)), "E_J": r["E_luk_J"], "do_bilansu_gazu": False},
               {"pozycja": "gaz_kp", "P_W": float(np.mean(Q)), "E_J": r["Q_gaz_J"], "do_bilansu_gazu": True},
               {"pozycja": "straty_1-kp", "P_W": float(np.mean(P - Q)), "E_J": r["E_straty_J"], "do_bilansu_gazu": False}]
    if zrodlo_cfd is not None:
        qv = zrodlo_cfd["q_v"] * zrodlo_cfd["V_strefy_m3"]
        wiersze.append({"pozycja": "zrodla_komorek_M08", "P_W": float(np.mean(qv)), "E_J": _trapz(t, qv), "do_bilansu_gazu": False,
                        "uwaga": f"Σq̇ᵥ·V_strefy ({zrodlo_cfd['strefa']}) — ta sama energia co gaz_kp, nie dodatkowa"})
    for w in wiersze:
        w["okno_s"] = dt_
    return wiersze

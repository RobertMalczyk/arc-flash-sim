"""M12 — prawo portu (część 0D, K04.3; F07). Właściciel prawa wydatku: M12 stosuje Cd raz. M09 tylko całkuje i księguje.

Kryteria: raporty/K04_3_specyfikacja.md. Prawo `M12-port-izentropowy` wersja 1 ([S16] NASA Glenn, Mass Flow Choking):
- dawca = strona o wyższym p, stan spiętrzenia = stan komory (gaz w spoczynku), ṁ > 0 dla a → b,
- π = p_odb/p_daw; π ≤ π* = (2/(γ+1))^(γ/(γ−1)) → wydatek krytyczny (dławienie), inaczej podkrytyczny,
- Ḣ = ṁ·h_t dawcy, h_t = c_p·T_daw — ta sama wartość na obu końcach portu (port liczony raz),
- |Δp| < Δp_lin → wydatek liniowy ṁ(Δp_lin)·Δp/Δp_lin (regularyzacja numeryczna przy równowadze; ṁ = 0 ⇔ Δp = 0).
Kontrole (E_PORT): 0 < Cd ≤ 1, A > 0, końce różne i istniejące, ten sam gaz, identyfikator jednokrotny.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

PRAWO = {"id": "M12-port-izentropowy", "wersja": "1", "dp_lin_Pa": 10.0,
         "zrodlo": "[S16] NASA Glenn, Mass Flow Choking — izentropowy wydatek gazu doskonałego",
         "zalozenia": ["stan spiętrzenia dawcy = stan komory (gaz w spoczynku, 0D)", "Cd·A stały, Cd stosowany raz (M12)",
                       "Ḣ = ṁ·c_p·T_dawcy (pełna entalpia strugi)", "|Δp| < dp_lin_Pa: wydatek liniowy (regularyzacja numeryczna)"]}


class PortError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


@dataclass(frozen=True)
class Port:
    id: str
    a: str
    b: str
    Cd: float
    A_m2: float
    t_otwarcia_s: float = 0.0
    zamkniety: bool = False          # K09.1: port zamknięty przez cały bieg → ṁ = Ḣ = 0 (karta „port closed”)

    def opis(self) -> dict:
        return asdict(self) | {"prawo": f"{PRAWO['id']} v{PRAWO['wersja']}"}


def sprawdz_porty(porty: list, regiony: dict) -> None:
    """regiony: id → obiekt z gamma i R_J_kgK. Podwójny identyfikator = podwójny strumień → odmowa przed startem."""
    ids = [p.id for p in porty]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise PortError("E_PORT", f"port {dup} zadany więcej niż raz — strumień byłby liczony podwójnie")
    for p in porty:
        if isinstance(p.Cd, bool) or not isinstance(p.Cd, (int, float)) or not math.isfinite(p.Cd) or not 0.0 < p.Cd <= 1.0:
            raise PortError("E_PORT", f"{p.id}: Cd = {p.Cd!r} poza (0, 1] (model dyszy)")
        if not isinstance(p.A_m2, (int, float)) or not math.isfinite(p.A_m2) or p.A_m2 <= 0.0:
            raise PortError("E_PORT", f"{p.id}: A = {p.A_m2!r} m² — wymagane A > 0")
        t = p.t_otwarcia_s
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0.0:
            raise PortError("E_PORT", f"{p.id}: t_otwarcia = {t!r} s — wymagane skończone ≥ 0")
        if not isinstance(p.zamkniety, bool):
            raise PortError("E_PORT", f"{p.id}: zamkniety = {p.zamkniety!r} — wymagane True/False")
        if p.a == p.b or p.a not in regiony or p.b not in regiony:
            raise PortError("E_PORT", f"{p.id}: końce {p.a!r} → {p.b!r} muszą być dwiema istniejącymi komorami {sorted(regiony)}")
        ra, rb = regiony[p.a], regiony[p.b]
        if (ra.gamma, ra.R_J_kgK) != (rb.gamma, rb.R_J_kgK):
            raise PortError("E_PORT", f"{p.id}: różne gazy po stronach portu — mieszanina poza zakresem V1/V2 0D")


def pi_kryt(gamma: float) -> float:
    return (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))


def _izentropowy(p_u: float, T_u: float, p_d: float, CdA: float, g: float, R: float) -> tuple[float, str]:
    pr = p_d / p_u
    if pr <= pi_kryt(g):
        return CdA * p_u * math.sqrt(g / (R * T_u)) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0))), "krytyczny"
    f = pr ** (2.0 / g) - pr ** ((g + 1.0) / g)
    return CdA * p_u * math.sqrt(2.0 * g / ((g - 1.0) * R * T_u) * max(f, 0.0)), "podkrytyczny"


def wydatek(p_a: float, T_a: float, p_b: float, T_b: float, Cd: float, A_m2: float, gamma: float, R: float,
            dp_lin: float = PRAWO["dp_lin_Pa"]) -> dict:
    """Stan portu a ↔ b: ṁ [kg/s] (> 0 dla a → b), Ḣ [W], h_t dawcy [J/kg], reżim, π."""
    cp = gamma * R / (gamma - 1.0)
    if p_a == p_b:
        return {"mdot": 0.0, "Hdot": 0.0, "h_t": 0.0, "rezim": "zero", "pi": 1.0, "dawca": None}
    s, (p_u, T_u, p_d), dawca = (1.0, (p_a, T_a, p_b), "a") if p_a > p_b else (-1.0, (p_b, T_b, p_a), "b")
    CdA = Cd * A_m2
    dp = p_u - p_d
    if dp < dp_lin:
        m_ref, _ = _izentropowy(p_u, T_u, p_u - dp_lin, CdA, gamma, R)
        m, rezim = m_ref * dp / dp_lin, "liniowy"
    else:
        m, rezim = _izentropowy(p_u, T_u, p_d, CdA, gamma, R)
    h_t = cp * T_u
    return {"mdot": s * m, "Hdot": s * m * h_t, "h_t": h_t, "rezim": rezim, "pi": p_d / p_u, "dawca": dawca}


def wydatek_stanow(a: dict, b: dict, Cd: float, A_m2: float, gamma: float, R: float, dp_lin: float = PRAWO["dp_lin_Pa"]) -> dict:
    """K09.2 (F07, CFD): stan portu z rozróżnieniem stanu spiętrzenia i ciśnienia statycznego każdej strony.
    a, b: {"p_t", "T_t", "p"} [Pa, K, Pa]. Dawca = strona o wyższym p_t; p_u = p_t dawcy, T_u = T_t dawcy, p_d = p odbiorcy
    (statyczne). Ta sama postać wydatku co `wydatek` (izentropowy, dławienie, pas liniowy) i Cd stosowany raz.
    Dla p = p_t po obu stronach wynik jest bitowo równy `wydatek` (0D: gaz w spoczynku)."""
    cp = gamma * R / (gamma - 1.0)
    if a["p_t"] == b["p_t"]:
        return {"mdot": 0.0, "Hdot": 0.0, "h_t": 0.0, "rezim": "zero", "pi": 1.0, "dawca": None}
    s, (p_u, T_u, p_d), dawca = (1.0, (a["p_t"], a["T_t"], b["p"]), "a") if a["p_t"] > b["p_t"] else (-1.0, (b["p_t"], b["T_t"], a["p"]), "b")
    CdA = Cd * A_m2
    dp = p_u - p_d
    if dp < dp_lin:
        m_ref, _ = _izentropowy(p_u, T_u, p_u - dp_lin, CdA, gamma, R)
        m, rezim = m_ref * max(dp, 0.0) / dp_lin, "liniowy"
    else:
        m, rezim = _izentropowy(p_u, T_u, p_d, CdA, gamma, R)
    h_t = cp * T_u
    return {"mdot": s * m, "Hdot": s * m * h_t, "h_t": h_t, "rezim": rezim, "pi": p_d / p_u, "dawca": dawca}

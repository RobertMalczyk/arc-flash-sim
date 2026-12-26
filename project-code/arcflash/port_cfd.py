"""M10 — port jako para ścian w CFD (K09.2, F07; Załącznik F: „w CFD adapter oblicza stan spiętrzenia z pól i EOS.
M10 rozkłada wydatek na parę ścian, zachowując kierunek pędu”). Prawo wydatku należy do M12 (`port.wydatek_stanow`).

Kryteria: raporty/K09_2_specyfikacja.md. Zasady:
- stan komory k ze średnich pól strefy `komora_k` (p, T, U komórek, ρ = p/(R·T) z EOS): p_t ważone objętością, T_t ważone masą,
  p statyczne ważone objętością; stan lokalny przy płacie tylko informacyjnie (N2),
- rekord portu przyjmowany tylko w kg/s (`E_JEDNOSTKA`); Cd nie jest tu stosowany (M12 stosuje go raz),
- płat strony a dostaje massFlowRate = −ṁ, płat strony b = +ṁ (ṁ > 0: a → b); dodatni massFlowRate = dopływ wzdłuż normalnej
  do komory, więc struga na obu końcach ma kierunek osi portu,
- T dopływu z entalpii całkowitej dawcy: c_p·T_in + ½U_in² = h_t, U_in = |ṁ|/(ρ_in·A_płatu), ρ_in = p_odb/(R·T_in),
- port zamknięty: oba płaty U noSlip, T zeroGradient (ściana),
- kontrole przed startem: objętość strefy = karta (`E_OBJETOSC`), para ścian (`E_PARA_SCIAN`), brak płatu (`E_BRAK_ENCJI`).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .encje import czytaj_boundary, czytaj_etykiety, czytaj_punkty, czytaj_sciany, geometria_scian
from .wyniki_cfd import czytaj_pole

JEDNOSTKA = "kg/s"
TOL_OBJETOSCI = 1e-9
TOL_PARY = 1e-12
TOL_T_IN = 1e-12


class PortCfdError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


# ---------------------------------------------------------------- stan komory z pól i EOS
def stan_komory(p: np.ndarray, T: np.ndarray, U: np.ndarray, V: np.ndarray, komorki: np.ndarray, gamma: float, R: float) -> dict:
    """Stan spiętrzenia i ciśnienie statyczne komory (strefy) z pól komórek. U: (n, 3)."""
    k = np.asarray(komorki, dtype=np.int64)
    p, T, V = np.asarray(p, float)[k], np.asarray(T, float)[k], np.asarray(V, float)[k]
    U = np.asarray(U, float)[k]
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(T)) and np.all(np.isfinite(U))) or np.any(T <= 0) or np.any(p <= 0):
        raise PortCfdError("E_POLE", "pola komory nieskończone lub niefizyczne (p ≤ 0, T ≤ 0)")
    cp = gamma * R / (gamma - 1.0)
    u2 = np.einsum("ij,ij->i", U, U)
    M2 = u2 / (gamma * R * T)
    rho = p / (R * T)
    pt = p * (1.0 + 0.5 * (gamma - 1.0) * M2) ** (gamma / (gamma - 1.0))
    Tt = T + u2 / (2.0 * cp)
    Vs, ms = float(np.sum(V)), float(np.sum(rho * V))
    return {"p_t": float(np.sum(V * pt)) / Vs, "T_t": float(np.sum(rho * V * Tt)) / ms, "p": float(np.sum(V * p)) / Vs,
            "m_kg": ms, "V_m3": Vs, "n_komorek": int(k.size), "max_Mach": float(np.sqrt(M2.max()))}


def stan_lokalny(p: np.ndarray, T: np.ndarray, U: np.ndarray, wlasciciele: np.ndarray, pola: np.ndarray, gamma: float, R: float) -> dict:
    """Informacyjnie (N2): stan z komórek przyległych do płatu, ważony polem ścian."""
    k = np.asarray(wlasciciele, dtype=np.int64)
    w = np.asarray(pola, float)
    cp = gamma * R / (gamma - 1.0)
    pk, Tk, Uk = np.asarray(p, float)[k], np.asarray(T, float)[k], np.asarray(U, float)[k]
    u2 = np.einsum("ij,ij->i", Uk, Uk)
    pt = pk * (1.0 + 0.5 * (gamma - 1.0) * u2 / (gamma * R * Tk)) ** (gamma / (gamma - 1.0))
    return {"p_t": float(np.sum(w * pt) / w.sum()), "T_t": float(np.sum(w * (Tk + u2 / (2 * cp))) / w.sum()), "p": float(np.sum(w * pk) / w.sum())}


# ---------------------------------------------------------------- rekord portu i warunki pary ścian
def rekord(stan_portu: dict, jednostka: str = JEDNOSTKA) -> dict:
    """Rekord M12 → M10: ṁ [kg/s], h_t [J/kg]. Inna jednostka strumienia (np. m3/s) → E_JEDNOSTKA (bez zamiany bez ρ)."""
    if jednostka != JEDNOSTKA:
        raise PortCfdError("E_JEDNOSTKA", f"strumień portu w {jednostka!r} — adapter przyjmuje tylko strumień masowy w {JEDNOSTKA}")
    m, h = float(stan_portu["mdot"]), float(stan_portu["h_t"])
    if not (math.isfinite(m) and math.isfinite(h)):
        raise PortCfdError("E_JEDNOSTKA", f"ṁ = {m!r}, h_t = {h!r} — wartości nieskończone")
    return {"mdot": m, "h_t": h, "jednostka": JEDNOSTKA}


def t_doplywu(mdot: float, h_t: float, p_odb: float, A_platu: float, gamma: float, R: float) -> dict:
    """T_in z c_p·T_in + ½U_in² = h_t, U_in = |ṁ|/(ρ_in·A), ρ_in = p_odb/(R·T_in) (punkt stały)."""
    cp = gamma * R / (gamma - 1.0)
    T = h_t / cp
    if mdot == 0.0 or h_t == 0.0:
        return {"T_in": T, "U_in": 0.0, "iteracje": 0}
    for i in range(1, 101):
        U = abs(mdot) * R * T / (p_odb * A_platu)
        Tn = (h_t - 0.5 * U * U) / cp
        if abs(Tn - T) <= TOL_T_IN * T:
            U = abs(mdot) * R * Tn / (p_odb * A_platu)
            return {"T_in": Tn, "U_in": U, "iteracje": i}
        T = Tn
    raise PortCfdError("E_T_DOPLYWU", f"T_in nie zbiega się (ṁ = {mdot!r}, h_t = {h_t!r})")


def warunki(rek: dict, plat_a: str, plat_b: str, p_a: float, p_b: float, A_platu: float, gamma: float, R: float) -> dict:
    """Warunki pary ścian z rekordu portu (ṁ > 0: a → b). p_a, p_b: ciśnienia statyczne komór (odbiorca → ρ_in)."""
    m, h = rek["mdot"], rek["h_t"]
    p_odb = p_b if m > 0 else p_a
    td = t_doplywu(m, h, p_odb, A_platu, gamma, R)
    return {"massFlowRate": {plat_a: -m, plat_b: m}, "T_in": td["T_in"], "U_in": td["U_in"], "iteracje_T_in": td["iteracje"],
            "odbiorca": plat_b if m > 0 else plat_a if m < 0 else None}


def _tabela(t0: float, t1: float, v: float) -> str:
    return f"(\n({t0!r} {v!r})\n({t1!r} {v!r})\n)\n"


def zapisz_tabele(case: Path, war: dict, t0: float, t1: float) -> dict:
    """constant/port/mdot_<płat> i T_<płat>: tabela stała na odcinku [t0, t1] (Function1 tableFile czytana przy restarcie)."""
    d = Path(case) / "constant" / "port"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for plat, m in war["massFlowRate"].items():
        for nazwa, v in ((f"mdot_{plat}", m), (f"T_{plat}", war["T_in"])):
            txt = _tabela(t0, t1, v)
            (d / nazwa).write_text(txt, encoding="utf-8", newline="\n")
            out[nazwa] = txt
    return out


def wpisy_brzegowe(platy: list[str], zamkniety: bool, T0: dict[str, float]) -> dict:
    """Wpisy boundaryField płatów portu w 0/U i 0/T (p: zeroGradient). T0: płat → T początkowe komory (wartość startowa wpisu)."""
    if zamkniety:
        return {"U": {p: "type noSlip;" for p in platy}, "T": {p: "type zeroGradient;" for p in platy}, "p": {p: "type zeroGradient;" for p in platy}}
    return {"U": {p: f'type flowRateInletVelocity; massFlowRate {{ type tableFile; file "<constant>/port/mdot_{p}"; }} value uniform (0 0 0);'
                  for p in platy},
            "T": {p: f'type uniformInletOutlet; uniformInletValue {{ type tableFile; file "<constant>/port/T_{p}"; }} value uniform {float(T0[p])!r};'
                  for p in platy},
            "p": {p: "type zeroGradient;" for p in platy}}


# ---------------------------------------------------------------- kontrole przed startem
def sprawdz_objetosci(V: np.ndarray, strefy: dict[str, np.ndarray], V_karty: dict[str, float]) -> dict:
    out = {}
    for k, Vk in V_karty.items():
        if k not in strefy or strefy[k].size == 0:
            raise PortCfdError("E_OBJETOSC", f"strefa {k!r} nieobecna lub pusta")
        Vs = float(np.sum(np.asarray(V, float)[strefy[k]]))
        e = abs(Vs / Vk - 1.0)
        if not e <= TOL_OBJETOSCI:
            raise PortCfdError("E_OBJETOSC", f"{k}: V z siatki {Vs!r} m3 ≠ V karty {Vk!r} m3 (e = {e:.3g}) — solver nie startuje")
        out[k] = {"V_siatki_m3": Vs, "V_karty_m3": Vk, "e": e, "n_komorek": int(strefy[k].size)}
    return out


def plat(case: Path, nazwa: str) -> dict:
    pm = Path(case) / "constant" / "polyMesh"
    b = czytaj_boundary(pm / "boundary")
    if nazwa not in b:
        raise PortCfdError("E_BRAK_ENCJI", f"płat {nazwa!r} nie istnieje w polyMesh (płaty: {sorted(b)})")
    s0, n = int(b[nazwa]["startFace"]), int(b[nazwa]["nFaces"])
    S, C = geometria_scian(czytaj_punkty(pm / "points"), czytaj_sciany(pm / "faces")[s0:s0 + n])
    A = np.linalg.norm(S, axis=1)
    own = czytaj_etykiety(pm / "owner")[s0:s0 + n]
    return {"A_m2": float(A.sum()), "pola_m2": A, "n": (S.sum(axis=0) / A.sum()), "n_scian": n, "wlasciciele": own, "srodki": C}


def sprawdz_pare(case: Path, plat_a: str, plat_b: str) -> dict:
    """Para ścian portu: oba płaty istnieją, równe pola, przeciwne normalne jednostkowe (płaskie płaty)."""
    a, b = plat(case, plat_a), plat(case, plat_b)
    for nm, x in ((plat_a, a), (plat_b, b)):
        if abs(np.linalg.norm(x["n"]) - 1.0) > TOL_PARY:
            raise PortCfdError("E_PARA_SCIAN", f"{nm}: płat niepłaski lub niespójnie zorientowany (|Σn·A|/A = {np.linalg.norm(x['n'])!r})")
    dA = abs(a["A_m2"] - b["A_m2"]) / max(a["A_m2"], b["A_m2"])
    dot = float(np.dot(a["n"], b["n"]))
    if not dA <= TOL_PARY or not abs(dot + 1.0) <= TOL_PARY:
        raise PortCfdError("E_PARA_SCIAN", f"{plat_a}/{plat_b}: pola {a['A_m2']!r}/{b['A_m2']!r} m2, n_a·n_b = {dot!r} — wymagane równe pola "
                                           "i przeciwne normalne")
    return {"A_m2": a["A_m2"], "n_a": a["n"].tolist(), "n_b": b["n"].tolist(), "n_a_dot_n_b": dot, "dA": dA,
            "n_scian": [a["n_scian"], b["n_scian"]]}


# ---------------------------------------------------------------- eksport strumienia portu (T43 M5)
def _wpis(boundary: str, nazwa: str) -> str | None:
    m = re.search(rf"\b{re.escape(nazwa)}\s*\{{", boundary)
    if not m:
        return None
    i, d = m.end(), 1
    for j in range(i, len(boundary)):
        d += {"{": 1, "}": -1}.get(boundary[j], 0)
        if d == 0:
            return boundary[i:j]
    return None


def _wartosci_wpisu(wpis: str, n: int) -> np.ndarray:
    m = re.search(r"value\s+uniform\s+([^\s;()]+)\s*;", wpis)
    if m:
        return np.full(n, float(m.group(1)))
    m = re.search(r"value\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(([^)]*)\)", wpis)
    if not m or int(m.group(1)) != n:
        raise PortCfdError("E_BRAK_POLA_SCIANY", "wpis płatu bez wartości φ")
    return np.array(m.group(2).split(), dtype=float)


def eksport_strumieni(case: Path, chwila: str, platy: list[str], n_scian: dict[str, int]) -> dict:
    """Σφ na płatach portu z pola phi chwili (odmowa per płat: brak wpisu → E_BRAK_POLA_SCIANY)."""
    f = Path(case) / chwila / "phi"
    s = f.read_text(encoding="utf-8") if f.exists() else ""
    jedn = re.search(r"dimensions\s+\[([^\]]*)\]", s)
    b = s[s.index("boundaryField"):] if "boundaryField" in s else ""
    out = {}
    for p in platy:
        if not s:
            out[p] = {"status": "ODMOWA", "kod": "E_BRAK_POLA", "powod": f"{chwila}/phi nie istnieje"}
            continue
        if not jedn or jedn.group(1).split() != ["1", "0", "-1", "0", "0", "0", "0"]:
            out[p] = {"status": "ODMOWA", "kod": "E_JEDNOSTKA", "powod": f"phi: wymiar [{jedn.group(1) if jedn else None}] ≠ [1 0 -1 0 0 0 0] (kg/s)"}
            continue
        w = _wpis(b, p)
        if w is None:
            out[p] = {"status": "ODMOWA", "kod": "E_BRAK_POLA_SCIANY", "powod": f"{chwila}/phi: brak wpisu płatu {p!r}"}
            continue
        try:
            v = _wartosci_wpisu(w, n_scian[p])
        except PortCfdError as e:
            out[p] = {"status": "ODMOWA", "kod": e.kod, "powod": str(e)}
            continue
        out[p] = {"status": "OK", "suma_phi_kg_s": float(v.sum()), "n_scian": int(v.size), "jednostka": "kg/s",
                  "znak": "dodatni = wypływ z komory płatu"}
    return out


def predkosc_platu(case: Path, chwila: str, plat: str) -> dict:
    """M3: prędkość warunku na płacie z wpisu boundaryField pola U chwili (średnia ścian, wektor)."""
    f = Path(case) / chwila / "U"
    s = f.read_text(encoding="utf-8") if f.exists() else ""
    b = s[s.index("boundaryField"):] if "boundaryField" in s else ""
    w = _wpis(b, plat)
    if w is None:
        raise PortCfdError("E_BRAK_POLA_SCIANY", f"{chwila}/U: brak wpisu płatu {plat!r}")
    m = re.search(r"value\s+uniform\s+\(([^)]*)\)\s*;", w)
    if m:
        v = np.array([m.group(1).split()], float)
    else:
        m = re.search(r"value\s+nonuniform\s+List<vector>\s*(\d+)\s*\((.*?)\)\s*;", w, re.S)
        if not m:
            raise PortCfdError("E_BRAK_POLA_SCIANY", f"{chwila}/U {plat}: wpis bez wartości")
        v = np.array([x.split() for x in re.findall(r"\(([^()]*)\)", m.group(2))], float)
    return {"U_srednia": v.mean(axis=0).tolist(), "n_scian": int(len(v)), "typ": (re.search(r"type\s+(\w+)\s*;", w) or [None, None])[1]}


def pola_chwili(case: Path, chwila: str, n: int) -> dict:
    """p, T, U komórek z chwili zapisu (adapter wyniki_cfd: wymiary, rozmiar)."""
    return {k: czytaj_pole(case, chwila, k, n)["wartosci"] for k in ("p", "T", "U")}

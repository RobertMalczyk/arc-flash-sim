"""T08 (K06.5): bilans masy i energii przez cały bieg CFD, w każdym kroku solvera (postproces, V1: zamknięty zbiornik).

Niezależnie od M08/M10: masa z volIntegrate(ρ) solvera co krok, energia wewnętrzna z volAverage(p)·V/(γ−1) co krok; stan
początkowy z pól 0/ i karty (R, γ); źródło kₚ∫P dt z karty mocy (P = 0 poza oknem karty, jak `duration` fvOptions);
strumienie brzegowe z φ w chwilach zapisu (trapezy, ṁ_b > 0 = wypływ); ciepło przewodzenia znane tylko dla ścian
adiabatycznych (T zeroGradient) i nieruchomych (U noSlip / fixedValue 0) — inaczej BLOCKED E_STRUMIEN_NIEZNANY.
Kody: E_BRAK_DANYCH, E_CIAGLOSC, E_STRUMIEN_NIEZNANY (BLOCKED); E_BILANS_MASY, E_BILANS (FAIL).
Kryteria: raporty/K06_5_specyfikacja.md.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .encje import czytaj_boundary
from .power import load_power_csv
from .verify import _objetosci, _pole
from .wyniki_cfd import chwile as _chwile, czytaj_postprocessing

LIMIT_M = 0.005
LIMIT_E = 0.02
SERIA_MASY = "postProcessing/masa/0/volFieldValue.dat"
SERIA_SREDNICH = "postProcessing/srednie/0/volFieldValue.dat"


class BilansError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _bez_komentarzy(s: str) -> str:
    return re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", s, flags=re.S))


def karta_gazu(path: Path) -> dict:
    """γ, R, kₚ i ścieżka karty mocy z karty przypadku (REF-BOX lub jej kopia TECH)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"gamma": float(d["fluid"]["gamma"]), "R": float(d["fluid"]["R_J_kgK"]), "kp": float(d["source"]["kp"]),
            "power_csv": Path(path).parent / d["source"]["csv"]}


def ustawienia(case: Path) -> dict:
    s = _bez_komentarzy((Path(case) / "system" / "controlDict").read_text(encoding="utf-8"))
    g = lambda k, dom=None: (re.search(rf"^\s*{k}\s+([^;\s]+)\s*;", s, re.M) or [None, dom])[1]
    return {"dt": float(g("deltaT")), "t_end": float(g("endTime")), "P": int(g("timePrecision", 6))}


def _naglowek_objetosci(path: Path) -> float | None:
    m = re.search(r"^#\s*Volume\s*:\s*([^\s]+)", Path(path).read_text(encoding="utf-8", errors="replace"), re.M)
    return float(m.group(1)) if m else None


def seria(case: Path, rel: str, kolumny: tuple[str, ...]) -> dict:
    f = Path(case) / rel
    if not f.exists():
        raise BilansError("E_BRAK_DANYCH", f"brak serii co krok {rel}")
    k = czytaj_postprocessing(f)
    brak = [c for c in ("Time",) + kolumny if c not in k]
    if brak:
        raise BilansError("E_BRAK_DANYCH", f"{rel}: brak kolumn {brak}")
    return {**k, "_V": _naglowek_objetosci(f), "_plik": f}


def ciaglosc(t: np.ndarray, ust: dict, nazwa: str) -> np.ndarray:
    """Kroki co Δt od Δt do endTime z dokładnością zapisu solvera (timePrecision); zwraca dokładne tₙ = n·Δt."""
    dt, te, P = ust["dt"], ust["t_end"], ust["P"]
    N = int(round(te / dt))
    if len(t) != N:
        raise BilansError("E_CIAGLOSC", f"{nazwa}: {len(t)} kroków zamiast {N} (endTime/deltaT)")
    tn = dt * np.arange(1, N + 1)
    tol = 0.5 * 10.0 ** (1 - P) * tn + 1e-15
    zle = np.nonzero(np.abs(t - tn) > tol)[0]
    if zle.size:
        i = int(zle[0])
        raise BilansError("E_CIAGLOSC", f"{nazwa}: krok {i + 1} w t = {t[i]!r} s zamiast {tn[i]!r} s (luka lub powtórzenie)")
    return tn


def _bloki(s: str) -> dict[str, str]:
    i = s.find("boundaryField")
    if i < 0:
        return {}
    b = s[i:]
    out, pos = {}, b.index("{") + 1
    for m in re.finditer(r"(\w+)\s*\{", b[pos:]):
        st = pos + m.end()
        j = b.index("}", st)
        if m.group(1) not in out:
            out[m.group(1)] = b[st:j]
    return out


def _typ(blok: str) -> str:
    m = re.search(r"\btype\s+([^;\s]+)\s*;", blok)
    return m.group(1) if m else ""


def warunki_scian(case: Path, chwila: str, platy: list[str]) -> dict:
    """Typy T i U na płatach; ściana nieadiabatyczna lub ruchoma → E_STRUMIEN_NIEZNANY."""
    out = {}
    bt = _bloki(_bez_komentarzy((Path(case) / chwila / "T").read_text(encoding="utf-8")))
    bu = _bloki(_bez_komentarzy((Path(case) / chwila / "U").read_text(encoding="utf-8")))
    for p in platy:
        tT, tU = _typ(bt.get(p, "")), _typ(bu.get(p, ""))
        ruch = tU not in ("noSlip",) and not (tU == "fixedValue" and re.search(r"value\s+uniform\s+\(\s*0\s+0\s+0\s*\)", bu.get(p, "")))
        if tT != "zeroGradient" or ruch:
            raise BilansError("E_STRUMIEN_NIEZNANY", f"{chwila}: płat {p}: T {tT or 'brak'}, U {tU or 'brak'} — strumień ciepła lub praca "
                                                     "ściany nieznane (bilans wymaga ścian adiabatycznych i nieruchomych)")
        out[p] = {"T": tT, "U": tU}
    return out


def strumien_brzegowy(case: Path, chwila: str, boundary: dict) -> dict:
    """Σφ_b [kg/s] na każdym płacie z pliku φ chwili zapisu (ṁ_b > 0 = wypływ)."""
    f = Path(case) / chwila / "phi"
    if not f.exists():
        raise BilansError("E_BRAK_DANYCH", f"{chwila}: brak pliku phi (strumień brzegowy)")
    bl = _bloki(_bez_komentarzy(f.read_text(encoding="utf-8")))
    out = {}
    for p, b in boundary.items():
        blok = bl.get(p)
        if blok is None:
            raise BilansError("E_BRAK_DANYCH", f"{chwila}/phi: brak płata {p}")
        mu = re.search(r"value\s+uniform\s+([^;\s]+)\s*;", blok)
        if mu:
            out[p] = float(mu.group(1)) * b["nFaces"]
            continue
        mn = re.search(r"value\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(([^)]*)\)", blok)
        if not mn or int(mn.group(1)) != b["nFaces"]:
            raise BilansError("E_BRAK_DANYCH", f"{chwila}/phi: płat {p} bez wartości dla {b['nFaces']} ścian")
        out[p] = float(np.sum(np.array(mn.group(2).split(), float)))
    return out


def stan_pol(case: Path, chwila: str, V: np.ndarray, gamma: float, R: float) -> dict:
    """Stan z pól chwili zapisu: m = ΣρV (ρ z pola, w 0/ z p/(RT)), E_w = ΣpV/(γ−1), E_kin = Σ½ρ|U|²V, średnie T i U."""
    n = V.size
    d = Path(case) / chwila
    p, T = _pole(d / "p", n), _pole(d / "T", n)
    U = _pole(d / "U", n, wektor=True)
    rho = _pole(d / "rho", n) if (d / "rho").exists() else p / (R * T)
    Vs = float(np.sum(V))
    return {"m_kg": float(np.sum(rho * V)), "pV": float(np.sum(p * V)), "E_w_J": float(np.sum(p * V)) / (gamma - 1.0),
            "E_kin_J": float(np.sum(0.5 * rho * np.sum(U * U, axis=1) * V)), "T_sr_K": float(np.sum(T * V)) / Vs,
            "U_sr": (U * V[:, None]).sum(axis=0) / Vs, "rho_z_pola": (d / "rho").exists()}


def q_in(t: np.ndarray, power_csv: Path, kp: float) -> np.ndarray:
    """kₚ∫₀ᵗP dt w chwilach t (P liniowe między próbkami karty — trapezy na połączonej siatce są dokładne; P = 0 poza kartą)."""
    tP, P = load_power_csv(Path(power_csv))
    tP, P = np.asarray(tP, float), np.asarray(P, float)
    tk = np.minimum(t, tP[-1])
    g = np.unique(np.concatenate([tP, tk[tk >= tP[0]]]))
    Pg = np.interp(g, tP, P)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (Pg[1:] + Pg[:-1]) * np.diff(g))])
    return kp * np.interp(tk, g, cum)


def calka_odcinkowa(tw: np.ndarray, q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """∫_{tw[0]}^{t} q dt przy q liniowym między chwilami tw (trapezy z częściowym ostatnim przedziałem)."""
    tw, q, t = np.asarray(tw, float), np.asarray(q, float), np.asarray(t, float)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(tw))])
    k = np.clip(np.searchsorted(tw, t, side="right") - 1, 0, len(tw) - 2)
    h = tw[k + 1] - tw[k]
    tau = t - tw[k]
    return cum[k] + q[k] * tau + 0.5 * (q[k + 1] - q[k]) / h * tau ** 2


def bilans(case: Path, karta: dict, limit_m: float = LIMIT_M, limit_e: float = LIMIT_E) -> dict:
    """T08 co krok dla jednego biegu. Zwraca status PASS/FAIL/BLOCKED, kod, rₘ, rₑ, serie i listę czytanych plików."""
    case = Path(case)
    pliki: list[Path] = []
    try:
        return _bilans(case, karta, limit_m, limit_e, pliki)
    except BilansError as ex:
        return {"status": "BLOCKED", "kod": ex.kod, "powod": str(ex), "pliki": [str(p) for p in pliki]}


def _bilans(case: Path, karta: dict, limit_m: float, limit_e: float, pliki: list) -> dict:
    g, R, kp = karta["gamma"], karta["R"], karta["kp"]
    cp = g * R / (g - 1.0)
    ust = ustawienia(case)
    pliki.append(case / "system" / "controlDict")
    sm = seria(case, SERIA_MASY, ("volIntegrate(rho)",))
    pliki.append(sm["_plik"])
    ss = seria(case, SERIA_SREDNICH, ("volAverage(p)",))
    pliki.append(ss["_plik"])
    tn = ciaglosc(sm["Time"], ust, "masa")
    tn2 = ciaglosc(ss["Time"], ust, "srednie")
    if not np.array_equal(tn, tn2):
        raise BilansError("E_CIAGLOSC", "serie masy i średnich mają różne kroki")
    V = _objetosci(case)
    pliki += [case / "0" / "V", case / "constant" / "polyMesh" / "boundary"]
    Vd = float(np.sum(V))
    boundary = czytaj_boundary(case / "constant" / "polyMesh" / "boundary")
    platy = sorted(boundary)
    zapisy = [c for c in _chwile(case)]
    if not zapisy or float(zapisy[0]) != 0.0:
        raise BilansError("E_BRAK_DANYCH", "brak chwili 0 (stan początkowy)")
    sciany, stany, mb, Qb = {}, {}, [], []
    for c in zapisy:
        sciany[c] = warunki_scian(case, c, platy)
        st = stan_pol(case, c, V, g, R)
        stany[c] = st
        pliki += [case / c / f for f in ("p", "T", "U", "rho", "phi") if (case / c / f).exists()]
        if float(c) == 0.0 and not (case / c / "phi").exists():
            fl = {p: 0.0 for p in platy}            # chwila 0: U = 0 w całej domenie (sprawdzone niżej), φ nie jest zapisywane
            if np.any(st["U_sr"] != 0.0) or st["E_kin_J"] != 0.0:
                raise BilansError("E_BRAK_DANYCH", "0/: brak phi przy U ≠ 0")
        else:
            fl = strumien_brzegowy(case, c, boundary)
        st["phi_b"] = fl
        s_phi = float(sum(fl.values()))
        mb.append(s_phi)
        Qb.append(s_phi * (cp * st["T_sr_K"] + 0.5 * float(st["U_sr"] @ st["U_sr"])))
    tw = np.array([float(c) for c in zapisy])
    if tw[-1] < tn[-1] - 1e-12 * tn[-1]:
        raise BilansError("E_BRAK_DANYCH", f"ostatnia chwila zapisu {tw[-1]} s < endTime {tn[-1]} s")
    s0 = stany[zapisy[0]]
    p0 = _pole(case / "0" / "p", V.size)
    T0 = _pole(case / "0" / "T", V.size)
    m0 = float(np.sum(p0 / (R * T0) * V))
    E0 = float(np.sum(p0 * V)) / (g - 1.0)
    m = np.asarray(sm["volIntegrate(rho)"], float)
    Ew = np.asarray(ss["volAverage(p)"], float) * Vd / (g - 1.0)
    Qin = q_in(tn, karta["power_csv"], kp)
    pliki.append(Path(karta["power_csv"]))
    Mb_int = calka_odcinkowa(tw, np.array(mb), tn)
    Qb_int = calka_odcinkowa(tw, np.array(Qb), tn)
    Rm = m - m0 + Mb_int
    Re = (Ew - E0) - (Qin - Qb_int)
    E_skala = max(float(Qin[-1]), abs(float(Qb_int[-1])))
    if E_skala <= 0.0:
        raise BilansError("E_BRAK_DANYCH", "zerowa skala energii (brak źródła i strumieni)")
    rm, re_ = np.abs(Rm) / m0, np.abs(Re) / E_skala
    # chwile zapisu: spójność serii z polami (B) i energia z E_kin
    zap = []
    for c in zapisy[1:]:
        tc = float(c)
        i = int(round(tc / ust["dt"])) - 1
        st = stany[c]
        Qin_c = float(q_in(np.array([tc]), karta["power_csv"], kp)[0])
        Qb_c = float(calka_odcinkowa(tw, np.array(Qb), np.array([tc]))[0])
        Mb_c = float(calka_odcinkowa(tw, np.array(mb), np.array([tc]))[0])
        Rek = (st["E_w_J"] + st["E_kin_J"] - E0 - s0["E_kin_J"]) - (Qin_c - Qb_c)
        zap.append({"chwila": c, "t_s": tc, "krok": i + 1, "m_pole_kg": st["m_kg"], "m_seria_kg": float(m[i]),
                    "d_m_wzgl": abs(st["m_kg"] - float(m[i])) / st["m_kg"], "pV_pole": st["pV"], "pV_seria": float(ss["volAverage(p)"][i]) * Vd,
                    "d_pV_wzgl": abs(st["pV"] - float(ss["volAverage(p)"][i]) * Vd) / st["pV"], "rho_z_pola": st["rho_z_pola"],
                    "E_kin_J": st["E_kin_J"], "phi_b_kg_s": st["phi_b"], "suma_phi_b_kg_s": float(sum(st["phi_b"].values())),
                    "Rm_kg": float(m[i] - m0 + Mb_c), "re_k": abs(Rek) / E_skala})
    out = {"n_krokow": int(tn.size), "dt_s": ust["dt"], "t_koniec_s": ust["t_end"], "timePrecision": ust["P"], "V_dom_m3": Vd,
           "V_naglowek_m3": {"masa": sm["_V"], "srednie": ss["_V"]}, "m0_kg": m0, "E0_J": E0, "E_skala_J": E_skala,
           "Q_in_koniec_J": float(Qin[-1]), "M_b_calka_kg": float(Mb_int[-1]), "Q_b_calka_J": float(Qb_int[-1]),
           "max_rm": float(rm.max()), "t_max_rm_s": float(tn[int(rm.argmax())]), "max_re": float(re_.max()), "t_max_re_s": float(tn[int(re_.argmax())]),
           "max_re_k": max((z["re_k"] for z in zap), default=0.0), "chwile_zapisu": zap, "sciany": sciany[zapisy[-1]],
           "limit_m": limit_m, "limit_e": limit_e, "karta": {"gamma": g, "R": R, "kp": kp, "power_csv": str(karta["power_csv"])},
           "serie": {"t_s": tn, "m_kg": m, "E_w_J": Ew, "Q_in_J": Qin, "M_b_J": Mb_int, "Q_b_J": Qb_int, "Rm_kg": Rm, "Re_J": Re,
                     "rm": rm, "re": re_},
           "pliki": [str(p) for p in pliki],
           "metoda": "m: volIntegrate(ρ) solvera co krok; E_w = volAverage(p)·ΣV/(γ−1) co krok; m₀, E₀ z pól 0/ i R karty; "
                     "Q_in = kₚ∫P dt z karty (P = 0 poza oknem); ∫ṁ_b, ∫Q_b z φ brzegowego w chwilach zapisu (trapezy)"}
    if out["max_rm"] > limit_m:
        return out | {"status": "FAIL", "kod": "E_BILANS_MASY", "powod": f"rₘ max {out['max_rm']:.3%} > {limit_m:.1%} (t = {out['t_max_rm_s']:.6g} s)"}
    if out["max_re"] > limit_e or out["max_re_k"] > limit_e:
        return out | {"status": "FAIL", "kod": "E_BILANS", "powod": f"rₑ max {max(out['max_re'], out['max_re_k']):.3%} > {limit_e:.0%} "
                                                                   f"(t = {out['t_max_re_s']:.6g} s)"}
    return out | {"status": "PASS", "kod": None, "powod": f"rₘ max {out['max_rm']:.2e}, rₑ max {out['max_re']:.2e} w {tn.size} krokach"}

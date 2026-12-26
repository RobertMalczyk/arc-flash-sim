"""M05 Material Database (K05.4: T04 Funkcje materiałów, T38 karty gazu i stali; F03).

Karta gazu: mieszanina gazów doskonałych z współczynników Shomate (udziały molowe), tablica cₚ i h w węzłach T,
interpolacja liniowa między węzłami, bez ekstrapolacji (E_POZA_ZAKRESEM). Karta stali: E, ν, ρ z jawnymi jednostkami,
krzywa plastyczna σ | ε_pl w osobnych kolumnach. Walidacja zwraca wszystkie braki (materiał, wielkość, kod, co blokuje).
Eksport: OpenFOAM thermophysicalProperties (hConst w T_ref) i blok materiału CCX.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

R_U = 8.314462618                      # J/(mol·K), definicja SI (k·N_A)
R_U_SOLVERA = 6.0221417930e+23 * 1.38065e-23   # J/(mol·K), OpenFOAM v2312 (N_A domyślne · k z etc/controlDict), K06.6
NAPREZENIE = {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9}
JEDN_GAZ = {"T": "K", "cp": "J/(kg K)", "h": "J/kg"}
TOL_R = 1e-9


class MaterialError(ValueError):
    def __init__(self, kod: str, msg: str, material: str = "", wielkosc: str = "", **extra):
        super().__init__(f"{kod}: {msg}")
        self.kod, self.material, self.wielkosc, self.extra = kod, material, wielkosc, extra


def _brak(material: str, wielkosc: str, kod: str, opis: str, blokuje: str = "karta") -> dict:
    return {"material": material, "wielkosc": wielkosc, "kod": kod, "opis": opis, "blokuje": blokuje}


# ---------- Shomate i mieszanina ----------
def _segment(segmenty: list[dict], T: float) -> dict:
    """Segment Shomate zawierający T; na wspólnej granicy wybierany segment niższy (konwencja karty)."""
    for s in segmenty:
        if s["T_min_K"] <= T <= s["T_max_K"]:
            return s
    raise MaterialError("E_POZA_ZAKRESEM", f"T = {T} K poza segmentami Shomate", wielkosc="Cp")


def shomate(segmenty: list[dict], T: float) -> tuple[float, float]:
    """Cp° [J/(mol·K)] i H° − H°(298,15 K) [J/mol] wg NIST: t = T/1000."""
    c = _segment(segmenty, T)["wsp"]
    A, B, C, D, E, F, _G, H = (c[k] for k in "ABCDEFGH")
    t = T / 1000.0
    cp = A + B * t + C * t ** 2 + D * t ** 3 + E / t ** 2
    dh = (A * t + B * t ** 2 / 2 + C * t ** 3 / 3 + D * t ** 4 / 4 - E / t + F - H) * 1000.0
    return cp, dh


def karta_gazu_z_shomate(spec: dict, shomate_dane: dict) -> dict:
    """Karta gazu (SI) z mieszaniny wg udziałów molowych: cₚ = Σxᵢ·Cpᵢ/M, h = Σxᵢ·ΔHᵢ/M, M w kg/mol."""
    x0 = spec["sklad_molowy"]
    s = sum(x0.values())
    x = {k: v / s for k, v in x0.items()}
    skl = shomate_dane["skladniki"]
    M_g = sum(x[k] * skl[k]["M_g_mol"] for k in x)
    M = M_g / 1000.0
    T = [float(t) for t in spec["wezly_T_K"]]
    cp, h = [], []
    for Tk in T:
        c = d = 0.0
        for k, xi in x.items():
            ck, dk = shomate(skl[k]["segmenty"], Tk)
            c += xi * ck
            d += xi * dk
        cp.append(c / M)
        h.append(d / M)
    return {"material": spec["material"], "rodzaj": "gaz_doskonaly_mieszanina", "M_g_mol": M_g, "R_J_kgK": R_U / M,
            "sklad_molowy": x, "zakres_T_K": [T[0], T[-1]],
            "tablica": {"T": {"jednostka": "K", "wartosci": T}, "cp": {"jednostka": "J/(kg K)", "wartosci": cp},
                        "h": {"jednostka": "J/kg", "odniesienie": "h(T) - h(298,15 K)", "wartosci": h}},
            "transport": {"mu": dict(spec["transport"]["mu"]), "Pr": dict(spec["transport"]["Pr"])},
            "pochodzenie": {"shomate": shomate_dane.get("pochodzenie"), "spec": spec.get("pochodzenie"),
                            "konwencja_granicy_segmentow": "segment niższy", "interpolacja": "liniowa w węzłach, bez ekstrapolacji"}}


# ---------- walidacja ----------
def _liczba(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def sprawdz_karte_gazu(k: dict) -> list[dict]:
    m = k.get("material") or "?"
    b: list[dict] = []
    M = k.get("M_g_mol")
    if not _liczba(M) or not M > 0:
        b.append(_brak(m, "M", "E_BRAK" if M is None else "E_KARTA", "masa molowa M [g/mol] > 0"))
    R = k.get("R_J_kgK")
    if not _liczba(R) or not R > 0:
        b.append(_brak(m, "R", "E_BRAK" if R is None else "E_KARTA", "R [J/(kg K)] > 0"))
    elif _liczba(M) and M > 0 and abs(R - R_U / (M / 1000.0)) > TOL_R * R:
        b.append(_brak(m, "R", "E_KARTA", f"R = {R} niezgodne z R_u/M = {R_U / (M / 1000.0)}"))
    tab = k.get("tablica") or {}
    kol = {}
    for w, j in JEDN_GAZ.items():
        c = tab.get(w)
        if not c or "wartosci" not in c:
            b.append(_brak(m, w, "E_BRAK", f"brak kolumny {w}"))
            continue
        if c.get("jednostka") != j:
            b.append(_brak(m, w, "E_JEDNOSTKA", f"jednostka {c.get('jednostka')!r}, wymagana {j!r}"))
            continue
        if not all(_liczba(v) for v in c["wartosci"]):
            b.append(_brak(m, w, "E_KARTA", "wartości nieliczbowe"))
            continue
        kol[w] = np.asarray(c["wartosci"], float)
    if "T" in kol:
        T = kol["T"]
        if T.size < 2 or np.any(np.diff(T) <= 0) or np.any(T <= 0):
            b.append(_brak(m, "T", "E_KARTA", "węzły T muszą być dodatnie i ściśle rosnące (≥2)"))
        else:
            z = k.get("zakres_T_K")
            if not z or len(z) != 2 or z[0] != T[0] or z[1] != T[-1]:
                b.append(_brak(m, "zakres_T_K", "E_KARTA", f"zakres {z} różny od skrajnych węzłów [{T[0]}, {T[-1]}]"))
        for w in ("cp", "h"):
            if w in kol and kol[w].size != T.size:
                b.append(_brak(m, w, "E_KARTA", f"{kol[w].size} wartości, {T.size} węzłów"))
                kol.pop(w)
    if "cp" in kol:
        if np.any(kol["cp"] <= 0):
            b.append(_brak(m, "cp", "E_KARTA", "cp ≤ 0"))
        elif _liczba(R) and R > 0 and np.any(kol["cp"] <= R):
            b.append(_brak(m, "cp", "E_KARTA", f"cp ≤ R w węźle → cᵥ ≤ 0 (min cp {kol['cp'].min()})"))
    tr = k.get("transport") or {}
    for w, j in (("mu", "Pa s"), ("Pr", "-")):
        c = tr.get(w)
        if not c or "wartosc" not in c:
            b.append(_brak(m, w, "E_BRAK", f"brak {w}"))
        elif c.get("jednostka") != j:
            b.append(_brak(m, w, "E_JEDNOSTKA", f"jednostka {c.get('jednostka')!r}, wymagana {j!r}"))
        elif not _liczba(c["wartosc"]) or not c["wartosc"] > 0:
            b.append(_brak(m, w, "E_KARTA", f"{w} ≤ 0"))
    return b


def _w_si(c, jednostki: dict) -> float | None:
    if not isinstance(c, dict) or c.get("jednostka") not in jednostki or not _liczba(c.get("wartosc")):
        return None
    return float(c["wartosc"]) * jednostki[c["jednostka"]]


def sprawdz_karte_stali(k: dict) -> list[dict]:
    m = k.get("material") or "?"
    b: list[dict] = []
    for w, jedn, war, opis in (("E", NAPREZENIE, lambda v: v > 0, "E > 0"),
                               ("nu", {"-": 1.0}, lambda v: -1.0 < v < 0.5, "−1 < ν < 0,5"),
                               ("rho", {"kg/m3": 1.0}, lambda v: v > 0, "ρ > 0")):
        c = k.get(w)
        if c is None:
            b.append(_brak(m, w, "E_BRAK", f"brak {w}"))
        elif not isinstance(c, dict) or c.get("jednostka") not in jedn:
            b.append(_brak(m, w, "E_JEDNOSTKA", f"jednostka {c.get('jednostka') if isinstance(c, dict) else None!r}, dozwolone {list(jedn)}"))
        elif _w_si(c, jedn) is None or not war(_w_si(c, jedn)):
            b.append(_brak(m, w, "E_KARTA", f"{opis}, jest {c.get('wartosc')!r}"))
    z = k.get("zakres_T_K")
    if not z or len(z) != 2 or not all(_liczba(v) for v in z) or not 0 < z[0] < z[1]:
        b.append(_brak(m, "zakres_T_K", "E_BRAK" if z is None else "E_KARTA", "zakres T [K]: 0 < T_min < T_max"))
    kp = k.get("krzywa_plastyczna")
    if kp is None:
        b.append(_brak(m, "krzywa_plastyczna", "E_BRAK", "brak krzywej plastycznej: ocena plastyczna i u_res zablokowane",
                       blokuje="plastycznosc"))
    elif kp.get("kolumny") != ["sigma", "eps_pl"]:
        b.append(_brak(m, "krzywa_plastyczna", "E_KARTA", f"kolumny {kp.get('kolumny')}, wymagane ['sigma', 'eps_pl']", "plastycznosc"))
    elif kp.get("jednostka_sigma") not in NAPREZENIE:
        b.append(_brak(m, "krzywa_plastyczna", "E_JEDNOSTKA", f"jednostka σ {kp.get('jednostka_sigma')!r}", "plastycznosc"))
    else:
        p = kp.get("punkty") or []
        ok = len(p) >= 1 and all(len(q) == 2 and _liczba(q[0]) and _liczba(q[1]) for q in p)
        if ok:
            s = np.array([q[0] for q in p], float)
            e = np.array([q[1] for q in p], float)
            ok = e[0] == 0.0 and np.all(np.diff(e) > 0) and np.all(s > 0) and np.all(np.diff(s) >= 0)
        if not ok:
            b.append(_brak(m, "krzywa_plastyczna", "E_KARTA",
                           "punkty (σ > 0 niemalejące, ε_pl od 0 ściśle rosnące)", "plastycznosc"))
    return b


# ---------- obiekty materiałów ----------
class Gaz:
    def __init__(self, k: dict):
        self.karta, self.nazwa = k, k["material"]
        self.M = float(k["M_g_mol"]) / 1000.0
        self.R = float(k["R_J_kgK"])
        t = k["tablica"]
        self.T = np.asarray(t["T"]["wartosci"], float)
        self.kol = {"cp": np.asarray(t["cp"]["wartosci"], float), "h": np.asarray(t["h"]["wartosci"], float)}
        self.mu = float(k["transport"]["mu"]["wartosc"])
        self.Pr = float(k["transport"]["Pr"]["wartosc"])

    @property
    def zakres(self) -> tuple[float, float]:
        return float(self.T[0]), float(self.T[-1])

    def wartosc(self, wielkosc: str, T: float) -> float:
        """Wartość z tablicy: w węźle dokładnie, między węzłami liniowo, poza [T_min, T_max] odmowa (bez ekstrapolacji)."""
        if wielkosc not in self.kol:
            raise MaterialError("E_BRAK", f"{self.nazwa}: brak wielkości {wielkosc}", self.nazwa, wielkosc)
        T = float(T)
        if not math.isfinite(T):
            raise MaterialError("E_FIZYKA", f"{self.nazwa}/{wielkosc}: T = {T}", self.nazwa, wielkosc, T=T)
        lo, hi = self.zakres
        if not lo <= T <= hi:
            raise MaterialError("E_POZA_ZAKRESEM", f"{self.nazwa}/{wielkosc}: T = {T} K poza zakresem karty [{lo}, {hi}] K",
                                self.nazwa, wielkosc, T=T, zakres=[lo, hi])
        y = self.kol[wielkosc]
        i = int(np.searchsorted(self.T, T, side="right")) - 1
        if i >= self.T.size - 1:
            return float(y[-1])
        if T == self.T[i]:
            return float(y[i])
        w = (T - self.T[i]) / (self.T[i + 1] - self.T[i])
        return float(y[i] + w * (y[i + 1] - y[i]))

    def cp(self, T: float) -> float:
        return self.wartosc("cp", T)

    def cv(self, T: float) -> float:
        return self.cp(T) - self.R

    def gamma(self, T: float) -> float:
        return self.cp(T) / self.cv(T)

    def k(self, T: float) -> float:
        return self.mu * self.cp(T) / self.Pr

    def rho(self, p_abs_Pa: float, T: float) -> float:
        """EOS gazu doskonałego ρ = p/(R·T); p bezwzględne > 0, T w zakresie karty."""
        if not (math.isfinite(p_abs_Pa) and p_abs_Pa > 0):
            raise MaterialError("E_FIZYKA", f"{self.nazwa}: p_abs = {p_abs_Pa} Pa ≤ 0", self.nazwa, "p")
        self.wartosc("cp", T)          # kontrola zakresu T
        return p_abs_Pa / (self.R * T)

    def ocen(self, wielkosc: str, Ts) -> list[dict]:
        out = []
        for T in Ts:
            try:
                out.append({"T_K": T, "status": "OK", "wartosc": self.wartosc(wielkosc, T)})
            except MaterialError as e:
                out.append({"T_K": T, "status": "BLOCKED", "kod": e.kod, "material": e.material, "wielkosc": e.wielkosc,
                            "komunikat": str(e), **{k: v for k, v in e.extra.items() if k != "T"}})
        return out


class Stal:
    def __init__(self, k: dict, z_krzywa: bool = True):
        self.karta, self.nazwa = k, k["material"]
        self.E = _w_si(k["E"], NAPREZENIE)
        self.nu = float(k["nu"]["wartosc"])
        self.rho = float(k["rho"]["wartosc"])
        self.zakres = tuple(float(v) for v in k["zakres_T_K"])
        kp = k.get("krzywa_plastyczna")
        self.krzywa = None
        if kp is not None and z_krzywa:
            f = NAPREZENIE[kp["jednostka_sigma"]]
            self.krzywa = [(float(s) * f, float(e)) for s, e in kp["punkty"]]

    def plastycznosc(self) -> list[tuple[float, float]]:
        if self.krzywa is None:
            b = (getattr(self, "blokada_plast", None) or [{"kod": "E_BRAK", "opis": "brak krzywej plastycznej"}])[0]
            raise MaterialError(b["kod"], f"{self.nazwa}: {b['opis']} — ocena plastyczna zablokowana", self.nazwa, "krzywa_plastyczna")
        return self.krzywa


def model_plastycznosci(stal: Stal) -> dict:
    """K13.2: rodzaj krzywej z karty — 'idealna' (jeden punkt (σy, 0): plastyczność idealna w CCX) albo 'wzmocnienie' (więcej punktów).
    Brak lub błąd krzywej → MaterialError (blokada plastyczności z karty)."""
    k = stal.plastycznosc()
    return {"rodzaj": "idealna" if len(k) == 1 else "wzmocnienie", "sigma_y_Pa": k[0][0], "n_punktow": len(k)}


def wczytaj_gaz(k: dict) -> tuple[Gaz | None, list[dict]]:
    b = sprawdz_karte_gazu(k)
    return (None if b else Gaz(k)), b


def wczytaj_stal(k: dict) -> tuple[Stal | None, list[dict]]:
    """Karta przyjęta do oceny sprężystej, gdy żaden brak nie blokuje karty; brak krzywej blokuje tylko plastyczność."""
    b = sprawdz_karte_stali(k)
    karta_ok = not [x for x in b if x["blokuje"] == "karta"]
    blokada = [x for x in b if x["blokuje"] == "plastycznosc"]
    stal = Stal(k, z_krzywa=not blokada) if karta_ok else None
    if stal is not None:
        stal.blokada_plast = blokada
    return stal, b


# ---------- eksport do solverów ----------
def eksport_openfoam(gaz: Gaz, T_ref: float, path: Path, r_u: float | None = R_U_SOLVERA) -> dict:
    """thermophysicalProperties (hePsiThermo, hConst, perfectGas): Cp = cₚ(T_ref) z karty. T_ref poza zakresem → odmowa, brak pliku.
    K06.6: molWeight = 1e3·r_u/R karty [g/mol], więc R solvera (RR/molWeight) = R karty; r_u = None → kontrakt K05.4 (molWeight = M)."""
    cp = gaz.cp(T_ref)
    mw = gaz.M * 1000.0 if r_u is None else 1e3 * float(r_u) / gaz.R
    tekst = ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n"
             '    location    "constant";\n    object      thermophysicalProperties;\n}\n'
             f"// K05.4 M05 arcflash/material.py — karta {gaz.nazwa}, Cp = cp(T_ref = {T_ref!r} K); stałe Cp ważne tylko w pobliżu T_ref\n\n"
             "thermoType\n{\n    type            hePsiThermo;\n    mixture         pureMixture;\n    transport       const;\n"
             "    thermo          hConst;\n    equationOfState perfectGas;\n    specie          specie;\n"
             "    energy          sensibleInternalEnergy;\n}\n\n"
             f"mixture\n{{\n    specie\n    {{\n        molWeight   {mw!r};\n    }}\n"
             f"    thermodynamics\n    {{\n        Cp          {cp!r};\n        Hf          0;\n    }}\n"
             f"    transport\n    {{\n        mu          {gaz.mu!r};\n        Pr          {gaz.Pr!r};\n    }}\n}}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tekst, encoding="utf-8", newline="\n")
    return {"plik": path.name, "T_ref_K": T_ref, "Cp": cp, "molWeight": mw, "mu": gaz.mu, "Pr": gaz.Pr,
            "konwencja": "M_karty" if r_u is None else "R_solvera", "R_u_J_molK": None if r_u is None else float(r_u)}


def eksport_ccx(stal: Stal, path: Path, nazwa_ccx: str = "STAL_TECH", z_plastycznoscia: bool = True) -> dict:
    """Blok materiału CCX w SI: *ELASTIC E [Pa], ν; *DENSITY [kg/m³]; *PLASTIC σ [Pa], ε_pl [–] (pomijany, gdy brak krzywej
    albo z_plastycznoscia=False — próba sprężysta K13.1)."""
    linie = [f"** K05.4 M05 arcflash/material.py — karta {stal.nazwa} (SI: Pa, kg/m3)", f"*MATERIAL, NAME={nazwa_ccx}",
             "*ELASTIC", f"{stal.E!r}, {stal.nu!r}", "*DENSITY", f"{stal.rho!r}"]
    plast = stal.krzywa is not None and z_plastycznoscia
    if plast:
        linie.append("*PLASTIC")
        linie += [f"{s!r}, {e!r}" for s, e in stal.krzywa]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(linie) + "\n", encoding="utf-8", newline="\n")
    return {"plik": path.name, "nazwa_ccx": nazwa_ccx, "E_Pa": stal.E, "nu": stal.nu, "rho": stal.rho, "plastic": plast}

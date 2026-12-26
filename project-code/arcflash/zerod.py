"""M09 Reduced Order Solver — sieć sztywnych komór z portami wewnętrznymi (K04.2: V1 jedna komora; K04.3: V1/V2 porty, F06/F10).

Kryteria: raporty/K04_2_specyfikacja.md, raporty/K04_3_specyfikacja.md. Stan: dla każdej komory [m, U], dla każdego portu [M_kum, H_kum]:
    dm_i/dt = Σ_k s_ik·ṁ_k              (s = −1 dla końca a, +1 dla końca b; port liczony raz)
    dU_i/dt = Q̇gaz_i(t) − Q̇ścian + Σ_k s_ik·Ḣ_k    (ściany adiabatyczne → 0)
Gaz idealny o stałym γ: p = (γ−1)·U/V, T = U/(m·cᵥ), cᵥ = R/(γ−1), e = U/m. Prawo portu (ṁ, Ḣ) należy do M12 (arcflash/port.py).
Wynik ma typ 'srednia_komory' i nośnik 'region:<id>' (0D nie zna pól przestrzennych; żądanie pola → „nieobsługiwane”, F06).
Księga portu liczona z przyjętego rozwiązania w chwilach wyjścia (nie z wywołań prawej strony).
Odmowy przed startem: E_PARAMETR, E_PORT, E_BRAK_PT, E_ZAKRES, E_EKSTRAPOLACJA. Po starcie: E_SOLVER.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import port as M12

TYP = "srednia_komory"
AKCJE_PORTU = {"open port at t=0": False, "port closed": True}      # akcja karty → port zamknięty przez cały bieg (K09.1)


class ZeroDError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


@dataclass(frozen=True)
class Region:
    id: str
    V_m3: float
    gamma: float
    R_J_kgK: float
    p0_abs_Pa: float
    T0_K: float
    zrodlo: str = ""

    @property
    def cv(self) -> float:
        return self.R_J_kgK / (self.gamma - 1.0)


SCHEMAT_KARTY_0D = "karta-0D-v1"     # K04.4: karta przypadku 0D z geometrią walca i pochodzeniem parametrów gazu
POCHODZENIE_GAZU = ("gamma", "R_J_kgK", "initial_p_abs_Pa", "initial_T_K")
RODZAJE_V = ("eksport_geometrii", "wariant")
TOL_V_EKSPORTU = 1e-6                # K00/K01: V eksportu wobec rachunku bryły ≤10⁻⁶ wzgl.


def objetosc_karty(d: dict) -> dict:
    """V regionu z karty karta-0D-v1: walec V_geom = π(D/2)²L; objętość z karty z rodzajem i źródłem (eksport: ≤10⁻⁶ wobec V_geom)."""
    g, ob = d["geometria"], d.get("objetosc")
    if g.get("typ") != "walec":
        raise ZeroDError("E_PARAMETR", f"geometria {g.get('typ')!r} — {SCHEMAT_KARTY_0D} obsługuje walec")
    V_g = math.pi * (float(g["diameter_m"]) / 2.0) ** 2 * float(g["length_m"])
    if ob is None:
        return {"V_m3": V_g, "V_geometrii_m3": V_g, "rodzaj": "geometria", "zrodlo": g.get("zrodlo")}
    V = float(ob["V_m3"])
    if ob.get("rodzaj") not in RODZAJE_V or not ob.get("zrodlo"):
        raise ZeroDError("E_PARAMETR", f"objętość {V!r} m³: rodzaj {ob.get('rodzaj')!r} (dozwolone {list(RODZAJE_V)}) i źródło wymagane")
    if ob["rodzaj"] == "eksport_geometrii" and not abs(V - V_g) <= TOL_V_EKSPORTU * V_g:
        raise ZeroDError("E_OBJETOSC", f"V eksportu {V!r} m³ ≠ π(D/2)²L = {V_g!r} m³ (tolerancja {TOL_V_EKSPORTU} wzgl.)")
    return {"V_m3": V, "V_geometrii_m3": V_g, "rodzaj": ob["rodzaj"], "zrodlo": ob["zrodlo"]}


def region_z_karty(case_path: Path, region_id: str = "gaz") -> Region:
    """Region gazu z karty (gałąź 0D: objętość z wymiarów, bez siatki — F02). Typ ciśnienia z nazwy klucza *_abs_Pa.
    Karta bez schematu: prostopadłościan dimensions_m (x·y·z). Karta karta-0D-v1 (K04.4): walec i pochodzenie γ, R, p₀, T₀."""
    case_path = Path(case_path)
    d = json.loads(case_path.read_text(encoding="utf-8"))
    fl, dm = d.get("fluid") or {}, d.get("dimensions_m") or {}
    nowa = d.get("schemat") == SCHEMAT_KARTY_0D
    try:
        V = objetosc_karty(d)["V_m3"] if nowa else float(dm["x"]) * float(dm["y"]) * float(dm["z"])
        r = Region(region_id, V, float(fl["gamma"]), float(fl["R_J_kgK"]), float(fl["initial_p_abs_Pa"]), float(fl["initial_T_K"]),
                   f"{d.get('case_id', case_path.stem)}/{case_path.name}")
    except (KeyError, TypeError, ValueError) as e:
        raise ZeroDError("E_PARAMETR", f"{case_path.name}: niekompletna karta gazu/wymiarów ({e!r})") from None
    if nowa:
        poch = fl.get("pochodzenie") or {}
        brak = [k for k in POCHODZENIE_GAZU if not poch.get(k)]
        if brak:
            raise ZeroDError("E_PARAMETR", f"{case_path.name}: brak pochodzenia {brak} — {SCHEMAT_KARTY_0D} wymaga cytatu albo założenia z etykietą")
    sprawdz_region(r)
    return r


def siec_z_karty_pary(case_path: Path) -> tuple[list[Region], list, dict]:
    """Karta dwóch komór z portem (REF-PAIR): regiony komora_1, komora_2 (kolejność list karty), port_12 (dodatni 1 → 2)."""
    case_path = Path(case_path)
    d = json.loads(case_path.read_text(encoding="utf-8"))
    try:
        V = [float(x) for x in d["volumes_m3"]]
        p = [float(x) for x in d["p_abs_Pa"]]
        T = [float(x) for x in d["initial_T_K"]]
        g, R, A, Cd = float(d["gamma"]), float(d["R_J_kgK"]), float(d["port_area_m2"]), float(d["Cd"])
        akcja = d["initial_action"]
        Qz, mz = float(d.get("external_heat_J", 0.0)), float(d.get("external_mass_kg", 0.0))
    except (KeyError, TypeError, ValueError) as e:
        raise ZeroDError("E_PARAMETR", f"{case_path.name}: niekompletna karta komór/portu ({e!r})") from None
    if not len(V) == len(p) == len(T) == 2:
        raise ZeroDError("E_PARAMETR", f"{case_path.name}: oczekiwane dwie komory (V, p, T), są {len(V)}/{len(p)}/{len(T)}")
    if akcja not in AKCJE_PORTU:
        raise ZeroDError("E_PARAMETR", f"{case_path.name}: nieznana akcja początkowa {akcja!r} (dozwolone {sorted(AKCJE_PORTU)})")
    zamkniety = AKCJE_PORTU[akcja]
    if Qz != 0.0:
        raise ZeroDError("E_BRAK_PT", f"{case_path.name}: external_heat_J = {Qz} J bez przebiegu czasowego — 0D wymaga Q̇(t)")
    if mz != 0.0:
        raise ZeroDError("E_ZAKRES", f"{case_path.name}: external_mass_kg = {mz} kg — źródło masy poza zakresem")
    src = f"{d.get('case_id', case_path.stem)}/{case_path.name}"
    reg = [Region(f"komora_{i + 1}", V[i], g, R, p[i], T[i], src) for i in range(2)]
    porty = [M12.Port("port_12", "komora_1", "komora_2", Cd, A, 0.0, zamkniety)]
    for r in reg:
        sprawdz_region(r)
    M12.sprawdz_porty(porty, {r.id: r for r in reg})
    return reg, porty, {"case_id": d.get("case_id"), "rola": d.get("role"), "akcja": akcja,
                        "t_otwarcia_s": None if zamkniety else 0.0, "zamkniety": zamkniety,
                        "referencja_karty": d.get("reference"), "plik": src}


def sprawdz_region(r: Region) -> None:
    bad = [k for k, v in (("V_m3", r.V_m3), ("R_J_kgK", r.R_J_kgK), ("p0_abs_Pa", r.p0_abs_Pa), ("T0_K", r.T0_K))
           if not (math.isfinite(v) and v > 0)]
    if not (math.isfinite(r.gamma) and r.gamma > 1.0):
        bad.append("gamma")
    if bad:
        raise ZeroDError("E_PARAMETR", f"region {r.id}: niedozwolone {bad} (wymagane > 0, γ > 1)")


def rozwiaz_siec(regiony: list[Region], porty: list, zrodla: dict, okno_s, dt_wyj_s: float, rtol: float = 1e-10,
                 atol_U: float = 1e-6, atol_m: float = 1e-12, metoda: str = "RK45") -> dict:
    """Całkuje sieć komór na [t0, t1]; wyjście na siatce dt_wyj_s. zrodla: id regionu → obiekt z dziedzina_s i __call__(t) [W] albo None."""
    import scipy
    from scipy.integrate import solve_ivp

    if not regiony:
        raise ZeroDError("E_PARAMETR", "brak komór")
    ids = [r.id for r in regiony]
    if len(set(ids)) != len(ids):
        raise ZeroDError("E_PARAMETR", f"powtórzony region {ids}")
    for r in regiony:
        sprawdz_region(r)
    reg = {r.id: r for r in regiony}
    try:
        M12.sprawdz_porty(porty, reg)
    except M12.PortError as e:
        raise ZeroDError(e.kod, str(e)[len(e.kod) + 2:]) from None
    t0, t1 = float(okno_s[0]), float(okno_s[1])
    n = round((t1 - t0) / dt_wyj_s)
    if not (t1 > t0 and n >= 1 and abs(n * dt_wyj_s - (t1 - t0)) <= 1e-9 * (t1 - t0)):
        raise ZeroDError("E_PARAMETR", f"okno [{t0}, {t1}] s niezgodne z krokiem wyjścia {dt_wyj_s} s")
    for rid, z in zrodla.items():
        if rid not in reg:
            raise ZeroDError("E_PARAMETR", f"źródło dla nieistniejącego regionu {rid!r}")
        if z is not None:
            a, b = z.dziedzina_s
            if t0 < a or t1 > b:
                from .czas import CzasError
                raise CzasError("E_EKSTRAPOLACJA", f"okno solvera [{t0}, {t1}] s poza dziedziną źródła [{a}, {b}] s — odmowa przed startem")
    t_eval = t0 + np.arange(n + 1) * dt_wyj_s
    t_eval[-1] = t1
    N, K = len(regiony), len(porty)
    idx = {r.id: i for i, r in enumerate(regiony)}
    kon = [(idx[p.a], idx[p.b]) for p in porty]
    zr = [zrodla.get(r.id) for r in regiony]
    y0, atol = [], []
    for r in regiony:
        y0 += [r.p0_abs_Pa * r.V_m3 / (r.R_J_kgK * r.T0_K), r.p0_abs_Pa * r.V_m3 / (r.gamma - 1.0)]
        atol += [atol_m, atol_U]
    for _ in porty:
        y0 += [0.0, 0.0]
        atol += [atol_m, atol_U]
    Q_scian = 0.0                                    # ściany adiabatyczne

    def stan(y, i):
        r = regiony[i]
        return (r.gamma - 1.0) * y[2 * i + 1] / r.V_m3, y[2 * i + 1] / (y[2 * i] * r.cv)

    def strumien(t, y, k):
        p = porty[k]
        if p.zamkniety or t < p.t_otwarcia_s:
            return None
        ia, ib = kon[k]
        (pa, Ta), (pb, Tb) = stan(y, ia), stan(y, ib)
        return M12.wydatek(pa, Ta, pb, Tb, p.Cd, p.A_m2, regiony[ia].gamma, regiony[ia].R_J_kgK)

    def rhs(t, y):
        d = [0.0] * len(y)
        for i in range(N):
            q = zr[i](t) if zr[i] is not None else 0.0
            d[2 * i + 1] = q - Q_scian
        for k in range(K):
            w = strumien(t, y, k)
            if w is None:
                continue
            ia, ib = kon[k]
            d[2 * ia] -= w["mdot"]
            d[2 * ib] += w["mdot"]
            d[2 * ia + 1] -= w["Hdot"]
            d[2 * ib + 1] += w["Hdot"]
            d[2 * N + 2 * k], d[2 * N + 2 * k + 1] = w["mdot"], w["Hdot"]
        return d

    sol = solve_ivp(rhs, (t0, t1), y0, method=metoda, t_eval=t_eval, rtol=rtol, atol=atol, max_step=dt_wyj_s)
    if not sol.success or sol.y.shape[1] != t_eval.size or not np.all(np.isfinite(sol.y)):
        raise ZeroDError("E_SOLVER", f"solve_ivp: success={sol.success}, {sol.message}; stan skończony: {bool(np.all(np.isfinite(sol.y)))}")
    wy = {}
    for i, r in enumerate(regiony):
        m, U = sol.y[2 * i], sol.y[2 * i + 1]
        wy[r.id] = {"typ": TYP, "nosnik": f"region:{r.id}", "region": asdict(r), "t_s": sol.t, "p_abs_Pa": (r.gamma - 1.0) * U / r.V_m3,
                    "T_K": U / (m * r.cv), "m_kg": m, "U_J": U, "e_J_kg": U / m, "rho_kg_m3": m / r.V_m3, "Q_scian_W": np.zeros_like(sol.t)}
    ksiegi = {}
    for k, p in enumerate(porty):
        st = [strumien(t, sol.y[:, j], k) for j, t in enumerate(sol.t)]
        md = np.array([w["mdot"] if w else 0.0 for w in st])
        ksiegi[p.id] = {"port": p.opis(), "prawo": dict(M12.PRAWO), "t_s": sol.t, "mdot_kg_s": md,
                        "Hdot_W": np.array([w["Hdot"] if w else 0.0 for w in st]),
                        "h_t_J_kg": np.array([w["h_t"] if w else 0.0 for w in st]),
                        "kierunek": ["0" if x == 0.0 else f"{p.a}→{p.b}" if x > 0 else f"{p.b}→{p.a}" for x in md],
                        "rezim": [w["rezim"] if w else "zamkniety" for w in st], "pi": np.array([w["pi"] if w else 1.0 for w in st]),
                        "M_kum_kg": sol.y[2 * N + 2 * k], "H_kum_J": sol.y[2 * N + 2 * k + 1]}
    solver = {"biblioteka": f"scipy {scipy.__version__}", "funkcja": "solve_ivp", "metoda": metoda, "rtol": rtol,
              "atol": {"m_kg": atol_m, "U_J": atol_U}, "max_step_s": dt_wyj_s, "nfev": int(sol.nfev),
              "status": int(sol.status), "komunikat": sol.message}
    if K:
        solver |= {"porty": K, "prawo_portu": f"{M12.PRAWO['id']} v{M12.PRAWO['wersja']}"}
    return {"typ": TYP, "regiony": wy, "porty": ksiegi, "t_s": sol.t, "solver": solver}


def rozwiaz(r: Region, zrodlo, okno_s, dt_wyj_s: float, rtol: float = 1e-10, atol_U: float = 1e-6, atol_m: float = 1e-12,
            metoda: str = "RK45") -> dict:
    """Jedna komora bez portów (K04.2) przez solver sieci; wynik w formacie K04.2."""
    w = rozwiaz_siec([r], [], {r.id: zrodlo}, okno_s, dt_wyj_s, rtol=rtol, atol_U=atol_U, atol_m=atol_m, metoda=metoda)
    out = dict(w["regiony"][r.id])
    out["solver"] = w["solver"] | {"zrodlo": "brak" if zrodlo is None else "Q̇gaz(t) M08"}
    return out


# ---------- F06/F10: obserwacje dostępne z 0D ----------
WIELKOSCI_0D = {"p_abs_Pa": "Pa", "T_K": "K", "m_kg": "kg", "U_J": "J", "e_J_kg": "J/kg", "rho_kg_m3": "kg/m3"}


def obserwacja(wynik: dict, wielkosc: str, operator: str, region: str | None = None, polozenie_m=None) -> dict:
    """Żądanie obserwacji z wyniku 0D. Tylko średnia komory (region, czas); pole lokalne, punkt XYZ lub prędkość U → status
    „nieobsługiwane” (F06) bez wartości i bez generowania danych."""
    regiony = wynik.get("regiony") or {wynik["nosnik"].split(":", 1)[1]: wynik}
    zad = {"wielkosc": wielkosc, "operator": operator, "region": region, "polozenie_m": polozenie_m}
    dost = {"operator": TYP, "wielkosci": sorted(WIELKOSCI_0D), "regiony": sorted(regiony)}
    if operator != TYP or polozenie_m is not None or wielkosc not in WIELKOSCI_0D:
        return {"status": "nieobsługiwane", "kod": "E_NIEOBSLUGIWANE", "zadanie": zad, "wartosci": None, "dostepne": dost,
                "powod": "0D publikuje tylko średnie komory (region, czas); pole lokalne, sonda XYZ i prędkość U(x,t) wymagają CFD (M10), F06"}
    if region not in regiony:
        return {"status": "odmowa", "kod": "E_REGION", "zadanie": zad, "wartosci": None, "dostepne": dost,
                "powod": f"nieznany region {region!r}"}
    r = regiony[region]
    return {"status": "ok", "kod": None, "typ": TYP, "nosnik": f"region:{region}", "zadanie": zad, "jednostka": WIELKOSCI_0D[wielkosc],
            "t_s": [float(x) for x in r["t_s"]], "wartosci": [float(x) for x in r[wielkosc]]}


SERIE_KOL = ("t_s", "p_abs_Pa", "T_K", "m_kg", "U_J", "e_J_kg", "rho_kg_m3")
KSIEGA_KOL = ("t_s", "mdot_kg_s", "Hdot_W", "h_t_J_kg", "kierunek", "rezim", "pi", "M_kum_kg", "H_kum_J")


def zapisz_serie(w: dict, path: Path) -> None:
    """CSV średnich komory (F06, format 0D): nagłówek z nośnikiem i typem w pierwszym wierszu komentarza."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# typ={w['typ']};nosnik={w['nosnik']}\n")
        f.write(",".join(SERIE_KOL) + "\n")
        for i in range(len(w["t_s"])):
            f.write(",".join(repr(float(w[k][i])) for k in SERIE_KOL) + "\n")


def wczytaj_serie(path: Path) -> dict:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    meta = dict(kv.split("=", 1) for kv in lines[0].lstrip("# ").split(";")) if lines[0].startswith("#") else {}
    body = lines[1:] if meta else lines
    head = body[0].split(",")
    data = np.array([[float(x) for x in ln.split(",")] for ln in body[1:] if ln.strip()])
    return {**{h: data[:, i] for i, h in enumerate(head)}, "meta": meta}


def zapisz_ksiege(k: dict, path: Path) -> None:
    """Księga portu (F07): ṁ, Ḣ, h_t, kierunek, reżim w każdej chwili wyjścia; nagłówek z id portu, końcami i wersją prawa."""
    p, pr = k["port"], k["prawo"]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# port={p['id']};a={p['a']};b={p['b']};Cd={p['Cd']!r};A_m2={p['A_m2']!r};prawo={pr['id']};wersja={pr['wersja']};"
                f"dp_lin_Pa={pr['dp_lin_Pa']!r}\n")
        f.write(",".join(KSIEGA_KOL) + "\n")
        for i in range(len(k["t_s"])):
            f.write(",".join(k[c][i] if c in ("kierunek", "rezim") else repr(float(k[c][i])) for c in KSIEGA_KOL) + "\n")


def wczytaj_ksiege(path: Path) -> dict:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    meta = dict(kv.split("=", 1) for kv in lines[0].lstrip("# ").split(";")) if lines[0].startswith("#") else {}
    body = lines[1:] if meta else lines
    head = body[0].split(",")
    rows = [ln.split(",") for ln in body[1:] if ln.strip()]
    out = {"meta": meta}
    for i, h in enumerate(head):
        col = [r[i] for r in rows]
        out[h] = col if h in ("kierunek", "rezim") else np.array([float(x) for x in col])
    return out

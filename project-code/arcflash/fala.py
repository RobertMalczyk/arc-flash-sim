"""Propagacja fali w długim kanale (K06.3, T30; V1): warunek początkowy impulsu ciśnienia i analiza sond CFD z dysku.

Kryteria: raporty/K06_3_specyfikacja.md. Zasady:
- „powietrze bez źródła”: impuls to zaburzenie początkowe p(x, 0) = p₀ + A·exp(−(x − x₀)²/(2σ²)), T izentropowe, U = 0; bez fvOptions,
- sondy poza kanałem → E_SONDA_POZA_DOMENA przed zapisem przypadku (OpenFOAM pomija takie sondy po cichu),
- okno obejmujące dotarcie fali odbitej do którejkolwiek sondy (z marginesem m·σ/c₀) → E_ODBICIE; c₀ = √(γRT₀) z karty gazu służy
  tylko do kontroli planu okna, wynik (czas przelotu) pochodzi wyłącznie z sond,
- Δp_S = p_S − p₀ (p₀ z karty, stan niezaburzony); chwila dotarcia = chwila maksimum Δp_S w (t₀; t₁]; pik < próg → E_BRAK_FALI,
  seria krótsza niż okno lub nieskończona → E_OKNO; liczba kolumn ≠ liczba położeń w nagłówku → E_SONDY,
- czas przelotu Δt_AB = t_B − t_A (znak = kierunek wzdłuż osi kanału: +x gdy > 0).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from . import cfd, oss

SONDY_DIR = "postProcessing/sondy/0"
TOL_M = 1e-6
TOL_OKNA = 1e-9      # s


class FalaError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


# ---------------------------------------------------------------- kontrole planu próby
def sondy_w_domenie(kanal: dict, sondy: list[dict]) -> None:
    lo = np.asarray(kanal["origin_m"], float)
    hi = lo + np.asarray(kanal["dims_m"], float)
    for s in sondy:
        x = np.asarray(s["xyz_m"], float)
        if x.shape != (3,) or not np.all((x >= lo - TOL_M) & (x <= hi + TOL_M)):
            raise FalaError("E_SONDA_POZA_DOMENA", f"sonda {s.get('sensor_id')} {s['xyz_m']} m poza kanałem {lo.tolist()}–{hi.tolist()} m")


def c0_gazu(gaz: dict) -> float:
    return math.sqrt(float(gaz["gamma"]) * float(gaz["R_J_kgK"]) * float(gaz["initial_T_K"]))


def okno_przed_odbiciem(kanal: dict, gaz: dict, x0: float, sigma: float, sondy: list[dict], okno, margines_sigma: float) -> dict:
    """Kanał [x_lo; x_hi] wzdłuż x, impuls w x₀: najwcześniejsze dotarcie fali odbitej od końca x_lo lub x_hi do każdej sondy
    musi wypaść po t₁ + m·σ/c₀, a bezpośrednie dotarcie (+ m·σ/c₀) przed t₁. Inaczej E_ODBICIE."""
    c0 = c0_gazu(gaz)
    a = float(kanal["origin_m"][0])
    b = a + float(kanal["dims_m"][0])
    t1 = float(okno[1])
    marg = float(margines_sigma) * float(sigma) / c0
    wy = {}
    for s in sondy:
        xs = float(s["xyz_m"][0])
        t_bezp = abs(xs - x0) / c0
        t_odb = min((x0 - a) + (xs - a), (b - x0) + (b - xs)) / c0
        wy[s["sensor_id"]] = {"t_bezposrednie_s": t_bezp, "t_odbicia_s": t_odb, "margines_s": marg}
        if t1 > t_odb - marg + TOL_OKNA:
            raise FalaError("E_ODBICIE", f"okno do {t1} s obejmuje falę odbitą w sondzie {s['sensor_id']} (od {t_odb - marg:.6g} s)")
        if t_bezp + marg > t1 + TOL_OKNA:
            raise FalaError("E_ODBICIE", f"bezpośrednia fala dociera do {s['sensor_id']} po oknie ({t_bezp + marg:.6g} s > {t1} s)")
    return {"c0_planu_m_s": c0, "sondy": wy}


# ---------------------------------------------------------------- warunek początkowy (bez źródła)
def _pole(nazwa: str, klasa: str, wym: str, war: str, patche: list[str], bc: str) -> str:
    wpisy = " ".join(f"{p} {{ type {bc}; }}" for p in patche)
    return cfd._naglowek(klasa, nazwa, "0") + f"dimensions      {wym};\ninternalField   {war};\nboundaryField {{ {wpisy} }}\n"


def impuls_poczatkowy(case: Path, karta: dict, x0: float, A: float, sigma: float, patche: list[str], ru: float = cfd.RU_SOLVERA) -> dict:
    """0/p i 0/T niejednorodne ze środków komórek (0/Cx po imporcie), 0/U = 0, gaz z karty; fvOptions nie powstaje."""
    case = Path(case)
    fl = karta["fluid"]
    p0, T0, g = float(fl["initial_p_abs_Pa"]), float(fl["initial_T_K"]), float(fl["gamma"])
    x = oss.read_foam_scalar_field(case / "0" / "Cx")
    p = p0 + float(A) * np.exp(-((x - float(x0)) ** 2) / (2.0 * float(sigma) ** 2))
    T = T0 * (p / p0) ** ((g - 1.0) / g)
    lista = lambda v: f"nonuniform List<scalar> {v.size}\n(\n" + "\n".join(repr(float(a)) for a in v) + "\n)"
    (case / "0" / "p").write_text(_pole("p", "volScalarField", "[1 -1 -2 0 0 0 0]", lista(p), patche, "zeroGradient"),
                                  encoding="utf-8", newline="\n")
    (case / "0" / "T").write_text(_pole("T", "volScalarField", "[0 0 0 1 0 0 0]", lista(T), patche, "zeroGradient"),
                                  encoding="utf-8", newline="\n")
    (case / "0" / "U").write_text(_pole("U", "volVectorField", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", patche, "noSlip"),
                                  encoding="utf-8", newline="\n")
    fo = case / "constant" / "fvOptions"
    if fo.exists():
        fo.unlink()
    gaz = cfd.zapisz_gaz(case, karta, ru=ru)
    return {"n_komorek": int(x.size), "p_max_Pa": float(p.max()), "T_max_K": float(T.max()), "x0_m": float(x0), "A_Pa": float(A),
            "sigma_m": float(sigma), **gaz}


FUNKCJE_SOND = """
functions
{{
    // K06.3 (T30): sondy punktowe (wartość komórki) i masa — liczone przez solver w każdym kroku
    sondy
    {{
        type            probes;
        libs            (sampling);
        fields          (p U);
        probeLocations  ({polozenia});
        interpolationScheme cell;
        writeControl    timeStep;
        writeInterval   1;
        log             false;
    }}
    masa
    {{
        type            volFieldValue;
        libs            (fieldFunctionObjects);
        fields          (rho);
        operation       volIntegrate;
        regionType      all;
        writeFields     false;
        writeControl    timeStep;
        writeInterval   1;
        log             false;
    }}
}}
"""


def funkcje(sondy: list[dict]) -> str:
    return FUNKCJE_SOND.format(polozenia=" ".join("(" + " ".join(repr(float(v)) for v in s["xyz_m"]) + ")" for s in sondy))


# ---------------------------------------------------------------- odczyt sond
def czytaj_sondy(case: Path) -> dict:
    """postProcessing/sondy/0/{p,U}: położenia z nagłówka (# Probe i (x y z)), czas, p [n×k], U [n×k×3]."""
    d = Path(case) / SONDY_DIR
    wy = {}
    for pole, wektor in (("p", False), ("U", True)):
        f = d / pole
        if not f.exists():
            raise FalaError("E_OKNO", f"brak pliku sond {SONDY_DIR}/{pole}")
        poz, t, v = [], [], []
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"#\s*Probe\s+(\d+)\s*\(([^)]*)\)", ln)
            if m:
                poz.append([float(a) for a in m.group(2).split()])
                continue
            if ln.startswith("#") or not ln.strip():
                continue
            a = ln.replace("(", " ").replace(")", " ").split()
            t.append(float(a[0]))
            v.append([float(x) for x in a[1:]])
        k = len(poz)
        n_kol = 3 * k if wektor else k
        if k == 0 or any(len(r) != n_kol for r in v):
            raise FalaError("E_SONDY", f"{pole}: {k} położeń w nagłówku, wiersze z {sorted({len(r) for r in v})} wartościami")
        arr = np.asarray(v, float).reshape(len(v), k, 3) if wektor else np.asarray(v, float).reshape(len(v), k)
        wy[pole] = {"t": np.asarray(t, float), "polozenia": np.asarray(poz, float), "v": arr}
    if wy["p"]["polozenia"].shape != wy["U"]["polozenia"].shape or not np.array_equal(wy["p"]["t"], wy["U"]["t"]):
        raise FalaError("E_SONDY", "pliki p i U sond mają różne położenia lub chwile")
    return {"t": wy["p"]["t"], "polozenia": wy["p"]["polozenia"], "p": wy["p"]["v"], "U": wy["U"]["v"]}


# ---------------------------------------------------------------- analiza
def dotarcie(t, dp, okno, prog: float) -> dict:
    t, dp = np.asarray(t, float), np.asarray(dp, float)
    t0, t1 = float(okno[0]), float(okno[1])
    if t.size == 0 or t[-1] < t1 - TOL_OKNA:
        raise FalaError("E_OKNO", f"seria kończy się w {t[-1] if t.size else None} s, okno do {t1} s")
    w = (t > t0) & (t <= t1 + TOL_OKNA)
    if not np.all(np.isfinite(dp[w])):
        raise FalaError("E_OKNO", "seria zawiera wartości nieskończone")
    i = int(np.argmax(dp[w]))
    pik = float(dp[w][i])
    if pik < float(prog):
        raise FalaError("E_BRAK_FALI", f"maksimum Δp {pik:.4g} Pa < próg wykrycia {prog} Pa")
    return {"t_piku_s": float(t[w][i]), "dp_piku_Pa": pik, "indeks": int(np.flatnonzero(w)[i])}


def _korelacja(t, a, b) -> float:
    """Opóźnienie b względem a z maksimum korelacji wzajemnej (informacyjnie; równy krok próbek)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = np.correlate(b - b.mean(), a - a.mean(), mode="full")
    k = int(np.argmax(c)) - (a.size - 1)
    return float(k * np.median(np.diff(t)))


def przelot(case: Path, tech: dict, gaz: dict) -> dict:
    """t_A, t_B (piki Δp sond w oknie), Δt_AB = t_B − t_A, kierunek, u_x i Δp przy pikach. Sondy z karty w kolejności A, B."""
    s = czytaj_sondy(case)
    sondy = tech["sondy"]
    if len(sondy) != 2 or s["polozenia"].shape[0] != 2:
        raise FalaError("E_SONDY", f"oczekiwano 2 sond, karta {len(sondy)}, plik {s['polozenia'].shape[0]}")
    p0 = float(gaz["initial_p_abs_Pa"])
    okno = tech["okno_s"]
    wy = {"p0_Pa": p0, "typ_cisnienia": "przyrost względem stanu niezaburzonego p₀ (wartość komórki sondy CFD)", "sondy": {}}
    for j, sd in enumerate(sondy):
        dp = s["p"][:, j] - p0
        d = dotarcie(s["t"], dp, okno, float(tech["prog_detekcji_Pa"]))
        wy["sondy"][sd["sensor_id"]] = {"xyz_m": s["polozenia"][j].tolist(), "t_piku_s": d["t_piku_s"], "dp_piku_Pa": d["dp_piku_Pa"],
                                        "ux_przy_piku_m_s": float(s["U"][d["indeks"], j, 0])}
    a, b = (wy["sondy"][sd["sensor_id"]] for sd in sondy)
    dtab = b["t_piku_s"] - a["t_piku_s"]
    w = (s["t"] > float(okno[0])) & (s["t"] <= float(okno[1]) + TOL_OKNA)
    wy.update({"dt_AB_s": dtab, "kierunek": "+x" if dtab > 0 else ("-x" if dtab < 0 else "nieokreślony"),
               "L_sond_m": float(s["polozenia"][1, 0] - s["polozenia"][0, 0]),
               "dt_korelacja_s": _korelacja(s["t"][w], s["p"][w, 0], s["p"][w, 1]), "n_probek": int(w.sum()), "okno_s": list(okno)})
    return wy


def komorka_sondy(case: Path, xyz) -> dict:
    """Komórka, której środek leży najbliżej punktu sondy (0/Cx, Cy, Cz), i odległość."""
    C = np.column_stack([oss.read_foam_scalar_field(Path(case) / "0" / f"C{k}") for k in "xyz"])
    d = np.linalg.norm(C - np.asarray(xyz, float), axis=1)
    i = int(np.argmin(d))
    return {"komorka": i, "odleglosc_m": float(d[i]), "srodek_m": C[i].tolist()}

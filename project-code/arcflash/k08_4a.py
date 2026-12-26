"""K08.4a (P11a): niedobicia energii w CFD przy kontraście gaz gorący/zimny — formalizacja TECH zmiany konfiguracji B → B′
(spec. raporty/K08_4a_specyfikacja.md). B′ = B (K06.8, schematy C005) + `div(phi,e) Gauss upwind` (wada W1: ogranicznik NVD/TVD
na czworościanach, r = 0,5) + `interpolate(rho) upwind phi` (wada W2: liniowa gęstość ściany w phiv i phiHbyA) — kandydat K2 (§6).

Przebieg (§8): E3 B′ pełny (A1–A4, C), E3 B do 0,01 s (D — detektor wady), Li E1/E2 B′ na kopiach przypadków zamrożonych wobec
zapisanych serii S5 (B1, B2, C), przypadki błędne (§9) bez startu solvera, wykres. Funkcje analizy działają na plikach przypadku
(testy i mutacje kodu oceniają nimi zapisany przebieg).
Uruchomienie:  python -X utf8 -m arcflash.k08_4a --tryb cfd|krotki [--runs runs]   (krotki: wszystkie biegi do 0,01 s — tylko próby kodu)
Moduł nie czyta rys. 2 ani PDF S07 (panel ΔPRE), wzorców (tests/, technical-oracles.json) ani wyników oceny.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import datetime as dt
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np

from . import cfd, k08_1, luk
from . import k06_7 as k7
from . import kalibracja_cfd as KC
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K08_4a_specyfikacja.md"
ZMIANA_DIV = {"div(phi,e)": "Gauss upwind"}                 # W1 (spec. §2.2, §6 K2)
ZMIANA_INTERP = {"interpolate(rho)": "upwind phi"}          # W2
INTERP_BAZA = "interpolationSchemes { default linear; }"
DELTA_K = 1.0            # δ kryteriów C i D (spec. §5)
T_D = 0.01               # okno detektora D [s]
LIMIT_RE, LIMIT_RM, LIMIT_LI = 0.02, 0.005, 0.01
PROG_MASKI_RE = 0.1      # rₑ oceniane dla Δp_0D > 10% Δp_0D końca
TOL_S5 = 1e-6            # kolumna S5: max |p − p₀ − seria| [Pa]
T_KONIEC_E3, N_KROKOW_E3 = 0.1401, 14010
CFD_REL = "inputs/przypadki/TANAKA-E3-CFD/case.json"
E3_REL = "inputs/przypadki/TANAKA-E3/karta.json"
D0_REL = "inputs/przypadki/TANAKA-E3-0D/case.json"
REK_CSV = "runs/K08.3d-20261214T103458-fac60042/wejscie_P11/P_TANAKA-E3.csv"
REK_JSON = "runs/K08.3d-20261214T103458-fac60042/wejscie_P11/P_TANAKA-E3.json"   # opis rekordu (luk.replay czyta obok CSV)
LI = {"E1": f"{k08_1.C005_REL}", "E2": "runs/K08.1-20261213T225537-035d5a14/E2"}   # katalogi z cfd/bieg/case i seria_S5.csv
PLIKI_LI = ("system", "constant", "0")


class K084aError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _wjson(p: Path, o) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(o, indent=2, ensure_ascii=False, default=KC._json) + "\n")


# ======================= konfiguracja B → B′ (spec. §7) =======================
def schematy_B() -> dict:
    """Schematy konfiguracji B = schematy karty Li E2 (C005, jak kontrola E_KONFIG etapu P)."""
    return dict(_json(ROOT / k08_1.E2_CFD_REL)["cfd"]["schematy"])


def kontrola_karty(kc: dict) -> dict:
    """Karta CFD E3: schematy = B ⊕ ZMIANA_DIV i interpolacja = ZMIANA_INTERP (inaczej E_KONFIG)."""
    sch, interp = dict(kc["cfd"]["schematy"]), dict(kc["cfd"].get("interpolacja", {}))
    ocz = {**schematy_B(), **ZMIANA_DIV}
    if sch != ocz or interp != ZMIANA_INTERP:
        raise K084aError("E_KONFIG", f"schematy {sch}, interpolacja {interp} ≠ B′ ({ocz}, {ZMIANA_INTERP})")
    return {"schematy": sch, "interpolacja": interp}


def karta_B(kc: dict) -> dict:
    """Kopia karty ze schematami B i bez interpolacji (kontrola D)."""
    k = copy.deepcopy(kc)
    k["cfd"]["schematy"] = schematy_B()
    k["cfd"].pop("interpolacja", None)
    return k


def zastosuj_interpolacje(case: Path, wpisy: dict) -> dict:
    """Dopisuje wpisy do bloku `interpolationSchemes { default linear; }` w system/fvSchemes (blok dokładnie raz, wpis nieobecny;
    inaczej E_SCHEMATY). Puste `wpisy` → bez zmian."""
    if not wpisy:
        return {}
    f = Path(case) / "system" / "fvSchemes"
    s = f.read_text(encoding="utf-8")
    for k in wpisy:
        if re.search(rf"{re.escape(k)}\s", s):
            raise K084aError("E_SCHEMATY", f"fvSchemes: wpis {k!r} już istnieje")
    if s.count(INTERP_BAZA) != 1:
        raise K084aError("E_SCHEMATY", f"fvSchemes: blok {INTERP_BAZA!r} występuje {s.count(INTERP_BAZA)} razy")
    s = s.replace(INTERP_BAZA, "interpolationSchemes { default linear; " + " ".join(f"{k} {v};" for k, v in wpisy.items()) + " }")
    f.write_text(s, encoding="utf-8", newline="\n")
    return dict(wpisy)


def skroc_bieg(case: Path, t_kon: float) -> None:
    """endTime → t_kon (wiersz `endTime` dokładnie raz)."""
    f = Path(case) / "system" / "controlDict"
    s = f.read_text(encoding="utf-8")
    s2, n = re.subn(r"^endTime(\s+)[^;\n]*;", lambda m: f"endTime{m.group(1)}{t_kon!r};", s, flags=re.M)
    if n != 1:
        raise K084aError("E_KONFIG", f"controlDict: endTime {n} razy")
    f.write_text(s2, encoding="utf-8", newline="\n")


# ======================= analiza z plików przypadku (spec. §4) =======================
def seria(case: Path, nazwa: str) -> tuple[np.ndarray, str]:
    """Seria volFieldValue `postProcessing/<nazwa>/<czas>/volFieldValue.dat` (kolejne katalogi startu); czas ściśle rosnący."""
    pliki = sorted((Path(case) / "postProcessing" / nazwa).glob("*/volFieldValue.dat"), key=lambda q: float(q.parent.name))
    rows, nagl = [], ""
    for q in pliki:
        for ln in q.read_text(encoding="utf-8").splitlines():
            if ln.startswith("#"):
                nagl += ln + "\n"
            elif ln.strip():
                rows.append([float(x) for x in ln.split()])
    a = np.array(rows)
    if a.ndim != 2 or a.shape[0] < 2 or not np.all(np.diff(a[:, 0]) > 0):
        raise K084aError("E_SERIA", f"{case}/{nazwa}: seria pusta lub czas nie rośnie ściśle")
    return a, nagl


def gaz(case: Path) -> dict:
    """T₀, p₀ (0/T, 0/p), R = R_u solvera / molWeight, c_p, κ = R/c_p, γ."""
    s = (Path(case) / "constant" / "thermophysicalProperties").read_text(encoding="utf-8")
    mw = float(re.search(r"molWeight\s+([0-9.eE+\-]+)", s).group(1))
    cp = float(re.search(r"Cp\s+([0-9.eE+\-]+)", s).group(1))
    jed = lambda n: float(re.search(r"internalField\s+uniform\s+([0-9.eE+\-]+)", (Path(case) / "0" / n).read_text(encoding="utf-8")).group(1))
    R = cfd.RU_SOLVERA / mw
    return {"T0_K": jed("T"), "p0_Pa": jed("p"), "R": R, "cp": cp, "kappa": R / cp, "gamma": cp / (cp - R)}


def wskaznik_izentropowy(case: Path, t_do: float | None = None) -> dict:
    """ΔT_viol(t) = T_min − T₀(p_min/p₀)^κ z serii `minim` (spec. §2.1); minimum po krokach (do t_do, jeśli podane)."""
    g = gaz(case)
    a, _ = seria(case, "minim")
    t, p, T = a[:, 0], a[:, 1], a[:, 2]
    w = np.ones_like(t, bool) if t_do is None else t <= t_do + 1e-12
    Tis = g["T0_K"] * (p / g["p0_Pa"]) ** g["kappa"]
    dv = (T - Tis)[w]
    i = int(np.argmin(dv))
    return {"dT_viol_min_K": float(dv[i]), "t_s": float(t[w][i]), "T_min_przy_K": float(T[w][i]), "T_is_przy_K": float(Tis[w][i]),
            "T_min_K": float(T[w].min()), "p_min_Pa": float(p[w].min()), "n": int(w.sum()), "t_koniec_s": float(t[w][-1]),
            "kappa": g["kappa"], "T0_K": g["T0_K"], "p0_Pa": g["p0_Pa"]}


def energia_rekordu(csv: Path) -> tuple[np.ndarray, np.ndarray]:
    a = np.genfromtxt(csv, delimiter=",", names=True)
    t, P = a[a.dtype.names[0]], a[a.dtype.names[1]]
    return t, np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t))])


def bilans_energii(case: Path, t_rek, E_rek, kp: float) -> dict:
    """rₑ(t) = (p̄ − p_0D)/(p_0D − p₀), p_0D = p₀ + (γ − 1)·kₚ·E(t)/V; max |rₑ| dla Δp_0D > 10% Δp_0D końca (T08)."""
    g = gaz(case)
    a, nagl = seria(case, "srednie")
    V = float(re.search(r"Volume\s*:\s*([0-9.eE+\-]+)", nagl).group(1))
    t, pbar = a[:, 0], a[:, 1]
    dp0d = (g["gamma"] - 1.0) * kp * np.interp(t, t_rek, E_rek) / V
    re_t = (pbar - g["p0_Pa"] - dp0d) / np.where(dp0d > 0, dp0d, np.nan)
    m = dp0d > PROG_MASKI_RE * dp0d[-1]
    i = int(np.nanargmax(np.abs(np.where(m, re_t, np.nan))))
    return {"r_e_max_abs": float(abs(re_t[i])), "t_s": float(t[i]), "r_e_koniec": float(re_t[-1]), "V_m3": V, "kp": kp,
            "p_sr_koniec_Pa": float(pbar[-1]), "dp_0D_koniec_Pa": float(dp0d[-1]), "n_ocenianych": int(m.sum())}


def bilans_masy(case: Path) -> dict:
    a, _ = seria(case, "masa")
    rm = a[:, 1] / a[0, 1] - 1.0
    i = int(np.argmax(np.abs(rm)))
    return {"r_m_max_abs": float(abs(rm[i])), "t_s": float(a[i, 0]), "m_poczatek_kg": float(a[0, 1]), "m_koniec_kg": float(a[-1, 1])}


def koniec_biegu(case: Path) -> dict:
    log = (Path(case) / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    czasy = re.findall(r"^Time = ([0-9.eE+\-]+)\s*$", log, flags=re.M)
    return {"End": bool(re.search(r"^End\s*$", log, re.M)), "n_krokow": len(czasy), "t_ostatni_s": float(czasy[-1]) if czasy else None,
            "blad": re.findall(r"(Negative initial temperature[^\n]*|FOAM FATAL[^\n]*)", log)[:1]}


def sondy_p(plik: Path) -> tuple[np.ndarray, np.ndarray]:
    a = np.loadtxt(plik, comments="#")
    return a[:, 0], a[:, 1:]


def seria_S5(csv: Path) -> tuple[np.ndarray, np.ndarray]:
    s = np.genfromtxt(csv, delimiter=",", names=True)
    return np.asarray(s["t_s"], float), np.asarray(s["dp_Pa"], float)


def metryki_li(ts, m) -> dict:
    tt, mm = np.r_[0.0, ts], np.r_[0.0, m]
    return {"pik_Pa": float(np.max(m)), "impuls_Pa_s": float(np.sum(np.diff(tt) * (mm[1:] + mm[:-1]) / 2.0))}


def porownaj_li(sondy_B: Path, seria_B: Path, sondy_K: Path, p0: float) -> dict:
    """Kolumna S5 = kolumna sond B, której p − p₀ odtwarza seria_S5.csv (≤ TOL_S5, inaczej E_SONDA); metryki B i K* na czasach
    serii B pokrytych biegiem K* (krótki bieg → okno krótsze); Δ względne, NRMSE = RMS(Δ)/(max − min) serii B."""
    ts, ms = seria_S5(seria_B)
    t0, P = sondy_p(sondy_B)
    t1, Q = sondy_p(sondy_K)
    w = ts <= t1[-1] + 1e-12
    ts, ms = ts[w], ms[w]
    i0 = np.searchsorted(np.round(t0, 9), np.round(ts, 9))
    i1 = np.searchsorted(np.round(t1, 9), np.round(ts, 9))
    if not (np.allclose(t0[np.minimum(i0, t0.size - 1)], ts, atol=1e-12, rtol=0)
            and np.allclose(t1[np.minimum(i1, t1.size - 1)], ts, atol=1e-12, rtol=0)):
        raise K084aError("E_SERIA", "czasy sond ≠ czasy serii S5")
    bl = [float(np.max(np.abs(P[i0, j] - p0 - ms))) for j in range(P.shape[1])]
    j = int(np.argmin(bl))
    if bl[j] > TOL_S5:
        raise K084aError("E_SONDA", f"żadna kolumna sond nie odtwarza seria_S5.csv (min {bl[j]:.3e} Pa)")
    mk = Q[i1, j] - p0
    a, b = metryki_li(ts, ms), metryki_li(ts, mk)
    return {"kolumna_S5": j, "blad_kolumny_Pa": bl[j], "n_probek": int(ts.size), "t_do_s": float(ts[-1]), "B": a, "K": b,
            "dpik_wzgl": (b["pik_Pa"] - a["pik_Pa"]) / a["pik_Pa"], "dimpuls_wzgl": (b["impuls_Pa_s"] - a["impuls_Pa_s"]) / a["impuls_Pa_s"],
            "NRMSE": float(np.sqrt(np.mean((mk - ms) ** 2)) / (ms.max() - ms.min())), "_t": ts, "_B": ms, "_K": mk}


# ======================= przypadki (spec. §8) =======================
def przypadek_E3(d: Path, kc: dict, k0: dict, ke3: dict, rek_csv: Path, t_kon: float | None) -> dict:
    """Ścieżka etapu P (k08_4p.przygotuj: siatka, strefa, źródło kₚ·P(t), system, schematy karty, interpolacja karty, sondy)."""
    from . import k08_4p
    geo = k08_4p.geometria(ke3)
    sl = k08_4p.sondy_lista(kc, geo)
    rm = k0["source"]["rekord_M07"]
    m07 = luk.replay(rek_csv, rm["port"], (float(rm["okno_s"][0]), float(rm["okno_s"][1])))
    (d / "cfd").mkdir(parents=True)
    luk.zapisz(m07, d / "cfd", "TANAKA-E3")
    pb = k08_4p.przygotuj(d, kc, k0, geo, m07, sl, d / "siatki")
    if t_kon is not None:
        skroc_bieg(pb["case"], t_kon)
    return {"case": pb["case"], "n": pb["n"], "kontrola_siatki": pb["kontrola_siatki"]["status"], "schematy": pb["schematy"],
            "fvSchemes": (pb["case"] / "system" / "fvSchemes").read_text(encoding="utf-8")}


def przypadek_li(d: Path, zrodlo: Path, t_kon: float | None) -> dict:
    """Kopia system/, constant/, 0/ przypadku zamrożonego; zmiana wyłącznie wpisów B → B′ (k06_7._schematy + interpolacja)."""
    case = d / "case"
    case.mkdir(parents=True)
    for k in PLIKI_LI:
        shutil.copytree(zrodlo / k, case / k)
    k7._schematy(case, ZMIANA_DIV)
    zastosuj_interpolacje(case, ZMIANA_INTERP)
    if t_kon is not None:
        skroc_bieg(case, t_kon)
    return {"case": case}


def _bieg(case: Path) -> dict:
    w = cfd.uruchom_wsl(case, f"K084a_{os.getpid()}_{uuid.uuid4().hex[:8]}")
    return {k: w.get(k) for k in ("polecenie", "kod", "czas_s", "zakonczony", "n_krokow", "katalog_biegu")}


# ======================= przypadki błędne (spec. §9) =======================
def _proba(fn) -> dict:
    try:
        fn()
        return {"status": "BRAK_ODMOWY", "kod": None}
    except (K084aError, k7.K067Error) as e:
        return {"status": "ODMOWA", "kod": getattr(e, "kod", None), "opis": str(e)}


def przypadki_bledne(out: Path, case_E3: Path, case_B: Path, li_wej: dict, kc: dict) -> dict:
    """X1 blok interpolationSchemes w innym zapisie (fvSchemes B, wpis nieobecny); X2 wpis obecny (fvSchemes B′); X3 czas serii
    minim niemonotoniczny; X4 seria S5 + 1 Pa; X5 karta z dodatkowo zmienionym div(phi,U). Bez startu solvera."""
    d = out / "bledne"
    d.mkdir()
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    X = {}
    c1 = d / "X1" / "system"
    c1.mkdir(parents=True)
    fB = (case_B / "system" / "fvSchemes").read_text(encoding="utf-8")
    if fB.count(INTERP_BAZA) != 1:
        raise K084aError("E_KONFIG", "fvSchemes kontroli B bez bloku interpolationSchemes w zapisie szablonu")
    (c1 / "fvSchemes").write_text(fB.replace(INTERP_BAZA, "interpolationSchemes\n{\n    default linear;\n}"), encoding="utf-8", newline="\n")
    X["X1"] = _proba(lambda: zastosuj_interpolacje(d / "X1", ZMIANA_INTERP))
    c2 = d / "X2" / "system"
    c2.mkdir(parents=True)
    shutil.copyfile(case_E3 / "system" / "fvSchemes", c2 / "fvSchemes")
    X["X2"] = _proba(lambda: zastosuj_interpolacje(d / "X2", ZMIANA_INTERP))
    c3 = d / "X3"
    shutil.copytree(case_E3 / "constant", c3 / "constant", ignore=shutil.ignore_patterns("polyMesh"))
    shutil.copytree(case_E3 / "0", c3 / "0", ignore=shutil.ignore_patterns("V", "C", "Cx", "Cy", "Cz"))
    src = next((case_E3 / "postProcessing" / "minim").glob("*/volFieldValue.dat"))
    L = src.read_text(encoding="utf-8").splitlines()
    k = [i for i, x in enumerate(L) if x.strip() and not x.startswith("#")]
    L[k[1]], L[k[2]] = L[k[2]], L[k[1]]
    (c3 / "postProcessing" / "minim" / "0").mkdir(parents=True)
    (c3 / "postProcessing" / "minim" / "0" / "volFieldValue.dat").write_text("\n".join(L[:k[50]]) + "\n", encoding="utf-8", newline="\n")
    X["X3"] = _proba(lambda: wskaznik_izentropowy(c3))
    s5 = d / "X4_seria_S5.csv"
    rows = li_wej["E1"]["seria"].read_text(encoding="utf-8").splitlines()
    s5.write_text("\n".join([rows[0]] + [f"{a},{float(b) + 1.0!r}" for a, b in (r.split(",") for r in rows[1:] if r.strip())]) + "\n",
                  encoding="utf-8", newline="\n")
    X["X4"] = _proba(lambda: porownaj_li(li_wej["E1"]["sondy"], s5, li_wej["E1"]["sondy"], 101325.0))
    kx = copy.deepcopy(kc)
    kx["cfd"]["schematy"]["div(phi,U)"] = "Gauss upwind"
    X["X5"] = _proba(lambda: kontrola_karty(kx))
    X["starty_solvera"] = len(cfd.WYWOLANIA_SOLVERA) - n0
    ocz = {"X1": "E_SCHEMATY", "X2": "E_SCHEMATY", "X3": "E_SERIA", "X4": "E_SONDA", "X5": "E_KONFIG"}
    ok = {x: X[x].get("kod") == v for x, v in ocz.items()}
    return {"przypadki": X, "oczekiwane": ocz, "zgodne": ok, "status": _status(all(ok.values()) and X["starty_solvera"] == 0)}


# ======================= przebieg =======================
def _przebieg(out: Path, res: dict, tryb: str) -> None:
    K = res["kryteria"]
    kat = out / "wejscia"
    kat.mkdir()
    przed = {rel: sha256_file(ROOT / rel) for rel in (CFD_REL, E3_REL, D0_REL, REK_CSV, REK_JSON, SPEC_REL, k08_1.E2_CFD_REL)}
    for nm, rel in (("case_CFD.json", CFD_REL), ("karta_E3.json", E3_REL), ("case_0D.json", D0_REL), ("P_TANAKA-E3.csv", REK_CSV),
                    ("P_TANAKA-E3.json", REK_JSON)):
        shutil.copyfile(ROOT / rel, kat / nm)
    li_wej = {}
    for s, rel in LI.items():
        zd = kat / f"li_{s}"
        for k in PLIKI_LI:
            shutil.copytree(ROOT / rel / "cfd" / "bieg" / "case" / k, zd / "case" / k)
        shutil.copyfile(ROOT / rel / "seria_S5.csv", zd / "seria_S5.csv")
        shutil.copyfile(ROOT / rel / "cfd" / "bieg" / "case" / "postProcessing" / "sondy" / "0" / "p", zd / "sondy_p")
        shutil.copytree(ROOT / rel / "cfd" / "bieg" / "case" / "postProcessing" / "minim", zd / "case" / "postProcessing" / "minim")
        li_wej[s] = {"case": zd / "case", "seria": zd / "seria_S5.csv", "sondy": zd / "sondy_p"}
    kc, k0, ke3 = _json(kat / "case_CFD.json"), _json(kat / "case_0D.json"), _json(kat / "karta_E3.json")
    res["konfiguracja"] = {"B": schematy_B(), "B_prim": kontrola_karty(kc), "zmiana": {**ZMIANA_DIV, **ZMIANA_INTERP}}
    if k0["source"]["rekord_M07"]["sha256_csv"] != sha256_file(kat / "P_TANAKA-E3.csv"):
        raise K084aError("E_WEJSCIE", "P_TANAKA-E3.csv ≠ sha256_csv karty 0D")
    krot = tryb == "krotki"
    pE = przypadek_E3(out / "E3_Bprim", kc, k0, ke3, kat / "P_TANAKA-E3.csv", T_D if krot else None)
    pB = przypadek_E3(out / "E3_B", karta_B(kc), k0, ke3, kat / "P_TANAKA-E3.csv", T_D)
    pL = {s: przypadek_li(out / f"Li_{s}", li_wej[s]["case"], T_D if krot else None) for s in LI}
    res["przypadki"] = {"E3_Bprim": {k: v for k, v in pE.items() if k not in ("case", "fvSchemes")},
                        "E3_B": {k: v for k, v in pB.items() if k not in ("case", "fvSchemes")}}
    zadania = {"E3_Bprim": pE["case"], "E3_B": pB["case"], **{f"Li_{s}": pL[s]["case"] for s in LI}}
    n_s0 = len(cfd.WYWOLANIA_SOLVERA)
    res["biegi"] = {"start": _now()}
    with cf.ThreadPoolExecutor(max_workers=len(zadania)) as ex:
        fut = {ex.submit(_bieg, c): n for n, c in zadania.items()}
        for f in cf.as_completed(fut):
            res["biegi"][fut[f]] = f.result()
    res["biegi"].update(koniec=_now(), wywolania_solvera=len(cfd.WYWOLANIA_SOLVERA) - n_s0)
    from . import k07_2
    res["biegi"]["stan_wsl"] = k07_2.stan_wsl()
    # ---- E3 B′: A1–A4, C ----
    cE, cB = pE["case"], pB["case"]
    kb = koniec_biegu(cE)
    t_rek, E_rek = energia_rekordu(kat / "P_TANAKA-E3.csv")
    kp = float(k0["source"]["kp"])
    n_ocz = round((T_D if krot else T_KONIEC_E3) / 1e-5)
    K["A1"] = {**kb, "kod": res["biegi"]["E3_Bprim"]["kod"], "n_oczekiwane": n_ocz,
               "status": _status(kb["End"] and res["biegi"]["E3_Bprim"]["kod"] == 0 and kb["n_krokow"] == n_ocz)}
    wE = wskaznik_izentropowy(cE)
    K["A2"] = {"T_min_K": wE["T_min_K"], "prog_K": 0.5 * wE["T0_K"], "status": _status(wE["T_min_K"] >= 0.5 * wE["T0_K"])}
    be = bilans_energii(cE, t_rek, E_rek, kp)
    K["A3"] = {**be, "limit": LIMIT_RE, "status": _status(be["r_e_max_abs"] <= LIMIT_RE)}
    bm = bilans_masy(cE)
    K["A4"] = {**bm, "limit": LIMIT_RM, "status": _status(bm["r_m_max_abs"] <= LIMIT_RM)}
    # ---- Li: B1, B2, C ----
    li = {}
    for s in LI:
        c = pL[s]["case"]
        g = gaz(c)
        por = porownaj_li(li_wej[s]["sondy"], li_wej[s]["seria"], c / "postProcessing" / "sondy" / "0" / "p", g["p0_Pa"])
        res.setdefault("_wykres", {})[f"Li_{s}"] = {k: por.pop(k) for k in ("_t", "_B", "_K")}
        li[s] = {**por, "koniec": koniec_biegu(c), "kod": res["biegi"][f"Li_{s}"]["kod"], "dT_viol": wskaznik_izentropowy(c)}
    b1 = max(abs(li["E1"]["dpik_wzgl"]), abs(li["E1"]["dimpuls_wzgl"]))
    pelne_li = all(li[s]["koniec"]["End"] and li[s]["kod"] == 0 for s in LI)
    K["B1"] = {"E1": {k: li["E1"][k] for k in ("dpik_wzgl", "dimpuls_wzgl", "NRMSE", "t_do_s")}, "max_abs": b1, "limit": LIMIT_LI,
               "kp_CAL_bez_zmian": b1 <= LIMIT_LI, "status": _status(pelne_li and b1 <= LIMIT_LI)}
    K["B2"] = {"E2": {k: li["E2"][k] for k in ("dpik_wzgl", "dimpuls_wzgl", "NRMSE", "t_do_s")},
               "skladnik_U95_schemat": {"pik_Pa": abs(li["E1"]["dpik_wzgl"]), "impuls_Pa_s": abs(li["E1"]["dimpuls_wzgl"]),
                                        "krzywa": li["E1"]["NRMSE"],
                                        "definicja": "względne Li E1 B′ wobec B (C005), okno serii S5; krzywa = ρ jak k06_8.przesuniecie; "
                                                     "rozkład U(−c; c) jak h, Δt, strefa (spec. K08.4a v1.1 §7)"},
               "status": "OBSERWACJA"}
    c_war = {"E3_Bprim": wE["dT_viol_min_K"], "Li_E1": li["E1"]["dT_viol"]["dT_viol_min_K"], "Li_E2": li["E2"]["dT_viol"]["dT_viol_min_K"]}
    K["C"] = {"dT_viol_min_K": c_war, "delta_K": DELTA_K, "E3_Bprim_szczegoly": wE,
              "status": _status(all(v >= -DELTA_K for v in c_war.values()))}
    wB = wskaznik_izentropowy(cB)
    wE_D = wskaznik_izentropowy(cE, T_D)
    kbB = koniec_biegu(cB)
    K["D"] = {"E3_B": wB, "E3_Bprim_okno": wE_D, "koniec_B": kbB, "delta_K": DELTA_K,
              "status": _status(kbB["End"] and abs(wB["t_koniec_s"] - T_D) < 1e-9 and wB["dT_viol_min_K"] < -DELTA_K
                                and wE_D["dT_viol_min_K"] >= -DELTA_K)}
    res["li"] = li
    res["li_B_dT_viol"] = {s: wskaznik_izentropowy(li_wej[s]["case"]) for s in LI}   # zapisane biegi B (dokumentacja wady)
    res["bledne"] = przypadki_bledne(out, cE, cB, li_wej, kc)
    # ---- fvSchemes: B′ = B + dokładnie wpisy zmiany ----
    fB, fE = (cB / "system" / "fvSchemes").read_text(encoding="utf-8"), (cE / "system" / "fvSchemes").read_text(encoding="utf-8")
    rozne = [(a, b) for a, b in zip(fB.splitlines(), fE.splitlines()) if a != b]
    res["fvSchemes_roznice_E3"] = rozne
    po = {rel: sha256_file(ROOT / rel) for rel in przed}
    res["wejscia"] = {"sha_przed": przed, "przed_rowne_po": przed == po,
                      "kopie": {nm: sha256_file(kat / nm) for nm in ("case_CFD.json", "karta_E3.json", "case_0D.json", "P_TANAKA-E3.csv",
                                                                      "P_TANAKA-E3.json")},
                      "li": {s: {"seria_S5": sha256_file(li_wej[s]["seria"]), "sondy_p": sha256_file(li_wej[s]["sondy"])} for s in LI}}
    res["_wykres"].update(E3=(cE, cB))


def _plot(out: Path, res: dict, w: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    cE, cB = w["E3"]
    for c, kol, et in ((cB, "#c00000", "B (zamrożona): limitedLinear e, ρ_f liniowa"), (cE, "#1f4e79", "B′: upwind e, ρ_f upwind")):
        g = gaz(c)
        a, _ = seria(c, "minim")
        ax[0].plot(a[:, 0] * 1e3, a[:, 2] - g["T0_K"] * (a[:, 1] / g["p0_Pa"]) ** g["kappa"], color=kol, lw=1.0, label=et)
    ax[0].axhline(-DELTA_K, color="k", ls="--", lw=0.8, label=f"−δ = −{DELTA_K:g} K")
    ax[0].set_xlabel("t [ms]")
    ax[0].set_ylabel("ΔT_viol = T_min − T₀(p_min/p₀)^κ [K]")
    ax[0].set_title("E3: naruszenie granicy izentropowej (C, D)", fontsize=9)
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=0.3)
    t_rek, E_rek = energia_rekordu(out / "wejscia" / "P_TANAKA-E3.csv")
    k0 = _json(out / "wejscia" / "case_0D.json")
    g = gaz(cE)
    a, nagl = seria(cE, "srednie")
    V = float(re.search(r"Volume\s*:\s*([0-9.eE+\-]+)", nagl).group(1))
    dp0d = (g["gamma"] - 1.0) * float(k0["source"]["kp"]) * np.interp(a[:, 0], t_rek, E_rek) / V
    ax[1].plot(a[:, 0] * 1e3, (a[:, 1] - g["p0_Pa"]) / 1e3, color="#1f4e79", lw=1.0, label="p̄ − p₀ (CFD B′)")
    ax[1].plot(a[:, 0] * 1e3, dp0d / 1e3, color="#7f7f7f", ls="--", lw=1.0, label="(γ − 1)·kₚ·E(t)/V (0D)")
    ax[1].set_xlabel("t [ms]")
    ax[1].set_ylabel("Δp [kPa]")
    ax[1].set_title(f"E3 B′: bilans energii T08, max |rₑ| = {res['kryteria']['A3']['r_e_max_abs']:.3%}", fontsize=9)
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    for s, kol in (("E1", "#1f4e79"), ("E2", "#548235")):
        d = w[f"Li_{s}"]
        ax[2].plot(d["_t"] * 1e3, d["_B"] / 1e3, color=kol, lw=1.6, alpha=0.45, label=f"Li {s} B (zapisana seria S5)")
        ax[2].plot(d["_t"] * 1e3, d["_K"] / 1e3, color=kol, lw=0.8, ls="--", label=f"Li {s} B′")
    ax[2].set_xlabel("t [ms]")
    ax[2].set_ylabel("Δp sondy S5 [kPa]")
    ax[2].set_title(f"Li: wpływ B → B′ (B1), max |Δ| E1 = {res['kryteria']['B1']['max_abs']:.3%}", fontsize=9)
    ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.3)
    fig.suptitle(f"K08.4a — zmiana konfiguracji CFD B → B′ ({res['tryb']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K08_4a.png", dpi=130)
    plt.close(fig)


def run(runs: Path, tryb: str, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K08.4a-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    import scipy
    res = {"run_id": run_id, "stage": "K08", "increment": "K08.4a (P11a): niedobicia energii w CFD — zmiana konfiguracji B → B′, TECH",
           "tryb": tryb, "rodzaj": "TECH (T08); Li — rodzina znana; E3 — dane wejściowe ujawnione, ΔPRE nieotwarte",
           "etykiety": ["zmiana schematu po ujawnieniu danych wejściowych E3, przed odczytem ΔPRE"],
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions() | {"scipy": scipy.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k08_4a"] + sys.argv[1:]), "kryteria": {}, "blad": None}
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res, tryb)
        except Exception as e:  # zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_kod"] = getattr(e, "kod", None)
            res["blad_slad"] = traceback.format_exc()[-3000:]
    wyk = res.pop("_wykres", None)
    pl = list(audyt)
    zakazane = [p for p in pl if p.startswith("tests/") or "technical-oracles" in p or p.startswith("inputs/S07/")
                or "rys2_karta" in p or "/kanaly/" in p]
    res["audyt_otwarc"] = {"n": len(pl), "zakazane": zakazane, "pliki": pl}
    try:
        if wyk is not None and res["blad"] is None:
            _plot(out, res, wyk)
    except Exception as e:  # brak obrazu wykrywa W6
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    sw = res.get("biegi", {}).get("stan_wsl") or {}
    K = res["kryteria"]
    K["W6"] = {"zakazane_otwarcia": zakazane, "obraz": (out / "K08_4a.png").is_file(), "stan_wsl": sw,
               "status": _status(not zakazane and (out / "K08_4a.png").is_file() and res["blad"] is None
                                 and sw.get("wpisy_arcflash_cfd") == 0 and sw.get("procesy_rhoPimpleFoam") == 0)}
    wym = ("A1", "A2", "A3", "A4", "B1", "C", "D", "W6")
    ok = (res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wym)
          and res.get("bledne", {}).get("status") == "PASS" and res.get("wejscia", {}).get("przed_rowne_po") is True)
    res["odbior"] = {"przebieg": _status(ok and tryb == "cfd"), "wymagane": list(wym) + ["bledne", "wejscia"],
                     "uwaga": None if tryb == "cfd" else "tryb krotki — tylko próby kodu, nie do odbioru"}
    res["finished"] = _now()
    _wjson(out / "results.json", res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tryb", choices=("cfd", "krotki"), required=True)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs), a.tryb)
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), "odbior": r["odbior"], "blad": r["blad"],
                      "kryteria": {k: v.get("status") for k, v in r["kryteria"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()

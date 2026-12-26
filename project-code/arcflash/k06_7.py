"""Przebieg K06.7 — T07 (+T16, T47): CFD zbiornika Li E1 zasilany mocą Replay z K03.4 (krok P6a planu v7).

Uruchomienie:  python -X utf8 -m arcflash.k06_7 [--runs runs]
Kryteria: raporty/K06_7_specyfikacja.md (K1–K13, X1–X6, O1–O4). Łańcuch: karta 0D (K04.4) + karta CFD → siatka.zbuduj_grupy
(walec o osi +x, strefa sześcienna) → cfd.importuj_nazwane → encje.opisz_polymesh → M07 luk.replay → M08 energia.rozdziel →
energia.normalizuj → cfd.przygotuj (R_u solvera) → cfd.uruchom (rhoPimpleFoam) → M10 wyniki_cfd → M14 sondy.
Kod nie czyta wzorców (tests/, technical-oracles.json). γ, R, p₀, T₀, p otoczenia, kₚ, rekord M07 i V — wyłącznie z karty 0D
(strażnik T39). Wejścia tylko do odczytu; kopie w wejscia/ ze SHA256. Krzywe Li nie są czytane ani rysowane.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from . import cfd, encje, energia, fala, luk, oss, siatka, sondy, verify
from . import wyniki_cfd as wc
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

CARD_REL = "inputs/przypadki/LI-CYL-CFD-E1/case.json"
SPEC_REL = "raporty/K06_7_specyfikacja.md"
LI2017_REL = "zrodla/karty_prob/LI2017.json"
K044 = "K04.4-20261211T141305-728d7fed"
CIS0D_REL = f"runs/{K044}/0D/cisnienia.csv"
SERIE0D_REL = f"runs/{K044}/0D/serie_gaz.csv"
SHA_CIS0D = "03a8c0751ceff706765752d353cf802204c1778d1cde582fab0b53c9acf3b7f2"     # spec. §3
SHA_SERIE0D = "9b0f7f03a7b420300b68c1db9eb00e85be1282b6159985fde144c922cfd2d0d0"   # spec. §3
ETYKIETA = "jawne, bez powiernika (D03 v3/v4)"
ETYKIETA_ZAL = "publikacja nie podaje"
LIMIT_T07 = 0.02          # Katalog T07: CFD ≤2%
LIMIT_V = 0.01            # T02 (K05.3)
LIMIT_A = 0.01            # T37 (K05.3)
TOL_STREFY = 1e-9         # V strefy = a³
TOL_SCIANY = 1e-9         # ślad sondy na ścianie [m]
TOL_SRED = 1e-9           # p̄ pól = p̄ serii (wzgl.)
TOL_CZASU = 1e-9          # dopasowanie chwil serii [s]
TOL_OKNA = 1e-12          # okno fvOptions [s]
TOL_R = 1e-9              # R solvera = R karty (wzgl.)
TOL_POZ = 1e-9            # punkt sondy = środek komórki; nagłówek probes [m]
TOL_CIS = 1e-9            # p_rise, p_gauge [Pa]
LIMIT_M = 0.005           # K06.1 C3
LIMIT_T16 = 0.01          # Katalog T16: ≤1% rozpiętości
LIMIT_T47_PA = 1.0        # Katalog T47: ±1 Pa
T_KARTY_GAZU_K = 2000.0   # O2: zakres karty gazu M05 (K05.4)
NOSNIK_PROBES = "cfd_probes"
NOSNIK_0D = "zerod_K044"
X1_SLAD = [0.4, -0.40, 0.0]
X3_SRODEK = [0.75, 0.0, 0.0]
X4_MNOZNIK = 1.01
X6_SONDA, X6_CHWILA_S = "S3", 0.03

FUNKCJE = """
functions
{{
    // K06.7: sondy ścienne (wartość komórki), średnie, masa, ekstrema — liczone przez solver w każdym kroku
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
    srednie
    {{
        type            volFieldValue;
        libs            (fieldFunctionObjects);
        fields          (p T rho);
        operation       volAverage;
        regionType      all;
        writeFields     false;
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
    maks
    {{
        type            volFieldValue;
        libs            (fieldFunctionObjects);
        fields          (p T);
        operation       max;
        regionType      all;
        writeFields     false;
        writeControl    timeStep;
        writeInterval   1;
        log             false;
    }}
    minim
    {{
        type            volFieldValue;
        libs            (fieldFunctionObjects);
        fields          (p T rho);
        operation       min;
        regionType      all;
        writeFields     false;
        writeControl    timeStep;
        writeInterval   1;
        log             false;
    }}
}}
"""


class K067Error(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _index(run_id: str) -> str | None:
    st = None
    for ln in (ROOT / "runs" / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e.get("run_id") == run_id:
                st = e.get("status")
    return st


def _rel(p: Path, out: Path) -> str:
    p = Path(p).resolve()
    try:
        return "<przebieg>/" + p.relative_to(out.resolve()).as_posix()
    except ValueError:
        return p.relative_to(ROOT).as_posix()


def _zapisz_json(path: Path, d) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(d, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    return path


def _probuj(fn, oczekiwany: str) -> dict:
    try:
        w = fn()
        rec = {"odmowa": False, "kod": None, "wynik": str(w)[:200]}
    except Exception as e:  # kod błędu z atrybutu `kod` (CzasError, SiatkaError, K067Error…); inny wyjątek zapisany osobno
        kod = getattr(e, "kod", None)
        rec = {"odmowa": True, "kod": kod or f"WYJATEK_{type(e).__name__}", "komunikat": str(e)[:400]}
    rec["oczekiwany"] = oczekiwany
    rec["zgodny"] = rec["odmowa"] and rec["kod"] == oczekiwany
    return rec


def _csv_kol(path: Path) -> tuple[list[str], np.ndarray]:
    L = Path(path).read_text(encoding="utf-8").splitlines()
    i = 1 if L[0].startswith("#") else 0
    head = L[i].split(",")
    return head, np.array([[float(x) for x in ln.split(",")] for ln in L[i + 1:] if ln.strip()])


# ======================= geometria karty =======================
def geometria(kc: dict, k0: dict) -> dict:
    """Walec domeny: położenie i oś z karty CFD, promień D/2 i długość L wyłącznie z karty 0D."""
    d = kc["domena"]
    return {"ksztalt": "walec", "srodek_podstawy_m": [float(v) for v in d["srodek_podstawy_m"]], "os": [float(v) for v in d["os"]],
            "promien_m": 0.5 * float(k0["geometria"]["diameter_m"]), "dlugosc_m": float(k0["geometria"]["length_m"])}


def _wsp_walca(geo: dict, x) -> tuple[float, float]:
    """(s, r): współrzędna osiowa od podstawy i odległość od osi."""
    p0, e = np.asarray(geo["srodek_podstawy_m"], float), np.asarray(geo["os"], float)
    v = np.asarray(x, float) - p0
    s = float(v @ e)
    return s, float(np.linalg.norm(v - s * e))


def sonda_na_scianie(slad, sciana: dict, geo: dict, tol: float = TOL_SCIANY) -> dict:
    """Ślad sondy: w zamkniętym walcu (inaczej E_SONDA_POZA_DOMENA) i na deklarowanej ścianie (inaczej E_SONDA_NIE_NA_SCIANIE).
    Ściana z płaszczyzną {os, wartosc_m} albo `reszta` = płaszcz (r = R)."""
    x = np.asarray(slad, float)
    if x.shape != (3,):
        raise K067Error("E_SONDA_POZA_DOMENA", f"ślad {slad} nie ma 3 współrzędnych")
    s, r = _wsp_walca(geo, x)
    R, L = float(geo["promien_m"]), float(geo["dlugosc_m"])
    if s < -tol or s > L + tol or r > R + tol:
        raise K067Error("E_SONDA_POZA_DOMENA", f"ślad {list(x)} m poza walcem (s = {s!r} m, r = {r!r} m; R = {R}, L = {L})")
    if sciana.get("reszta"):
        na = abs(r - R) <= tol
    else:
        pl = sciana["plaszczyzna"]
        na = abs(x["xyz".index(pl["os"])] - float(pl["wartosc_m"])) <= tol
    if not na:
        raise K067Error("E_SONDA_NIE_NA_SCIANIE", f"ślad {list(x)} m nie leży na ścianie {sciana['nazwa']!r} (s = {s!r}, r = {r!r})")
    return {"s_m": s, "r_m": r}


def strefa_box(kc: dict) -> dict:
    st = kc["strefa"]
    if st.get("ksztalt") != "szescian":
        raise K067Error("E_GEOMETRIA", f"strefa: obsługiwany sześcian, jest {st.get('ksztalt')!r}")
    a = float(st["bok_m"])
    return {"nazwa": st["nazwa"], "origin_m": [float(c) - 0.5 * a for c in st["srodek_m"]], "dims_m": [a, a, a], "V_m3": a ** 3}


def strefa_w_walcu(box: dict, geo: dict, tol: float = TOL_SCIANY) -> bool:
    """Sześcian (wypukły) w walcu ⇔ 8 narożników w walcu."""
    o, d = np.asarray(box["origin_m"], float), np.asarray(box["dims_m"], float)
    for i in range(8):
        c = o + d * np.array([(i >> k) & 1 for k in range(3)], float)
        s, r = _wsp_walca(geo, c)
        if s < -tol or s > float(geo["dlugosc_m"]) + tol or r > float(geo["promien_m"]) + tol:
            return False
    return True


def szacunek_T_strefy(t, Q, p, V_z: float, T0: float, p0: float, gamma: float) -> np.ndarray:
    """Strefa stała, jednorodnie ogrzewana przy ciśnieniu quasi-jednorodnym: T = T₀(p/p₀)^((γ−1)/γ)·exp((γ−1)/(γV_z)·∫Q̇/p dt)."""
    t, Q, p = np.asarray(t, float), np.asarray(Q, float), np.asarray(p, float)
    f = Q / p
    I = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t))])
    with np.errstate(over="ignore"):
        return T0 * (p / p0) ** ((gamma - 1.0) / gamma) * np.exp((gamma - 1.0) / (gamma * V_z) * I)


# ======================= wzorzec i odczyty =======================
def wzorzec(t_p, P, kp: float, gamma: float, V: float, T0: float, p0: float, chwile) -> dict:
    """Δp = (γ−1)·kₚ·∫₀ᵗP dt/V (trapezy po węzłach rekordu), ΔT = Δp·T₀/p₀ = kₚE/(m₀cᵥ). Chwile muszą być węzłami rekordu."""
    t_p, P = np.asarray(t_p, float), np.asarray(P, float)
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t_p))])
    idx = []
    for c in chwile:
        k = int(np.argmin(np.abs(t_p - float(c))))
        if abs(t_p[k] - float(c)) > TOL_CZASU:
            raise K067Error("E_CZAS", f"chwila {c!r} s nie jest węzłem rekordu (najbliższy {t_p[k]!r} s)")
        idx.append(k)
    Ec = E[idx]
    dp = (gamma - 1.0) * kp * Ec / V
    return {"t_s": t_p[idx], "E_J": Ec, "dp_Pa": dp, "dT_K": dp * T0 / p0, "P_W": P[idx]}


def srednie_pol(case: Path, chwile: list[str], n: int, V: np.ndarray) -> dict:
    """Odczyt M10 pól w chwilach zapisu: p̄ = Σp·V/ΣV, T̄ₘ = Σρ·T·V/Σρ·V (ważona masą — T07), T̄_V, m = Σρ·V, E_kin = Σ½ρ|U|²V."""
    wy = {}
    for c in chwile:
        t = wc.czas_chwili(case, c)
        p = wc.czytaj_pole(case, c, "p", n)["wartosci"]
        T = wc.czytaj_pole(case, c, "T", n)["wartosci"]
        rho = wc.czytaj_pole(case, c, "rho", n)["wartosci"]
        U = wc.czytaj_pole(case, c, "U", n)["wartosci"]
        m = float(np.sum(rho * V))
        wy[c] = {"t_s": t, "p_sr_Pa": float(np.sum(p * V) / np.sum(V)), "T_m_K": float(np.sum(rho * T * V) / m),
                 "T_V_K": float(np.sum(T * V) / np.sum(V)), "m_kg": m, "E_kin_J": float(np.sum(0.5 * rho * np.sum(U * U, axis=1) * V)),
                 "p_min_Pa": float(p.min()), "p_max_Pa": float(p.max()), "T_max_K": float(T.max()), "T_min_K": float(T.min()),
                 "udzial_masy_T_ponad_karte": float(np.sum((rho * V)[T > T_KARTY_GAZU_K]) / m)}
    return wy


def seria(case: Path, nazwa: str) -> dict:
    return wc.czytaj_postprocessing(Path(case) / "postProcessing" / nazwa / "0" / "volFieldValue.dat")


def wiersz_serii(t_ser: np.ndarray, t: float) -> int:
    k = int(np.argmin(np.abs(t_ser - t)))
    if abs(t_ser[k] - t) > TOL_CZASU:
        raise K067Error("E_CZAS", f"brak wiersza serii dla t = {t!r} s (najbliższy {t_ser[k]!r} s)")
    return k


def okno_zrodla(fvoptions: Path, t_k: float, dt_s: float) -> dict:
    """Okno fvOptions: timeStart 0, duration = t_k + ½Δt, ostatni węzeł tablicy = t_k (tablica nie przedłuża mocy poza rekord)."""
    fo = verify.czytaj_fvoptions(fvoptions)
    t_tab = [t for t, _ in fo["tablica"]]
    ok_start = fo["timeStart"] is not None and abs(fo["timeStart"]) <= TOL_OKNA
    ok_dur = fo["duration"] is not None and abs(fo["duration"] - (t_k + 0.5 * dt_s)) <= TOL_OKNA
    ok_tab = bool(t_tab) and abs(t_tab[-1] - t_k) <= TOL_OKNA and abs(t_tab[0]) <= TOL_OKNA
    return {"timeStart_s": fo["timeStart"], "duration_s": fo["duration"], "oczekiwane_duration_s": t_k + 0.5 * dt_s,
            "pierwszy_wezel_s": t_tab[0] if t_tab else None, "ostatni_wezel_s": t_tab[-1] if t_tab else None, "n_wezlow": len(t_tab),
            "ok": bool(ok_start and ok_dur and ok_tab)}


def czas_biegu(log: Path) -> dict:
    s = Path(log).read_text(encoding="utf-8", errors="replace") if Path(log).exists() else ""
    m = re.findall(r"ExecutionTime\s*=\s*([0-9.eE+\-]+)\s*s\s+ClockTime\s*=\s*([0-9.eE+\-]+)\s*s", s)
    return {"ExecutionTime_s": float(m[-1][0]) if m else None, "ClockTime_s": float(m[-1][1]) if m else None}


# ======================= sondy ścienne =======================
def sondy_scienne(case: Path, kc: dict, n: int) -> list[dict]:
    """Umieszczenie `przyscienne_wlasciciel`: ściana brzegowa deklarowanego patcha o najbliższym środku → komórka właściciela →
    punkt sondy = środek komórki (0/C)."""
    pm = encje.czytaj_polymesh(case)
    C = sondy.srodki_komorek(case, n)
    wy = []
    for s in kc["sondy"]["lista"]:
        b = pm["boundary"].get(s["sciana"])
        if b is None:
            raise K067Error("E_SONDY", f"{s['sensor_id']}: brak patcha {s['sciana']!r} w polyMesh")
        idx = np.arange(b["startFace"], b["startFace"] + b["nFaces"])
        _, c = encje.geometria_scian(pm["points"], [pm["faces"][i] for i in idx])
        x = np.asarray(s["slad_m"], float)
        j = int(np.argmin(np.linalg.norm(c - x, axis=1)))
        sc = int(idx[j])
        kom = int(pm["owner"][sc])
        pkt = C[kom]
        wy.append({"sensor_id": s["sensor_id"], "sciana": s["sciana"], "slad_m": x.tolist(), "sciana_nr": sc,
                   "srodek_sciany_m": c[j].tolist(), "komorka": kom, "punkt_m": [float(v) for v in pkt],
                   "d_slad_sciana_m": float(np.linalg.norm(c[j] - x)), "d_slad_punkt_m": float(np.linalg.norm(pkt - x))})
    return wy


def funkcje(punkty: list) -> str:
    return FUNKCJE.format(polozenia=" ".join("(" + " ".join(repr(float(v)) for v in p) + ")" for p in punkty))


def karta_m14(kc: dict, sc: list[dict], katalog_cfd: str, katalog_0d: str) -> dict:
    r = kc["rama"]
    return {"rama_siatki": r["id"], "ramy": {r["id"]: {"origin_m": r["origin_m"], "osie": r["osie"]}},
            "nosniki": {NOSNIK_PROBES: {"rodzaj": "openfoam_probes", "zrodlo": katalog_cfd, "pole": "p", "wielkosc": "p", "jednostka": "Pa",
                                        "typ_cisnienia": "absolutne",
                                        "opis": "OpenFOAM v2312 probes (interpolationScheme cell), sondy ścienne K06.7 (przyscienne_wlasciciel)"},
                        NOSNIK_0D: {"rodzaj": "zerod_serie", "zrodlo": katalog_0d, "plik": "serie_gaz.csv", "wielkosc": "p_abs_Pa",
                                    "jednostka": "Pa", "typ_cisnienia": "absolutne", "opis": f"M09 0D Li E1, {K044} (średnia komory)"}},
            "sondy": [{"sensor_id": s["sensor_id"], "typ_obserwacji": "wartosc_lokalna", "nosnik": NOSNIK_PROBES, "frame_id": r["id"],
                       "xyz_m": s["punkt_m"], "typ_cisnienia": "absolutne"} for s in sc]
                     + [{"sensor_id": "CH-01", "typ_obserwacji": "srednia_komory", "nosnik": NOSNIK_0D, "region": "gaz", "typ_cisnienia": "absolutne"}]}


def cisnienia_sond(rek: list[dict], p0_sond: dict, p_ot: float, zrodlo_p0: str, zrodlo_ot: str) -> list[dict]:
    """p_rise = p − p(t₀) komórki sondy z pola początkowego; p_gauge = p − p_otoczenia z karty 0D. Tylko rekordy sond ściennych z OK."""
    wy = []
    for r in rek:
        sid = r["sensor_id"]
        if sid not in p0_sond or r["flaga"] != "OK":
            continue
        v = float(r["wartosc"])
        wy.append({"sensor_id": sid, "t_s": float(r["t_s"]), "p_abs_Pa": v, "p_rise_Pa": v - p0_sond[sid], "p_gauge_Pa": v - p_ot,
                   "p0_Pa": p0_sond[sid], "p_otoczenia_Pa": p_ot,
                   "odniesienie_rise": f"p(t₀) komórki sondy z {zrodlo_p0} = {p0_sond[sid]!r} Pa",
                   "odniesienie_gauge": f"p_otoczenia z {zrodlo_ot} = {p_ot!r} Pa"})
    return wy


# ======================= wejścia (K1) =======================
def wejscia(out: Path, kc: dict, k0: dict) -> tuple[dict, dict]:
    rm, ob, geo = k0["source"]["rekord_M07"], k0["objetosc"]["zrodlo"], k0["geometria"]["zrodlo"]
    src = {"case_CFD.json": (CARD_REL, None), "case_0D.json": (kc["karta_0D"]["plik"], kc["karta_0D"]["sha256"]),
           "P_LI-E1.csv": (rm["csv"], rm["sha256_csv"]), "P_LI-E1.json": (rm["json"], rm["sha256_json"]),
           "K01_results.json": (ob["plik"], ob["sha256"]), "LI-CYL_case.json": (geo["plik"], geo["sha256"]),
           "LI2017.json": (LI2017_REL, k0["fluid"]["pochodzenie"]["nazwa"]["sha256"]),
           "cisnienia.csv": (CIS0D_REL, SHA_CIS0D), "serie_gaz.csv": (SERIE0D_REL, SHA_SERIE0D)}
    kat = out / "wejscia"
    przed, kopie, zgodnosc = {}, {}, {}
    for nazwa, (rel, sha_ocz) in src.items():
        p = ROOT / rel
        przed[rel] = sha256_file(p)
        if sha_ocz is not None:
            zgodnosc[rel] = {"oczekiwany": sha_ocz, "zrodlo": przed[rel], "zgodne": sha_ocz == przed[rel]}
        shutil.copyfile(p, kat / nazwa)
        kopie[nazwa] = sha256_file(kat / nazwa)
    po = {rel: sha256_file(ROOT / rel) for rel, _ in src.values()}
    k034 = Path(rm["csv"]).parts[1]
    idx = {k034: _index(k034), K044: _index(K044), ob["run_id"]: _index(ob["run_id"])}
    ok = (all(v["zgodne"] for v in zgodnosc.values()) and przed == po and all(kopie[n] == przed[rel] for n, (rel, _) in src.items())
          and idx[k034] == "ODEBRANY" and idx[K044] == "ODEBRANY" and idx[ob["run_id"]] == "ODEBRANY_TECH")
    K1 = {"sha_oczekiwane": zgodnosc, "kopie_sha256": kopie, "przed_rowne_po": przed == po, "index": idx,
          "karta_CFD_wskazuje_0D": kc["karta_0D"], "status": _status(ok)}
    return K1, {"przed": przed, "po": po}


# ======================= karta (K2) =======================
def kontrola_karty(kc: dict, k0: dict, licyl: dict, t_p, P, t0d, p0d) -> dict:
    geo = geometria(kc, k0)
    fl = k0["fluid"]
    kp = float(k0["source"]["kp"])
    sciany = {s["nazwa"]: s for s in kc["sciany"]}
    slady, bledy = {}, []
    for s in kc["sondy"]["lista"]:
        try:
            slady[s["sensor_id"]] = sonda_na_scianie(s["slad_m"], sciany[s["sciana"]], geo)
        except (K067Error, KeyError) as e:
            bledy.append(f"{s['sensor_id']}: {e}")
    box = strefa_box(kc)
    w_walcu = strefa_w_walcu(box, geo)
    rz = kc["strefa"]["pochodzenie"]["rozmiar"]
    if not np.array_equal(np.asarray(t0d, float), np.asarray(t_p, float)):
        raise K067Error("E_CZAS", "siatka czasu 0D K04.4 ≠ siatka rekordu M07")
    Q = kp * np.asarray(P, float)
    szac = {}
    for a in rz["boki_m"]:
        T = szacunek_T_strefy(t_p, Q, p0d, float(a) ** 3, float(fl["initial_T_K"]), float(fl["initial_p_abs_Pa"]), float(fl["gamma"]))
        szac[f"{a:g}"] = {"V_z_m3": float(a) ** 3, "T_max_K": float(np.max(T)), "T_k_K": float(T[-1])}
    spelnia = [float(a) for a in rz["boki_m"] if szac[f"{a:g}"]["T_max_K"] <= float(rz["T_max_K"])]
    a_reg = min(spelnia) if spelnia else None
    etyk = (rz.get("etykieta") == ETYKIETA_ZAL and bool(kc["sondy"].get("etykieta"))
            and all(s.get("pochodzenie") for s in kc["sondy"]["lista"]))
    nie_powtarza = not any(k in json.dumps(kc) for k in ('"gamma"', '"kp"', '"initial_p_abs_Pa"', '"V_m3"', '"diameter_m"'))
    ok = (not bledy and w_walcu and a_reg is not None and abs(a_reg - float(kc["strefa"]["bok_m"])) <= 1e-12 and etyk and nie_powtarza
          and geo["os"] == [1.0, 0.0, 0.0] and licyl["diameter_m"] == k0["geometria"]["diameter_m"]
          and licyl["length_m"] == k0["geometria"]["length_m"])
    return {"geometria": geo, "slady": slady, "bledy_sond": bledy, "strefa": box, "strefa_w_walcu": w_walcu, "szacunek_T_strefy": szac,
            "bok_z_reguly_m": a_reg, "bok_karty_m": float(kc["strefa"]["bok_m"]), "T_max_reguly_K": float(rz["T_max_K"]),
            "etykiety": etyk, "karta_CFD_bez_danych_0D": nie_powtarza,
            "z_karty_0D": {"gamma": fl["gamma"], "R_J_kgK": fl["R_J_kgK"], "p0_Pa": fl["initial_p_abs_Pa"], "T0_K": fl["initial_T_K"],
                           "p_otoczenia_Pa": k0["otoczenie"]["p_abs_Pa"], "kp": kp, "V_m3": k0["objetosc"]["V_m3"],
                           "D_m": k0["geometria"]["diameter_m"], "L_m": k0["geometria"]["length_m"]},
            "status": _status(ok)}


# ======================= siatka (K3) =======================
def siatka_i_import(out: Path, kc: dict, geo: dict, box: dict) -> dict:
    d = out / "cfd"
    spec = {"id": kc["siatka"]["id"], "h_m": float(kc["siatka"]["h_m"])}
    patche = [s["nazwa"] for s in kc["sciany"]]
    g = siatka.zbuduj_grupy(geo, spec, d / "gmsh", kc["sciany"], strefa=box)
    case = d / "case"
    imp = cfd.importuj_nazwane(g["msh"], case, patche)
    return {"gmsh": g, "case": case, "import": imp, "patche": patche, "spec": spec}


def kontrola_siatki(case: Path, kc: dict, geo: dict, box: dict, imp: dict, mapa: dict) -> dict:
    dekl = ([{"nazwa": box["nazwa"], "rodzaj": "cellZone", "wymagana": True}, {"nazwa": siatka.RESZTA, "rodzaj": "cellZone", "wymagana": True}]
            + [{"nazwa": s["nazwa"], "rodzaj": "patch", "wymagana": True, "normalna": s["normalna"]} for s in kc["sciany"]])
    opis = encje.opisz_polymesh(case, kc["case_id"], kc["siatka"]["id"], dekl, (geo["srodek_podstawy_m"], geo["os"]))
    R, L = float(geo["promien_m"]), float(geo["dlugosc_m"])
    V_an = math.pi * R * R * L
    cm = imp["checkMesh"]
    odczyty = {"suma_komorek": opis["brzeg"]["V_suma_komorek_m3"], "dywergencja_brzegu": opis["brzeg"]["V_dywergencja_m3"],
               "checkMesh_strefy": float(sum(v["V_m3"] for v in cm["strefy"].values())) if cm["strefy"] else None}
    e_V = {k: (abs(v / V_an - 1.0) if v is not None else None) for k, v in odczyty.items()}
    A_an = {s["nazwa"]: (math.pi * R * R if not s.get("reszta") else 2.0 * math.pi * R * L) for s in kc["sciany"]}
    pola = {n: {"analityczne_m2": a, "parser_m2": opis["encje"][n]["pole_m2"], "e": abs(opis["encje"][n]["pole_m2"] / a - 1.0),
                "patchIntegrate_m2": imp["patchIntegrate"][n]["pole_m2"]} for n, a in A_an.items()}
    orient = {n: {**opis["encje"][n]["orientacja"], "n_scian": opis["encje"][n]["n_scian"]} for n in A_an}
    st = cfd.strefa_po_imporcie(case, box["nazwa"], box["V_m3"])
    e_st = abs(st["V_m3"] / box["V_m3"] - 1.0)
    ok = (cm["mesh_ok"] and all(v is not None and v <= LIMIT_V for v in e_V.values()) and all(p["e"] <= LIMIT_A for p in pola.values())
          and all(o["n_zgodnych"] == o["n_scian"] and o["n_scian"] > 0 for o in orient.values()) and e_st <= TOL_STREFY
          and opis["pokrycie"]["komorki_bez_strefy"] == 0 and opis["pokrycie"]["komorki_w_wielu_strefach"] == 0)
    return {"V_an_m3": V_an, "V_odczyty_m3": odczyty, "e_V": e_V, "limit_V": LIMIT_V, "pola": pola, "limit_A": LIMIT_A,
            "orientacja": orient, "strefa": {k: v for k, v in st.items() if k != "komorki"}, "e_V_strefy": e_st, "tol_strefy": TOL_STREFY,
            "checkMesh": {k: cm[k] for k in ("mesh_ok", "n_komorek", "n_bledow_gwiazdka", "n_nieudanych", "strefy")},
            "pokrycie": opis["pokrycie"], "mesh_id": opis["mesh_id"], "gmsh_grupy": {k: {kk: v for kk, v in g.items() if kk != "encje"}
                                                                                    for k, g in mapa["grupy"].items()},
            "status": _status(ok)}


def _schematy(case: Path, schematy: dict) -> dict:
    f = case / "system" / "fvSchemes"
    s = f.read_text(encoding="utf-8")
    for k, v in schematy.items():
        wz = re.compile(rf"^(\s*){re.escape(k)}\s+[^;\n]*;", re.M)
        if len(wz.findall(s)) != 1:
            raise K067Error("E_SCHEMATY", f"fvSchemes: wpis {k!r} nie występuje dokładnie raz")
        s = wz.sub(lambda m: f"{m.group(1)}{k}      {v};", s)
    f.write_text(s, encoding="utf-8", newline="\n")
    return {k: v for k, v in schematy.items()}


# ======================= przebieg =======================
def _przebieg(out: Path, res: dict) -> None:
    kc = json.loads((ROOT / CARD_REL).read_text(encoding="utf-8"))
    k0 = json.loads((ROOT / kc["karta_0D"]["plik"]).read_text(encoding="utf-8"))
    K = res["kontrole"]
    K["K1"], sha = wejscia(out, kc, k0)
    res["wejscia_sha256"], res["wejscia_sha256_po"] = sha["przed"], sha["po"]
    kat = out / "wejscia"
    kc = json.loads((kat / "case_CFD.json").read_text(encoding="utf-8"))
    k0 = json.loads((kat / "case_0D.json").read_text(encoding="utf-8"))
    licyl = json.loads((kat / "LI-CYL_case.json").read_text(encoding="utf-8"))
    fl, rm = k0["fluid"], k0["source"]["rekord_M07"]
    g, R, p0, T0 = float(fl["gamma"]), float(fl["R_J_kgK"]), float(fl["initial_p_abs_Pa"]), float(fl["initial_T_K"])
    p_ot, kp, V = float(k0["otoczenie"]["p_abs_Pa"]), float(k0["source"]["kp"]), float(k0["objetosc"]["V_m3"])
    okno = (float(rm["okno_s"][0]), float(rm["okno_s"][1]))
    dt_s, co = float(kc["cfd"]["dt_s"]), int(kc["cfd"]["zapis_co_krokow"])
    h = float(kc["siatka"]["h_m"])

    # M07 (rekord jak K04.4) i 0D K04.4 (kopie wejść)
    d = out / "cfd"
    d.mkdir()
    m07 = luk.replay(kat / "P_LI-E1.csv", rm["port"], okno)
    luk.zapisz(m07, d, "LI-E1")
    t_p, P = np.asarray(m07["t_s"], float), np.asarray(m07["P_W"], float)
    _, raw = _csv_kol(kat / "P_LI-E1.csv")
    _, c0d = _csv_kol(kat / "cisnienia.csv")
    K["K2"] = kontrola_karty(kc, k0, licyl, t_p, P, c0d[:, 0], c0d[:, 1])
    geo, box = K["K2"]["geometria"], K["K2"]["strefa"]
    if K["K2"]["bledy_sond"] or not K["K2"]["strefa_w_walcu"]:
        raise K067Error("E_KARTA", f"karta CFD odrzucona przed siatką: {K['K2']['bledy_sond']}, strefa w walcu {K['K2']['strefa_w_walcu']}")

    # siatka i import (K3)
    si = siatka_i_import(out, kc, geo, box)
    case, imp = si["case"], si["import"]
    res["siatka"] = {"msh": _rel(si["gmsh"]["msh"], out), "case": _rel(case, out), "spec": si["spec"],
                     "import": {k: imp[k] for k in ("kod", "czas_s", "checkMesh", "patchIntegrate")}}
    if imp["kod"] != 0 or not imp["checkMesh"]["mesh_ok"]:
        res["blokada"] = {"przyczyna": f"import OpenFOAM: kod {imp['kod']}, mesh_ok {imp['checkMesh']['mesh_ok']}",
                          "warunek_odblokowania": "naprawić OpenFOAM v2312 w WSL, powtórzyć K06.7"}
        raise K067Error("E_IMPORT", res["blokada"]["przyczyna"])
    K["K3"] = kontrola_siatki(case, kc, geo, box, imp, si["gmsh"]["mapa"])
    Vc = oss.read_foam_scalar_field(case / "0" / "V")
    n = int(Vc.size)
    V_h = float(np.sum(Vc))

    # M08, przypadek, sondy, funkcje
    st = cfd.strefa_po_imporcie(case, box["nazwa"], box["V_m3"])
    rozd = energia.rozdziel(m07, kp, box["nazwa"], f"{k0['case_id']}/case.json: source.kp ({k0['source'].get('kp_pochodzenie')})")
    zr = energia.normalizuj(rozd, st)
    karta_s = {"case_id": kc["case_id"], "fluid": fl, "cfd": {"dt_s": dt_s, "zapis_co_krokow": co}}
    cfd.zapisz_system(case, karta_s, okno)
    sch = _schematy(case, kc["cfd"]["schematy"])
    sc = sondy_scienne(case, kc, n)
    cdict = case / "system" / "controlDict"
    cdict.write_text(cdict.read_text(encoding="utf-8") + funkcje([s["punkt_m"] for s in sc]), encoding="utf-8", newline="\n")
    prep = cfd.przygotuj(case, karta_s, zr, patche=si["patche"])
    R_s = cfd.RU_SOLVERA / float(prep["molWeight"])
    bieg = cfd.uruchom(case)
    cz = czas_biegu(case / "log.rhoPimpleFoam")
    res["solver"] = {k: bieg.get(k) for k in ("polecenie", "kod", "czas_s", "log_N_komorek", "log_V_m3", "zakonczony", "n_krokow")}
    if bieg["kod"] != 0 or not bieg["zakonczony"]:
        res["blokada"] = {"przyczyna": f"rhoPimpleFoam: kod {bieg['kod']}, zakończony {bieg['zakonczony']}",
                          "warunek_odblokowania": "sprawdzić log.rhoPimpleFoam, naprawić przypadek, powtórzyć K06.7"}
        raise K067Error("E_SOLVER", res["blokada"]["przyczyna"])
    n_krokow_ocz = int(round((okno[1] - okno[0]) / dt_s))

    # K4: źródło i okno
    sz = verify.suma_zrodla(case, d / "moc_LI-E1.csv", kp)
    ok_z = okno_zrodla(case / "constant" / "fvOptions", okno[1], dt_s)
    s_sr, s_m = seria(case, "srednie"), seria(case, "masa")
    t_ser = s_sr["Time"]
    K["K4"] = {"suma_zrodla": {k: sz[k] for k in ("status", "kod", "limit", "e_P", "e_E", "E_cfd_J", "E_ref_J", "strefa", "n_komorek",
                                                  "V_strefy_m3", "volumeMode", "okno_zrodla_s")},
               "okno": ok_z, "n_krokow": bieg["n_krokow"], "n_krokow_oczekiwane": n_krokow_ocz, "t_ostatni_serii_s": float(t_ser[-1]),
               "rekord_M07_rowny_surowemu": bool(np.array_equal(t_p, raw[:, 0]) and np.array_equal(P, raw[:, 1])),
               "R_solvera_J_kgK": R_s, "R_karty_J_kgK": R, "molWeight": prep["molWeight"], "Cp": prep["Cp"], "ru": cfd.RU_SOLVERA,
               "kontrola_mocy_M10": prep["kontrola_mocy"], "schematy": sch,
               "status": _status(sz["status"] == "PASS" and ok_z["ok"] and bieg["n_krokow"] == n_krokow_ocz
                                 and abs(float(t_ser[-1]) - okno[1]) <= TOL_CZASU and abs(R_s / R - 1.0) <= TOL_R
                                 and bool(np.array_equal(t_p, raw[:, 0]) and np.array_equal(P, raw[:, 1])))}

    # T07 (K5–K8)
    chw = cfd.czasy_zapisu(case)
    sp = srednie_pol(case, chw, n, Vc)
    t_ch = [sp[c]["t_s"] for c in chw] + [okno[1]]
    wz = wzorzec(t_p, P, kp, g, V, T0, p0, t_ch)
    k_ser = [wiersz_serii(t_ser, t) for t in t_ch]
    i0d = [int(np.argmin(np.abs(c0d[:, 0] - t))) for t in t_ch]
    m0_h = p0 * V_h / (R_s * T0)
    rows = []
    for j, t in enumerate(t_ch):
        ks = k_ser[j]
        p_ser = float(s_sr["volAverage(p)"][ks])
        if j < len(chw):
            c = chw[j]
            p_sr, T_m, m = sp[c]["p_sr_Pa"], sp[c]["T_m_K"], sp[c]["m_kg"]
            zrodlo = f"pola {c}"
        else:
            c, p_sr, m = None, p_ser, float(s_m["volIntegrate(rho)"][ks])
            T_m, zrodlo = p_ser * V_h / (R_s * m), "seria srednie/masa"
        dp = p_sr - p0
        dT = T_m - T0
        rows.append({"chwila": c, "t_s": t, "zrodlo": zrodlo, "dp_Pa": dp, "dp_serii_Pa": p_ser - p0, "e_pol_serii": abs(p_sr - p_ser) / p_sr,
                     "dp_wz_Pa": float(wz["dp_Pa"][j]), "e_wz": abs(dp - wz["dp_Pa"][j]) / wz["dp_Pa"][j],
                     "e_wz_Vh": abs(dp - wz["dp_Pa"][j] * V / V_h) / (wz["dp_Pa"][j] * V / V_h),
                     "dp_0D_Pa": float(c0d[i0d[j], 2]), "e_0D": abs(dp - c0d[i0d[j], 2]) / c0d[i0d[j], 2], "t_0D_s": float(c0d[i0d[j], 0]),
                     "dT_m_K": dT, "dT_wz_K": float(wz["dT_K"][j]), "e_dT": abs(dT - wz["dT_K"][j]) / wz["dT_K"][j],
                     "T_V_K": float(s_sr["volAverage(T)"][ks]), "m_kg": m, "e_m": abs(m / m0_h - 1.0),
                     "E_kin_J": sp[c]["E_kin_J"] if c else None, "E_J": float(wz["E_J"][j])})
    with open(out / "zestawienie.csv", "w", encoding="utf-8", newline="\n") as f:
        kol = list(rows[0])
        f.write(",".join(kol) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else (repr(r[k]) if not isinstance(r[k], str) else r[k]) for k in kol) + "\n")
    e5 = max(r["e_wz"] for r in rows)
    es = max(r["e_pol_serii"] for r in rows[:-1])
    K["K5"] = {"n_chwil": len(rows), "max_e_wz": e5, "chwila_max": rows[int(np.argmax([r["e_wz"] for r in rows]))]["t_s"],
               "max_e_pol_serii": es, "tol_serii": TOL_SRED, "limit": LIMIT_T07, "V_wzorca_m3": V, "V_siatki_m3": V_h,
               "dp_k_Pa": rows[-1]["dp_Pa"], "dp_k_wz_Pa": rows[-1]["dp_wz_Pa"], "e_k": rows[-1]["e_wz"],
               "status": _status(e5 <= LIMIT_T07 and es <= TOL_SRED and len(rows) == len(chw) + 1)}
    e6 = max(r["e_0D"] for r in rows)
    K["K6"] = {"max_e_0D": e6, "limit": LIMIT_T07, "zrodlo_0D": CIS0D_REL, "dp_k_0D_Pa": rows[-1]["dp_0D_Pa"],
               "rozne_chwile_0D": int(sum(abs(r["t_0D_s"] - r["t_s"]) > TOL_CZASU for r in rows)),
               "status": _status(e6 <= LIMIT_T07 and all(abs(r["t_0D_s"] - r["t_s"]) <= TOL_CZASU for r in rows))}
    e7 = max(r["e_dT"] for r in rows)
    K["K7"] = {"max_e_dT": e7, "limit": LIMIT_T07, "dT_k_K": rows[-1]["dT_m_K"], "dT_k_wz_K": rows[-1]["dT_wz_K"],
               "srednia": "ważona masą Σρ·T·V/Σρ·V (pola); w 66,28 ms p̄·V_h/(R_s·m) (seria)", "status": _status(e7 <= LIMIT_T07)}
    e_ms = float(np.max(np.abs(s_m["volIntegrate(rho)"] / m0_h - 1.0)))
    e_mp = max(r["e_m"] for r in rows)
    K["K8"] = {"m0_kg": m0_h, "max_e_seria": e_ms, "max_e_pola": e_mp, "n_krokow_serii": int(s_m["Time"].size), "limit": LIMIT_M,
               "status": _status(e_ms <= LIMIT_M and e_mp <= LIMIT_M)}

    # M14: sondy (K9, K10)
    karta = karta_m14(kc, sc, _rel(case, out), _rel(kat, out))
    _zapisz_json(out / "sondy_karta.json", karta)
    rek = sondy.rekordy(karta, {NOSNIK_PROBES: case, NOSNIK_0D: kat})
    sondy.zapisz_csv(rek, out / "sondy.csv", out.name)
    _zapisz_json(out / "sensor.json", sondy.metadane(karta, rek) | {"umieszczenie": sc})
    sd = fala.czytaj_sondy(case)
    ids = [s["sensor_id"] for s in sc]
    poz = []
    for j, s in enumerate(sc):
        bp = [r["blad_pozycji_m"] for r in rek if r["sensor_id"] == s["sensor_id"] and r.get("blad_pozycji_m") is not None]
        C = sondy.srodki_komorek(case, n)[s["komorka"]]
        poz.append({**s, "patch_zgodny": s["sciana"] == kc["sondy"]["lista"][j]["sciana"],
                    "d_punkt_srodek_m": float(np.linalg.norm(np.asarray(s["punkt_m"]) - C)),
                    "d_naglowek_m": float(np.linalg.norm(sd["polozenia"][j] - np.asarray(s["punkt_m"]))),
                    "blad_pozycji_M14_max_m": max(bp) if bp else None})
    licz = {sid: sum(1 for r in rek if r["sensor_id"] == sid and r["flaga"] == "OK") for sid in ids + ["CH-01"]}
    po_sondzie = {sid: [r for r in rek if r["sensor_id"] == sid and r["t_s"] is not None] for sid in ids}
    t_sond = {sid: np.array([r["t_s"] for r in v], float) for sid, v in po_sondzie.items()}
    zg = []
    for c in chw:
        tt = wc.czas_chwili(case, c)
        pp = wc.czytaj_pole(case, c, "p", n)["wartosci"]
        rozp = float(pp.max() - pp.min())
        for s in sc:
            ii = np.flatnonzero(np.abs(t_sond[s["sensor_id"]] - tt) <= TOL_CZASU)
            rr = [po_sondzie[s["sensor_id"]][i] for i in ii]
            v = rr[0]["wartosc"] if len(rr) == 1 and rr[0]["flaga"] == "OK" else None
            zg.append({"chwila": c, "sensor_id": s["sensor_id"], "p_sondy_Pa": v, "p_komorki_Pa": float(pp[s["komorka"]]),
                       "roznica_Pa": None if v is None else abs(v - float(pp[s["komorka"]])), "rozpietosc_Pa": rozp})
    ok9a = all(p["patch_zgodny"] and p["d_slad_sciana_m"] <= h and p["d_punkt_srodek_m"] <= TOL_POZ and p["d_naglowek_m"] <= TOL_POZ
               and p["blad_pozycji_M14_max_m"] is not None and p["blad_pozycji_M14_max_m"] <= 0.1 * h for p in poz)
    ok9b = all(licz[sid] == n_krokow_ocz for sid in ids) and licz["CH-01"] == int(t_p.size) and all(r["flaga"] == "OK" for r in rek)
    ok9c = all(z["roznica_Pa"] is not None and z["roznica_Pa"] <= LIMIT_T16 * z["rozpietosc_Pa"] for z in zg)
    K["K9"] = {"polozenia": poz, "h_m": h, "limit_pozycji_m": 0.1 * h, "rekordy_OK": licz, "oczekiwane_na_sonde": n_krokow_ocz,
               "oczekiwane_CH01": int(t_p.size), "n_rekordow": len(rek), "flagi": sorted({r["flaga"] for r in rek}),
               "zgodnosc_pola": {"n": len(zg), "max_roznica_Pa": max((z["roznica_Pa"] or 0.0) for z in zg),
                                 "min_rozpietosc_Pa": min(z["rozpietosc_Pa"] for z in zg), "limit_wzgl_rozpietosci": LIMIT_T16},
               "a": _status(ok9a), "b": _status(ok9b), "c": _status(ok9c), "status": _status(ok9a and ok9b and ok9c)}
    p0_pole = wc.czytaj_pole(case, "0", "p", n)["wartosci"]
    p0_sond = {s["sensor_id"]: float(p0_pole[s["komorka"]]) for s in sc}
    cs = cisnienia_sond(rek, p0_sond, p_ot, "pola 0/p przypadku", f"karty 0D (otoczenie.p_abs_Pa)")
    with open(out / "sondy_cisnienia.csv", "w", encoding="utf-8", newline="\n") as f:
        kol = ["sensor_id", "t_s", "p_abs_Pa", "p_rise_Pa", "p_gauge_Pa", "p0_Pa", "p_otoczenia_Pa", "odniesienie_rise", "odniesienie_gauge"]
        f.write(";".join(kol) + "\n")
        for r in cs:
            f.write(";".join(r[k] if isinstance(r[k], str) else repr(r[k]) for k in kol) + "\n")
    wym = ("typ_obserwacji", "operator", "t_s", "nosnik", "zrodlo", "zrodlo_sha256")
    kompl = sum(bool(all(r.get(k) not in (None, "") for k in wym) and (r["typ_obserwacji"] != "wartosc_lokalna" or r.get("frame_id")))
                for r in rek)
    ok10a = all(z["roznica_Pa"] is not None and z["roznica_Pa"] <= LIMIT_T47_PA for z in zg)
    ok10c = (len(cs) == len(ids) * n_krokow_ocz
             and all(abs(r["p_rise_Pa"] - (r["p_abs_Pa"] - r["p0_Pa"])) <= TOL_CIS and abs(r["p_gauge_Pa"] - (r["p_abs_Pa"] - p_ot)) <= TOL_CIS
                     and "0/p" in r["odniesienie_rise"] and "otoczenie" in r["odniesienie_gauge"] for r in cs))
    K["K10"] = {"max_roznica_Pa": K["K9"]["zgodnosc_pola"]["max_roznica_Pa"], "limit_Pa": LIMIT_T47_PA,
                "rekordy_kompletne": kompl, "n_rekordow": len(rek), "wymagane_pola": list(wym),
                "operatory": sorted({r["operator"] for r in rek}), "typy": sorted({r["typ_obserwacji"] for r in rek}),
                "cisnienia": {"n": len(cs), "p0_sond_Pa": p0_sond, "p_otoczenia_Pa": p_ot}, "a": _status(ok10a),
                "b": _status(kompl == len(rek)), "c": _status(ok10c), "status": _status(ok10a and kompl == len(rek) and ok10c)}

    # przypadki błędne (K11)
    K["K11"] = przypadki_bledne(out, kc, k0, kat, case, geo, d / "moc_LI-E1.csv", kp, sc, rm, karta)

    # czas biegu (K12) — do D04
    run_t = {"zegar_solvera_s": bieg["czas_s"], "ClockTime_s": cz["ClockTime_s"], "ExecutionTime_s": cz["ExecutionTime_s"],
             "zegar_importu_s": imp["czas_s"], "n_komorek": n, "n_krokow": bieg["n_krokow"], "rdzenie": 1, "dt_s": dt_s,
             "us_na_komorke_krok": bieg["czas_s"] / (n * bieg["n_krokow"]) * 1e6 if n and bieg["n_krokow"] else None,
             "katalog_przypadku": "Windows (/mnt/c przez WSL)"}
    K["K12"] = {**run_t, "status": _status(all(v is not None and (not isinstance(v, (int, float)) or v > 0) for v in run_t.values())
                                           and bieg["zakonczony"] and bieg["kod"] == 0)}

    # obserwacje (bez progu)
    s_mx, s_mn = seria(case, "maks"), seria(case, "minim")
    sdp = sd["p"] - p0
    t_sd = sd["t"]
    k_sd = [wiersz_serii(t_ser, t) for t in t_sd]
    dps = s_sr["volAverage(p)"][k_sd] - p0
    res["obserwacje"] = {
        "O1_T_V": [{"t_s": r["t_s"], "T_V_minus_T0_K": r["T_V_K"] - T0, "dT_m_K": r["dT_m_K"]} for r in rows],
        "O2_T": {"T_max_K": float(np.max(s_mx["max(T)"])), "t_T_max_s": float(s_mx["Time"][int(np.argmax(s_mx["max(T)"]))]),
                 "T_min_K": float(np.min(s_mn["min(T)"])), "t_T_min_s": float(s_mn["Time"][int(np.argmin(s_mn["min(T)"]))]),
                 "udzial_masy_T_ponad_karte": {c: sp[c]["udzial_masy_T_ponad_karte"] for c in chw}, "T_karty_K": T_KARTY_GAZU_K},
        "O3_rozbicie": {"V_siatki_wzgl": V_h / V - 1.0, "max_e_wz_Vh": max(r["e_wz_Vh"] for r in rows),
                        "e_k_wz_Vh": rows[-1]["e_wz_Vh"], "E_kin_max_J": max(r["E_kin_J"] for r in rows if r["E_kin_J"] is not None)},
        "O4_sondy": {"max_rozrzut_Pa": float(np.max(sdp.max(axis=1) - sdp.min(axis=1))),
                     "max_rozrzut_wzgl_dp": float(np.max((sdp.max(axis=1) - sdp.min(axis=1))[t_sd >= 0.002] / dps[t_sd >= 0.002])),
                     "max_S5_minus_S6_Pa": float(np.max(np.abs(sdp[:, ids.index("S5")] - sdp[:, ids.index("S6")]))),
                     "max_odchylenie_od_sredniej_Pa": {sid: float(np.max(np.abs(sdp[:, j] - dps))) for j, sid in enumerate(ids)},
                     "d_slad_punkt_m": {s["sensor_id"]: s["d_slad_punkt_m"] for s in sc}}}
    res["wynik"] = {"dp_k_Pa": rows[-1]["dp_Pa"], "dp_k_wz_Pa": rows[-1]["dp_wz_Pa"], "dp_k_0D_Pa": rows[-1]["dp_0D_Pa"],
                    "dT_k_K": rows[-1]["dT_m_K"], "V_siatki_m3": V_h, "n_komorek": n, "n_komorek_strefy": st["n_komorek"],
                    "chwile_zapisu": chw, "zestawienie": rows, "sondy": sc, "kp": kp, "gamma": g, "p0_Pa": p0, "T0_K": T0,
                    "pliki": {"zestawienie": "zestawienie.csv", "sondy": "sondy.csv", "sensor": "sensor.json",
                              "cisnienia_sond": "sondy_cisnienia.csv", "karta_M14": "sondy_karta.json", "case": _rel(case, out)}}
    res["_wykres"] = {"t_p": t_p, "P": P, "kp": kp, "g": g, "V": V, "V_h": V_h, "p0": p0, "T0": T0, "t_ser": t_ser,
                      "dp_ser": s_sr["volAverage(p)"] - p0, "TV_ser": s_sr["volAverage(T)"], "t_mx": s_mx["Time"], "Tmax": s_mx["max(T)"],
                      "t_mn": s_mn["Time"], "Tmin": s_mn["min(T)"], "t_m": s_m["Time"], "m": s_m["volIntegrate(rho)"], "m0": m0_h,
                      "R_s": R_s, "rows": rows, "t0d": c0d[:, 0], "dp0d": c0d[:, 2], "t_sd": t_sd, "sdp": sdp, "dps": dps, "ids": ids,
                      "geo": geo, "box": box, "sc": sc}


# ======================= przypadki błędne (K11) =======================
def przypadki_bledne(out: Path, kc: dict, k0: dict, kat: Path, case: Path, geo: dict, moc_csv: Path, kp: float, sc: list[dict],
                     rm: dict, karta: dict) -> dict:
    b = out / "bledne"
    b.mkdir()
    przed = len(cfd.WYWOLANIA_SOLVERA)
    sciany = {s["nazwa"]: s for s in kc["sciany"]}

    def x1():
        kx = copy.deepcopy(kc)
        s5 = [s for s in kx["sondy"]["lista"] if s["sensor_id"] == "S5"][0]
        s5["slad_m"] = list(X1_SLAD)
        _zapisz_json(b / "X1_case_CFD.json", kx)
        for s in kx["sondy"]["lista"]:
            sonda_na_scianie(s["slad_m"], sciany[s["sciana"]], geo)
        return "przyjęta"

    X = {"X1": _probuj(x1, "E_SONDA_POZA_DOMENA")}
    X["X2"] = _probuj(lambda: luk.replay(kat / "P_LI-E1.csv", rm["port"], (0.0, 0.07)), "E_EKSTRAPOLACJA")

    def x3():
        kx = copy.deepcopy(kc)
        kx["strefa"]["srodek_m"] = list(X3_SRODEK)
        _zapisz_json(b / "X3_case_CFD.json", kx)
        bx = strefa_box(kx)
        return siatka.zbuduj_grupy(geo, {"id": "X3", "h_m": float(kc["siatka"]["h_m"])}, b / "X3" / "gmsh", kc["sciany"], strefa=bx)["msh"]

    X["X3"] = _probuj(x3, "E_GEOMETRIA")
    X["X1"]["wywolania_solvera"] = X["X3"]["wywolania_solvera"] = len(cfd.WYWOLANIA_SOLVERA) - przed
    # X4: tablica fvOptions z jedną wartością × 1,01 → E_MOC
    c4 = b / "X4" / "case"
    (c4 / "constant" / "polyMesh").mkdir(parents=True)
    (c4 / "0").mkdir()
    shutil.copyfile(case / "constant" / "polyMesh" / "cellZones", c4 / "constant" / "polyMesh" / "cellZones")
    shutil.copyfile(case / "0" / "V", c4 / "0" / "V")
    fo = (case / "constant" / "fvOptions").read_text(encoding="utf-8")
    pary = re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s*\)", fo[fo.index("table"):])
    imax = int(np.argmax([float(q) for _, q in pary]))
    t_s, q_s = pary[imax]
    stary = f"({t_s} {q_s})"
    nowy = f"({t_s} {float(q_s) * X4_MNOZNIK!r})"
    if fo.count(stary) != 1:
        raise K067Error("E_X4", f"wpis tablicy {stary} nie jest jednoznaczny")
    (c4 / "constant" / "fvOptions").write_text(fo.replace(stary, nowy), encoding="utf-8", newline="\n")
    s4 = verify.suma_zrodla(c4, moc_csv, kp)
    X["X4"] = {"odmowa": s4["status"] == "FAIL", "kod": s4["kod"], "e_P": s4["e_P"], "e_E": s4["e_E"], "zmieniony_wpis": [stary, nowy],
               "oczekiwany": "E_MOC", "zgodny": s4["status"] == "FAIL" and s4["kod"] == "E_MOC"}
    # X5: punkt z nośnika 0D → E_TYP_OBSERWACJI
    k5 = copy.deepcopy(karta)
    k5["sondy"] = [{"sensor_id": "X5", "typ_obserwacji": "wartosc_lokalna", "nosnik": NOSNIK_0D, "frame_id": kc["rama"]["id"],
                    "xyz_m": sc[0]["punkt_m"], "typ_cisnienia": "absolutne"}]
    r5 = sondy.rekordy(k5, {NOSNIK_0D: kat})
    X["X5"] = {"flagi": sorted({r["flaga"] for r in r5}), "n": len(r5), "komunikat": r5[0].get("komunikat") if r5 else None,
               "oczekiwany": "E_TYP_OBSERWACJI", "zgodny": bool(r5) and all(r["flaga"] == "E_TYP_OBSERWACJI" and r["wartosc"] is None for r in r5)}
    # X6: probes p z jedną wartością S3 = nan → E_BRAK_PROBKI dla tego rekordu
    c6 = b / "X6" / "case"
    shutil.copytree(case / fala.SONDY_DIR, c6 / fala.SONDY_DIR)
    (c6 / "0").mkdir()
    for k in ("C", "Cx", "Cy", "Cz"):
        if (case / "0" / k).exists():
            shutil.copyfile(case / "0" / k, c6 / "0" / k)
    j6 = [s["sensor_id"] for s in sc].index(X6_SONDA)
    L = (c6 / fala.SONDY_DIR / "p").read_text(encoding="utf-8").splitlines()
    zm = None
    for i, ln in enumerate(L):
        if not ln.startswith("#") and ln.strip():
            w = ln.split()
            if abs(float(w[0]) - X6_CHWILA_S) <= TOL_CZASU:
                w[1 + j6] = "nan"
                L[i] = " ".join(w)
                zm = float(w[0])
                break
    (c6 / fala.SONDY_DIR / "p").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    k6 = copy.deepcopy(karta)
    k6["sondy"] = [s for s in k6["sondy"] if s["sensor_id"] == X6_SONDA]
    r6 = sondy.rekordy(k6, {NOSNIK_PROBES: c6})
    zle = [r for r in r6 if r["flaga"] != "OK"]
    X["X6"] = {"zmieniona_chwila_s": zm, "n": len(r6), "n_flag": len(zle), "flagi": sorted({r["flaga"] for r in r6}),
               "t_flagi_s": [r["t_s"] for r in zle], "oczekiwany": "E_BRAK_PROBKI",
               "zgodny": zm is not None and len(zle) == 1 and zle[0]["flaga"] == "E_BRAK_PROBKI" and zle[0]["wartosc"] is None
               and abs(zle[0]["t_s"] - zm) <= TOL_CZASU}
    return {"przypadki": X, "zgodne": sum(bool(x["zgodny"]) for x in X.values()), "wymagane": len(X),
            "wywolania_solvera_X1_X3": X["X1"]["wywolania_solvera"],
            "status": _status(all(x["zgodny"] for x in X.values()) and X["X1"]["wywolania_solvera"] == 0)}


# ======================= run =======================
def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K06.7-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("wejscia",):
        (out / sub).mkdir()
    import matplotlib
    env = env_versions() | {"matplotlib": matplotlib.__version__}
    res = {"run_id": run_id, "stage": "K06", "increment": "K06.7 T07 (+T16, T47): CFD zbiornika Li E1 zasilany mocą z K03.4 (P6a)",
           "rodzaj": "weryfikacja obliczeń CFD wzorcem analitycznym T07 i zestawienie z 0D K04.4 na wejściu Replay z publikacji, " + ETYKIETA,
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env,
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "karta": CARD_REL,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k06_7"] + sys.argv[1:]),
           "parametry": {"limit_T07": LIMIT_T07, "limit_V": LIMIT_V, "limit_A": LIMIT_A, "limit_m": LIMIT_M, "limit_T16": LIMIT_T16,
                         "limit_T47_Pa": LIMIT_T47_PA, "tol_strefy": TOL_STREFY, "tol_serii": TOL_SRED, "tol_czasu_s": TOL_CZASU,
                         "tol_poz_m": TOL_POZ, "X1_slad_m": X1_SLAD, "X3_srodek_m": X3_SRODEK, "X4_mnoznik": X4_MNOZNIK,
                         "X6": [X6_SONDA, X6_CHWILA_S]},
           "kontrole": {}, "blad": None}
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res)
        except Exception as e:  # odmowa karty, blokada importu/solvera albo błąd łańcucha: zapis zamiast wywrócenia
            res["blad"] = f"{type(e).__name__}: {e}"
    wyk = res.pop("_wykres", None)
    res["audyt_otwarc"] = {"pliki": list(audyt), "pod_tests": [p for p in audyt if p.startswith("tests/")],
                           "oracle": [p for p in audyt if "technical-oracles" in p]}
    of = out / "cfd" / "case" / "wersja_openfoam.txt"
    env["openfoam"] = of.read_text(encoding="utf-8").strip() if of.exists() else None
    K = res["kontrole"]
    K["K13"] = {"audyt_pod_tests": res["audyt_otwarc"]["pod_tests"], "audyt_oracle": res["audyt_otwarc"]["oracle"],
                "wersje": {k: env.get(k) for k in ("python", "numpy", "gmsh", "matplotlib", "openfoam")},
                "status": _status(not res["audyt_otwarc"]["pod_tests"] and not res["audyt_otwarc"]["oracle"]
                                  and all(env.get(k) for k in ("python", "numpy", "gmsh", "matplotlib", "openfoam")))}
    wym = [f"K{i}" for i in range(1, 14)]
    if res.get("blokada"):
        res["status"] = "BLOCKED"
    else:
        res["status"] = "PASS" if res["blad"] is None and all((K.get(k) or {}).get("status") == "PASS" for k in wym) else "FAIL"
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    res["czas_przebiegu_s"] = (dt.datetime.fromisoformat(res["finished"]) - t0).total_seconds()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                      encoding="utf-8")
    if wyk is not None:
        try:
            _plot(out, res, wyk)
        except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
            (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _plot(out: Path, res: dict, d: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.ticker import NullFormatter
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "0.9",
                         "grid.linewidth": 0.6, "axes.edgecolor": "0.6", "font.size": 9})
    K, rows = res["kontrole"], d["rows"]
    t_p, P = d["t_p"], d["P"]
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t_p))])
    dp_wz = (d["g"] - 1.0) * d["kp"] * E / d["V"]
    tr = np.array([r["t_s"] for r in rows])
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.4))
    a1, a2, a3, a4, a5, a6 = ax.ravel()
    a1.plot(d["t_ser"] * 1e3, d["dp_ser"] / 1e3, color="#257de0", lw=2.4, label="CFD: Δp̄ = p̄ − p₀ (seria volAverage co krok)")
    a1.plot(tr * 1e3, [r["dp_Pa"] / 1e3 for r in rows], "o", ms=4, color="#257de0", mfc="white", label="CFD: Δp̄ z pól (33 zapisy) + 66,28 ms")
    a1.plot(t_p * 1e3, dp_wz / 1e3, color="k", lw=1.0, ls="--", label="wzorzec T07 (γ−1)·kₚ·∫P dt/V (V karty 0D)")
    a1.plot(d["t0d"] * 1e3, d["dp0d"] / 1e3, color="#f47230", lw=1.0, ls=":", label="0D K04.4 (M09)")
    a1b = a1.twinx()
    a1b.fill_between(t_p * 1e3, 0, P / 1e6, color="0.85", lw=0, zorder=0)
    a1b.set_ylabel("P łuku [MW] (tło)", color="0.5")
    a1b.spines["right"].set_visible(True)
    a1b.grid(False)
    a1.set_zorder(a1b.get_zorder() + 1)
    a1.patch.set_visible(False)
    a1.set(title="T07: przyrost ciśnienia średniego (CFD, wzorzec, 0D)", xlabel="czas od zapłonu [ms]", ylabel="Δp̄ [kPa]")
    a1.legend(frameon=False, fontsize=7.5, loc="lower right")
    w = d["t_ser"] >= 0.002 - 1e-9
    wz_ser = np.interp(d["t_ser"][w], t_p, dp_wz)
    a2.plot(d["t_ser"][w] * 1e3, (d["dp_ser"][w] / wz_ser - 1) * 100, color="#257de0", lw=1.2, label="CFD (seria) wobec wzorca, V karty 0D")
    a2.plot(d["t_ser"][w] * 1e3, (d["dp_ser"][w] / (wz_ser * d["V"] / d["V_h"]) - 1) * 100, color="#00b894", lw=1.0, ls="--",
            label=f"to samo przy V siatki (V_h/V − 1 = {(d['V_h'] / d['V'] - 1) * 100:+.3f}%)")
    a2.plot(tr * 1e3, [(r["dp_Pa"] / r["dp_wz_Pa"] - 1) * 100 for r in rows], "o", ms=4, color="#257de0", mfc="white", label="chwile kryterium (pola)")
    a2.plot(tr * 1e3, [(r["dp_Pa"] / r["dp_0D_Pa"] - 1) * 100 for r in rows], "x", ms=5, color="#f47230", label="CFD wobec 0D K04.4")
    for s in (1, -1):
        a2.axhline(s * LIMIT_T07 * 100, color="#d03b3b", lw=1.0, ls="--")
    a2.text(1, LIMIT_T07 * 100 * 0.9, "próg T07 ±2%", color="#d03b3b", fontsize=8, va="top")
    a2.set(title=f"Błąd względny Δp̄: maks. {K['K5']['max_e_wz'] * 100:.3f}% (wzorzec), {K['K6']['max_e_0D'] * 100:.3f}% (0D)",
           xlabel="czas od zapłonu [ms]", ylabel="(Δp̄_CFD / Δp_ref − 1) [%]", ylim=(-2.5, 2.5))
    a2.legend(frameon=False, fontsize=7.5, loc="lower right")
    kol = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#d03b3b", "#7f8c8d"]
    for j, sid in enumerate(d["ids"]):
        a3.plot(d["t_sd"] * 1e3, d["sdp"][:, j] - d["dps"], lw=0.8, color=kol[j % len(kol)], label=f"{sid}")
    a3.set(title="Sondy ścienne: p_rise sondy − Δp̄ komory (fala w zbiorniku)", xlabel="czas od zapłonu [ms]", ylabel="[Pa]")
    a3.legend(frameon=False, fontsize=7.5, ncol=3)
    a4.plot(d["t_mx"] * 1e3, d["Tmax"], color="#d03b3b", lw=1.0, label="T_max komórek (seria max)")
    a4.plot(d["t_ser"] * 1e3, d["TV_ser"], color="#8e44ad", lw=1.0, label="T̄_V średnia objętościowa (obserwacja O1)")
    a4.plot(tr * 1e3, [d["T0"] + r["dT_m_K"] for r in rows], "o", ms=4, color="#257de0", mfc="white", label="T̄ₘ ważona masą (T07)")
    a4.plot(t_p * 1e3, d["T0"] + dp_wz * d["T0"] / d["p0"], color="k", lw=1.0, ls="--", label="wzorzec T₀ + ΔT = T₀(1 + Δp/p₀)")
    a4.plot(d["t_mn"] * 1e3, d["Tmin"], color="#00b894", lw=1.0, label="T_min komórek (seria min)")
    a4.axhline(T_KARTY_GAZU_K, color="0.4", lw=0.8, ls=":")
    a4.text(1, T_KARTY_GAZU_K, "zakres karty gazu M05 (2000 K)", fontsize=7.5, va="bottom", color="0.4")
    a4.set(title="Temperatura: T07 dotyczy T̄ₘ; ekstrema lokalne to obserwacja O2", xlabel="czas od zapłonu [ms]", ylabel="T [K]",
           yscale="log")
    a4.set_yticks([250, 300, 400, 500, 700, 1000, 1500, 2000], labels=["250", "300", "400", "500", "700", "1000", "1500", "2000"])
    a4.yaxis.set_minor_formatter(NullFormatter())
    a4.legend(frameon=False, fontsize=7.5, loc="center right")
    geo, box, sc = d["geo"], d["box"], d["sc"]
    R, L = geo["promien_m"], geo["dlugosc_m"]
    a5.add_patch(Rectangle((0, -R), L, 2 * R, fill=False, ec="0.3", lw=1.2))
    a5.add_patch(Rectangle((box["origin_m"][0], box["origin_m"][2]), box["dims_m"][0], box["dims_m"][2], fc="#f47230", alpha=0.25, ec="#f47230"))
    xo = L + 0.25 + R
    a5.add_patch(Circle((xo, 0), R, fill=False, ec="0.3", lw=1.2))
    a5.add_patch(Rectangle((xo + box["origin_m"][1], box["origin_m"][2]), box["dims_m"][1], box["dims_m"][2], fc="#f47230", alpha=0.25,
                           ec="#f47230"))
    for s in sc:
        sl, pk = s["slad_m"], s["punkt_m"]
        if abs(sl[1]) < 1e-9:
            a5.plot(sl[0], sl[2], "x", color="k", ms=6)
            a5.plot(pk[0], pk[2], "o", color="#257de0", ms=4)
            a5.annotate(s["sensor_id"], (sl[0], sl[2]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        if abs(sl[0] - 0.4) < 1e-9:
            a5.plot(xo + sl[1], sl[2], "x", color="k", ms=6)
            a5.plot(xo + pk[1], pk[2], "o", color="#257de0", ms=4)
            a5.annotate(s["sensor_id"], (xo + sl[1], sl[2]), xytext=(4, -10), textcoords="offset points", fontsize=8)
    a5.text(0.0, R + 0.03, "A", fontsize=9)
    a5.text(L - 0.03, R + 0.03, "B", fontsize=9)
    a5.text(0.15, -R - 0.08, "widok x–z (y = 0)", fontsize=8)
    a5.text(xo - 0.2, -R - 0.08, "przekrój x = 0,4 m (y–z)", fontsize=8)
    a5.set(title="Geometria (rama Li): strefa źródła i sondy (× ślad, ● punkt sondy)", xlabel="x [m] / y + przesunięcie [m]", ylabel="z [m]",
           aspect="equal", xlim=(-0.1, xo + R + 0.1), ylim=(-R - 0.12, R + 0.1))
    a6.axis("off")
    opis = {"K1": "wejścia i pochodzenie", "K2": "karta CFD (strefa, sondy)", "K3": "siatka V, A, normalne", "K4": "źródło i okno",
            "K5": "T07 Δp̄ ≤2%", "K6": "T07 CFD a 0D ≤2%", "K7": "T07 ΔT̄ₘ ≤2%", "K8": "masa ≤0,5%", "K9": "T16 sondy",
            "K10": "T47 operatory", "K11": "przypadki błędne", "K12": "czas biegu (D04)", "K13": "higiena"}
    lin = [f"Status K06.7 (T07, T16, T47; CFD Li E1): {res['status']}", ""]
    for k, o in opis.items():
        lin.append(f"{k:4s} {o:28s} {K.get(k, {}).get('status')}")
    w5, k12 = K["K5"], K["K12"]
    lin += ["", f"Δp̄(66,28 ms) = {w5['dp_k_Pa']:.1f} Pa; wzorzec {w5['dp_k_wz_Pa']:.1f} Pa (e {w5['e_k'] * 100:.3f}%)",
            f"V siatki {w5['V_siatki_m3']:.6f} m³ ({(w5['V_siatki_m3'] / w5['V_wzorca_m3'] - 1) * 100:+.3f}%)",
            f"ΔT̄ₘ(66,28 ms) = {K['K7']['dT_k_K']:.3f} K; wzorzec {K['K7']['dT_k_wz_K']:.3f} K",
            f"siatka {k12['n_komorek']} kom., {k12['n_krokow']} kroków Δt {k12['dt_s'] * 1e6:.0f} µs, 1 rdzeń",
            f"solver {k12['zegar_solvera_s']:.0f} s zegara ({k12['us_na_komorke_krok']:.2f} µs/kom.·krok)",
            "", f"run_id: {res['run_id']}", "kₚ = 0,5 (start M01, nie strojony); " + ETYKIETA,
            "Krzywe Li nie są tu kryterium ani ilustracją (P6b/P7)."]
    a6.text(0.0, 0.98, "\n".join(lin), va="top", fontsize=8.3, family="monospace")
    fig.suptitle("K06.7 — CFD zbiornika Li 2017, strzał E1, moc Replay z K03.4 (weryfikacja wzorcem T07, zestawienie z 0D K04.4)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "K06_7_cfd.png", dpi=105)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()

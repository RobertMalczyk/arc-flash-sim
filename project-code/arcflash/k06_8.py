"""Przebieg K06.8 — T09 zbieżność h i Δt dla sondy Li E1 (S5, czujnik dp) i składniki U95 modelu (krok P6b planu v8).

Uruchomienie:  python -X utf8 -m arcflash.k06_8 [--runs runs]
Kryteria: raporty/K06_8_specyfikacja.md (K1–K13, X1–X7, O1–O5). Karta wariantów (h, Δt, bok strefy, obszar czujnika) wskazuje
kartę CFD K06.7 ścieżką i SHA; wszystko inne z karty CFD K06.7 i karty 0D, którą ona wskazuje (funkcje k06_7 bez zmian).
6 biegów rhoPimpleFoam równolegle na dysku WSL (cfd.uruchom_wsl) → sondy S1–S6 + 35 punktów obszaru czujnika (p co krok) →
pik i impuls p_rise w oknie (0; t_k] (zbieznosc.pik_impuls), T09 (zbieznosc.ocena_osi), składniki U95 modelu, łączenie Monte Carlo.
Kod nie czyta wzorców (tests/, technical-oracles.json). Krzywe Li nie są czytane ani rysowane; kₚ z karty 0D bez strojenia.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import datetime as dt
import json
import math
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np

from . import cfd, energia, luk, oss, siatka, verify, zbieznosc
from . import k06_7 as k7
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

CARD_REL = "inputs/przypadki/LI-CYL-CFD-E1-U95/warianty.json"
SPEC_REL = "raporty/K06_8_specyfikacja.md"
K067 = "K06.7-20261211T153318-067f3fc0"
K067_RES_REL = f"runs/{K067}/results.json"
K067_CASE_REL = f"runs/{K067}/cfd/case"
SHA_KARTY_CFD = "6cb1db02a05386ac398027a1e6948f75732d3d04eaa7e87d90416f80355ad0c3"   # spec. §3
ETYKIETA = k7.ETYKIETA
LIMIT_H, LIMIT_DT = 0.05, 0.03      # Katalog T09
R_MIN, R_MAX = 1.25, 1.60           # spec. K3 (stosunek ok. 1,4)
LIMIT_T07 = 0.02                    # Katalog T07: CFD ≤2%
LIMIT_M = 0.005                     # K06.1 C3
TOL_H = 1e-12                       # stosunki h i Δt w karcie
TOL_CZASU = 1e-9                    # s
TOL_POZ = 1e-9                      # m
TOL_OKNA = zbieznosc.TOL_OKNA
CHWILE_K6 = ("0.01", "0.02", "0.03", "0.04", "0.05", "0.06")
POLA_K6 = ("p", "T", "U", "rho", "phi")
N_OBSZARU = 35
SONDY_P = "postProcessing/sondy/0/p"
FUNKCJE = k7.FUNKCJE.replace("fields          (p U);", "fields          (p);", 1)
if "(p U)" in FUNKCJE:
    raise RuntimeError("K06.8: blok probes bez zmiany pól (oczekiwane tylko p)")
X2_X_M = 0.85
X3_SLAD = [0.4, 0.0, 0.35]
X4_KONIEC_S = 0.06


class K068Error(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


# ======================= karta wariantów =======================
def karta_bazowa(kw: dict, sciezka: Path) -> dict:
    """Karta CFD K06.7 wskazana przez kartę wariantów: SHA pliku = SHA w karcie wariantów (inaczej E_WEJSCIE, przed siatką)."""
    s = sha256_file(sciezka)
    if s != kw["karta_bazowa"]["sha256"]:
        raise K068Error("E_WEJSCIE", f"karta bazowa {sciezka}: SHA {s[:16]}… ≠ {kw['karta_bazowa']['sha256'][:16]}… z karty wariantów")
    return json.loads(Path(sciezka).read_text(encoding="utf-8"))


def kontrola_wariantow(kw: dict, kc: dict) -> dict:
    """B = konfiguracja karty bazowej; każdy inny bieg różni się od B dokładnie jedną wielkością (h, Δt, bok); osie T09:
    h₂ = h₁/1,4, h₃ = h₁/1,4², Δt₂ = Δt₁/2, Δt₃ = Δt₁/4; zapis pól co zapis_pol_co_s = całkowita liczba kroków. Naruszenie → E_OS."""
    b = {x["id"]: x for x in kw["biegi"]}
    if len(b) != len(kw["biegi"]) or "B" not in b:
        raise K068Error("E_OS", f"biegi {list(b)}: brak biegu B albo powtórzony identyfikator")
    wl = ("h_m", "dt_s", "bok_m")
    baza = {"h_m": float(kc["siatka"]["h_m"]), "dt_s": float(kc["cfd"]["dt_s"]), "bok_m": float(kc["strefa"]["bok_m"])}
    if any(float(b["B"][k]) != baza[k] for k in wl):
        raise K068Error("E_OS", f"bieg B {[b['B'][k] for k in wl]} ≠ konfiguracja karty bazowej {list(baza.values())}")
    zmiany = {}
    for i, x in b.items():
        z = [k for k in wl if float(x[k]) != baza[k]]
        if i != "B" and len(z) != 1:
            raise K068Error("E_OS", f"bieg {i}: zmienione {z} — wymagana dokładnie jedna wielkość wobec B")
        zmiany[i] = z
    oh, od = kw["osie_T09"]["h"], kw["osie_T09"]["dt"]
    if oh[0] != "B" or od[0] != "B" or len(oh) != 3 or len(od) != 3:
        raise K068Error("E_OS", f"osie T09 {oh}, {od}: trzy biegi od B")
    if any(zmiany[i] != ["h_m"] for i in oh[1:]) or any(zmiany[i] != ["dt_s"] for i in od[1:]):
        raise K068Error("E_OS", "oś h zmienia tylko h, oś Δt tylko Δt")
    h = [float(b[i]["h_m"]) for i in oh]
    d = [float(b[i]["dt_s"]) for i in od]
    if abs(h[0] / h[1] / 1.4 - 1.0) > TOL_H or abs(h[0] / h[2] / 1.96 - 1.0) > TOL_H:
        raise K068Error("E_OS", f"oś h {h}: stosunki {h[0] / h[1]!r}, {h[0] / h[2]!r} ≠ 1,4 i 1,4²")
    if abs(d[0] / d[1] / 2.0 - 1.0) > TOL_H or abs(d[0] / d[2] / 4.0 - 1.0) > TOL_H:
        raise K068Error("E_OS", f"oś Δt {d}: stosunki ≠ 2 i 4")
    co = {}
    for i, x in b.items():
        n = float(kw["zapis_pol_co_s"]) / float(x["dt_s"])
        if n < 1 or abs(n - round(n)) > 1e-9:
            raise K068Error("E_OS", f"bieg {i}: zapis co {kw['zapis_pol_co_s']} s nie jest całkowitą liczbą kroków Δt {x['dt_s']}")
        co[i] = int(round(n))
    return {"zmiany_wobec_B": zmiany, "zapis_co_krokow": co, "h_osi_m": h, "dt_osi_s": d, "baza": baza}


def pod_pokrywa(theta_deg: float, ob: dict, R: float) -> bool:
    """Sektor pod pokrywą odciążającą: |θ − θ_p| ≤ asin(½·szerokość/R) (kąty modulo 360°)."""
    pol = math.degrees(math.asin(0.5 * float(ob["pokrywa"]["szerokosc_m"]) / R))
    d = (float(theta_deg) - float(ob["pokrywa"]["kat_srodka_deg"]) + 180.0) % 360.0 - 180.0
    return abs(d) <= pol


def sprawdz_punkt_obszaru(slad, ob: dict, geo: dict, sciany: dict) -> dict:
    """Punkt obszaru czujnika: na płaszczu (k06_7.sonda_na_scianie; poza walcem → E_SONDA_POZA_DOMENA), x w pasie obszaru,
    poza sektorem pokrywy (inaczej E_OBSZAR)."""
    w = k7.sonda_na_scianie(slad, sciany[ob["sciana"]], geo)
    x = np.asarray(slad, float)
    th = math.degrees(math.atan2(x[2], x[1])) % 360.0
    if not (min(ob["x_m"]) - TOL_POZ <= x[0] <= max(ob["x_m"]) + TOL_POZ):
        raise K068Error("E_OBSZAR", f"punkt {list(x)}: x poza pasem {min(ob['x_m'])}–{max(ob['x_m'])} m")
    if pod_pokrywa(th, ob, float(geo["promien_m"])):
        raise K068Error("E_OBSZAR", f"punkt {list(x)}: θ = {th:.2f}° pod pokrywą odciążającą")
    return {**w, "theta_deg": th}


def obszar_czujnika(ob: dict, geo: dict, sciany: dict) -> list[dict]:
    """Punkty R = (x, R·cos θ, R·sin θ) z siatki x × θ karty, bez sektora pokrywy; każdy sprawdzony `sprawdz_punkt_obszaru`."""
    R = float(geo["promien_m"])
    wy = []
    for x in ob["x_m"]:
        for th in ob["kat_deg"]:
            if pod_pokrywa(th, ob, R):
                continue
            p = [float(x), R * math.cos(math.radians(th)), R * math.sin(math.radians(th))]
            sprawdz_punkt_obszaru(p, ob, geo, sciany)
            wy.append({"sensor_id": f"R{int(round(float(x) * 100)):02d}_{int(th):03d}", "slad_m": p, "sciana": ob["sciana"],
                       "x_m": float(x), "theta_deg": float(th)})
    return wy


# ======================= sondy i metryki =======================
def czytaj_sondy_p(case: Path) -> dict:
    """postProcessing/sondy/0/p: położenia z nagłówka (# Probe i (x y z)), czas, p [n×k]. Wiersz o złej liczbie kolumn → E_SONDY."""
    f = Path(case) / SONDY_P
    if not f.exists():
        raise K068Error("E_SONDY", f"brak pliku {SONDY_P}")
    poz, t, v = [], [], []
    for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"#\s*Probe\s+(\d+)\s*\(([^)]*)\)", ln)
        if m:
            poz.append([float(a) for a in m.group(2).split()])
            continue
        if ln.startswith("#") or not ln.strip():
            continue
        a = ln.split()
        t.append(float(a[0]))
        v.append([float(x) for x in a[1:]])
    if not poz or any(len(r) != len(poz) for r in v):
        raise K068Error("E_SONDY", f"{len(poz)} położeń w nagłówku, wiersze z {sorted({len(r) for r in v})} wartościami")
    return {"t": np.asarray(t, float), "polozenia": np.asarray(poz, float), "p": np.asarray(v, float).reshape(len(v), len(poz))}


def metryki_sond(case: Path, ids: list[str], okno) -> dict:
    """p_rise = p − p₀ (p₀ = internalField uniform z 0/p przypadku); pik i impuls każdej sondy w oknie (zbieznosc.pik_impuls)."""
    sd = czytaj_sondy_p(case)
    if sd["p"].shape[1] != len(ids):
        raise K068Error("E_SONDY", f"{sd['p'].shape[1]} kolumn sond, oczekiwane {len(ids)}")
    p0 = zbieznosc.p0_przypadku(case)
    f = sd["p"] - p0
    return {"p0_Pa": p0, "metryki": {sid: zbieznosc.pik_impuls(sd["t"], f[:, j], okno) for j, sid in enumerate(ids)},
            "t": sd["t"], "f": f, "ids": list(ids), "polozenia": sd["polozenia"]}


def przesuniecie(t_a, f_a, t_b, f_b, okno) -> float:
    """ρ(a, b) = √(średnia (f_a − f_b)²) / (max f_b − min f_b) na chwilach biegu b w (t₀; t₁]; chwile a dopasowane (≤10⁻⁹ s)."""
    t_a, f_a, t_b, f_b = (np.asarray(x, float) for x in (t_a, f_a, t_b, f_b))
    w = (t_b > float(okno[0])) & (t_b <= float(okno[1]) + TOL_OKNA)
    tb, fb = t_b[w], f_b[w]
    k = np.clip(np.searchsorted(t_a, tb), 1, t_a.size - 1)
    k = np.where(np.abs(t_a[k - 1] - tb) <= np.abs(t_a[k] - tb), k - 1, k)
    if tb.size == 0 or np.max(np.abs(t_a[k] - tb)) > TOL_CZASU:
        raise K068Error("E_CZAS", "chwile biegów nie pokrywają się (≤10⁻⁹ s) w oknie")
    d = f_a[k] - fb
    return float(np.sqrt(np.mean(d * d)) / (fb.max() - fb.min()))


def skladniki(M: dict, serie: dict, ids_R: list[str], okno, s5: str = "S5") -> dict:
    """Składniki U95 modelu (spec. §6) wobec biegu B: h (h3), Δt (dt3), położenie (max po R wobec S5, bieg B), strefa (a030).
    M[bieg][sonda] = {pik_Pa, impuls_Pa_s}; serie[bieg] = {t, f [n×k], ids}."""
    wy = {}
    for met in ("pik_Pa", "impuls_Pa_s"):
        b = M["B"][s5][met]
        poz = {p: abs(M["B"][p][met] - b) / b for p in ids_R}
        pm = max(poz, key=poz.get)
        wy[met] = {"h": abs(M["h3"][s5][met] - b) / b, "dt": abs(M["dt3"][s5][met] - b) / b, "polozenie": poz[pm],
                   "polozenie_punkt": pm, "strefa": abs(M["a030"][s5][met] - b) / b, "wartosc_B": b}

    def kr(bieg, sonda):
        s = serie[bieg]
        return s["t"], s["f"][:, s["ids"].index(sonda)]
    tB, fB = kr("B", s5)
    rp = {p: przesuniecie(*kr("B", p), tB, fB, okno) for p in ids_R}
    pm = max(rp, key=rp.get)
    wy["krzywa"] = {"h": przesuniecie(*kr("h3", s5), tB, fB, okno), "dt": przesuniecie(*kr("dt3", s5), tB, fB, okno),
                    "polozenie": rp[pm], "polozenie_punkt": pm, "strefa": przesuniecie(*kr("a030", s5), tB, fB, okno),
                    "zakres_B_Pa": float(fB.max() - fB.min())}
    return wy


SKLADNIKI = ("h", "dt", "polozenie", "strefa")


def u95_mc(c, n: int, seed: int, q: float) -> dict:
    """X_i ~ U(−c_i; +c_i) niezależne, S = ΣX_i, U95 = kwantyl q z |S| (N próbek, numpy default_rng(seed)). c_i NaN lub < 0 → E_SKLADNIK."""
    c = np.asarray(c, float)
    if c.ndim != 1 or c.size == 0 or not np.all(np.isfinite(c)) or np.any(c < 0):
        raise K068Error("E_SKLADNIK", f"składniki {c.tolist()}: wymagane skończone i ≥ 0")
    rng = np.random.default_rng(int(seed))
    S = np.abs((rng.uniform(-1.0, 1.0, size=(int(n), c.size)) * c).sum(axis=1))
    return {"U95": float(np.quantile(S, float(q))), "suma_liniowa": float(c.sum()), "rss_2sigma": float(2.0 * np.sqrt(np.sum(c * c) / 3.0)),
            "n_probek": int(n), "ziarno": int(seed), "kwantyl": float(q), "skladniki": c.tolist()}


# ======================= T09 =======================
def r_osi_h(N: list[int]) -> list[float]:
    return [(N[1] / N[0]) ** (1.0 / 3.0), (N[2] / N[1]) ** (1.0 / 3.0)]


def ocena_osi_sondy(os_: str, przypadki: list[tuple[str, Path]], M: dict, sonda: str, limit: float) -> dict:
    """T09 jednej osi dla sondy: spójność (oś h — ten sam Δt w controlDict, N rośnie; oś Δt — ta sama siatka N i SHA owner,
    Δt maleje; inaczej E_OS), r, ocena piku i impulsu zbieznosc.ocena_osi (bez zmian względem K06.2)."""
    opis = [{"id": b, "dt_s": zbieznosc.dt_przypadku(c), **zbieznosc.siatka_przypadku(c)} for b, c in przypadki]
    if os_ == "h":
        if len({o["dt_s"] for o in opis}) != 1:
            raise K068Error("E_OS", f"oś h: różne Δt {[o['dt_s'] for o in opis]}")
        N = [o["n_komorek"] for o in opis]
        if not N[0] < N[1] < N[2]:
            raise K068Error("E_OS", f"oś h: liczby komórek {N} nie rosną")
        r = r_osi_h(N)
    elif os_ == "dt":
        if len({(o["n_komorek"], o["owner_sha256"]) for o in opis}) != 1:
            raise K068Error("E_OS", "oś Δt: różne siatki")
        d = [o["dt_s"] for o in opis]
        if not d[0] > d[1] > d[2]:
            raise K068Error("E_OS", f"oś Δt: kroki {d} nie maleją")
        r = [d[0] / d[1], d[1] / d[2]]
    else:
        raise K068Error("E_OS", f"nieznana oś {os_!r}")
    ids = [b for b, _ in przypadki]
    return {"os": os_, "biegi": opis, "r21": r[0], "r32": r[1], "limit": limit, "sonda": sonda,
            "pik": zbieznosc.ocena_osi([M[b][sonda]["pik_Pa"] for b in ids], limit, r[0], r[1]),
            "impuls": zbieznosc.ocena_osi([M[b][sonda]["impuls_Pa_s"] for b in ids], limit, r[0], r[1])}


def ocena_t09(werdykty: list[str]) -> str:
    """FAIL, jeśli którakolwiek ocena FAIL; inaczej BLOCKED, jeśli którakolwiek BLOCKED; inaczej PASS (spec. §5)."""
    if "FAIL" in werdykty:
        return "FAIL"
    if "BLOCKED" in werdykty:
        return "BLOCKED"
    return "PASS"


# ======================= tożsamość B z K06.7 (K6) =======================
def tozsamosc(case_b: Path, case_ref: Path, n_ref_sond: int = 6) -> dict:
    """Pliki pól w chwilach CHWILE_K6 i polyMesh bajtowo; kolumny pierwszych n sond pliku probes p tekstowo we wszystkich wierszach."""
    rozne, brak = [], []
    for c in CHWILE_K6:
        for f in POLA_K6:
            a, b = Path(case_b) / c / f, Path(case_ref) / c / f
            if not a.exists() or not b.exists():
                brak.append(f"{c}/{f}")
            elif a.read_bytes() != b.read_bytes():
                rozne.append(f"{c}/{f}")
    pm_a, pm_b = Path(case_b) / "constant" / "polyMesh", Path(case_ref) / "constant" / "polyMesh"
    pm = sorted(p.name for p in pm_b.iterdir() if p.is_file())
    for nm in pm:
        if not (pm_a / nm).exists() or (pm_a / nm).read_bytes() != (pm_b / nm).read_bytes():
            rozne.append(f"polyMesh/{nm}")

    def wiersze(case, k):
        out = []
        for ln in (Path(case) / SONDY_P).read_text(encoding="utf-8").splitlines():
            if ln.strip() and not ln.startswith("#"):
                out.append(ln.split()[:k + 1])
        return out
    wa, wb = wiersze(case_b, n_ref_sond), wiersze(case_ref, n_ref_sond)
    n_r = sum(1 for x, y in zip(wa, wb) if x != y) + abs(len(wa) - len(wb))
    return {"pliki_porownane": len(CHWILE_K6) * len(POLA_K6) + len(pm), "rozne": rozne, "brak": brak, "polyMesh": pm,
            "wiersze_sond": len(wb), "wiersze_sond_rozne": n_r, "ok": not rozne and not brak and n_r == 0 and len(wa) == len(wb) > 0}


# ======================= wejścia (K1) =======================
def wejscia(out: Path, kw: dict) -> tuple[dict, dict, dict, dict]:
    kc = karta_bazowa(kw, ROOT / kw["karta_bazowa"]["plik"])
    k0 = json.loads((ROOT / kc["karta_0D"]["plik"]).read_text(encoding="utf-8"))
    K1, sha = k7.wejscia(out, kc, k0)            # karta CFD, karta 0D i wszystko, co wskazuje (SHA z kart, INDEX K03.4, K04.4, K01)
    kat = out / "wejscia"
    r67 = json.loads((ROOT / K067_RES_REL).read_text(encoding="utf-8"))
    dod = {"warianty.json": CARD_REL, "K06.7_results.json": K067_RES_REL}
    ref = [f"{K067_CASE_REL}/{c}/{f}" for c in CHWILE_K6 for f in POLA_K6] + [f"{K067_CASE_REL}/{SONDY_P}"]
    przed = {rel: sha256_file(ROOT / rel) for rel in list(dod.values()) + ref}
    for nazwa, rel in dod.items():
        shutil.copyfile(ROOT / rel, kat / nazwa)
    kop = {n: sha256_file(kat / n) for n in dod}
    po = {rel: sha256_file(ROOT / rel) for rel in przed}
    kb = kw["karta_bazowa"]
    zg67 = {n: {"K06.7": r67["kontrole"]["K1"]["kopie_sha256"].get(n), "teraz": s, "zgodne": r67["kontrole"]["K1"]["kopie_sha256"].get(n) == s}
            for n, s in K1["kopie_sha256"].items()}
    ok = (K1["status"] == "PASS" and kb["sha256"] == SHA_KARTY_CFD and kb["plik"] == k7.CARD_REL and kb["run_id"] == K067
          and all(v["zgodne"] for v in zg67.values()) and przed == po and all(kop[n] == przed[r] for n, r in dod.items())
          and k7._index(K067) == "ODEBRANY")
    K1 = {**K1, "k06_7": {"status_K1": K1["status"], "zgodnosc_kopii_z_K06_7": zg67, "index_K06_7": k7._index(K067),
                          "karta_bazowa": kb, "sha_karty_spec": SHA_KARTY_CFD, "pliki_referencji_K6_sha256": {r: przed[r] for r in ref},
                          "dodatkowe_kopie_sha256": kop, "przed_rowne_po": przed == po}, "status": _status(ok)}
    return K1, {"przed": {**sha["przed"], **przed}, "po": {**sha["po"], **po}}, kc, k0


# ======================= przebieg =======================
def _przygotuj_bieg(out: Path, b: dict, kc: dict, k0: dict, geo: dict, sia: dict, m07: dict, kontr: dict, sondy_lista: list[dict]) -> dict:
    fl, kp = k0["fluid"], float(k0["source"]["kp"])
    rm = k0["source"]["rekord_M07"]
    okno = (float(rm["okno_s"][0]), float(rm["okno_s"][1]))
    kc2 = copy.deepcopy(kc)
    kc2["strefa"]["bok_m"] = float(b["bok_m"])
    kc2["siatka"] = {**kc["siatka"], "id": sia["id"], "h_m": float(b["h_m"])}
    box = k7.strefa_box(kc2)
    case = out / "cfd" / b["id"] / "case"
    patche = [s["nazwa"] for s in kc["sciany"]]
    imp = cfd.importuj_nazwane(sia["msh"], case, patche)
    if imp["kod"] != 0 or not imp["checkMesh"]["mesh_ok"]:
        raise K068Error("E_IMPORT", f"{b['id']}: import kod {imp['kod']}, mesh_ok {imp['checkMesh']['mesh_ok']}")
    K3 = k7.kontrola_siatki(case, kc2, geo, box, imp, sia["mapa"])
    n = int(oss.read_foam_scalar_field(case / "0" / "V").size)
    st = cfd.strefa_po_imporcie(case, box["nazwa"], box["V_m3"])
    rozd = energia.rozdziel(m07, kp, box["nazwa"], f"{k0['case_id']}/case.json: source.kp ({k0['source'].get('kp_pochodzenie')})")
    zr = energia.normalizuj(rozd, st)
    karta_s = {"case_id": kc["case_id"], "fluid": fl, "cfd": {"dt_s": float(b["dt_s"]), "zapis_co_krokow": kontr["zapis_co_krokow"][b["id"]]}}
    cfd.zapisz_system(case, karta_s, okno)
    sch = k7._schematy(case, kc["cfd"]["schematy"])
    sc = k7.sondy_scienne(case, {"sondy": {"lista": sondy_lista}}, n)
    cdict = case / "system" / "controlDict"
    cdict.write_text(cdict.read_text(encoding="utf-8") + FUNKCJE.format(
        polozenia=" ".join("(" + " ".join(repr(float(v)) for v in s["punkt_m"]) + ")" for s in sc)), encoding="utf-8", newline="\n")
    prep = cfd.przygotuj(case, karta_s, zr, patche=patche)
    return {"case": case, "import": {k: imp[k] for k in ("kod", "czas_s", "checkMesh")}, "K3": K3, "n": n, "box": box,
            "strefa": {k: v for k, v in st.items() if k != "komorki"}, "sondy": sc, "prep": prep, "schematy": sch, "karta_s": karta_s}


def _analiza_biegu(out: Path, b: dict, pb: dict, solv: dict, k0: dict, t_p, P, ids: list[str], nazwa_mocy: str = "LI-E1") -> dict:
    """nazwa_mocy: tabela mocy <out>/cfd/moc_<nazwa_mocy>.csv do kontroli sumy źródła (K08.1: LI-E2; domyślnie LI-E1 jak K06.8, K07.2)."""
    fl, kp = k0["fluid"], float(k0["source"]["kp"])
    g, p0, T0, V = float(fl["gamma"]), float(fl["initial_p_abs_Pa"]), float(fl["initial_T_K"]), float(k0["objetosc"]["V_m3"])
    rm = k0["source"]["rekord_M07"]
    okno = (float(rm["okno_s"][0]), float(rm["okno_s"][1]))
    case, dts = pb["case"], float(b["dt_s"])
    n_ocz = int(round((okno[1] - okno[0]) / dts))
    sz = verify.suma_zrodla(case, out / "cfd" / f"moc_{nazwa_mocy}.csv", kp)
    ok_z = k7.okno_zrodla(case / "constant" / "fvOptions", okno[1], dts)
    s_sr, s_m, s_mx, s_mn = (k7.seria(case, x) for x in ("srednie", "masa", "maks", "minim"))
    Vc = oss.read_foam_scalar_field(case / "0" / "V")
    V_h = float(np.sum(Vc))
    R_s = cfd.RU_SOLVERA / float(pb["prep"]["molWeight"])
    m0_h = p0 * V_h / (R_s * T0)
    e_m = float(np.max(np.abs(s_m["volIntegrate(rho)"] / m0_h - 1.0)))
    sd = czytaj_sondy_p(case)
    d_nagl = float(np.max(np.linalg.norm(sd["polozenia"] - np.asarray([s["punkt_m"] for s in pb["sondy"]]), axis=1)))
    K4 = {"kod": solv["kod"], "zakonczony": solv["zakonczony"], "n_krokow": solv["n_krokow"], "n_krokow_oczekiwane": n_ocz,
          "suma_zrodla": {k: sz[k] for k in ("status", "kod", "limit", "e_P", "e_E", "V_strefy_m3")}, "okno": ok_z,
          "e_masy": e_m, "limit_masy": LIMIT_M, "min_p_Pa": float(np.min(s_mn["min(p)"])), "min_T_K": float(np.min(s_mn["min(T)"])),
          "sondy_kolumny": int(sd["p"].shape[1]), "sondy_wiersze": int(sd["p"].shape[0]), "sondy_skonczone": bool(np.all(np.isfinite(sd["p"]))),
          "max_d_naglowek_m": d_nagl}
    K4["status"] = _status(solv["kod"] == 0 and solv["zakonczony"] and solv["n_krokow"] == n_ocz and sz["status"] == "PASS" and ok_z["ok"]
                           and e_m <= LIMIT_M and K4["min_p_Pa"] > 0 and K4["min_T_K"] > 0 and K4["sondy_kolumny"] == len(ids)
                           and K4["sondy_wiersze"] == n_ocz and K4["sondy_skonczone"] and d_nagl <= TOL_POZ)
    t_ch = [round(0.002 * k, 6) for k in range(1, int(round(okno[1] / 0.002)) + 1)] + [okno[1]]
    wz = k7.wzorzec(t_p, P, kp, g, V, T0, p0, t_ch)
    ks = [k7.wiersz_serii(s_sr["Time"], t) for t in t_ch]
    dp = s_sr["volAverage(p)"][ks] - p0
    e5 = np.abs(dp - wz["dp_Pa"]) / wz["dp_Pa"]
    K5 = {"n_chwil": len(t_ch), "max_e_wz": float(e5.max()), "chwila_max_s": float(t_ch[int(np.argmax(e5))]), "dp_k_Pa": float(dp[-1]),
          "dp_k_wz_Pa": float(wz["dp_Pa"][-1]), "V_siatki_m3": V_h, "limit": LIMIT_T07, "status": _status(float(e5.max()) <= LIMIT_T07)}
    cz = k7.czas_biegu(case / "log.rhoPimpleFoam")
    n = pb["n"]
    K12 = {"zegar_solvera_s": solv["czas_s"], "ClockTime_s": cz["ClockTime_s"], "ExecutionTime_s": cz["ExecutionTime_s"],
           "zegar_importu_s": pb["import"]["czas_s"], "n_komorek": n, "n_krokow": solv["n_krokow"], "dt_s": dts, "rdzenie": 1,
           "us_na_komorke_krok": solv["czas_s"] / (n * solv["n_krokow"]) * 1e6 if n and solv["n_krokow"] else None,
           "katalog_przypadku": solv.get("katalog_biegu")}
    met = metryki_sond(case, ids, okno)
    chw = cfd.czasy_zapisu(case)
    sp = k7.srednie_pol(case, chw, n, Vc)
    O3 = {"T_max_K": float(np.max(s_mx["max(T)"])), "t_T_max_s": float(s_mx["Time"][int(np.argmax(s_mx["max(T)"]))]),
          "T_min_K": float(np.min(s_mn["min(T)"])), "udzial_masy_T_ponad_karte": {c: sp[c]["udzial_masy_T_ponad_karte"] for c in chw}}
    return {"K4": K4, "K5": K5, "K12": K12, "met": met, "O3": O3, "dp_sr": {"t": s_sr["Time"], "dp": s_sr["volAverage(p)"] - p0},
            "chwile_zapisu": chw}


def _przebieg(out: Path, res: dict) -> None:
    K = res["kontrole"]
    kw0 = json.loads((ROOT / CARD_REL).read_text(encoding="utf-8"))
    K["K1"], sha, _, _ = wejscia(out, kw0)
    res["wejscia_sha256"], res["wejscia_sha256_po"] = sha["przed"], sha["po"]
    kat = out / "wejscia"
    kw = json.loads((kat / "warianty.json").read_text(encoding="utf-8"))
    kc = karta_bazowa(kw, kat / "case_CFD.json")
    k0 = json.loads((kat / "case_0D.json").read_text(encoding="utf-8"))
    fl, rm, kp = k0["fluid"], k0["source"]["rekord_M07"], float(k0["source"]["kp"])
    okno = (float(rm["okno_s"][0]), float(rm["okno_s"][1]))
    geo = k7.geometria(kc, k0)
    sciany = {s["nazwa"]: s for s in kc["sciany"]}

    # K2: karta wariantów, strefa A02, obszar czujnika
    kontr = kontrola_wariantow(kw, kc)
    d = out / "cfd"
    d.mkdir()
    m07 = luk.replay(kat / "P_LI-E1.csv", rm["port"], okno)
    luk.zapisz(m07, d, "LI-E1")
    t_p, P = np.asarray(m07["t_s"], float), np.asarray(m07["P_W"], float)
    _, c0d = k7._csv_kol(kat / "cisnienia.csv")
    kc_a = copy.deepcopy(kc)
    kc_a["strefa"]["bok_m"] = float(kw["strefa_wariant"]["bok_m"])
    box_a = k7.strefa_box(kc_a)
    Tz = k7.szacunek_T_strefy(t_p, kp * P, c0d[:, 1], box_a["V_m3"], float(fl["initial_T_K"]), float(fl["initial_p_abs_Pa"]), float(fl["gamma"]))
    T_lim = float(kc["strefa"]["pochodzenie"]["rozmiar"]["T_max_K"])
    R_pkt = obszar_czujnika(kw["obszar_czujnika"], geo, sciany)
    s5 = kw["sonda_oceniana"]["sensor_id"]
    sondy_lista = list(kc["sondy"]["lista"]) + R_pkt
    ids = [s["sensor_id"] for s in sondy_lista]
    ids_R = [s["sensor_id"] for s in R_pkt]
    etyk = (kw["strefa_wariant"]["pochodzenie"].get("etykieta") == k7.ETYKIETA_ZAL and kw["obszar_czujnika"]["pochodzenie"].get("etykieta")
            == k7.ETYKIETA_ZAL and bool(kw["sonda_oceniana"].get("pochodzenie")) and s5 in [s["sensor_id"] for s in kc["sondy"]["lista"]])
    a_z_wariantu = {float(x["bok_m"]) for x in kw["biegi"] if x["id"] != "B"} - {float(kc["strefa"]["bok_m"])}
    K["K2"] = {"kontrola_wariantow": kontr, "strefa_wariant": {**box_a, "w_walcu": k7.strefa_w_walcu(box_a, geo), "T_z_max_K": float(np.max(Tz)),
                                                                "T_max_reguly_K": T_lim},
               "obszar": {"n_punktow": len(R_pkt), "oczekiwane": N_OBSZARU, "punkty": R_pkt,
                          "kat_pokrywy_deg": math.degrees(math.asin(0.5 * float(kw["obszar_czujnika"]["pokrywa"]["szerokosc_m"]) / geo["promien_m"]))},
               "etykiety": etyk, "sonda_oceniana": s5,
               "status": _status(k7.strefa_w_walcu(box_a, geo) and float(np.max(Tz)) <= T_lim and len(R_pkt) == N_OBSZARU and etyk
                                 and a_z_wariantu == {box_a["dims_m"][0]})}

    # siatki (unikalne pary h, bok) i przygotowanie biegów
    pary = {}
    for b in kw["biegi"]:
        pary.setdefault((float(b["h_m"]), float(b["bok_m"])), []).append(b["id"])
    sia = {}
    for (h, a), bb in pary.items():
        sid = "LI-CYL-CFD-h040" if (h, a) == (kontr["baza"]["h_m"], kontr["baza"]["bok_m"]) else f"LI-CYL-CFD-h{h * 1000:.3f}-a{a:.2f}"
        kc_s = copy.deepcopy(kc)
        kc_s["strefa"]["bok_m"] = a
        g = siatka.zbuduj_grupy(geo, {"id": sid, "h_m": h}, d / "siatki" / sid, kc["sciany"], strefa=k7.strefa_box(kc_s))
        for i in bb:
            sia[i] = {"id": sid, "msh": g["msh"], "mapa": g["mapa"]}
    biegi = {b["id"]: b for b in kw["biegi"]}
    with cf.ThreadPoolExecutor(max_workers=len(biegi)) as ex:
        pb = dict(zip(biegi, ex.map(lambda i: _przygotuj_bieg(out, biegi[i], kc, k0, geo, sia[i], m07, kontr, sondy_lista), biegi)))
    res["siatki"] = {i: {"id": sia[i]["id"], "msh": k7._rel(sia[i]["msh"], out), "n_komorek": pb[i]["n"], "import": pb[i]["import"],
                         "strefa": pb[i]["strefa"], "case": k7._rel(pb[i]["case"], out)} for i in biegi}
    K3b = {i: pb[i]["K3"] for i in biegi}
    oh, od = kw["osie_T09"]["h"], kw["osie_T09"]["dt"]
    N_h = [pb[i]["n"] for i in oh]
    r_h = r_osi_h(N_h)
    own = {i: zbieznosc.siatka_przypadku(pb[i]["case"])["owner_sha256"] for i in od}
    ok3 = (all(k["status"] == "PASS" for k in K3b.values()) and N_h[0] < N_h[1] < N_h[2] and all(R_MIN <= r <= R_MAX for r in r_h)
           and len(set(own.values())) == 1 and len({pb[i]["n"] for i in od}) == 1)
    K["K3"] = {"biegi": {i: {k: v for k, v in K3b[i].items() if k not in ("gmsh_grupy",)} for i in biegi}, "N_osi_h": N_h, "r_osi_h": r_h,
               "r_zakres": [R_MIN, R_MAX], "owner_osi_dt": own, "status": _status(ok3)}

    # biegi równolegle na dysku WSL
    znacz = f"K068_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    t_start = dt.datetime.now().astimezone()
    with cf.ThreadPoolExecutor(max_workers=len(biegi)) as ex:
        solv = dict(zip(biegi, ex.map(lambda i: cfd.uruchom_wsl(pb[i]["case"], f"{znacz}_{i}"), biegi)))
    res["solver"] = {i: {k: solv[i].get(k) for k in ("polecenie", "kod", "czas_s", "zakonczony", "n_krokow", "katalog_biegu")} for i in biegi}
    res["solver_zegar_lacznie_s"] = (dt.datetime.now().astimezone() - t_start).total_seconds()
    zle = [i for i in biegi if solv[i]["kod"] != 0 or not solv[i]["zakonczony"]]
    if zle:
        res["blokada"] = {"przyczyna": f"rhoPimpleFoam: biegi {zle} z kodem {[solv[i]['kod'] for i in zle]}",
                          "warunek_odblokowania": "sprawdzić log.rhoPimpleFoam, naprawić przypadek, powtórzyć K06.8"}
        raise K068Error("E_SOLVER", res["blokada"]["przyczyna"])

    an = {i: _analiza_biegu(out, biegi[i], pb[i], solv[i], k0, t_p, P, ids) for i in biegi}
    K["K4"] = {"biegi": {i: an[i]["K4"] for i in biegi}, "status": _status(all(an[i]["K4"]["status"] == "PASS" for i in biegi))}
    K["K5"] = {"biegi": {i: an[i]["K5"] for i in biegi}, "status": _status(all(an[i]["K5"]["status"] == "PASS" for i in biegi))}
    K["K6"] = {**tozsamosc(pb["B"]["case"], ROOT / K067_CASE_REL), "referencja": K067_CASE_REL}
    K["K6"]["status"] = _status(K["K6"]["ok"])

    # T09 (K7, K8)
    M = {i: an[i]["met"]["metryki"] for i in biegi}
    K["K7"] = ocena_osi_sondy("h", [(i, pb[i]["case"]) for i in oh], M, s5, LIMIT_H)
    K["K8"] = ocena_osi_sondy("dt", [(i, pb[i]["case"]) for i in od], M, s5, LIMIT_DT)
    for k in ("K7", "K8"):
        K[k]["werdykt"] = ocena_t09([K[k]["pik"]["werdykt"], K[k]["impuls"]["werdykt"]])
        K[k]["status"] = K[k]["werdykt"]
    t09 = ocena_t09([K["K7"]["werdykt"], K["K8"]["werdykt"]])

    # metryki (K9) i U95 (K10)
    with open(out / "metryki.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("bieg,sensor_id,pik_Pa,t_piku_s,impuls_Pa_s,n_probek\n")
        for i in biegi:
            for sid in ids:
                m = M[i][sid]
                f.write(f"{i},{sid},{m['pik_Pa']!r},{m['t_piku_s']!r},{m['impuls_Pa_s']!r},{m['n_probek']}\n")
    K["K9"] = {"n_wierszy": len(biegi) * len(ids), "plik": "metryki.csv", "p0_Pa": {i: an[i]["met"]["p0_Pa"] for i in biegi},
               "status": _status(all(np.isfinite([M[i][s][k] for i in biegi for s in ids for k in ("pik_Pa", "impuls_Pa_s")])))}
    serie = {i: {"t": an[i]["met"]["t"], "f": an[i]["met"]["f"], "ids": an[i]["met"]["ids"]} for i in biegi}
    sk = skladniki(M, serie, ids_R, okno, s5)
    u = kw["U95_modelu"]
    U = {met: u95_mc([sk[met][s] for s in SKLADNIKI], u["n_probek"], u["ziarno"], u["kwantyl"]) for met in ("pik_Pa", "impuls_Pa_s", "krzywa")}
    with open(out / "skladniki_U95.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("metryka,skladnik,c_wzgl,punkt\n")
        for met in ("pik_Pa", "impuls_Pa_s", "krzywa"):
            for s in SKLADNIKI:
                f.write(f"{met},{s},{sk[met][s]!r},{sk[met]['polozenie_punkt'] if s == 'polozenie' else ''}\n")
            f.write(f"{met},U95_MC,{U[met]['U95']!r},\n")
    K["K10"] = {"skladniki": sk, "U95": U, "metoda": u, "n_punktow_obszaru": len(ids_R),
                "status": _status(all(np.isfinite(sk[m][s]) and sk[m][s] >= 0 for m in ("pik_Pa", "impuls_Pa_s", "krzywa") for s in SKLADNIKI)
                                  and len(ids_R) == N_OBSZARU)}

    # przypadki błędne (K11)
    K["K11"] = przypadki_bledne(out, kw, kc, geo, sciany, an["B"]["met"], ids, okno)
    K["K12"] = {"biegi": {i: an[i]["K12"] for i in biegi}, "biegi_rownolegle": len(biegi), "zegar_serii_s": res["solver_zegar_lacznie_s"],
                "status": _status(all(all(v is not None and (not isinstance(v, (int, float)) or v > 0) for v in an[i]["K12"].values())
                                      and "WSL" in str(an[i]["K12"]["katalog_przypadku"]) for i in biegi))}

    # obserwacje (bez progu)
    dps = {i: an[i]["dp_sr"] for i in biegi}
    Mdp = {i: {"sr": zbieznosc.pik_impuls(dps[i]["t"], dps[i]["dp"], okno)} for i in biegi}
    O1 = {"srednia_komory": {"h": ocena_osi_sondy("h", [(i, pb[i]["case"]) for i in oh], Mdp, "sr", LIMIT_H),
                             "dt": ocena_osi_sondy("dt", [(i, pb[i]["case"]) for i in od], Mdp, "sr", LIMIT_DT)}}
    for sid in [s["sensor_id"] for s in kc["sondy"]["lista"] if s["sensor_id"] != s5]:
        O1[sid] = {"h": ocena_osi_sondy("h", [(i, pb[i]["case"]) for i in oh], M, sid, LIMIT_H),
                   "dt": ocena_osi_sondy("dt", [(i, pb[i]["case"]) for i in od], M, sid, LIMIT_DT)}
    O2 = {}
    for i in ("h3", "a030", "dt3"):
        O2[i] = {met: max(abs(M[i][p][met] - M[i][s5][met]) / M[i][s5][met] for p in ids_R) for met in ("pik_Pa", "impuls_Pa_s")}
    w5 = {i: (serie[i]["t"] <= 0.005 + TOL_CZASU) for i in biegi}
    j5 = ids.index(s5)
    O5 = {i: przesuniecie(serie[i]["t"], serie[i]["f"][:, j5], serie["B"]["t"], serie["B"]["f"][:, j5], (0.0, 0.005)) for i in biegi if i != "B"}
    res["obserwacje"] = {"O1_T09_inne": O1, "O2_polozenie_w_innych_biegach": O2, "O3_T": {i: an[i]["O3"] for i in biegi},
                         "O4_GCI": {k: {m: {"rzad_p": K[k][m]["rzad_p"], "GCI3": K[k][m]["GCI3"], "uwaga": K[k][m]["gci_uwaga"]}
                                        for m in ("pik", "impuls")} for k in ("K7", "K8")},
                         "O5_rho_S5_0_5ms": O5, "O5_uwaga": "ρ na oknie (0; 5 ms] wobec B (mianownik: zakres B w tym oknie)",
                         "max_rozrzut_sond_B_Pa": float(np.max(serie["B"]["f"].max(axis=1) - serie["B"]["f"].min(axis=1)))}
    res["wynik"] = {"T09": t09, "sonda": s5, "okno_s": list(okno), "metryki_S5": {i: M[i][s5] for i in biegi},
                    "U95_modelu": {m: U[m]["U95"] for m in U}, "skladniki": {m: {s: sk[m][s] for s in SKLADNIKI} for m in sk},
                    "n_sond": len(ids), "ids": ids, "sondy_biegow": {i: pb[i]["sondy"] for i in biegi},
                    "pliki": {"metryki": "metryki.csv", "skladniki": "skladniki_U95.csv"}}
    res["_wykres"] = {"serie": serie, "ids": ids, "s5": s5, "M": M, "sk": sk, "U": U, "R_pkt": R_pkt, "K7": K["K7"], "K8": K["K8"],
                      "dps": dps, "okno": okno}


# ======================= przypadki błędne (K11) =======================
def przypadki_bledne(out: Path, kw: dict, kc: dict, geo: dict, sciany: dict, metB: dict, ids: list[str], okno) -> dict:
    b = out / "bledne"
    b.mkdir()
    przed = len(cfd.WYWOLANIA_SOLVERA)
    wy = {}
    kw1 = copy.deepcopy(kw)
    h2 = [x["h_m"] for x in kw1["biegi"] if x["id"] == "h2"][0]
    for x in kw1["biegi"]:
        if x["id"] == "dt2":
            x["h_m"] = h2
    k7._zapisz_json(b / "X1_warianty.json", kw1)
    wy["X1"] = k7._probuj(lambda: kontrola_wariantow(kw1, kc), "E_OS")
    ob2 = copy.deepcopy(kw["obszar_czujnika"])
    ob2["x_m"] = [X2_X_M]
    wy["X2"] = k7._probuj(lambda: obszar_czujnika(ob2, geo, sciany), "E_SONDA_POZA_DOMENA")
    wy["X3"] = k7._probuj(lambda: sprawdz_punkt_obszaru(X3_SLAD, kw["obszar_czujnika"], geo, sciany), "E_OBSZAR")
    j = ids.index(kw["sonda_oceniana"]["sensor_id"])
    w = metB["t"] <= X4_KONIEC_S + TOL_CZASU
    wy["X4"] = k7._probuj(lambda: zbieznosc.pik_impuls(metB["t"][w], metB["f"][w, j], okno), "E_OKNO")
    o5 = zbieznosc.ocena_osi([100.0, 100.5, 102.0], LIMIT_H, 1.4, 1.4)
    wy["X5"] = {"odmowa": o5["werdykt"] == "BLOCKED", "kod": o5["kod"], "werdykt": o5["werdykt"], "oczekiwany": "E_NIEUPORZADKOWANA",
                "zgodny": o5["werdykt"] == "BLOCKED" and o5["kod"] == "E_NIEUPORZADKOWANA"}
    x6a = k7._probuj(lambda: u95_mc([0.01, float("nan"), 0.0, 0.0], 1000, 1, 0.95), "E_SKLADNIK")
    x6b = k7._probuj(lambda: u95_mc([0.01, -0.01, 0.0, 0.0], 1000, 1, 0.95), "E_SKLADNIK")
    wy["X6"] = {"nan": x6a, "ujemny": x6b, "zgodny": x6a["zgodny"] and x6b["zgodny"]}
    kopia = b / "X7_case_CFD.json"
    raw = (out / "wejscia" / "case_CFD.json").read_bytes()
    kopia.write_bytes(raw.replace(b'"bok_m": 0.27', b'"bok_m": 0.28', 1))
    wy["X7"] = k7._probuj(lambda: karta_bazowa(kw, kopia), "E_WEJSCIE")
    wy["X7"]["zmieniony_bajt"] = kopia.read_bytes() != raw
    po = len(cfd.WYWOLANIA_SOLVERA)
    ok = all(v["zgodny"] for v in wy.values()) and po == przed and wy["X7"]["zmieniony_bajt"]
    return {**wy, "wywolania_solvera": po - przed, "n_zgodnych": sum(bool(v["zgodny"]) for v in wy.values()), "n": len(wy), "status": _status(ok)}


# ======================= uruchomienie =======================
def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K06.8-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "wejscia").mkdir()
    import matplotlib
    env = env_versions() | {"matplotlib": matplotlib.__version__}
    res = {"run_id": run_id, "stage": "K06", "increment": "K06.8 T09 zbieżność h i Δt dla sondy Li E1 (S5) + składniki U95 modelu (P6b)",
           "rodzaj": "weryfikacja numeryczna (zbieżność) i budżet niepewności modelu na wejściu Replay z publikacji, " + ETYKIETA,
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env,
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "karta": CARD_REL, "karta_sha256": sha256_file(ROOT / CARD_REL),
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k06_8"] + sys.argv[1:]),
           "parametry": {"limit_h": LIMIT_H, "limit_dt": LIMIT_DT, "r_zakres": [R_MIN, R_MAX], "limit_T07": LIMIT_T07, "limit_m": LIMIT_M,
                         "szum_T09": zbieznosc.SZUM, "tol_h": TOL_H, "tol_czasu_s": TOL_CZASU, "tol_poz_m": TOL_POZ,
                         "chwile_K6": list(CHWILE_K6), "pola_K6": list(POLA_K6), "n_obszaru": N_OBSZARU,
                         "X2_x_m": X2_X_M, "X3_slad_m": X3_SLAD, "X4_koniec_s": X4_KONIEC_S},
           "kontrole": {}, "blad": None}
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res)
        except Exception as e:  # odmowa karty, blokada importu/solvera albo błąd łańcucha: zapis zamiast wywrócenia
            res["blad"] = f"{type(e).__name__}: {e}"
    wyk = res.pop("_wykres", None)
    res["audyt_otwarc"] = {"pliki": list(audyt), "pod_tests": [p for p in audyt if p.startswith("tests/")],
                           "oracle": [p for p in audyt if "technical-oracles" in p]}
    of = out / "cfd" / "B" / "case" / "wersja_openfoam.txt"
    env["openfoam"] = of.read_text(encoding="utf-8").strip() if of.exists() else None
    K = res["kontrole"]
    K["K13"] = {"audyt_pod_tests": res["audyt_otwarc"]["pod_tests"], "audyt_oracle": res["audyt_otwarc"]["oracle"],
                "wersje": {k: env.get(k) for k in ("python", "numpy", "gmsh", "matplotlib", "openfoam")},
                "status": _status(not res["audyt_otwarc"]["pod_tests"] and not res["audyt_otwarc"]["oracle"]
                                  and all(env.get(k) for k in ("python", "numpy", "gmsh", "matplotlib", "openfoam")))}
    tech = [f"K{i}" for i in (1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13)]
    if res.get("blokada"):
        res["status"] = "BLOCKED"
    elif res["blad"] is not None or not all((K.get(k) or {}).get("status") == "PASS" for k in tech):
        res["status"] = "FAIL"
    else:
        res["status"] = res["wynik"]["T09"]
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
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "0.9",
                         "grid.linewidth": 0.6, "axes.edgecolor": "0.6", "font.size": 9})
    s, ids, s5, M = d["serie"], d["ids"], d["s5"], d["M"]
    j5 = ids.index(s5)
    kol = {"B": "#222222", "h2": "#4c78a8", "h3": "#1f3d7a", "dt2": "#e45756", "dt3": "#9c1f1f", "a030": "#54a24b"}
    opis = {"B": "B (h 0,04 m, Δt 10 µs, strefa 0,27 m)", "h2": "h2 (h/1,4)", "h3": "h3 (h/1,4²)", "dt2": "dt2 (Δt/2)",
            "dt3": "dt3 (Δt/4)", "a030": "a030 (strefa 0,30 m)"}
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    fig.suptitle(f"K06.8: zbieżność h i Δt dla sondy {s5} (czujnik dp) i składniki U95 modelu — CFD Li E1 na mocy K03.4, kₚ 0,5 "
                 f"(bez strojenia, bez krzywych Li)\n{res['run_id']}   T09: {res['wynik']['T09']}   status: {res['status']}", fontsize=10)
    a = ax[0, 0]
    for i in s:
        a.plot(s[i]["t"] * 1e3, s[i]["f"][:, j5] / 1e3, color=kol[i], lw=0.9, label=opis[i])
    a.set(xlabel="t [ms]", ylabel=f"p_rise sondy {s5} [kPa]", title=f"Przyrost ciśnienia {s5}, okno (0; {d['okno'][1] * 1e3:.2f}] ms")
    a.legend(fontsize=7, loc="lower right")
    for a, (t0, t1), tyt in ((ax[0, 1], (0.0, 6.0), "Początek: fala (0–6 ms)"), (ax[0, 2], (56.0, d["okno"][1] * 1e3), "Koniec okna: pik")):
        for i in s:
            w = (s[i]["t"] * 1e3 >= t0) & (s[i]["t"] * 1e3 <= t1 + 1e-6)
            a.plot(s[i]["t"][w] * 1e3, s[i]["f"][w, j5] / 1e3, color=kol[i], lw=0.9)
            if t0 > 0:
                m = M[i][s5]
                a.plot(m["t_piku_s"] * 1e3, m["pik_Pa"] / 1e3, "o", color=kol[i], ms=4)
        a.set(xlabel="t [ms]", ylabel=f"p_rise {s5} [kPa]", title=tyt)
    a = ax[1, 0]
    for k, os_, mk in (("K7", "h", "o"), ("K8", "Δt", "s")):
        for met, ls in (("pik", "-"), ("impuls", "--")):
            f = d[k][met]["f"]
            a.plot([1, 2, 3], [(x / f[0] - 1.0) * 100 for x in f], ls, marker=mk, label=f"oś {os_}: {met} (ε₂₃ {d[k][met]['eps23'] * 100:.3f}%, "
                                                                                    f"{d[k][met]['werdykt']})")
    a.axhline(0, color="0.5", lw=0.6)
    a.set(xticks=[1, 2, 3], xticklabels=["poziom 1 (B)", "poziom 2", "poziom 3"], ylabel="zmiana wobec B [%]",
          title="T09: pik i impuls S5 na poziomach (progi ε₂₃: h 5%, Δt 3%)")
    a.legend(fontsize=7)
    a = ax[1, 1]
    sk, U = d["sk"], d["U"]
    x = np.arange(len(SKLADNIKI))
    for k, (met, nm) in enumerate((("pik_Pa", "pik"), ("impuls_Pa_s", "impuls"), ("krzywa", "krzywa ρ"))):
        v = [sk[met][c] * 100 for c in SKLADNIKI]
        a.bar(x + (k - 1) * 0.27, v, width=0.26, label=f"{nm}: U95 {U[met]['U95'] * 100:.3f}%")
    a.set(xticks=x, xticklabels=["siatka h", "krok Δt", "położenie", "strefa"], ylabel="składnik c [% wartości B]",
          title="Składniki U95 modelu (S5) i U95 Monte Carlo")
    a.legend(fontsize=7)
    a = ax[1, 2]
    R = d["R_pkt"]
    v = np.array([(M["B"][p["sensor_id"]]["pik_Pa"] / M["B"][s5]["pik_Pa"] - 1.0) * 100 for p in R])
    sc = a.scatter([p["theta_deg"] for p in R], [p["x_m"] for p in R], c=v, cmap="RdBu_r", s=90, vmin=-np.max(np.abs(v)), vmax=np.max(np.abs(v)))
    a.plot([180], [0.40], "k+", ms=12)
    a.annotate(s5, (180, 0.40), xytext=(6, 6), textcoords="offset points", fontsize=8)
    a.axvspan(90 - res["kontrole"]["K2"]["obszar"]["kat_pokrywy_deg"], 90 + res["kontrole"]["K2"]["obszar"]["kat_pokrywy_deg"],
              color="0.85", zorder=0)
    a.text(90, 0.505, "pokrywa", ha="center", fontsize=7, color="0.4")
    a.set(xlabel="θ [°] (0 = +y, 90 = +z, 180 = −y)", ylabel="x [m]", xticks=range(0, 360, 45),
          title="Obszar czujnika: pik wobec S5 (bieg B) [%]")
    fig.colorbar(sc, ax=a, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / "K06_8_zbieznosc.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs))
    r = json.loads((out / "results.json").read_text(encoding="utf-8"))
    print(out, r["status"], r.get("blad"))
    return 0 if r["status"] in ("PASS", "BLOCKED", "FAIL") and r.get("blad") is None else 1


if __name__ == "__main__":
    sys.exit(main())

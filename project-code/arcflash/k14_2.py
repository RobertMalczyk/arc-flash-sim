"""Przebieg K14.2 (C1) — synchronizacja widoków przypadku V3 na wspólnym zegarze CFD K15.3b P1: pola p, T, U (M10), sondy S1–S4
(K15.3c), θ(t) z przyjętej historii M12, siły (amplituda DP × *CLOAD K15.4a) i u_c panelu (K15.4a) (T48, T16, T47).

Zegar wspólny: t = t_solver CFD K15.3b P1 − t_znacznik (t_od pierwszego odcinka księgi z Q_J > 0); zegar CCX = zegar CFD (amplituda
TIME=TOTAL TIME z serii przebiegi.csv K15.3b). Widoki klatkowe (pola, panel z plikiem VTU) wyznaczają klatki, widoki seryjne (sondy,
klapa, siły) są próbkowane w chwilach klatek bez interpolacji. Kontrole widoku: E_RUN_ID (index, results_run_id), E_MESH_ID (deklaracja,
tablica, lancuch), E_ZEGAR (znacznik, siatka, pvd, ksiega, wartosc), E_SONDA (polozenie), E_ODCZYT. Widok z niespełnioną kontrolą ma
BLOKADA we wszystkich klatkach i nie ma wartości. Wykres rysuje wyłącznie z CSV (synchronizacja.csv, zegar_wzorcowy.csv).

Uruchomienie:  python -X utf8 -m arcflash.k14_2 [--runs runs]
Wykres z CSV:  python -X utf8 -m arcflash.k14_2 --wykres <katalog przebiegu>
Kryteria: raporty/K14_2_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K14_2_wzorzec.json).
Korzeń przebiegów źródłowych: zmienna ARCFLASH_RUNS (domyślnie ROOT/runs).
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import functools
import io
import json
import math
import os
import re
import shutil
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import cfd, encje
from . import wyniki_cfd as M10
from .k00 import ROOT, code_hash, env_versions
from .k14_1 import _J, _k, _pvd, _txt, czytaj_csv, korzen, status_index
from .karty_ccx import czytaj_przemieszczenia
from .k15_3b import K153bError, serie
from .k15_3c import K153cError, czytaj_sondy_starty
from .manifest import sha256_file

SPEC_REL = "raporty/K14_2_specyfikacja.md"
UZUP_REL = "raporty/K14_2_specyfikacja_uzupelnienie.md"
UZUP2_REL = "raporty/K14_2_specyfikacja_uzupelnienie_2.md"
UZUP3_REL = "raporty/K14_2_specyfikacja_uzupelnienie_3.md"
SPEC_B_REL = "raporty/K15_5b_specyfikacja.md"   # część B: K14.2b (P1 NaN u_c, P2 SHA plików u(t), X19, X20)
TOL_U_DAT = 1e-9       # E_ZEGAR wartosc PANEL_U: |u_c − u_y,dat| ≤ 10⁻⁹·skala (próg S3 wobec .dat; uzupełnienie 3, V5)
KARTA_REL = "inputs/fixture_TECH/K14_2/karta_K14_2.json"
WIDOKI = ("POLE_p", "POLE_T", "POLE_U", "SONDA_S1_wyl", "SONDA_S2_luk", "SONDA_S3_panel", "SONDA_S4_otoczenie", "KLAPA", "SILY",
          "PANEL_U")
SONDY = ("SONDA_S1_wyl", "SONDA_S2_luk", "SONDA_S3_panel", "SONDA_S4_otoczenie")
TOL_T = 1e-9           # zgodność chwil: klatka, próbka, siatki, PVD, wiersz funkcji solvera (spec. §3)
TOL_ZEGARA = 1e-3      # E_ZEGAR wartosc: |x − x_ref| ≤ 10⁻³·skala (T48: wykres ±0,1% skali)
TOL_THETA = 1e-12      # E_ZEGAR ksiega: θ historii = θ księgi [rad]
TOL_POL = 1e-9         # E_SONDA polozenie [m]
TOL_P0 = 1e-6          # E_ZEGAR znacznik: p0_Pa nagłówka amplitudy = p₀ zegara [Pa]
KOLUMNY = ["klatka", "t_s", "widok", "status", "kody", "zrodlo_run_id", "katalog", "mesh_id", "etykieta_zrodla", "t_zrodla_s",
           "wielkosc", "typ", "operator", "wartosc", "jednostka", "plik_klatki", "sha256_klatki", "plik_wartosci", "typ_obserwacji",
           "odniesienie", "polozenie_m", "komorka"]
PNG = "K14_2_wykres.png"
BLEDY_ODCZYTU = (OSError, KeyError, ValueError, IndexError, TypeError, ET.ParseError, M10.WynikiError, K153bError, K153cError,
                 tarfile.TarError, json.JSONDecodeError)

P_AMP = "ccx/dyn/obciazenie_amp.inp"
P_CLOAD = "ccx/dyn/obciazenie_cload.inp"
P_FEA = "ccx/dyn/fea.inp"
P_SILY = "obciazenie/FEA_S/sily.csv"
P_PARA = "siatki/FEA_S/para.json"
P_INDEKS = "scena/indeks_czasu.csv"
P_PVD = "scena/przebieg.pvd"
P_U = "przebieg_u.csv"
P_DAT = "ccx/dyn/dyn.dat"


# ======================= odczyt z buforem (klucz: ścieżka, czas modyfikacji, rozmiar) =======================
def _st(p: Path) -> tuple:
    s = Path(p).stat()
    return (str(Path(p).resolve()), s.st_mtime_ns, s.st_size)


@functools.lru_cache(maxsize=8)
def _siatka_k(klucz: tuple) -> M10.Siatka:
    return M10.Siatka(Path(klucz[0]).parent.parent.parent)


def _siatka(case: Path) -> M10.Siatka:
    return _siatka_k(_st(Path(case) / "constant/polyMesh/points"))


@functools.lru_cache(maxsize=64)
def _pole_k(klucz: tuple, case: str, chwila: str, nazwa: str, n: int) -> np.ndarray:
    return M10.czytaj_pole(Path(case), chwila, nazwa, n)["wartosci"]


def _pole(case: Path, chwila: str, nazwa: str) -> np.ndarray:
    return _pole_k(_st(Path(case) / chwila / nazwa), str(case), chwila, nazwa, _siatka(case).n_kom)


@functools.lru_cache(maxsize=32)
def _sciana_k(klucz: tuple, case: str, chwila: str, plat: str) -> dict:
    return M10.wartosci_sciany(Path(case), chwila, plat, _siatka(Path(case)))


def _sciana(case: Path, chwila: str, plat: str) -> dict:
    return _sciana_k(_st(Path(case) / chwila / "p"), str(case), chwila, plat)


@functools.lru_cache(maxsize=16)
def _mesh_poly_k(klucz: tuple, case: str, a: str, b: str) -> str:
    return encje.mesh_id_polymesh(Path(case), a, b)


@functools.lru_cache(maxsize=16)
def _inp_k(klucz: tuple) -> dict:
    return encje.czytaj_inp(Path(klucz[0]))


def mesh_z_plikow(deklarowany: str, sciezka: Path, cfd_: bool) -> str:
    """mesh_id przeliczony z plików z prefiksem (case_id:siatka) deklaracji: polyMesh (M04 mesh_id_polymesh) albo treść INP (M04)."""
    cz = str(deklarowany).split(":")
    if len(cz) != 3:
        return f"<nieczytelna deklaracja {deklarowany!r}>"
    if cfd_:
        return _mesh_poly_k(_st(Path(sciezka) / "constant/polyMesh/points"), str(sciezka), cz[0], cz[1])
    return encje.mesh_id_inp_tresci(_inp_k(_st(sciezka))["tresc"], cz[0], cz[1])


@functools.lru_cache(maxsize=4)
def _serie_k(klucz: tuple, case: str, dts: float, t_end: float, prec: int) -> dict:
    return serie(Path(case), 0.0, dts, t_end, prec)


@functools.lru_cache(maxsize=4)
def _naglowki_k(klucz: tuple, obj: str) -> dict:
    s = czytaj_sondy_starty(Path(klucz[0]), obj, "p")
    return {"polozenia": s["polozenia"], "naglowki_rowne": s["naglowki_rowne"], "n_plikow": s["n_plikow"]}


@functools.lru_cache(maxsize=4)
def _area_k(klucz: tuple, obj: str) -> float:
    with tarfile.open(klucz[0], "r:gz") as tf:
        for m in tf.getmembers():
            cz = m.name.split("/")
            if m.isfile() and len(cz) == 4 and cz[0] == "postProcessing" and cz[1] == obj:
                mm = re.search(r"^#\s*Area\s*:\s*(\S+)", tf.extractfile(m).read().decode("utf-8"), re.M)
                if mm:
                    return float(mm.group(1))
    raise ValueError(f"brak nagłówka '# Area' obiektu {obj} w {Path(klucz[0]).name}")


@functools.lru_cache(maxsize=8)
def _sondy_csv_k(klucz: tuple) -> dict:
    """sondy_cisnienia.csv (K15.3c; separator ';') → {sensor_id: {t_s (tekst), p_rise_Pa, odniesienie_rise}}."""
    out: dict = {}
    with open(klucz[0], encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            d = out.setdefault(r["sensor_id"], {"t_txt": [], "t": [], "x": [], "odn": []})
            d["t_txt"].append(r["t_s"])
            d["t"].append(float(r["t_s"]))
            d["x"].append(float(r["p_rise_Pa"]))
            d["odn"].append(r["odniesienie_rise"])
    return out


@functools.lru_cache(maxsize=8)
def _sha_k(klucz: tuple) -> str:
    return sha256_file(Path(klucz[0]))


def _sha(p: Path) -> str:
    return _sha_k(_st(p))


@functools.lru_cache(maxsize=4)
def _dat_punkt_k(klucz: tuple) -> dict:
    """u_y węzła zbioru PUNKT z bloków przemieszczeń .dat CCX (bez postaci własnych): {t, u_y, n_wezlow}."""
    B = [b for b in czytaj_przemieszczenia(Path(klucz[0]), "PUNKT") if b["postac"] is None]
    nw = sorted({len(b["U"]) for b in B})
    if nw != [1]:
        raise ValueError(f"{Path(klucz[0]).name}: zbiór PUNKT ma {nw} węzłów w blokach (oczekiwany 1)")
    return {"t": np.array([float(b["czas"]) for b in B]), "u_y": np.array([float(next(iter(b["U"].values()))[1]) for b in B])}


def _csv_wiersze(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ======================= czas: indeksy z tolerancją =======================
def _indeksy(ts: np.ndarray, q) -> np.ndarray:
    """Dla każdej chwili q indeks w posortowanym ts z |ts − q| ≤ TOL_T, inaczej −1 (bez najbliższej próbki poza tolerancją)."""
    q = np.atleast_1d(np.asarray(q, float))
    if ts.size == 0:
        return np.full(q.size, -1)
    j = np.clip(np.searchsorted(ts, q), 1, max(ts.size - 1, 1))
    j0 = np.clip(j - 1, 0, ts.size - 1)
    k = np.where(np.abs(ts[j0] - q) <= np.abs(ts[j] - q), j0, j)
    return np.where(np.abs(ts[k] - q) <= TOL_T, k, -1)


def _w_oknie(t, okno) -> np.ndarray:
    t = np.asarray(t, float)
    return (t >= okno[0] - TOL_T) & (t <= okno[1] + TOL_T)


# ======================= zegar i zegar wzorcowy =======================
def znacznik_ksiegi(path: Path) -> float:
    """t_znacznik = t_od pierwszego odcinka księgi z Q_J > 0 (energia źródła łuku w odcinku)."""
    for r in _csv_wiersze(path):
        if float(r["Q_J"]) > 0:
            return float(r["t_od"])
    raise ValueError(f"{Path(path).name}: brak odcinka z Q_J > 0")


def _chwila_zaplonu(case: Path, zn: float) -> str:
    hit = [c for c in M10.chwile(case) if abs(M10.czas_chwili(case, c) - zn) <= TOL_T]
    if len(hit) != 1:
        raise ValueError(f"brak zapisu pól w chwili zapłonu t₀ = {zn!r} s")
    return hit[0]


def _srednia_platu(case: Path, chwila: str, plat: str) -> float:
    g = _siatka(case).plat(plat)
    w = _sciana(case, chwila, plat)
    return float(np.sum(w["wartosci"] * g["pola_m2"]) / np.sum(g["pola_m2"]))


@functools.lru_cache(maxsize=4)
def _strefy_k(klucz: tuple) -> dict:
    return cfd.czytaj_strefy(Path(klucz[0]).parent.parent.parent)


def _srednia_strefy(case: Path, chwila: str, strefa: str) -> float:
    i = _strefy_k(_st(Path(case) / "constant/polyMesh/cellZones"))[strefa]
    V = _siatka(case).V[i]
    return float(np.sum(_pole(case, chwila, "T")[i] * V) / np.sum(V))


def wzorzec(case: Path, zw: dict, zn: float) -> dict:
    """Zegar wzorcowy z funkcji solvera K15.3b P1 (co krok 10 µs) i z pól zapisu zapłonu (t = 0):
    dp = areaAverage(p) − p₀, F = dp·A (A z nagłówka '# Area'), T̄ łuku = volAverage(T), sondy = kolumny sond − p₀, ṁ = |Σφ| klapa_luk."""
    s = _serie_k(_st(Path(case) / "postProcessing.tar.gz"), str(case), float(zw["dt_s"]), float(zw["t_koniec_s"]), int(zw["precyzja"]))
    c0 = _chwila_zaplonu(case, zn)
    p0 = _srednia_platu(case, c0, zw["plat"])
    T0 = _srednia_strefy(case, c0, zw["strefa_T"])
    pc0 = _pole(case, c0, "p")
    s0 = float(pc0[0] - p0) if float(np.ptp(pc0)) == 0.0 else math.nan
    A = _area_k(_st(Path(case) / "postProcessing.tar.gz"), zw["panel"][0])
    tp = s[zw["panel"][0]]["t"]
    for o in (zw["T_luk"][0], zw["sondy"], zw["klapa_phi"][0]):
        if s[o]["t"].shape != tp.shape or np.abs(s[o]["t"] - tp).max() > TOL_T:
            raise ValueError(f"chwile funkcji {o} ≠ chwile {zw['panel'][0]}")
    pbar = s[zw["panel"][0]]["v"][:, s[zw["panel"][0]]["kol"].index(zw["panel"][1])]
    so = s[zw["sondy"]]["v"][:, 1:]
    t_sol = np.concatenate([[M10.czas_chwili(case, c0)], tp])
    dp = np.concatenate([[0.0], pbar - p0])
    return {"t_s": t_sol - zn, "t_solver_s": t_sol, "dp_Pa": dp, "F_N": dp * A,
            "T_luk_K": np.concatenate([[T0], s[zw["T_luk"][0]]["v"][:, s[zw["T_luk"][0]]["kol"].index(zw["T_luk"][1])]]),
            "sondy_Pa": np.vstack([np.full((1, so.shape[1]), s0), so - p0]),
            "mdot_kg_s": np.concatenate([[math.nan], np.abs(s[zw["klapa_phi"][0]]["v"][:, s[zw["klapa_phi"][0]]["kol"].index(zw["klapa_phi"][1])])]),
            "p0_Pa": p0, "A_m2": A, "chwila_t0": c0,
            "naglowki_sond": _naglowki_k(_st(Path(case) / "postProcessing.tar.gz"), zw["sondy"])}


def _spojnosc(t_nat, x_nat, ref: dict, x_ref: np.ndarray, okno) -> tuple[list[dict], dict]:
    """E_ZEGAR wartosc: |x(t) − x_ref(t)| ≤ TOL_ZEGARA·skala w każdej chwili natywnej w oknie; skala = max |x_ref| w oknie."""
    t_nat, x_nat = np.asarray(t_nat, float), np.asarray(x_nat, float)
    w = _w_oknie(t_nat, okno)
    t_nat, x_nat = t_nat[w], x_nat[w]
    m = _w_oknie(ref["t_s"], okno)
    skala = float(np.nanmax(np.abs(x_ref[m])))
    idx = _indeksy(ref["t_s"], t_nat)
    ok = idx >= 0
    xr = np.where(ok, x_ref[np.where(ok, idx, 0)], math.nan)
    zle = ~ok | np.isnan(xr) | np.isnan(x_nat)
    brak = t_nat[zle]
    d = np.abs(x_nat - xr)[~zle]
    odch = float(d.max()) if d.size else 0.0
    kon = []
    if brak.size:
        kon.append(_k("E_ZEGAR", "wartosc", f"brak wiersza zegara wzorcowego w chwilach {[float(x) for x in brak[:3]]} s ({brak.size})"))
    if odch > TOL_ZEGARA * skala:
        kon.append(_k("E_ZEGAR", "wartosc", f"max |x − x_ref| = {odch!r} > {TOL_ZEGARA}·skala ({TOL_ZEGARA * skala!r})"))
    return kon, {"max_odchylenie": odch, "skala": skala, "tol": TOL_ZEGARA * skala, "n_chwil": int(t_nat.size)}


def deklaracja(nazwa: str, mz: str, sp: dict) -> list[dict]:
    """E_MESH_ID deklaracja: mesh_id przeliczony z plików = mesh_id z karty widoku."""
    if mz != sp["mesh_id"]:
        return [_k("E_MESH_ID", "deklaracja", f"{nazwa}: mesh_id z plików {mz} ≠ deklaracja {sp['mesh_id']}")]
    return []


def kontrola_przebiegu(root: Path, run_id: str) -> list[dict]:
    out = []
    st = status_index(root, run_id)
    if st is None or not str(st).startswith("ODEBRANY"):  # kontrola index
        out.append(_k("E_RUN_ID", "index", f"{run_id}: status w INDEX.jsonl korzenia = {st!r} (wymagany ODEBRANY…)"))
    rj = Path(root) / run_id / "results.json"
    rid = _J(rj).get("run_id") if rj.is_file() else None
    if rid != run_id:  # kontrola results_run_id
        out.append(_k("E_RUN_ID", "results_run_id", f"{run_id}/results.json: run_id {rid!r} ≠ {run_id!r} (obcy przebieg)"))
    return out


# ======================= widoki pól (klatkowe) =======================
def _nat(t, t_zr, x, etykieta, plik, plik_w, **extra) -> dict:
    return {"t": float(t), "t_zrodla": float(t_zr), "wartosc": x, "etykieta": etykieta, "plik": plik, "plik_wartosci": plik_w, **extra}


def widok_pole(n: str, sp: dict, case: Path, Z: dict) -> dict:
    mz = mesh_z_plikow(sp["mesh_id"], case, True)
    kon = deklaracja(n, mz, sp)
    nat = []
    for c in M10.chwile(case):
        t = M10.czas_chwili(case, c)
        if n == "POLE_p":
            x = _srednia_platu(case, c, sp["plat"])
            plik = f"{c}/p"
        elif n == "POLE_T":
            x = _srednia_strefy(case, c, sp["strefa"])
            plik = f"{c}/T"
        else:
            U = _pole(case, c, "U")
            x = float(np.sqrt(np.einsum("ij,ij->i", U, U)).max())
            plik = f"{c}/U"
        nat.append(_nat(t - Z["zn"], t, x, f"zapis {c} (uniform/time)", plik, plik, chwila=c))
    sp_ = None
    if n == "POLE_p":
        p0 = [x["wartosc"] for x in nat if abs(x["t"]) <= TOL_T]  # p₀ = p̄ w zapisie zapłonu
        if len(p0) != 1:
            raise ValueError("POLE_p: brak zapisu w chwili zapłonu")
        for x in nat:
            x["wartosc"] = x["wartosc"] - p0[0]
        k2, sp_ = _spojnosc([x["t"] for x in nat], [x["wartosc"] for x in nat], Z["ref"], Z["ref"]["dp_Pa"], Z["okno"])
        kon += k2
    elif n == "POLE_T":
        k2, sp_ = _spojnosc([x["t"] for x in nat], [x["wartosc"] for x in nat], Z["ref"], Z["ref"]["T_luk_K"], Z["okno"])
        kon += k2
    return {"kontrole": kon, "natywne": nat, "mesh_id_z_plikow": mz, "spojnosc": sp_}


# ======================= sondy (seryjne) =======================
def widok_sonda(n: str, sp: dict, d: Path, Z: dict, case_cfd: Path, root3c: Path) -> dict:
    mz = mesh_z_plikow(sp["mesh_id"], case_cfd, True)
    kon = deklaracja(n, mz, sp)
    sid = sp["sensor_id"]
    sj = _J(d / "sensor.json")["sondy"][sid]
    r3 = _J(root3c / sp["run_id"] / "results.json")
    klucz = f"runs/{Z['run_pole']}/results.json"
    if r3.get("wejscia_sha256", {}).get(klucz) != _sha(Z["root_pole"] / Z["run_pole"] / "results.json"):  # kontrola lancuch
        kon.append(_k("E_MESH_ID", "lancuch", f"{n}: {sp['run_id']} wejscia_sha256[{klucz}] ≠ SHA results.json przebiegu pól"))
    if r3.get("pliki_sha256", {}).get("sondy_cisnienia.csv") != _sha(d / "sondy_cisnienia.csv"):
        kon.append(_k("E_MESH_ID", "lancuch", f"{n}: pliki_sha256[sondy_cisnienia.csv] w {sp['run_id']}/results.json ≠ SHA czytanego pliku"))
    H = Z["ref"]["naglowki_sond"]
    e = np.linalg.norm(np.asarray(H["polozenia"], float) - np.asarray(sj["naglowek_m"], float), axis=1)
    kol = [int(j) for j in np.flatnonzero(e <= TOL_POL)]
    if len(kol) != 1 or not H["naglowki_rowne"]:  # kontrola polozenie
        kon.append(_k("E_SONDA", "polozenie", f"{n}: naglowek_m {sj['naglowek_m']} pasuje do kolumn sond solvera {kol} "
                                              f"(wymagana jedna; nagłówki równe we wszystkich startach: {H['naglowki_rowne']})"))
    S = _sondy_csv_k(_st(d / "sondy_cisnienia.csv"))[sid]
    pol = " ".join(repr(float(v)) for v in sj["punkt_m"])
    nat = [_nat(float(t) - Z["zn"], float(t), float(x), f"{sid} t_s={tt}", "sondy_cisnienia.csv", "sondy_cisnienia.csv",
                operator=sj["operator"], typ_obserwacji=sj["typ_obserwacji"], odniesienie=o, polozenie_m=pol, komorka=sj["komorka"])
           for tt, t, x, o in zip(S["t_txt"], S["t"], S["x"], S["odn"])]
    sp_ = None
    if len(kol) == 1:
        k2, sp_ = _spojnosc([x["t"] for x in nat], [x["wartosc"] for x in nat], Z["ref"], Z["ref"]["sondy_Pa"][:, kol[0]], Z["okno"])
        kon += k2
        sp_["kolumna_sond_solvera"] = kol[0]
    return {"kontrole": kon, "natywne": nat, "mesh_id_z_plikow": mz, "spojnosc": sp_}


# ======================= klapa (seryjny, historia przyjęta M12) =======================
def widok_klapa(n: str, sp: dict, d: Path, Z: dict, case_cfd: Path) -> dict:
    mz = mesh_z_plikow(sp["mesh_id"], case_cfd, True)
    kon = deklaracja(n, mz, sp)
    H = _csv_wiersze(d / "historia.csv")
    K = _csv_wiersze(d / "ksiega.csv")
    nat = [_nat(float(h["t_s"]) - Z["zn"], float(h["t_s"]), float(h["theta_rad"]), f"historia.csv i={h['i']}", "historia.csv",
                "historia.csv", operator=sp["operator"]) for h in H]
    dtc = np.array([float(r["t_do"]) - float(r["t_od"]) for r in K])
    if dtc.size == 0 or float(dtc.max() - dtc.min()) > TOL_T:
        raise ValueError("ksiega.csv: krok odcinka Δt_c nie jest stały")
    dtc0 = float(np.median(dtc))
    zle = [x["t_zrodla"] for x in nat if abs(x["t_zrodla"] - round(x["t_zrodla"] / dtc0) * dtc0) > TOL_T]
    if zle:  # kontrola siatka
        kon.append(_k("E_ZEGAR", "siatka", f"{n}: chwile historii poza siatką n·Δt_c (Δt_c = {dtc0!r} s): {zle[:3]}"))
    tdo = np.array([float(r["t_do"]) for r in K])
    o = np.argsort(tdo)
    tdo, th = tdo[o], np.array([float(r["theta"]) for r in K])[o]
    bez, roz = [], []
    for x in nat:
        if x["t_zrodla"] > TOL_T:
            i = int(_indeksy(tdo, x["t_zrodla"])[0])
            if i < 0:
                bez.append(x["t_zrodla"])
            elif abs(th[i] - x["wartosc"]) > TOL_THETA:
                roz.append(x["t_zrodla"])
    if bez or roz:  # kontrola ksiega
        kon.append(_k("E_ZEGAR", "ksiega", f"{n}: chwile historii bez wiersza księgi {bez[:3]} ({len(bez)}), θ ≠ θ księgi {roz[:3]} ({len(roz)})"))
    md = np.abs(np.array([float(r["mdot_e"]) for r in K]))[o]
    k2, sp_ = _spojnosc(tdo - Z["zn"], md, Z["ref"], Z["ref"]["mdot_kg_s"], Z["okno"])
    return {"kontrole": kon + k2, "natywne": nat, "mesh_id_z_plikow": mz, "spojnosc": sp_, "dt_c_s": dtc0}


# ======================= siły i panel (łańcuch FEA) =======================
def naglowek_inp(path: Path) -> dict:
    """Linie '** klucz = wartość[; klucz = wartość]' nagłówka pliku karty CCX → słownik (ostatnie wystąpienie)."""
    out = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if not ln.startswith("**"):
            continue
        for cz in ln[2:].split(";"):
            if " = " in cz:
                k, v = cz.split(" = ", 1)
                out[k.strip()] = v.strip()
    return out


def mesh_linie(path: Path) -> list[str]:
    return [ln[len(encje.NAGLOWEK_INP):].strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()
            if ln.startswith(encje.NAGLOWEK_INP)]


def czytaj_amplitude(path: Path, nazwa: str = "DP") -> dict:
    t, a, w, linia = [], [], False, None
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            w = s.upper().startswith("*AMPLITUDE") and f"NAME={nazwa.upper()}" in s.upper().replace(" ", "").split(",")
            if w:
                linia = s
            continue
        if w:
            v = [float(x) for x in s.split(",") if x.strip()]
            t += v[0::2]
            a += v[1::2]
    if linia is None or len(t) != len(a) or not t:
        raise ValueError(f"{Path(path).name}: brak *AMPLITUDE NAME={nazwa}")
    return {"t": np.asarray(t, float), "a": np.asarray(a, float), "linia": linia}


def suma_cload(path: Path, amp: str = "DP", dof: int = 2) -> float:
    S, w, n = 0.0, False, 0
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            w = s.upper().startswith("*CLOAD") and f"AMPLITUDE={amp.upper()}" in s.upper().replace(" ", "")
            continue
        if w:
            c = [x.strip() for x in s.split(",")]
            n += 1
            if int(c[1]) == dof:
                S += float(c[2])
    if n == 0:
        raise ValueError(f"{Path(path).name}: brak *CLOAD z AMPLITUDE={amp}")
    return S


def _lancuch_fea(n: str, sp: dict, d: Path, Z: dict, b2: Path) -> tuple[list[dict], str, dict]:
    """Wspólne dla SILY i PANEL_U: mesh_id (deklaracja, tablica, lancuch) i znacznik zegara (nagłówek amplitudy)."""
    fea = d / P_FEA
    mz = mesh_z_plikow(sp["mesh_id"], fea, False)
    kon = deklaracja(n, mz, sp)
    inp = _inp_k(_st(fea))
    m_inp = mesh_z_plikow(inp["naglowek_mesh_id"] or sp["mesh_id"], fea, False)
    zle = {}
    for p in (P_AMP, P_CLOAD):
        if mesh_linie(d / p) != [m_inp]:
            zle[p] = mesh_linie(d / p)
    with open(d / P_SILY, encoding="utf-8", newline="") as f:
        ms = {r["mesh_id"] for r in csv.DictReader(ln for ln in f if not ln.startswith("#"))}
    if ms != {m_inp}:
        zle[P_SILY] = sorted(ms)
    if zle:  # kontrola tablica
        kon.append(_k("E_MESH_ID", "tablica", f"{n}: mesh_id tablic {zle} ≠ treść fea.inp {m_inp}"))
    para = _J(d / P_PARA)
    lz = []
    if mesh_z_plikow(para["FEA"]["mesh_id"], fea, False) != para["FEA"]["mesh_id"]:
        lz.append(f"FEA para.json {para['FEA']['mesh_id']} ≠ treść fea.inp")
    if mesh_z_plikow(para["CFD"]["mesh_id"], b2, True) != para["CFD"]["mesh_id"]:
        lz.append(f"CFD para.json {para['CFD']['mesh_id']} ≠ polyMesh B2")
    g3 = _siatka(Z["case"]).plat(Z["plat"])
    g2 = _siatka(b2).plat(para["para"]["CFD"])
    if not (np.array_equal(g3["pola_m2"], g2["pola_m2"]) and np.array_equal(g3["wlasciciele"], g2["wlasciciele"])):
        lz.append(f"płat {Z['plat']} przypadku pól ≠ płat {para['para']['CFD']} B2 (pola ścian lub komórki właścicieli)")
    if lz:  # kontrola lancuch
        kon.append(_k("E_MESH_ID", "lancuch", f"{n}: " + "; ".join(lz)))
    h = naglowek_inp(d / P_AMP)
    amp = czytaj_amplitude(d / P_AMP)
    zz = []
    if h.get("seria_sha256") != _sha(Z["root_pole"] / Z["run_pole"] / "scena/przebiegi.csv"):
        zz.append(f"seria_sha256 {h.get('seria_sha256')!r} ≠ SHA scena/przebiegi.csv {Z['run_pole']}")
    try:
        p0h = float(h.get("p0_Pa"))
    except (TypeError, ValueError):
        p0h = math.nan
    if not abs(p0h - Z["ref"]["p0_Pa"]) <= TOL_P0:
        zz.append(f"p0_Pa {h.get('p0_Pa')!r} ≠ p₀ zegara {Z['ref']['p0_Pa']!r}")
    if h.get("dp") != "p_panel_Pa - p0":
        zz.append(f"dp = {h.get('dp')!r} (wymagane 'p_panel_Pa - p0')")
    if "TIME=TOTALTIME" not in amp["linia"].upper().replace(" ", ""):
        zz.append(f"*AMPLITUDE bez TIME=TOTAL TIME: {amp['linia']!r}")
    if zz:  # kontrola znacznik
        kon.append(_k("E_ZEGAR", "znacznik", f"{n}: " + "; ".join(zz)))
    return kon, mz, amp


def widok_sily(n: str, sp: dict, d: Path, Z: dict, b2: Path) -> dict:
    kon, mz, amp = _lancuch_fea(n, sp, d, Z, b2)
    Fy = suma_cload(d / P_CLOAD)
    nat = [_nat(t - Z["zn"], t, float(a) * Fy, f"*AMPLITUDE DP punkt {k}", P_AMP, P_AMP, operator=sp["operator"])
           for k, (t, a) in enumerate(zip(amp["t"], amp["a"]), 1)]
    k2, sp_ = _spojnosc([x["t"] for x in nat], [x["wartosc"] for x in nat], Z["ref"], Z["ref"]["F_N"], Z["okno"])
    return {"kontrole": kon + k2, "natywne": nat, "mesh_id_z_plikow": mz, "spojnosc": sp_, "suma_F_ref_y_N": Fy}


def widok_panel(n: str, sp: dict, d: Path, Z: dict, b2: Path) -> dict:
    kon, mz, amp = _lancuch_fea(n, sp, d, Z, b2)
    IX = _csv_wiersze(d / P_INDEKS)
    U = _csv_wiersze(d / P_U)
    pvd = _pvd(d / P_PVD)
    ta = np.sort(amp["t"])
    tu = np.array([float(r["t_s"]) for r in U])
    poza, poza_pvd, nat = [], [], []
    for w in IX:
        t = float(w["t_s"])
        ia, k = int(_indeksy(ta, t)[0]), int(_indeksy(tu, t)[0])
        if ia < 0 or k < 0:
            poza.append(t)
        if w["plik_vtu"] not in pvd or abs(pvd[w["plik_vtu"]] - t) > TOL_T:
            poza_pvd.append(t)
        x = float(U[k]["u_c_m"]) if k >= 0 else None  # u_c z wiersza przebieg_u.csv w chwili klatki
        fu = float(U[k]["F_y_N"]) if k >= 0 else math.nan  # F_y_N tego samego wiersza (uzupełnienie 2, V1)
        nat.append(_nat(t - Z["zn"], t, x, f"krok {w['krok']}, przyrost {w['przyrost']}, klatka FRD {w['klatka_frd']}",
                        f"scena/{w['plik_vtu']}", P_U, operator=sp["operator"], F_zadana=float(w["F_zadana_N"]), F_wiersza_u=fu))
    if poza:  # kontrola siatka
        kon.append(_k("E_ZEGAR", "siatka", f"{n}: chwile indeksu spoza chwil amplitudy lub przebieg_u.csv: {poza[:3]} ({len(poza)})"))
    if poza_pvd:  # kontrola pvd
        kon.append(_k("E_ZEGAR", "pvd", f"{n}: chwile indeksu ≠ timestep PVD: {poza_pvd[:3]} ({len(poza_pvd)})"))
    k2, sp_ = _spojnosc([x["t"] for x in nat], [x["F_zadana"] for x in nat], Z["ref"], Z["ref"]["F_N"], Z["okno"])
    k3, spu = _spojnosc([x["t"] for x in nat], [x["F_wiersza_u"] for x in nat], Z["ref"], Z["ref"]["F_N"], Z["okno"])
    if k3:  # kontrola wiersza u_c (F_y_N przebieg_u.csv)
        k2 = k2 + [_k(k["kod"], k["kontrola"], f"{n}: przebieg_u.csv F_y_N wiersza u_c: {k['komunikat']}") for k in k3]
    ku, spd = _spojnosc_u_dat(nat, _dat_punkt_k(_st(d / P_DAT)), Z["okno"])
    if ku:  # kontrola u_c wobec dyn.dat
        k2 = k2 + [_k("E_ZEGAR", "wartosc", f"{n}: u_c wobec u_y PUNKT {P_DAT}: {m}") for m in ku]
    zs = pliki_u_niezgodne(d)
    if zs:  # kontrola sha plików u(t) (K14.2b P2)
        kon.append(_k("E_MESH_ID", "lancuch", f"{n}: pliki_sha256[{', '.join(zs)}] w {sp['run_id']}/results.json ≠ SHA czytanego pliku"))
    return {"kontrole": kon + k2, "natywne": nat, "mesh_id_z_plikow": mz, "spojnosc": sp_, "spojnosc_u": spu,
            "spojnosc_u_dat": spd}


PLIKI_U_SHA = (P_U, P_DAT)   # K14.2b P2: pliki u(t) związane z zapisem producenta (pliki_sha256 results.json K15.4a)


def pliki_u_niezgodne(d: Path) -> list[str]:
    """K14.2b P2: pliki u(t), których SHA256 ≠ pliki_sha256 w results.json katalogu przebiegu (brak klucza = niezgodność)."""
    rj = Path(d) / "results.json"
    zapis = (_J(rj).get("pliki_sha256") or {}) if rj.is_file() else {}
    return [p for p in PLIKI_U_SHA if zapis.get(p) is None or zapis.get(p) != _sha(Path(d) / p)]


def _spojnosc_u_dat(nat: list, dat: dict, okno) -> tuple[list[str], dict]:
    """Uzupełnienie 3, V5: u_c klatki = u_y węzła PUNKT w bloku .dat o tym samym czasie CCX (t_zrodla); ≤ TOL_U_DAT·max |u_y,dat|
    w oknie."""
    w = _w_oknie(dat["t"], okno)
    uw = np.asarray(dat["u_y"], float)[w]
    uw = uw[np.isfinite(uw)]                       # K14.2b P1: skala tylko z wartości skończonych (NaN jawnie)
    skala = float(np.max(np.abs(uw))) if uw.size else math.nan
    brak, d = [], []
    for x in nat:
        if not _w_oknie(np.array([x["t"]]), okno)[0]:
            continue
        ts = x["t_zrodla"]
        i = int(_indeksy(dat["t"], ts)[0])
        xu = math.nan if x["wartosc"] is None else float(x["wartosc"])
        xd = float(dat["u_y"][i]) if i >= 0 else math.nan
        if not (math.isfinite(xu) and math.isfinite(xd)):  # K14.2b P1: NaN/±inf u_c albo u_y,dat = brak wartości
            brak.append(ts)
        else:
            d.append(abs(xu - xd))
    odch = float(max(d)) if d else 0.0             # d bez NaN (P1), więc max wbudowane nie pomija wartości
    kom = []
    if brak:
        kom.append(f"brak bloku .dat albo wartości u_c w chwilach {brak[:3]} s ({len(brak)})")
    if not odch <= TOL_U_DAT * skala:
        kom.append(f"max |u_c − u_y,dat| = {odch!r} > {TOL_U_DAT}·skala ({TOL_U_DAT * skala!r})")
    return kom, {"max_odchylenie": odch, "skala": skala, "tol": TOL_U_DAT * skala, "n_chwil": len(d)}


# ======================= synchronizacja =======================
def _probka(v: dict, t: float, seryjny: bool) -> dict | None:
    i = int(_indeksy(v["tn"], t)[0])
    return v["natywne"][v["porz"][i]] if i >= 0 else None


def _sciezka(sp: dict, rel: str) -> str:
    baza = f"<przebieg>/{sp['korzen']}" if sp.get("korzen") else "<korzen>"
    kat = "" if sp["katalog"] in (".", "") else f"/{sp['katalog']}"
    return f"{baza}/{sp['run_id']}{kat}/{rel}"


def _skala(wart: list, jedn: str, widok: str, klatki: list) -> dict:
    return {"min": float(min(wart)), "max": float(max(wart)), "jednostka": jedn, "widok": widok, "klatki_s": klatki}


def _zakresy(karta: dict, root: Path) -> list[dict]:
    out = []
    for z in karta.get("zakresy", []):
        e = {k: z[k] for k in ("klucz", "status", "powod", "warunek") if k in z}
        if "zrodlo" in z:
            v = _J(root / z["zrodlo"]["run_id"] / "results.json")
            for k in z["zrodlo"]["sciezka"].split("."):
                v = v[k]
            e["zrodlo"] = dict(z["zrodlo"])
            e["tekst"] = v
        out.append(e)
    return out


def synchronizuj(karta: dict, out: Path, root: Path | None = None) -> dict:
    """Pełna synchronizacja widoków karty. Nie zapisuje plików. Korzeń widoku: `korzen` (względem out) albo korzeń przebiegów."""
    root = Path(root) if root else korzen()
    W = karta["widoki"]
    nazwy = [n for n in WIDOKI if n in W]

    def rk(sp):
        return (Path(out) / sp["korzen"]) if sp.get("korzen") else root

    spz = W[karta["zegar"]["widok_zegara"]]
    rz = rk(spz)
    case = rz / spz["run_id"] / spz["katalog"]
    zn = znacznik_ksiegi(rz / spz["run_id"] / karta["zegar"]["ksiega"])
    ref = wzorzec(case, karta["zegar_wzorcowy"], zn)
    okno = [float(x) for x in karta["okno_s"]]
    Z = {"zn": zn, "ref": ref, "case": case, "okno": okno, "root_pole": rz, "run_pole": spz["run_id"], "plat": karta["zegar_wzorcowy"]["plat"]}
    V, sha = {}, {}
    for n in nazwy:
        sp = W[n]
        r = rk(sp)
        d = r / sp["run_id"] / sp["katalog"]
        kon = kontrola_przebiegu(r, sp["run_id"])
        try:
            if n.startswith("POLE_"):
                v = widok_pole(n, sp, d, Z)
            elif n in SONDY:
                v = widok_sonda(n, sp, d, Z, rk(sp["case_cfd"]) / sp["case_cfd"]["run_id"] / sp["case_cfd"]["katalog"], r)
            elif n == "KLAPA":
                v = widok_klapa(n, sp, d, Z, rk(sp["case_cfd"]) / sp["case_cfd"]["run_id"] / sp["case_cfd"]["katalog"])
            elif n == "SILY":
                v = widok_sily(n, sp, d, Z, rk(sp["case_b2"]) / sp["case_b2"]["run_id"] / sp["case_b2"]["katalog"])
            else:
                v = widok_panel(n, sp, d, Z, rk(sp["case_b2"]) / sp["case_b2"]["run_id"] / sp["case_b2"]["katalog"])
        except BLEDY_ODCZYTU as e:
            v = {"kontrole": [_k("E_ODCZYT", "odczyt", f"{n}: {type(e).__name__}: {e}")], "natywne": [], "mesh_id_z_plikow": None,
                 "spojnosc": None}
        v["kontrole"] = kon + v["kontrole"]
        v["status"] = "OK" if not v["kontrole"] else "BLOKADA"
        v["katalog_abs"] = d
        tn = np.array([x["t"] for x in v["natywne"]], float)
        v["porz"] = np.argsort(tn, kind="stable")
        v["tn"] = tn[v["porz"]]
        V[n] = v
    zad = [float(t) for t in karta.get("klatki_zadane_s", [])]
    ts = sorted([x["t"] for n in nazwy if V[n]["status"] == "OK" and W[n]["rola"] == "klatkowy" for x in V[n]["natywne"]
                 if okno[0] - TOL_T <= x["t"] <= okno[1] + TOL_T] + zad)
    klatki = []
    for t in ts:
        if not klatki or t - klatki[-1] > TOL_T:
            klatki.append(t)
    wiersze = []
    for i, t in enumerate(klatki):
        for n in nazwy:
            sp, v = W[n], V[n]
            w = {k: "" for k in KOLUMNY}
            w.update(klatka=i, t_s=t, widok=n, zrodlo_run_id=sp["run_id"], katalog=sp["katalog"], wielkosc=sp["wielkosc"], typ=sp["typ"],
                     jednostka=sp["jednostka"])
            if v["status"] != "OK":
                w.update(status="BLOKADA", kody="+".join(sorted({k["kod"] for k in v["kontrole"]})))
                wiersze.append(w)
                continue
            w["mesh_id"] = v["mesh_id_z_plikow"]
            x = _probka(v, t, sp["rola"] == "seryjny")
            if x is None:
                w.update(status="BRAK_PROBKI", kody="E_BRAK_PROBKI")
            else:
                pk = v["katalog_abs"] / x["plik"]
                if pk not in sha:
                    sha[pk] = _sha(pk)
                w.update(status="OK", etykieta_zrodla=x["etykieta"], t_zrodla_s=x["t_zrodla"], wartosc=x["wartosc"],
                         plik_klatki=_sciezka(sp, x["plik"]), sha256_klatki=sha[pk], plik_wartosci=_sciezka(sp, x["plik_wartosci"]),
                         operator=x.get("operator", sp.get("operator", "")))
                for k in ("typ_obserwacji", "odniesienie", "polozenie_m", "komorka"):
                    w[k] = x.get(k, "")
            wiersze.append(w)
    ile = {s: sum(1 for w in wiersze if w["status"] == s) for s in ("OK", "BRAK_PROBKI", "BLOKADA")}
    skale = {}
    for kl, n, nazwa_pola, jedn in (("p", "POLE_p", "p", "Pa"), ("T", "POLE_T", "T", "K"), ("U", "POLE_U", "U", "m/s")):
        if n in V and V[n]["status"] == "OK":
            xs = [x for x in V[n]["natywne"] if okno[0] - TOL_T <= x["t"] <= okno[1] + TOL_T]
            vals = []
            for x in xs:
                f = _pole(V[n]["katalog_abs"], x["chwila"], nazwa_pola)
                f = np.sqrt(np.einsum("ij,ij->i", f, f)) if f.ndim == 2 else f
                vals += [float(f.min()), float(f.max())]
            skale[kl] = _skala(vals, jedn, n, [x["t"] for x in xs])
    if "PANEL_U" in V and V["PANEL_U"]["status"] == "OK":
        xs = [x for x in V["PANEL_U"]["natywne"] if okno[0] - TOL_T <= x["t"] <= okno[1] + TOL_T]
        skale["u_c"] = _skala([x["wartosc"] for x in xs], "m", "PANEL_U", [x["t"] for x in xs])
    widoki = {n: {"status": V[n]["status"], "kody": sorted({k["kod"] for k in V[n]["kontrole"]}),
                  "kontrole": [k["kontrola"] for k in V[n]["kontrole"]], "komunikaty": [k["komunikat"] for k in V[n]["kontrole"]],
                  "rola": W[n]["rola"], "run_id": W[n]["run_id"], "katalog": W[n]["katalog"], "korzen": W[n].get("korzen"),
                  "mesh_id_deklarowany": W[n]["mesh_id"], "mesh_id_z_plikow": V[n]["mesh_id_z_plikow"],
                  "n_natywnych": len(V[n]["natywne"]), "spojnosc": V[n]["spojnosc"], "wielkosc": W[n]["wielkosc"], "typ": W[n]["typ"],
                  "jednostka": W[n]["jednostka"]} for n in nazwy}
    for n in nazwy:
        for k in ("dt_c_s", "suma_F_ref_y_N", "spojnosc_u", "spojnosc_u_dat"):
            if k in V[n]:
                widoki[n][k] = V[n][k]
    return {"zegar": {"nazwa": karta["zegar"]["nazwa"], "nazwa_krotka": karta["zegar"]["nazwa_krotka"], "znacznik_s": zn,
                      "zrodlo_znacznika": _sciezka({**spz, "katalog": "."}, karta["zegar"]["ksiega"]), "chwila_t0": ref["chwila_t0"],
                      "p0_Pa": ref["p0_Pa"], "A_m2": ref["A_m2"],
                      "polozenia_sond_solvera_m": np.asarray(ref["naglowki_sond"]["polozenia"], float).tolist()},
            "okno_s": okno, "klatki_s": klatki, "n_klatek": len(klatki), "n_ok": ile["OK"], "n_brak": ile["BRAK_PROBKI"],
            "n_blokada": ile["BLOKADA"], "widoki": widoki, "skale": skale, "zakresy": _zakresy(karta, root),
            "wiersze": wiersze, "_ref": ref}


# ======================= zapis CSV / indeks =======================
KOL_REF = ["t_s", "t_solver_s", "dp_ref_Pa", "F_ref_N", "T_luk_ref_K", "sonda0_ref_Pa", "sonda1_ref_Pa", "sonda2_ref_Pa", "sonda3_ref_Pa",
           "mdot_klapa_ref_kg_s"]


def _txt2(v) -> str:
    if isinstance(v, (float, np.floating)) and math.isnan(float(v)):
        return ""
    return _txt(v)


def zapisz(S: dict, d: Path, run_id: str) -> dict:
    """synchronizacja.csv (nagłówek '# meta {json}'), zegar_wzorcowy.csv, indeks.json; zwraca skróty plików."""
    d.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "zegar": S["zegar"]["nazwa"], "znacznik_s": S["zegar"]["znacznik_s"],
            "widoki": {n: {k: v[k] for k in ("status", "kody", "kontrole", "rola", "run_id", "mesh_id_z_plikow", "wielkosc", "typ",
                                             "jednostka")} for n, v in S["widoki"].items()},
            "zakresy": [{k: z[k] for k in ("klucz", "status")} for z in S["zakresy"]]}
    b = io.StringIO()
    b.write("# meta " + json.dumps(meta, ensure_ascii=False) + "\n")
    wr = csv.writer(b, lineterminator="\n")
    wr.writerow(KOLUMNY)
    for w in S["wiersze"]:
        wr.writerow([_txt(w[k]) for k in KOLUMNY])
    with open(d / "synchronizacja.csv", "w", encoding="utf-8", newline="") as f:
        f.write(b.getvalue())
    ref, z = S["_ref"], S["zegar"]
    mr = {"run_id": run_id, "zrodlo": "funkcje solvera K15.3b P1 (postProcessing.tar.gz, co 10 µs); t = 0 z pól zapisu zapłonu",
          "p0_Pa": ref["p0_Pa"], "A_m2": ref["A_m2"], "chwila_t0": ref["chwila_t0"],
          "dp_ref": "areaAverage(p) panel − p0", "F_ref": "dp_ref·A (A z nagłówka '# Area' panel)", "T_luk_ref": "volAverage(T) przedzial_luku_sr",
          "sondy_ref": "kolumny sond solvera (kolejność nagłówków '# Probe') − p0", "polozenia_sond_m": z["polozenia_sond_solvera_m"],
          "mdot_klapa_ref": "|sum(phi)| klapa_luk_phi; t = 0 brak (φ nie jest zapisane w zapisie 0)"}
    b = io.StringIO()
    b.write("# meta " + json.dumps(mr, ensure_ascii=False) + "\n")
    wr = csv.writer(b, lineterminator="\n")
    wr.writerow(KOL_REF)
    m = _w_oknie(ref["t_s"], S["okno_s"])
    for i in np.flatnonzero(m):
        wr.writerow([_txt2(float(x)) for x in [ref["t_s"][i], ref["t_solver_s"][i], ref["dp_Pa"][i], ref["F_N"][i], ref["T_luk_K"][i],
                                              *ref["sondy_Pa"][i], ref["mdot_kg_s"][i]]])
    with open(d / "zegar_wzorcowy.csv", "w", encoding="utf-8", newline="") as f:
        f.write(b.getvalue())
    ind = {k: v for k, v in S.items() if k not in ("wiersze", "_ref")}
    with open(d / "indeks.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(ind, ensure_ascii=False, indent=1, default=float) + "\n")
    return {p: sha256_file(d / p) for p in ("synchronizacja.csv", "zegar_wzorcowy.csv", "indeks.json")}


# ======================= wykres wyłącznie z CSV =======================
STYL = {"POLE_p": ("o", "#1f5fa8", 0, 1.0), "SONDA_S1_wyl": (".", "#d1495b", 0, 1.0), "SONDA_S2_luk": (".", "#e08e0b", 0, 1.0),
        "SONDA_S3_panel": (".", "#2a9d55", 0, 1.0), "SONDA_S4_otoczenie": (".", "#7b3fa0", 0, 1.0), "POLE_T": ("o", "#b5523b", 1, 1.0),
        "POLE_U": ("o", "#3b7fb5", 2, 1.0), "KLAPA": ("s", "#444444", 3, 180.0 / math.pi), "SILY": ("^", "#2a9d55", 4, 1.0),
        "PANEL_U": ("D", "#c46a00", 5, 1e3)}
OSIE = ["Δp przyrost od zapłonu (Pa)", "T̄ przedziału łuku (K)", "max ‖U‖ (m/s)", "θ klapy (°)", "F_y na panel (N), różnica stron",
        "u_c środka panelu (mm)"]
REF = [("dp_ref_Pa", 0, "REF Δp̄ panelu: funkcja solvera (10 µs)"), ("T_luk_ref_K", 1, "REF T̄ łuku: volAverage(T) solvera (10 µs)"),
       ("F_ref_N", 4, "REF F = (areaAverage(p) − p₀)·A (10 µs)")]


def _f(s: str) -> float:
    return float(s) if s != "" else math.nan


def rysuj(sync_csv: Path, ref_csv: Path):
    """Figura z CSV K14.2 (bez dostępu do przebiegów źródłowych). Oś t w ms; θ w stopniach; u_c w mm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta, rows = czytaj_csv(sync_csv)
    mr, ref = czytaj_csv(ref_csv)
    fig, ax = plt.subplots(6, 1, figsize=(13, 17), sharex=True, gridspec_kw={"left": 0.08, "right": 0.68, "top": 0.93, "bottom": 0.04})
    tr = np.array([_f(r["t_s"]) for r in ref]) * 1e3
    for kol, ia, et in REF:
        ax[ia].plot(tr, [_f(r[kol]) for r in ref], "-", color="0.6", lw=1.0, label=et, zorder=1)
    for n, (mk, kl, ia, mn) in STYL.items():
        wv = meta["widoki"].get(n)
        if wv is None:
            continue
        ok = [r for r in rows if r["widok"] == n and r["status"] == "OK"]
        if wv["status"] != "OK":
            ax[ia].text(0.99, 0.04 + 0.12 * (n in SONDY and SONDY.index(n)), f"{n}: BLOKADA {'+'.join(wv['kody'])} {wv['kontrole']}",
                        transform=ax[ia].transAxes, ha="right", va="bottom", fontsize=8, color="#b00000",
                        bbox={"boxstyle": "square", "fc": "#fff0f0", "ec": "#b00000"})
            continue
        if not ok:
            continue
        mid = wv["mesh_id_z_plikow"].split(":")[-1]
        ax[ia].plot([float(r["t_s"]) * 1e3 for r in ok], [float(r["wartosc"]) * mn for r in ok], mk, ls="none", color=kl,
                    ms=7 if mk != "." else 6, mfc="none" if mk in "os^D" else kl,
                    label=f"{n} {wv['run_id'].split('-')[0]}…{wv['run_id'][-8:]} mesh {mid} ({len(ok)})", zorder=3)
    for a, et in zip(ax, OSIE):
        a.set_ylabel(et, fontsize=9)
        a.grid(alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(loc="best", fontsize=7.5)
    ax[-1].set_xlabel(f"t od zapłonu (ms), zegar wspólny: {meta['zegar']}", fontsize=9)
    tk = sorted({float(r["t_s"]) for r in rows})
    fig.suptitle(f"K14.2 synchronizacja widoków przypadku V3 na wspólnym zegarze (TECH, pokaz techniczny na geometrii demo)  {meta['run_id']}\n"
                 f"źródła: " + ", ".join(sorted({v['run_id'] for v in meta['widoki'].values()})) +
                 f"\nklatki {len(tk)}, wiersze OK {sum(r['status'] == 'OK' for r in rows)}, "
                 f"BRAK_PROBKI {sum(r['status'] == 'BRAK_PROBKI' for r in rows)}, BLOKADA {sum(r['status'] == 'BLOKADA' for r in rows)}",
                 fontsize=10)
    lin = ["Widoki (status, kody):"]
    for n, wv in meta["widoki"].items():
        lin.append(f"{n}: {wv['status']}" + (f" {'+'.join(wv['kody'])}" if wv["status"] != "OK" else ""))
    lin += ["", "Zakresy i etykiety:"] + [f"{z['klucz']}: {z['status']}" for z in meta["zakresy"]]
    lin += ["", "BRAK_PROBKI i BLOKADA", "nie są rysowane;", "bez interpolacji w czasie.", "",
            f"REF p₀ = {mr['p0_Pa']:.3f} Pa (zapis {mr['chwila_t0']})", f"A panelu = {mr['A_m2']} m²"]
    fig.text(0.70, 0.92, "\n".join(lin), va="top", ha="left", fontsize=8.5, family="monospace",
             bbox={"boxstyle": "round", "fc": "#f7f7f7", "ec": "0.6"})
    return fig


def wykres(d: Path, sync_csv: Path | None = None, ref_csv: Path | None = None, png: Path | None = None) -> str:
    import matplotlib.pyplot as plt
    fig = rysuj(sync_csv or d / "synchronizacja.csv", ref_csv or d / "zegar_wzorcowy.csv")
    p = png or d / PNG
    fig.savefig(p, dpi=80, metadata={"Software": None})
    plt.close(fig)
    return sha256_file(p)


# ======================= przypadki błędne V3 =======================
PLIKI_FEA = [P_FEA, P_AMP, P_CLOAD, P_SILY, P_PARA]
PLIKI_PANELU = PLIKI_FEA + [P_INDEKS, P_PVD, "scena/vtu", P_U, P_DAT]
PLIKI_SOND = ["sondy_cisnienia.csv", "sensor.json"]
PLIKI_KLAPY = ["cfd/P1/historia.csv", "cfd/P1/ksiega.csv"]


def _kopia(out: Path, root: Path, nazwa: str, run_id: str, pliki: list[str], index: bool = True, pelne_results: bool = False,
           run_id_results: str | None = None, kat: str = "bledne") -> tuple[str, Path]:
    """Kopia czytanych plików przebiegu źródłowego w out/<kat>/<nazwa>/korzen/<run_id>/ z results.json i INDEX.jsonl korzenia."""
    kr = Path(out) / kat / nazwa / "korzen"
    d = kr / run_id
    for p in pliki:
        s, c = root / run_id / p, d / p
        c.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir():
            shutil.copytree(s, c)
        else:
            shutil.copyfile(s, c)
    res = _J(root / run_id / "results.json")
    if not pelne_results:
        res = {"run_id": res["run_id"], "uwaga": "K14.2: kopia minimalna results.json przebiegu źródłowego (pole run_id)"}
    if run_id_results:
        res["run_id"] = run_id_results
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "results.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    with open(kr / "INDEX.jsonl", "w", encoding="utf-8", newline="\n") as f:
        if index:
            f.write(json.dumps({"run_id": run_id, "status": status_index(root, run_id)}, ensure_ascii=False) + "\n")
    return f"{kat}/{nazwa}/korzen", d


def _przesun_wezel(path: Path) -> None:
    raw = path.read_text(encoding="utf-8")
    linie = raw.split("\n")
    i = next(j for j, ln in enumerate(linie) if ln.strip().upper().startswith("*NODE")) + 1
    c = [x.strip() for x in linie[i].split(",")]
    c[1] = repr(float(c[1]) + 0.001)
    linie[i] = ", ".join(c)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(linie))


def _przesun_kolumne(path: Path, kol: str, dt_s: float, sep: str = ",") -> None:
    with open(path, encoding="utf-8", newline="") as f:
        rd = list(csv.reader(f, delimiter=sep))
    j = rd[0].index(kol)
    b = io.StringIO()
    wr = csv.writer(b, delimiter=sep, lineterminator="\n")
    wr.writerow(rd[0])
    for r in rd[1:]:
        r[j] = repr(float(r[j]) + dt_s)
        wr.writerow(r)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(b.getvalue())


def _przesun_amplitude(path: Path, dt_s: float) -> None:
    """t + dt_s w parach (t, a) bloku *AMPLITUDE (nagłówek bez zmian)."""
    out, w = [], False
    for ln in path.read_text(encoding="utf-8").split("\n"):
        s = ln.strip()
        if s.startswith("*") and not s.startswith("**"):
            w = s.upper().startswith("*AMPLITUDE")
            out.append(ln)
        elif w and s and not s.startswith("**"):
            v = [x.strip() for x in s.split(",") if x.strip()]
            for k in range(0, len(v), 2):
                v[k] = repr(float(v[k]) + dt_s)
            out.append(", ".join(v))
        else:
            out.append(ln)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(out))


def _zmien_tekst(path: Path, stary: str, nowy: str) -> None:
    s = path.read_text(encoding="utf-8")
    if s.count(stary) != 1:
        raise ValueError(f"{path.name}: tekst {stary!r} występuje {s.count(stary)} razy")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(s.replace(stary, nowy))


OPISY_X = {
    "X1": "karta: PANEL_U deklaruje mesh_id FEA_B K15.2b (siatka transferu)",
    "X2": "kopia K15.4a: ccx/dyn/fea.inp z jednym węzłem przesuniętym o 1 mm (nagłówek bez zmian)",
    "X3": "karta: POLE_T deklaruje mesh_id B2 (bez stitchMesh)",
    "X4": "kopia K15.4a: scena/indeks_czasu.csv z t_s + 1 ms",
    "X5": "kopia K15.4a: ccx/dyn/obciazenie_amp.inp z t + 0,5 ms w parach (t, a) (nagłówek bez zmian)",
    "X6": "kopia K15.4a: nagłówek amplitudy z seria_sha256 = 64 × '0'",
    "X7": "obcy run_id: kopia K15.3c, results.json z run_id oceny świeżej",
    "X8": "przebieg nieodebrany: kopia plików klapy K15.3b bez wpisu w INDEX.jsonl korzenia",
    "X9": "klatka żądana 0,0125 s",
    "X10": "kopia plików klapy K15.3b: historia.csv z t_s + 1 ms",
    "X11": "kopia K15.3c: sondy_cisnienia.csv z t_s + 1 ms",
    "X12": "kopia K15.3c: sensor.json z naglowek_m S3_panel przesuniętym o 0,01 m w x",
    "X13": "kopia K15.4a: przebieg_u.csv z kolumnami danych z wiersza k − 1 (t_s bez zmian)",
    "X14": "kopia plików klapy K15.3b: historia.csv z t_s + 0,1 ms (poza siatką n·Δt_c)",
    "X15": "kopia K15.4a: nagłówek amplitudy z p0_Pa = 102000.0",
    "X16": "kopia K15.3c: results.json z wejscia_sha256 przebiegu pól = 64 × '0'",
    "X17": "kopia K15.4a: przebieg_u.csv z samą kolumną u_c_m z wiersza k − 1 (t_s i F_y_N bez zmian)",
    "X18": "kopia K15.4a: przebieg_u.csv z samą kolumną F_y_N z wiersza k − 1 (t_s i u_c_m bez zmian)",
    # K14.2b (spec. raporty/K15_5b_specyfikacja.md B4)
    "X19": "kopia K15.4a: przebieg_u.csv z u_c_m = nan w wierszu t = 0,05 s (pliki_sha256 przeliczone)",
    "X20": "kopia K15.4a: zgodna zmiana u_c_m (przebieg_u.csv) i u_y PUNKT (dyn.dat) w t = 0,05 s; pliki_sha256 bez zmian",
}
X_T = 0.05                   # K14.2b: chwila zmiany w X19 i X20 [s]
X20_U = ("0.00460997", "0.00461", "4.609970E-03", "4.610000E-03")   # u_c_m stare → nowe; u_y .dat stare → nowe


def _uzgodnij_sha(d: Path, rel: str) -> None:
    """Kopia K15.4a: pliki_sha256[rel] w results.json = SHA zmienionego pliku (zgodny zapis producenta; K14.2b B3)."""
    rj = _J(d / "results.json")
    if rel not in rj.get("pliki_sha256", {}):
        raise ValueError(f"{d.name}: brak pliki_sha256[{rel}] w results.json")
    rj["pliki_sha256"][rel] = sha256_file(d / rel)
    with open(d / "results.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rj, ensure_ascii=False, indent=2) + "\n")


def _zmien_u_wiersza(path: Path, t: float, stary: str, nowy: str) -> None:
    """przebieg_u.csv: u_c_m wiersza o t_s = t (stara wartość tekstowo sprawdzona) → nowy tekst."""
    with open(path, encoding="utf-8", newline="") as f:
        rd = list(csv.reader(f))
    jt, ju = rd[0].index("t_s"), rd[0].index("u_c_m")
    w = [r for r in rd[1:] if r and abs(float(r[jt]) - t) <= TOL_T]
    if len(w) != 1 or w[0][ju] != stary:
        raise ValueError(f"{path.name}: wiersz t = {t} z u_c_m = {stary!r}: {len(w)} trafień")
    w[0][ju] = nowy
    b = io.StringIO()
    csv.writer(b, lineterminator="\n").writerows(rd)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(b.getvalue())


def _zmien_punkt_dat(path: Path, t: float, stary: str, nowy: str) -> None:
    """dyn.dat: składowa y węzła w bloku 'displacements … for set PUNKT and time t' (pierwszy wiersz danych bloku)."""
    with open(path, encoding="utf-8", newline="") as f:
        L = f.read().split("\n")
    nag = [i for i, ln in enumerate(L) if "for set PUNKT and time" in ln and abs(float(ln.split()[-1]) - t) <= TOL_T]
    if len(nag) != 1:
        raise ValueError(f"{path.name}: blok PUNKT t = {t}: {len(nag)} trafień")
    i = next(j for j in range(nag[0] + 1, len(L)) if L[j].strip())
    c = L[i].split()
    if len(c) != 4 or c[2] != stary:
        raise ValueError(f"{path.name}: wiersz {i + 1} {L[i]!r} bez u_y = {stary}")
    L[i] = L[i].replace(f" {stary} ", f" {nowy} ", 1)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(L))


def _wiersz_wstecz(path: Path, kolumny: list[str] | None = None) -> None:
    """Kolumny danych (albo tylko `kolumny`) z wiersza k − 1 (t_s bez zmian, pierwszy wiersz bez zmian)."""
    with open(path, encoding="utf-8", newline="") as f:
        rd = list(csv.reader(f))
    j = rd[0].index("t_s")
    zm = {rd[0].index(k) for k in kolumny} if kolumny else set(range(len(rd[0]))) - {j}
    dane = [list(r) for r in rd[1:]]
    for i in range(len(dane) - 1, 0, -1):
        dane[i] = [dane[i - 1][c] if c in zm else dane[i][c] for c in range(len(dane[i]))]
    b = io.StringIO()
    csv.writer(b, lineterminator="\n").writerows([rd[0]] + dane)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(b.getvalue())


def karty_x(out: Path, karta: dict, root: Path) -> dict:
    """Karty X1–X20 (kopie plików w out/bledne/Xn/korzen; kopie K15.4a z pełnym results.json, K14.2b B3). Zwraca {Xn: karta}."""
    W, PZ = karta["widoki"], karta["przypadki"]
    K = {n: copy.deepcopy(karta) for n in OPISY_X}
    r4, r3c, r3b = W["SILY"]["run_id"], W["SONDA_S1_wyl"]["run_id"], W["KLAPA"]["run_id"]
    K["X1"]["widoki"]["PANEL_U"]["mesh_id"] = PZ["mesh_id_FEA_B_K15_2b"]
    kr, d = _kopia(out, root, "X2", r4, PLIKI_PANELU, pelne_results=True)
    _przesun_wezel(d / P_FEA)
    K["X2"]["widoki"]["SILY"]["korzen"] = kr
    K["X2"]["widoki"]["PANEL_U"]["korzen"] = kr
    K["X3"]["widoki"]["POLE_T"]["mesh_id"] = PZ["mesh_id_CFD_B2_K15_2b"]
    kr, d = _kopia(out, root, "X4", r4, PLIKI_PANELU, pelne_results=True)
    _przesun_kolumne(d / P_INDEKS, "t_s", 0.001)
    K["X4"]["widoki"]["PANEL_U"]["korzen"] = kr
    kr, d = _kopia(out, root, "X5", r4, PLIKI_PANELU, pelne_results=True)
    _przesun_amplitude(d / P_AMP, 0.0005)
    K["X5"]["widoki"]["SILY"]["korzen"] = kr
    K["X5"]["widoki"]["PANEL_U"]["korzen"] = kr
    kr, d = _kopia(out, root, "X6", r4, PLIKI_PANELU, pelne_results=True)
    h = naglowek_inp(d / P_AMP)["seria_sha256"]
    _zmien_tekst(d / P_AMP, f"** seria_sha256 = {h}\n", f"** seria_sha256 = {'0' * 64}\n")
    K["X6"]["widoki"]["SILY"]["korzen"] = kr
    K["X6"]["widoki"]["PANEL_U"]["korzen"] = kr
    kr, _ = _kopia(out, root, "X7", r3c, PLIKI_SOND, pelne_results=True, run_id_results=PZ["run_id_obcy_K15_3c"])
    for n in SONDY:
        K["X7"]["widoki"][n]["korzen"] = kr
    kr, _ = _kopia(out, root, "X8", r3b, PLIKI_KLAPY, index=False)
    K["X8"]["widoki"]["KLAPA"]["korzen"] = kr
    K["X9"]["klatki_zadane_s"] = [0.0125]
    kr, d = _kopia(out, root, "X10", r3b, PLIKI_KLAPY)
    _przesun_kolumne(d / "cfd/P1/historia.csv", "t_s", 0.001)
    K["X10"]["widoki"]["KLAPA"]["korzen"] = kr
    kr, d = _kopia(out, root, "X11", r3c, PLIKI_SOND, pelne_results=True)
    _przesun_kolumne(d / "sondy_cisnienia.csv", "t_s", 0.001, sep=";")
    for n in SONDY:
        K["X11"]["widoki"][n]["korzen"] = kr
    kr, d = _kopia(out, root, "X12", r3c, PLIKI_SOND, pelne_results=True)
    sj = _J(d / "sensor.json")
    sj["sondy"]["S3_panel"]["naglowek_m"][0] += 0.01
    with open(d / "sensor.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(sj, ensure_ascii=False) + "\n")
    for n in SONDY:
        K["X12"]["widoki"][n]["korzen"] = kr
    kr, d = _kopia(out, root, "X13", r4, PLIKI_PANELU, pelne_results=True)
    _wiersz_wstecz(d / P_U)
    _uzgodnij_sha(d, P_U)
    K["X13"]["widoki"]["PANEL_U"]["korzen"] = kr
    kr, d = _kopia(out, root, "X14", r3b, PLIKI_KLAPY)
    _przesun_kolumne(d / "cfd/P1/historia.csv", "t_s", 0.0001)
    K["X14"]["widoki"]["KLAPA"]["korzen"] = kr
    kr, d = _kopia(out, root, "X15", r4, PLIKI_PANELU, pelne_results=True)
    p0h = naglowek_inp(d / P_AMP)["p0_Pa"]
    _zmien_tekst(d / P_AMP, f"** p0_Pa = {p0h};", "** p0_Pa = 102000.0;")
    K["X15"]["widoki"]["SILY"]["korzen"] = kr
    K["X15"]["widoki"]["PANEL_U"]["korzen"] = kr
    kr, d = _kopia(out, root, "X16", r3c, PLIKI_SOND, pelne_results=True)
    rj = _J(d / "results.json")
    klucz = f"runs/{W['POLE_p']['run_id']}/results.json"
    if klucz not in rj.get("wejscia_sha256", {}):
        raise ValueError(f"X16: brak {klucz} w wejscia_sha256 {r3c}")
    rj["wejscia_sha256"][klucz] = "0" * 64
    with open(d / "results.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rj, ensure_ascii=False, indent=2) + "\n")
    for n in SONDY:
        K["X16"]["widoki"][n]["korzen"] = kr
    kr, d = _kopia(out, root, "X17", r4, PLIKI_PANELU, pelne_results=True)
    _wiersz_wstecz(d / P_U, ["u_c_m"])
    _uzgodnij_sha(d, P_U)
    K["X17"]["widoki"]["PANEL_U"]["korzen"] = kr
    kr, d = _kopia(out, root, "X18", r4, PLIKI_PANELU, pelne_results=True)
    _wiersz_wstecz(d / P_U, ["F_y_N"])
    _uzgodnij_sha(d, P_U)
    K["X18"]["widoki"]["PANEL_U"]["korzen"] = kr
    kr, d = _kopia(out, root, "X19", r4, PLIKI_PANELU, pelne_results=True)
    _zmien_u_wiersza(d / P_U, X_T, X20_U[0], "nan")
    _uzgodnij_sha(d, P_U)
    K["X19"]["widoki"]["PANEL_U"]["korzen"] = kr
    kr, d = _kopia(out, root, "X20", r4, PLIKI_PANELU, pelne_results=True)
    _zmien_u_wiersza(d / P_U, X_T, X20_U[0], X20_U[1])
    _zmien_punkt_dat(d / P_DAT, X_T, X20_U[2], X20_U[3])
    K["X20"]["widoki"]["PANEL_U"]["korzen"] = kr
    for n, k in K.items():
        dx = Path(out) / "bledne" / n
        dx.mkdir(parents=True, exist_ok=True)
        with open(dx / "karta.json", "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(k, ensure_ascii=False, indent=1) + "\n")
    return K


# ======================= przypadek TECH syntetyczny T48 =======================
SYN = "SYN-K14.2-T48"
SYN_OBCY = "SYN-K14.2-T48-OBCY"
T48_CHWILE = ((0.0, 0.0), (0.01, 5.0), (0.03, 15.0))  # (t [s], θ [°]) Katalogu T48


def _zapisz_csv(path: Path, naglowek: list[str], wiersze: list[dict]) -> None:
    b = io.StringIO()
    wr = csv.DictWriter(b, fieldnames=naglowek, lineterminator="\n")
    wr.writeheader()
    wr.writerows(wiersze)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(b.getvalue())


def korzen_T48(out: Path, root: Path, run_klapy: str, nazwa: str, run_id_results: str) -> str:
    """Korzeń syntetyczny T48: historia 3 chwil (0; 10; 30 ms) z θ = 0°, 5°, 15° w radianach i księga K15.3b z tymi θ."""
    kr = Path(out) / "tech_T48" / nazwa
    d = kr / SYN / "cfd/P1"
    src = root / run_klapy / "cfd/P1"
    with open(src / "historia.csv", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        H, hn = list(rd), rd.fieldnames
    with open(src / "ksiega.csv", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        K, kn = list(rd), rd.fieldnames
    nowe = []
    for t, deg in T48_CHWILE:
        h = [r for r in H if abs(float(r["t_s"]) - t) <= TOL_T]
        if len(h) != 1:
            raise ValueError(f"T48: brak wiersza historii w t = {t}")
        h = dict(h[0])
        h["theta_rad"] = repr(math.radians(deg))
        nowe.append(h)
        for r in K:
            if t > 0 and abs(float(r["t_do"]) - t) <= TOL_T:
                r["theta"] = repr(math.radians(deg))
    _zapisz_csv(d / "historia.csv", hn, nowe)
    _zapisz_csv(d / "ksiega.csv", kn, K)
    with open(kr / SYN / "results.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"run_id": run_id_results, "uwaga": "K14.2: przebieg TECH syntetyczny T48 (Katalog: 0, 10, 30 ms; 0°, 5°, 15°)"},
                           ensure_ascii=False) + "\n")
    with open(kr / "INDEX.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"run_id": SYN, "status": "ODEBRANY_TECH (syntetyczny K14.2)"}, ensure_ascii=False) + "\n")
    return f"tech_T48/{nazwa}"


def karty_T48(out: Path, karta: dict, root: Path) -> dict:
    W = karta["widoki"]
    K = {}
    for nm, rid in (("P", SYN), ("X", SYN_OBCY)):
        kr = korzen_T48(out, root, W["KLAPA"]["run_id"], f"korzen_{nm}", rid)
        k = copy.deepcopy(karta)
        k["widoki"] = {n: copy.deepcopy(W[n]) for n in ("POLE_p", "SONDA_S3_panel", "KLAPA")}
        k["widoki"]["KLAPA"].update(run_id=SYN, korzen=kr)
        k["okno_s"] = [0.0, 0.03]
        k["klatki_zadane_s"] = [0.02]
        k["zakresy"] = []
        K[nm] = k
        with open(Path(out) / "tech_T48" / f"karta_{nm}.json", "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(k, ensure_ascii=False, indent=1) + "\n")
    return K


def podsumowanie(S: dict) -> dict:
    return {"n_klatek": S["n_klatek"], "n_ok": S["n_ok"], "n_brak": S["n_brak"], "n_blokada": S["n_blokada"],
            "widoki": {n: {k: v[k] for k in ("status", "kody", "kontrole", "mesh_id_z_plikow")} for n, v in S["widoki"].items()},
            "klatki_s": S["klatki_s"],
            "statusy": {n: {s: sum(1 for w in S["wiersze"] if w["widok"] == n and w["status"] == s) for s in ("OK", "BRAK_PROBKI", "BLOKADA")}
                        for n in S["widoki"]}}


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K14.2-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    root = korzen()
    karta = _J(ROOT / KARTA_REL)
    shutil.copyfile(ROOT / KARTA_REL, out / "karta.json")
    zr = sorted({w["run_id"] for w in karta["widoki"].values()} | {w[k]["run_id"] for w in karta["widoki"].values()
                                                                    for k in ("case_cfd", "case_b2") if k in w}
                | {z["zrodlo"]["run_id"] for z in karta["zakresy"] if "zrodlo" in z})
    res = {"run_id": run_id, "stage": "K14", "increment": "K14.2 (C1) synchronizacja widoków przypadku V3: pola p, T, U, sondy, θ(t), siły, u",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL),
                    "uzupelnienie": {"file": UZUP_REL, "sha256": sha256_file(ROOT / UZUP_REL)},
                    "uzupelnienie_2": {"file": UZUP2_REL, "sha256": sha256_file(ROOT / UZUP2_REL)},
                    "uzupelnienie_3": {"file": UZUP3_REL, "sha256": sha256_file(ROOT / UZUP3_REL)},
                    "K14_2b": {"file": SPEC_B_REL, "sha256": sha256_file(ROOT / SPEC_B_REL), "czesc": "B (P1, P2, X19, X20)"}},
           "wejscia_sha256": {KARTA_REL: sha256_file(ROOT / KARTA_REL), "arcflash/k14_2.py": sha256_file(Path(__file__))},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k14_2"] + sys.argv[1:]),
           "korzen_zrodel": "<korzen> = ARCFLASH_RUNS albo ROOT/runs",
           "zrodla": {rid: {"status_index": status_index(root, rid), "results_sha256": sha256_file(root / rid / "results.json")}
                      for rid in zr}}
    S = synchronizuj(karta, out, root)
    res["P"] = {**podsumowanie(S), "pliki_sha256": zapisz(S, out, run_id), "zegar": S["zegar"], "skale": S["skale"],
                "spojnosc": {n: v["spojnosc"] for n, v in S["widoki"].items()}}
    res["X"] = {}
    for n, k in karty_x(out, karta, root).items():
        SX = synchronizuj(k, out, root)
        res["X"][n] = {"opis": OPISY_X[n], **podsumowanie(SX), "pliki_sha256": zapisz(SX, out / "bledne" / n, f"{run_id}/{n}"),
                       "komunikaty": {m: v["komunikaty"] for m, v in SX["widoki"].items() if v["komunikaty"]}}
    res["T48"] = {}
    for n, k in karty_T48(out, karta, root).items():
        ST = synchronizuj(k, out, root)
        res["T48"][n] = {**podsumowanie(ST), "pliki_sha256": zapisz(ST, out / "tech_T48" / n, f"{run_id}/T48-{n}"),
                         "klapa": [{"t_s": w["t_s"], "status": w["status"], "kody": w["kody"], "wartosc_rad": w["wartosc"]}
                                   for w in ST["wiersze"] if w["widok"] == "KLAPA"],
                         "komunikaty": {m: v["komunikaty"] for m, v in ST["widoki"].items() if v["komunikaty"]}}
    res["zakresy"] = S["zakresy"]
    res["zakres"] = ("TECH V3, pokaz techniczny na geometrii demo (D01 v2): wspólny zegar i indeks klatek dziesięciu widoków z odebranych "
                     "przebiegów V3 (K15.3b P1, K15.3c, K15.4a); EXP BLOCKED, T09 sond BLOCKED, u(t) po 60 ms bez wykazanej zbieżności; "
                     "bez sceny 3D i pvpython (C2).")
    try:
        res["wykres"] = {"plik": PNG, "sha256": wykres(out), "zrodla": ["synchronizacja.csv", "zegar_wzorcowy.csv"]}
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test G
        res["wykres"] = {"blad": repr(e)}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    with open(out / "results.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(res, indent=2, ensure_ascii=False, default=float) + "\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--wykres", default=None, help="narysować wykres z CSV istniejącego katalogu przebiegu (do pliku K14_2_wykres_odtw.png)")
    a = ap.parse_args(argv)
    if a.wykres:
        d = Path(a.wykres)
        print(wykres(d, png=d / "K14_2_wykres_odtw.png"))
        return
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()

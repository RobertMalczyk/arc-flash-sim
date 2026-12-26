"""K14.3b (C2b): klatka statyczna sceny V3 ze wszystkimi warstwami s. 11 i kompletem wykresów (spec. raporty/K14_3b_specyfikacja.md).

Polecenie: python -X utf8 -m arcflash.k14_3b [--chwila 0.05] [--runs runs] [--dev]
Wyjście runs/K14.3b-<czas>-<kod[:8]>/: klatka.png (1920 × 1080), plansza_V3.png, plansza_pomiar.png, wykresy_dane.csv, scena.json,
results.json, X/ (przypadki błędne), tech_T48/ (T48-P). Bez solvera: pola z K14.3a (C2a), serie z indeksu K14.2b (droga (b)).

Reguły obrazu S1–S8 i kontrole K1–K12: spec. §5–§6 (znaczniki [Sk]/[Kk] w kodzie). Widoki 3D: pv_k14_3b.py (pvbatch w WSL).
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

from . import encje
from . import k14_2 as K2
from . import k14_3a as A
from .k00 import ROOT, code_hash, env_versions

PVBATCH = "/opt/paraview-6.2.1/bin/pvbatch"
PV_LIB = "/opt/paraview-6.2.1/lib/mesa"
WSL_BAZA = "k14_3b_scena"
SPEC_REL = "raporty/K14_3b_specyfikacja.md"

R_POLA = "K14.3a-20261217T134353-8084ebee"      # pola co 1 ms (C2a)
R_INDEKS = "K14.2-20261217T101945-0426911c"     # indeks klatek K14.2b (serie)
R_K153B = "K15.3b-20261215T141402-1e058d57"     # etykieta_T
R_K153C = "K15.3c-20261216T074758-02280148"     # zbieżność sond
R_K154A = "K15.4a-20261216T114509-f732f38d"     # VTU ugięcia, ΔV/V
R_K154B = "K15.4b-20261216T142607-d2219541"     # u(t) poziomów T09, E1–E8
R_K155B = "K15.5b-20261217T105520-882a1a83"     # statusy EXP/NUM
R_K081 = "K08.1-20261213T225537-035d5a14"
R_K084 = "K08.4-20261214T183129-aa3cd982"
PNG_SHA = {f"{R_K081}/K08_1.png": "7600ba3a3f3c1ef0ef869e71d1b60f627f0680eec0b90cae4ac635b65b0f0c27",
           f"{R_K084}/K08_4.png": "b91d674c9029e3de591608f60296a2c9f261e1462200a15a3f1552c1e3779155"}
KARTA_DEMO = "zrodla/karty_V3/DEMO-V3.json"
KARTA_CFD = "inputs/przypadki/V3-DEMO/cfd_B3.json"
EH_JSON = "raporty/K15_3b_problem_portu/eH_kierunek.json"
CHWILA = 0.05
POWIEKSZENIE_U = 20.0              # [S6]
PRZEKROJ_X = 0.4572                # [S2]
TOL_T = 1e-9
TOL_THETA_DEG = 0.5                # T17/T48: kąt ±0,5°
TOL_WYKRES = 1e-3                  # T17/T48: wykres ≤0,1% skali
N_TABLICY = 256                    # przedziały tablicy barw (S1)
STREFY_SR = ("przedzial_luku", "przedzial_wylacznika", "otoczenie")   # K8b: strefy pokrywające całą siatkę
TOL_SR = 1e-10                     # K8b: szum ≤ 1,4e-14 (zapis 15 cyfr), skutek X9 ≥ 2,8e-7 (diagnoza przed odbiorem, uzupełnienie 1)
OPISY_SOND = {"S1_wyl": [-0.35, 0.35], "S2_luk": [-0.45, -0.4], "S3_panel": [-0.9, 0.45], "S4_otoczenie": [0.05, 0.1]}
PASMO_BLOCKED = ("przy BLOCKED pasmo B ± U95 to rozrzut poziomów (H3, T3 wobec B), nie granica błędu; "
                 "PASS przy małym rozrzucie nie dowodzi zbieżności asymptotycznej")   # uzupełnienie 2 spec. K15.3c (V2), plan v24
ZAKRES_U = "zbieżność u wykazana tylko dla u_max w {t} ms (T09 u_max PASS: ε₂₃ {eh} na osi h, {et} na osi Δt); u(t) po 60 ms bez wykazanej zbieżności"
MODEL_ZASTEPCZY = "w CFD klapa to port o stałej siatce — model zastępczy (A04)"


class K143bError(RuntimeError):
    def __init__(self, kod, msg):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _k(kod, kontrola, msg) -> dict:
    return {"kod": kod, "kontrola": kontrola, "komunikat": msg}


def wsl_path(p: Path) -> str:
    p = Path(p).resolve()
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]


def wsl(cmd: str, timeout=1200) -> subprocess.CompletedProcess:
    from .wiz01_1 import DISTRO
    return subprocess.run(["wsl", "-d", DISTRO, "--", "bash", "-lc", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout)


def przecinek(x, fmt="{:.1f}") -> str:
    """[S7] liczba z danych, przecinek dziesiętny."""
    return fmt.format(x).replace(".", ",")


# ======================= źródła =======================
def czytaj_csv(p: Path, sep=",") -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def synchronizacja(indeks_dir: Path) -> list[dict]:
    L = Path(indeks_dir, "synchronizacja.csv").read_text(encoding="utf-8").splitlines()
    return list(csv.DictReader(L[1:]))


def wiersz_sync(S: list[dict], t: float, widok: str) -> dict | None:
    w = [r for r in S if r["widok"] == widok and abs(float(r["t_s"]) - t) <= TOL_T]
    return w[0] if len(w) == 1 else None


def seria_sync(S: list[dict], widok: str) -> tuple[np.ndarray, np.ndarray]:
    """Wiersze OK widoku (BRAK_PROBKI = brak punktu, bez uzupełnień)."""
    w = [r for r in S if r["widok"] == widok and r["status"] == "OK" and r["wartosc"] != ""]
    return np.array([float(r["t_s"]) for r in w]), np.array([float(r["wartosc"]) for r in w])


def postprocessing(case: Path, funkcje: list[str]) -> dict:
    """Serie funkcji obiektów OpenFOAM z postProcessing.tar.gz (katalogi restartu sklejone; duplikaty czasu muszą być równe)."""
    out = {}
    teksty = {fn: {} for fn in funkcje}
    with tarfile.open(case / "postProcessing.tar.gz", mode="r|gz") as tf:   # jeden przebieg strumienia (bez cofania w gzip)
        for m in tf:
            cz = m.name.split("/")
            if m.isfile() and len(cz) >= 3 and cz[1] in teksty and m.name.endswith(".dat"):
                teksty[cz[1]][m.name] = tf.extractfile(m).read().decode("utf-8")
    for fn in funkcje:
        if True:
            rows, kol = {}, None
            for n in sorted(teksty[fn]):
                txt = teksty[fn][n]
                for ln in txt.splitlines():
                    if ln.startswith("# Time"):
                        kol = ln[1:].split("\t")
                        kol = [k.strip() for k in kol]
                    elif ln.strip() and not ln.startswith("#"):
                        v = [float(x) for x in ln.split()]
                        if v[0] in rows and rows[v[0]] != v[1:]:
                            raise K143bError("E_ODCZYT", f"{fn}: dwie różne wartości w t = {v[0]}")
                        rows[v[0]] = v[1:]
            t = np.array(sorted(rows))
            out[fn] = {"kolumny": kol[1:], "t": t, "v": np.array([rows[x] for x in t])}
    return out


def kolumna(pp: dict, fn: str, nazwa: str) -> tuple[np.ndarray, np.ndarray]:
    d = pp[fn]
    return d["t"], d["v"][:, d["kolumny"].index(nazwa)]


# ======================= kontrole wejść =======================
def kontrola_runid(runs: Path, run_ids: dict) -> dict:
    """[K4] każdy przebieg wejścia: INDEX ODEBRANY* i results.json z tym samym run_id (k14_2.kontrola_przebiegu)."""
    out = {}
    for rola, rid in run_ids.items():
        out[rola] = {"run_id": rid, "bledy": K2.kontrola_przebiegu(Path(runs), rid)}
    return out


def kontrola_sladu(zrodlo: Path, chwila: str, S: list[dict] | None) -> dict:
    """[K1] [S5] t* = wiersz klatki_pol.csv; SHA plików p, T, U = ślad; t* ∈ klatki indeksu."""
    sl = czytaj_csv(zrodlo / "scena" / "klatki_pol.csv")
    w = [r for r in sl if r["chwila"] == chwila]
    if len(w) != 1:
        raise K143bError("E_BRAK_CHWILI", f"chwila {chwila} nie jest wierszem scena/klatki_pol.csv {zrodlo.name} ({len(sl)} wierszy)")
    w = w[0]
    if w["run_id"] != zrodlo.name:
        raise K143bError("E_SLAD", f"klatki_pol.csv: run_id {w['run_id']} ≠ {zrodlo.name}")
    zle = []
    for f in ("p", "T", "U"):
        p = zrodlo / w[f"plik_{f}"]
        s = _sha(p) if p.is_file() else None
        if s != w[f"sha256_{f}"]:
            zle.append(f"{w[f'plik_{f}']}: SHA {s} ≠ ślad {w[f'sha256_{f}'][:16]}…")
    if zle:
        raise K143bError("E_SLAD", "; ".join(zle))
    t = float(w["t_s"])
    if S is not None and not any(abs(float(r["t_s"]) - t) <= TOL_T for r in S):
        raise K143bError("E_BRAK_CHWILI", f"t = {t} nie jest klatką indeksu {R_INDEKS}")
    return {"status": "PASS", "wiersz": w, "n_chwil_sladu": len(sl), "t_s": t}


def kontrola_mesh(zrodlo: Path, indeks_dir: Path, k154a: Path) -> dict:
    """[K2] mesh_id CFD: polyMesh K14.3a = results.json K14.3a = widoki CFD indeksu; FEA: indeks K15.4a = PANEL_U indeksu."""
    R = _J(zrodlo / "results.json")
    dekl = R["przypadek"]["mesh_id_B3"]
    case_id, siatka, _ = dekl.split(":")
    z_plikow = encje.mesh_id_polymesh(zrodlo / "cfd" / "P1" / "case", case_id, siatka)
    I = _J(indeks_dir / "indeks.json")
    cfd_bl, fea_bl = [], []
    if z_plikow != dekl:  # kontrola mesh CFD
        cfd_bl.append(_k("E_MESH_ID", "cfd_pliki", f"mesh_id z polyMesh {z_plikow} ≠ results.json {dekl}"))
    for n in ("POLE_p", "POLE_T", "POLE_U", "KLAPA", "SONDA_S1_wyl", "SONDA_S2_luk", "SONDA_S3_panel", "SONDA_S4_otoczenie"):
        m = I["widoki"][n]["mesh_id_z_plikow"]
        if m != z_plikow:
            cfd_bl.append(_k("E_MESH_ID", "cfd_indeks", f"widok {n}: mesh_id indeksu {m} ≠ {z_plikow}"))
    mf = _J(k154a / "scena" / "indeks.json")["mesh_id"]
    for n in ("PANEL_U", "SILY"):
        m = I["widoki"][n]["mesh_id_z_plikow"]
        if m != mf:
            fea_bl.append(_k("E_MESH_ID", "fea_indeks", f"widok {n}: mesh_id indeksu {m} ≠ K15.4a {mf}"))
    return {"mesh_id_cfd": z_plikow, "mesh_id_fea": mf, "cfd": cfd_bl, "fea": fea_bl}


def kontrola_zegara(zrodlo: Path, indeks_dir: Path) -> dict:
    """[K3] znacznik księgi K14.3a = znacznik indeksu (t od zapłonu = t_solver − znacznik)."""
    zn = K2.znacznik_ksiegi(zrodlo / "cfd" / "P1" / "ksiega.csv")
    zi = float(_J(indeks_dir / "indeks.json")["zegar"]["znacznik_s"])
    bl = [] if abs(zn - zi) <= TOL_T else [_k("E_ZEGAR", "znacznik", f"znacznik księgi {zrodlo.name} {zn} s ≠ indeks {zi} s")]
    return {"znacznik_ksiegi_s": zn, "znacznik_indeksu_s": zi, "bledy": bl}


def kontrola_png() -> dict:
    """[K9] SHA osadzonych wykresów pomiarowych (Li K08.1, Tanaka K08.4) = SHA ze spec."""
    out = {}
    for rel, s in PNG_SHA.items():
        p = RUNS / rel
        x = _sha(p) if p.is_file() else None
        out[rel] = {"sha256": x, "oczekiwany": s, "bledy": [] if x == s else [_k("E_SHA", "png", f"{rel}: SHA {x} ≠ {s[:16]}…")]}
    return out


# ======================= skale [S1] =======================
def _zaokr(lo, hi, jd_lo, jd_hi, log):
    """Granice zaokrąglone na zewnątrz; dopóki wartość skrajna leży w pierwszym/ostatnim przedziale tablicy, granica o jednostkę dalej."""
    a = math.floor(lo / jd_lo) * jd_lo
    b = math.ceil(hi / jd_hi) * jd_hi
    f = (lambda x: math.log10(x)) if log else (lambda x: x)
    for _ in range(100):
        w = (f(b) - f(a)) / N_TABLICY
        zmiana = False
        if f(lo) - f(a) <= w:
            a -= jd_lo
            zmiana = True
        if f(b) - f(hi) <= w:
            b += jd_hi
            zmiana = True
        if not zmiana:
            return [a, b]
    raise K143bError("E_SKALA", "pętla granic skali bez zbieżności")


_SKALE = {}


def skale(case: Path, chwile: list[str], p0: float, klucz=None) -> dict:
    """[S1] min/max internalField po wszystkich chwilach śladu (t = 0 włącznie). klucz = SHA plików śladu (pamięć w procesie)."""
    if klucz is not None and (klucz, p0) in _SKALE:
        return copy.deepcopy(_SKALE[(klucz, p0)])
    w = _skale(case, chwile, p0)
    if klucz is not None:
        _SKALE[(klucz, p0)] = copy.deepcopy(w)
    return w


def _skale(case: Path, chwile: list[str], p0: float) -> dict:
    T = [np.inf, -np.inf]
    D = [np.inf, -np.inf]
    Umax = 0.0
    for c in chwile:
        p = A.internal(case / c / "p")
        t = A.internal(case / c / "T")
        u = A.internal(case / c / "U")
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(t)) and np.all(np.isfinite(u))):
            raise K143bError("E_NAN", f"chwila {c}: pole nieskończone")
        T = [min(T[0], float(t.min())), max(T[1], float(t.max()))]
        D = [min(D[0], float((p - p0).min()) / 1e3), max(D[1], float((p - p0).max()) / 1e3)]
        um = np.linalg.norm(u.reshape(-1, 3), axis=1) if u.size > 3 else np.array([float(np.linalg.norm(u))])
        Umax = max(Umax, float(um.max()))
    return {"T": _zaokr(T[0], T[1], 10.0, 1000.0, True), "dp_kPa": _zaokr(D[0], D[1], 1.0, 1.0, False),
            "U": [0.0, _zaokr(0.0, Umax, 10.0, 10.0, False)[1]],
            "surowe": {"T": T, "dp_kPa": D, "U": [0.0, Umax]}, "n_chwil": len(chwile)}


# ======================= geometria [S3] =======================
def klapa_punkty(theta: float, demo: dict, L: float) -> dict:
    """[S3] płyta klapy: oś zawiasu z karty (punkt, kierunek +x, długość b), ramię L wzdłuż +y obrócone o θ wokół +x (ku +z)."""
    k = demo["pola"]["klapa"]["wartosc"]
    o = np.array(k["os_zawiasu"]["punkt_m"], float)
    e = np.array(k["os_zawiasu"]["kierunek"], float)
    p1 = o + e * float(k["os_zawiasu"]["dlugosc_m"])
    p2 = o + L * np.array([0.0, math.cos(theta), math.sin(theta)])
    return {"origin": o.tolist(), "point1": p1.tolist(), "point2": p2.tolist()}


def kat_z_punktow(pk: dict) -> float:
    v = np.array(pk["point2"]) - np.array(pk["origin"])
    return math.degrees(math.atan2(v[2], v[1]))


def kontrola_klapy(odczyt_klapy: dict, theta_idx: float, demo: dict) -> dict:
    """[K6] kąt płyty odczytany z potoku po renderze = θ(t*) indeksu ± 0,5°; oś = punkt karty ± 1e-6 m."""
    kat = kat_z_punktow(odczyt_klapy)
    o = np.array(odczyt_klapy["origin"])
    oz = np.array(demo["pola"]["klapa"]["wartosc"]["os_zawiasu"]["punkt_m"], float)
    bl = []
    if not abs(kat - math.degrees(theta_idx)) <= TOL_THETA_DEG:
        bl.append(_k("E_KLAPA", "kat", f"kąt płyty z potoku {kat:.4f}° ≠ θ indeksu {math.degrees(theta_idx):.4f}° (±{TOL_THETA_DEG}°)"))
    if not float(np.abs(o - oz).max()) <= 1e-6:
        bl.append(_k("E_KLAPA", "os", f"oś płyty {o.tolist()} ≠ karta {oz.tolist()}"))
    return {"kat_potok_deg": kat, "theta_indeksu_deg": math.degrees(theta_idx), "bledy": bl}


def kontrola_barw(odczyt: dict, widoki: list[str]) -> dict:
    """[K7] komórki w barwie poza skalą (barwa z tablicy potoku) = wartości poza [lo, hi]."""
    out, bl = {}, []
    for n in widoki:
        w = odczyt[f"widok_{n}"]
        out[n] = {k: w[k] for k in ("barwa_ponizej", "barwa_powyzej", "wartosci_ponizej", "wartosci_powyzej", "zakres_lut")}
        if w["barwa_ponizej"] != w["wartosci_ponizej"] or w["barwa_powyzej"] != w["wartosci_powyzej"]:
            bl.append(_k("E_SKALA", n, f"barwy poza skalą {w['barwa_ponizej']}/{w['barwa_powyzej']} ≠ wartości poza skalą "
                                       f"{w['wartosci_ponizej']}/{w['wartosci_powyzej']} (poniżej/powyżej)"))
        if w["auto_skala"].strip("'\"") != "Never":
            bl.append(_k("E_SKALA", n, f"automatyczne skalowanie {w['auto_skala']}"))
    return {"widoki": out, "bledy": bl}


def _rozwin(a: np.ndarray, f: str, n: int) -> np.ndarray:
    """Pole jednorodne (internalField uniform, np. t = 0) jako wartość w każdej z n komórek; U jako (n, 3)."""
    a = a.reshape(-1, 3) if f == "U" else a
    if a.shape[0] == 1:
        a = np.repeat(a, n, axis=0)
    return a


def kontrola_pola(case: Path, chwila: str, pv: Path, pocz: dict | None = None) -> dict:
    """[K8] wartości czytnika ParaView (float32) = float32(parser internalField) w 100% komórek (0 ULP)."""
    z = np.load(pv)
    bl, n = [], {}
    V = A.internal(case / "0" / "V")
    for f in ("p", "T", "U"):
        a = _rozwin(A.internal(case / chwila / f), f, V.size)
        b = np.asarray(z[f])
        n[f] = int(b.shape[0])
        if b.shape != a.shape or not np.array_equal(b.astype(np.float32), a.astype(np.float32)):
            k = int(np.sum(b.astype(np.float32) != a.astype(np.float32))) if b.shape == a.shape else -1
            bl.append(_k("E_POLE", f, f"pole {f}: {k} komórek z różnicą wobec float32(parser) (kształt {b.shape} / {a.shape})"))
    # [K8] (b) uzupełnienie 1 spec.: średnia objętościowa p i T stref z pola = volAverage funkcji obiektów solvera w t* (źródło niezależne
    # od pliku pola; czytnik i parser czytają ten sam plik, więc zmianę danych przy przeliczonym SHA widzi dopiero ta część)
    s = (case / "constant" / "polyMesh" / "cellZones").read_text(encoding="utf-8")
    strefy = {m.group(1): np.array(m.group(3).split(), dtype=int) for m in re.finditer(
        r"(\w+)\s*\{\s*type\s+cellZone;\s*cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", s)}
    pp = postprocessing(case, [f"{z}_sr" for z in STREFY_SR])
    sr = {}
    for f, kol in (("p", "volAverage(p)"), ("T", "volAverage(T)")):
        a = _rozwin(A.internal(case / chwila / f), f, V.size)
        for z in STREFY_SR:
            i = strefy[z]
            x = float((a[i] * V[i]).sum() / V[i].sum())
            t, v = kolumna(pp, f"{z}_sr", kol)
            y = wartosc_w(t, v, float(chwila))
            if y is None and float(chwila) == 0.0 and pocz is not None:   # t = 0: brak zapisu funkcji → stan początkowy z karty CFD
                y = pocz[f]
            e = abs(x - y) / abs(y) if y is not None else float("nan")
            sr[f"{z}|{f}"] = {"z_pola": x, "funkcja_obiektu": y, "e_wzgl": e}
            if not e <= TOL_SR:   # NaN (brak próbki) też blokuje
                bl.append(_k("E_POLE", f"{z}|{f}", f"średnia {f} strefy {z} z pola {x!r} ≠ {kol} solvera {y!r} (e {e:.2e} > {TOL_SR:g})"))
    return {"n_komorek": n, "srednie_stref": sr, "bledy": bl}


def kontrola_panelu(odczyt_panelu: dict, uc_idx: float, skala_u: float) -> dict:
    """[K12] u_y węzła środka po odwrotnym przeliczeniu (÷ powiększenie) = u_c(t*) indeksu ± 0,1% skali u."""
    u = (odczyt_panelu["xyz_po_warp"][1] - odczyt_panelu["xyz_wezla"][1]) / POWIEKSZENIE_U
    bl = [] if abs(u - uc_idx) <= TOL_WYKRES * skala_u else [
        _k("E_PANEL", "u_c", f"u z linii panelu {u:.6e} m ≠ u_c indeksu {uc_idx:.6e} m (tol {TOL_WYKRES * skala_u:.2e} m)")]
    return {"u_z_linii_m": u, "u_c_indeksu_m": uc_idx, "bledy": bl}


# ======================= serie i kursor [K5], [K11] =======================
def serie_klatki(zrodlo: Path, S: list[dict], k154a: Path, p0: float) -> dict:
    case = zrodlo / "cfd" / "P1" / "case"
    pp = postprocessing(case, ["przedzial_luku_sr", "przedzial_wylacznika_sr", "otoczenie_sr", "panel", "przedzial_luku_max",
                               "przedzial_wylacznika_max", "otoczenie_max"])
    ser = {"p": {}, "T": {}, "theta": {}, "u": {}}
    for z, lab in (("przedzial_luku", "p̄ przedziału łuku"), ("przedzial_wylacznika", "p̄ przedziału wyłącznika"),
                   ("otoczenie", "p̄ otoczenia")):
        t, v = kolumna(pp, f"{z}_sr", "volAverage(p)")
        ser["p"][lab] = {"t": t, "v": (v - p0) / 1e3, "zrodlo": f"{R_POLA}/postProcessing/{z}_sr volAverage(p)"}
    t, v = kolumna(pp, "panel", "areaAverage(p)")
    ser["p"]["p̄ panelu"] = {"t": t, "v": (v - p0) / 1e3, "zrodlo": f"{R_POLA}/postProcessing/panel areaAverage(p)"}
    for s in ("S1_wyl", "S2_luk", "S3_panel", "S4_otoczenie"):
        t, v = seria_sync(S, f"SONDA_{s}")
        ser["p"][f"sonda {s}"] = {"t": t, "v": v / 1e3, "zrodlo": f"{R_INDEKS}/synchronizacja.csv SONDA_{s}"}
    for z, lab in (("przedzial_luku", "łuk"), ("przedzial_wylacznika", "wyłącznik"), ("otoczenie", "otoczenie")):
        t, v = kolumna(pp, f"{z}_sr", "volAverage(T)")
        ser["T"][f"T̄ {lab}"] = {"t": t, "v": v, "zrodlo": f"{R_POLA}/postProcessing/{z}_sr volAverage(T)"}
        t, v = kolumna(pp, f"{z}_max", "max(T)")
        ser["T"][f"T_max {lab}"] = {"t": t, "v": v, "zrodlo": f"{R_POLA}/postProcessing/{z}_max max(T)"}
    t, v = seria_sync(S, "KLAPA")
    ser["theta"]["θ klapy"] = {"t": t, "v": np.degrees(v), "zrodlo": f"{R_INDEKS}/synchronizacja.csv KLAPA"}
    t, v = seria_sync(S, "PANEL_U")
    ser["u"]["u_c środka panelu"] = {"t": t, "v": v * 1e3, "zrodlo": f"{R_INDEKS}/synchronizacja.csv PANEL_U"}
    return ser


def wartosc_w(t: np.ndarray, v: np.ndarray, ts: float) -> float | None:
    j = np.where(np.abs(t - ts) <= TOL_T)[0]
    return float(v[j[0]]) if j.size == 1 else None


def kontrola_kursora(ser: dict, S: list[dict], zrodlo: Path, k154a: Path, ts: float, p0: float, przes_wiersza: int = 0) -> dict:
    """[K5] wartość serii w t* (pierwsze źródło) = wartość w t* z drugiego źródła; tolerancja 0,1% skali serii (θ: 0,5°)."""
    pr = czytaj_csv(zrodlo / "scena" / "przebiegi.csv")
    tp = np.array([float(r["t_s"]) for r in pr])
    kl = czytaj_csv(zrodlo / "scena" / "klapa.csv")
    tk = np.array([float(r["t_s"]) for r in kl])
    pu = czytaj_csv(k154a / "przebieg_u.csv")
    tu = np.array([float(r["t_s"]) for r in pu])
    I = _J(Path(RUNS) / R_INDEKS / "indeks.json")

    def drugie(nazwa):
        kol = {"p̄ przedziału łuku": "p_przedzial_luku_Pa", "p̄ przedziału wyłącznika": "p_przedzial_wylacznika_Pa",
               "p̄ otoczenia": "p_otoczenie_Pa", "p̄ panelu": "p_panel_Pa", "sonda S1_wyl": "S1_wyl_Pa", "sonda S2_luk": "S2_luk_Pa",
               "sonda S3_panel": "S3_panel_Pa", "sonda S4_otoczenie": "S4_otoczenie_Pa"}
        if nazwa in kol:
            x = wartosc_w(tp, np.array([float(r[kol[nazwa]]) for r in pr]), ts)
            return None if x is None else (x - p0) / 1e3, f"{zrodlo.name}/scena/przebiegi.csv {kol[nazwa]}"
        if nazwa == "T̄ łuk":
            w = wiersz_sync(S, ts, "POLE_T")
            return (float(w["wartosc"]) if w and w["status"] == "OK" else None), f"{R_INDEKS}/synchronizacja.csv POLE_T"
        if nazwa == "θ klapy":
            x = wartosc_w(tk, np.array([float(r["theta_rad"]) for r in kl]), ts)
            return (None if x is None else math.degrees(x)), f"{zrodlo.name}/scena/klapa.csv theta_rad"
        if nazwa == "u_c środka panelu":
            x = wartosc_w(tu, np.array([float(r["u_c_m"]) for r in pu]), ts)
            return (None if x is None else x * 1e3), f"{R_K154A}/przebieg_u.csv u_c_m"
        return None, None

    wynik, bl = {}, []
    for gr, D in ser.items():
        for nazwa, s in D.items():
            t, v = s["t"], s["v"]
            j = np.where(np.abs(t - ts) <= TOL_T)[0]
            if j.size != 1:
                continue
            x1 = float(v[min(max(j[0] + przes_wiersza, 0), len(v) - 1)])
            s["kursor"] = x1
            x2, z2 = drugie(nazwa)
            if x2 is None:
                wynik[nazwa] = {"kursor": x1, "drugie": None, "zrodlo_drugie": z2}
                continue
            skala = float(np.nanmax(v) - np.nanmin(v))
            tol = TOL_THETA_DEG if gr == "theta" else TOL_WYKRES * skala
            ok = abs(x1 - x2) <= tol
            wynik[nazwa] = {"kursor": x1, "drugie": x2, "zrodlo_drugie": z2, "tol": tol, "ok": ok}
            if not ok:
                s["blokada"] = "E_WARTOSC"
                bl.append(_k("E_WARTOSC", nazwa, f"{nazwa}: w t* {x1!r} ≠ {x2!r} ({z2}), tol {tol:.3g}"))
    _ = I
    return {"serie": wynik, "bledy": bl}


def wykresy_dane(path: Path, wykresy: dict) -> int:
    """[K11] każda narysowana seria: wykres, seria, t, wartość, źródło."""
    n = 0
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wykres", "seria", "t_s", "wartosc", "jednostka", "zrodlo"])
        for wyk, D in wykresy.items():
            for nazwa, s in D["serie"].items():
                if s.get("blokada"):
                    continue
                for a, b in zip(s["t"], s["v"]):
                    w.writerow([wyk, nazwa, repr(float(a)), repr(float(b)), D["jednostka"], s["zrodlo"]])
                    n += 1
    return n


# ======================= etykiety [K10] =======================
def etykiety(runs: Path) -> dict:
    """[S4] teksty etykiet wyłącznie ze źródeł (K15.3b, K15.4b, eH_kierunek.json, uzupełnienie 2 K15.3c)."""
    r3b = _J(runs / R_K153B / "results.json")
    r4b = _J(runs / R_K154B / "results.json")
    eh = _J(ROOT / EH_JSON)
    T09 = r4b["kontrole"]["T09"]["osie"]
    E = r4b["etykiety"]
    return {
        "T": r3b["kontrole"]["K13"]["etykieta_T"],
        "E": {k: E[k] for k in sorted(E)},
        "e_H": (f"otoczenie i S4: energia w porcie e_H = {przecinek(eh['e_H'], '{:.3f}')} — ciśnienie otoczenia zawyżone o ok. "
                f"{eh['szacunek_dp_otoczenia_Pa']:.0f} Pa przy wzroście {eh['wzrost_p_otoczenia_koniec_Pa']:.0f} Pa do 100 ms; "
                "przedziałów i panelu to nie dotyczy"),
        "e_H_liczby": {k: eh[k] for k in ("e_H", "szacunek_dp_otoczenia_Pa", "wzrost_p_otoczenia_koniec_Pa")},
        "pasmo": PASMO_BLOCKED,
        "zakres_u": ZAKRES_U.format(t=przecinek(r4b["wyniki"]["t_u_max_s"] * 1e3, "{:.0f}"),
                                    eh=przecinek(T09["h"]["eps23"] * 100, "{:.3f}") + "%",
                                    et=przecinek(T09["dt"]["eps23"] * 100, "{:.4f}") + "%"),
        "model_zastepczy": MODEL_ZASTEPCZY,
        "zrodla": {"T": f"{R_K153B}/results.json kontrole.K13.etykieta_T", "E": f"{R_K154B}/results.json etykiety",
                   "e_H": EH_JSON, "pasmo": "raporty/K15_3c_specyfikacja_uzupelnienie_2.md V2; plan v24",
                   "zakres_u": f"{R_K154B}/results.json kontrole.T09.osie, wyniki.t_u_max_s"},
    }


def kontrola_etykiet(sc: dict, runs: Path, n_chwil: int) -> dict:
    """[K10] teksty etykiet sceny = teksty źródeł (normalizacja białych znaków); liczba chwil = wiersze śladu."""
    E0 = etykiety(runs)
    norm = lambda s: " ".join(str(s).split())
    bl = []
    if norm(sc["etykiety"]["T"]) != norm(E0["T"]):
        bl.append(_k("E_ETYKIETA", "T", "etykieta T ≠ etykieta_T K15.3b"))
    for k, v in E0["E"].items():
        if norm(sc["etykiety"]["E"].get(k)) != norm(v):
            bl.append(_k("E_ETYKIETA", k, f"etykieta {k} ≠ K15.4b"))
    if sc["n_chwil_w_etykiecie"] != n_chwil:
        bl.append(_k("E_ETYKIETA", "n_chwil", f"liczba chwil na wykresie T {sc['n_chwil_w_etykiecie']} ≠ ślad {n_chwil}"))
    st = czytaj_csv(runs / R_K155B / "scena" / "statusy_V3.csv", sep=";")
    for r in st:
        w = sc["statusy"].get(r["wiersz"])
        if w is None or norm(w["przyczyna_1_znany_blad"]) != norm(r["przyczyna_1_znany_blad"]) or w["werdykt"] != r["werdykt"]:
            bl.append(_k("E_ETYKIETA", f"status {r['wiersz']}", "wiersz statusu ≠ statusy_V3.csv K15.5b"))
    return {"bledy": bl}


# ======================= render 3D =======================
def render_3d(zrodlo: Path, chwila: str, out: Path, sk: dict, theta_rys: float, demo: dict, cfdk: dict, k154a: Path,
              widoki: list[str], panel: bool = True, skala_powiekszenia: float = POWIEKSZENIE_U) -> dict:
    case = zrodlo / "cfd" / "P1" / "case"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{zrodlo.name}_{chwila}_{out.name}_{os.getpid()}".replace(".", "_")   # PID: równoległe przebiegi (mutacje) bez kolizji
    wcase = f"~/{WSL_BAZA}/{tag}"
    wc = wsl_path(case)
    lin = [f"ln -s {wc}/constant {wcase}/constant", f"ln -s {wc}/system {wcase}/system", f"ln -s {wc}/{chwila} {wcase}/{chwila}"]
    if chwila != "0":
        lin.append(f"ln -s {wc}/0 {wcase}/0")
    r = wsl(f"rm -rf {wcase} && mkdir -p {wcase} && " + " && ".join(lin) + f" && touch {wcase}/case.foam && readlink -f {wcase}")
    if r.returncode:
        raise K143bError("E_WSL", r.stderr[-400:])
    wabs = r.stdout.strip().splitlines()[-1]
    sondy = demo["pola"]["sondy"]["wartosc"]
    S = []
    for n, s in sondy.items():
        p = s["punkt_m"] if isinstance(s, dict) else s
        x = p[0]
        opis = f"{n} (x = {przecinek(x, '{:.3f}')} m)" if abs(x - PRZEKROJ_X) > 0.01 else n
        S.append({"nazwa": n, "punkt_m": [PRZEKROJ_X + 0.05, p[1], p[2]], "opis": opis, "przesuniecie_opisu_m": OPISY_SOND.get(n, [0.05, 0.1]),
                  "poza_kadrem": not (-1.0 <= p[1] <= 3.0 and 0.0 <= p[2] <= 3.0)})
    S = [s for s in S if not s["poza_kadrem"]]
    L = float(_J(ROOT / "inputs/przypadki/V3-DEMO/zawias_B3.json")["L_m"])
    kl = klapa_punkty(theta_rys, demo, L)
    g = demo["pola"]
    ob = g["geometria.zewnetrzne_m"]["wartosc"]
    py = g["przedzialy"]["wartosc"]["przegroda_y_m"]
    ot = g["otwor_przegrody"]["wartosc"]
    pn = g["panel"]["wartosc"]
    sz = cfdk["strefa_zrodla"]
    xm = PRZEKROJ_X + 0.02
    obrysy = [{"typ": "box", "bbox": [0.0, ob[0], 0.0, ob[1], 0.0, ob[2]], "kolor": [0, 0, 0], "szer": 2.5},
              {"typ": "linia", "p1": [xm, py, 0.0], "p2": [xm, py, ob[2]], "kolor": [0.35, 0.35, 0.35], "szer": 2.0},
              {"typ": "linia", "p1": [xm + 0.01, py, ot["srodek_xz_m"][1] - ot["bok_m"] / 2],
               "p2": [xm + 0.01, py, ot["srodek_xz_m"][1] + ot["bok_m"] / 2], "kolor": [1.0, 0.55, 0.0], "szer": 6.0},
              {"typ": "box", "bbox": [sz["srodek_m"][0] - sz["bok_m"] / 2, sz["srodek_m"][0] + sz["bok_m"] / 2,
                                      sz["srodek_m"][1] - sz["bok_m"] / 2, sz["srodek_m"][1] + sz["bok_m"] / 2,
                                      sz["srodek_m"][2] - sz["bok_m"] / 2, sz["srodek_m"][2] + sz["bok_m"] / 2],
               "kolor": [1.0, 0.55, 0.0], "szer": 1.5},
              {"typ": "linia", "p1": [xm, pn["y_m"], pn["z_od_m"]], "p2": [xm, pn["y_m"], pn["z_do_m"]], "kolor": [0.1, 0.3, 1.0],
               "szer": 2.0}]
    napisy = [{"tekst": "otoczenie (domena CFD)", "pos": [xm, -0.9, 2.75]},
              {"tekst": "poza domeną CFD", "pos": [xm, -0.95, 1.2], "kolor": [0.4, 0.4, 0.4]},
              {"tekst": "poza domeną CFD", "pos": [xm, 2.15, 0.25], "kolor": [0.4, 0.4, 0.4]},
              {"tekst": "wyłącznik", "pos": [xm, 0.05, 0.12]}, {"tekst": "przedział łuku", "pos": [xm, 1.05, 0.12]},
              {"tekst": "strefa łuku", "pos": [xm, sz["srodek_m"][1] - 0.24, sz["srodek_m"][2] - 0.33], "kolor": [1.0, 0.45, 0.0]},
              {"tekst": "otwór", "pos": [xm, py + 0.03, ot["srodek_xz_m"][1] + 0.2], "kolor": [1.0, 0.45, 0.0]},
              {"tekst": "klapa", "pos": [xm, 1.3, 2.36], "kolor": [0.0, 0.5, 0.0]},
              {"tekst": f"panel (ugięcie ×{POWIEKSZENIE_U:g})", "pos": [xm, 2.06, 0.5], "kolor": [0.75, 0.0, 0.75]}]
    pvd = _J(k154a / "scena" / "indeks.json")
    pc = czytaj_csv(k154a / "scena" / "indeks_czasu.csv")
    vtu = [r["plik_vtu"] for r in pc if abs(float(r["t_s"]) - float(chwila)) <= TOL_T]
    W = {"out": wsl_path(out), "case_foam": f"{wabs}/case.foam", "chwila_s": float(chwila), "p0_Pa": P0,
         "n_komorek": int(A.internal(case / "0" / "V").size),   # objętości komórek (p w t = 0 jest jednorodne: 1 wartość)
         "skale": {"T": sk["T"], "dp_kPa": sk["dp_kPa"], "U": sk["U"]},
         "przekroj": {"origin": [PRZEKROJ_X, 1.0, 1.0], "normal": [1, 0, 0]},
         "kamera": {"pozycja": [PRZEKROJ_X + 10, 1.05, 1.45], "cel": [PRZEKROJ_X, 1.05, 1.45], "gora": [0, 0, 1], "skala": 1.95},
         "rozmiar_widoku": [640, 600], "wektory": {"co_ktory": 3, "dlugosc_m": 0.07},
         "obrysy": obrysy, "napisy": napisy, "klapa": kl, "sondy": S,
         "widoki": [v for v in WIDOKI if v["nazwa"] in widoki]}
    if panel and vtu:
        W["panel"] = {"vtu": wsl_path(k154a / "scena" / vtu[0]), "pole_u": "U", "skala": skala_powiekszenia,
                      "punkt_odczytu": pvd["punkt_odczytu"]["xyz_m"]}
    (out / "scena_wejscie.json").write_text(json.dumps(W, ensure_ascii=False, indent=1), encoding="utf-8")
    pv = wsl_path(Path(__file__).with_name("pv_k14_3b.py"))
    from .wiz01_1 import DISTRO, SKRYPT_REL   # skrypt WSL WIZ-01.1 (zmienne tylko w skrypcie, kod wyjścia = kod sceny)
    r = subprocess.run(["wsl", "-d", DISTRO, "--", "bash", wsl_path(ROOT / SKRYPT_REL), PVBATCH, pv, wsl_path(out / "scena_wejscie.json")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200)
    (out / "pvbatch.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
    if r.returncode:
        b = out / "scena_blad.json"
        kod = _J(b)["kod"] if b.is_file() else "E_PVBATCH"
        raise K143bError(kod, f"pvbatch kod {r.returncode}: {r.stderr[-400:]}")
    od = _J(out / "odczyt_sceny.json")
    od["klapa_wejscie"] = kl
    od["napisy"] = napisy
    od["sondy_opisy"] = S
    od["sondy_poza_kadrem"] = [n for n in sondy if n not in {s["nazwa"] for s in S}]
    return od


P0 = 102100.0
WIDOKI = [{"nazwa": "T", "pole": "T", "skala": "T", "paleta": "Turbo", "log": True, "ponizej": True, "plik": "widok_T.png",
           "kolor_opisu": [1.0, 1.0, 1.0]},
          {"nazwa": "dp", "pole": "dp_kPa", "skala": "dp_kPa", "paleta": "Cool to Warm", "log": False, "ponizej": True,
           "plik": "widok_dp.png", "kolor_opisu": [0.0, 0.0, 0.0]},
          {"nazwa": "U", "pole": "magU", "skala": "U", "paleta": "Viridis", "log": False, "ponizej": False,
           "plik": "widok_U.png", "kolor_opisu": [1.0, 1.0, 1.0], "wektory": True}]


def rzut(od: dict, y: float, z: float) -> tuple[float, float]:
    """Piksel obrazu widoku dla punktu (y, z) przekroju: kamera równoległa wzdłuż −x, góra +z, prawo +y (odczyt kamery z potoku)."""
    k = od["kamera"]
    wpx, hpx = k["rozmiar"]
    s = k["skala_rownolegla"]
    return wpx / 2 + (y - k["cel"][1]) * (hpx / 2) / s, hpx / 2 - (z - k["cel"][2]) * (hpx / 2) / s


# ======================= skład obrazów =======================
# barwa = strefa (średnia linią ciągłą, max i sondy kreską); sondy w barwie swojej strefy
KOLOR_STREFY = {"łuk": "#c0392b", "S2_luk": "#c0392b", "wyłącznik": "#1f77b4", "S1_wyl": "#1f77b4", "panel": "#8e44ad",
                "otocz": "#2e8b57", "θ": "#2e8b57", "u_c": "#8e44ad"}


def _zawin(s: str, n: int) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(s, n))


def _ramka_blokady(ax, tekst):
    """[S8] ramka BLOKADA z kodem w miejscu zablokowanego widoku (bez wartości)."""
    ax.set_xticks([]), ax.set_yticks([])
    ax.text(0.5, 0.5, tekst, ha="center", va="center", fontsize=10, color="darkred", wrap=True, transform=ax.transAxes)
    for s in ax.spines.values():
        s.set_color("darkred"), s.set_linewidth(2)


def _os_przecinek(ax):
    import matplotlib.ticker as mt
    f = mt.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(f)
    ax.yaxis.set_major_formatter(f)


def sklad_klatki(out: Path, sc: dict, ser: dict, ts: float, blok: dict, plik="klatka.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ms = przecinek(ts * 1e3, "{:.1f}")
    zr = sc["zrodlo_mocy"]
    akt = zr["t_od_s"] <= ts <= zr["t_do_s"]
    fig.text(0.005, 0.992, f"V3 — rozdzielnica demo (pokaz techniczny, D01 v2) | t = {ms} ms od zapłonu | źródło łuku: scenariusz zadany "
             f"{przecinek(zr['P_W'] / 1e6, '{:.0f}')} MW, {przecinek(zr['t_od_s'] * 1e3, '{:.0f}')}–{przecinek(zr['t_do_s'] * 1e3, '{:.0f}')} ms, "
             f"kₚ = {przecinek(sc['kp'], '{:.4f}')} → {'AKTYWNE' if akt else 'WYŁĄCZONE'} | "
             "TECH, niewalidowane: EXP V3 BLOCKED", fontsize=12, va="top", weight="bold")
    fig.text(0.005, 0.966, f"pola: {sc['run_pola']} (chwila {sc['chwila']}, ślad klatki_pol.csv, mesh {sc['mesh_cfd']}) | serie: indeks "
             f"{sc['run_indeksu']} (zegar „{sc['zegar']}”) | ugięcie: {sc['run_fea']} | klatka: {sc['run_id']}", fontsize=8.5, va="top")
    tyt = {"T": "Temperatura gazu T [K] (skala log., stała)", "dp": "Δp = p − p₀ [kPa], p₀ = 102,1 kPa (ciśnienie początkowe; nie p_abs)",
           "U": "|U| [m/s] (stała skala) i kierunek U (strzałki, długość stała)"}
    for i, n in enumerate(("T", "dp", "U")):
        ax = fig.add_axes([i / 3 + 0.002, 0.385, 1 / 3 - 0.004, 0.555])
        ax.set_title(tyt[n], fontsize=10, pad=3)
        if blok.get("cfd"):
            _ramka_blokady(ax, "BLOKADA " + blok["cfd"])
            continue
        ax.imshow(mpimg.imread(out / f"widok_{n}.png"))
        ax.set_xticks([]), ax.set_yticks([])
        od = sc["odczyt_potoku"]
        obw = [pe.withStroke(linewidth=2.5, foreground="w")]
        for t_ in od["napisy"]:
            kol = t_.get("kolor", [0, 0, 0])
            ax.text(*rzut(od, t_["pos"][1], t_["pos"][2]), t_["tekst"], fontsize=7.5, color=kol, path_effects=obw, va="bottom")
        for s in od["sondy_opisy"]:
            (y, z), (dy, dz) = s["punkt_m"][1:], s["przesuniecie_opisu_m"]
            x0, y0 = rzut(od, y, z)
            x1, y1 = rzut(od, y + dy, z + dz)
            ax.plot([x0, x1], [y0, y1], color="k", lw=0.6)
            ax.text(x1, y1, s["opis"].replace(".", ","), fontsize=7.5, color="k", path_effects=obw,
                    ha="right" if dy < 0 else "left", va="center")
        w = sc["barwy"][n]
        ax.text(0.01, 0.01, f"poza skalą: {w['barwa_ponizej']} kom. poniżej (turkus), {w['barwa_powyzej']} powyżej (magenta)",
                transform=ax.transAxes, fontsize=7.5, va="bottom", color="k", backgroundcolor="w")
    th = sc["theta_deg"]
    fig.text(0.005, 0.372, f"Klapa: θ = {przecinek(th, '{:.1f}')}° (M11, indeks K14.2b) — {MODEL_ZASTEPCZY}.  Panel: u_c = "
             f"{przecinek(sc['u_c_mm'], '{:.3f}')} mm (linia magenta, ugięcie ×{POWIEKSZENIE_U:g}; mesh {sc['mesh_fea']}).  Sondy: "
             f"S1, S2 rzutowane z x ≈ 0; {', '.join(sc['sondy_poza_kadrem'])} poza kadrem (z = 5,286 m).", fontsize=8.5, va="top")
    osie = [("p", "Δp [kPa]", "ciśnienia: p̄ stref (postProcessing) i sondy (indeks)"),
            ("T", "T [K]", f"T̄ i T_max stref; pola zapisane w {sc['n_chwil_w_etykiecie']} chwilach (co 1 ms)"),
            ("theta", "θ [°]", "kąt klapy θ(t) (M11)"), ("u", "u_c [mm]", "ugięcie środka panelu u_c(t) (CCX, K15.4a)")]
    for i, (k, yl, tt) in enumerate(osie):
        a = fig.add_axes([0.035 + i * 0.247, 0.17, 0.205, 0.165])
        a.set_title(tt, fontsize=8.5)
        if k == "u" and blok.get("fea"):
            _ramka_blokady(a, "BLOKADA " + blok["fea"])
            continue
        for nazwa, s in ser[k].items():
            if s.get("blokada"):
                a.plot([], [], label=f"{nazwa}: BLOKADA {s['blokada']}")
                continue
            kol = next((c for z, c in KOLOR_STREFY.items() if z in nazwa), "#1f77b4")
            styl = dict(lw=0.7, ls="--") if nazwa.startswith("sonda") or nazwa.startswith("T_max") else dict(lw=1.4)
            a.plot(s["t"] * 1e3, s["v"], label=nazwa, color=kol, **styl)
            if "kursor" in s:
                a.plot([ts * 1e3], [s["kursor"]], "ko", ms=3)
        if k == "T":
            a.set_yscale("log")
        a.axvline(ts * 1e3, color="k", lw=1.2)
        a.set_xlabel("t [ms]", fontsize=8), a.set_ylabel(yl, fontsize=8)
        a.tick_params(labelsize=7)
        a.grid(alpha=0.3)
        a.legend(fontsize=5.8, ncol=2 if k == "p" else 1, loc="best")
        if k != "T":
            _os_przecinek(a)
    E = sc["etykiety"]
    stopka = [f"T: {E['T']}", f"Przedziały i panel (E1): {E['E']['E1']}", f"p̄ otoczenia, S4: {E['e_H']}",
              f"u: {E['zakres_u']}", f"Statusy: {sc['statusy_krotko']}", f"Znany błąd: {sc['znany_blad_krotko']}"]
    fig.text(0.005, 0.118, "\n".join(_zawin(s, 300) for s in stopka), fontsize=6.9, va="top")
    fig.savefig(out / plik, dpi=100)
    plt.close(fig)


def plansza_V3(out: Path, runs: Path, sc: dict) -> dict:
    """Zbieżność sond K15.3c, u(t) poziomów T09 z różnicami, ΔV/V z progiem i wstawką, statusy EXP/NUM; serie do wykresy_dane."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import k15_4a as A4
    W = {}
    fig = plt.figure(figsize=(24, 15), dpi=100)
    fig.suptitle("V3 — komplet wykresów (pokaz techniczny na geometrii demo, D01 v2; TECH, EXP BLOCKED) — klatka " + sc["run_id"],
                 fontsize=14, y=0.995)
    c = runs / R_K153C
    rc = _J(c / "results.json")["T09"]
    o = rc["oceny"]
    se = {r: czytaj_csv(c / "scena" / f"t09_{r}.csv") for r in ("H1", "B", "H3", "T1", "T3")}
    u95 = {(r["sygnal"], r["metryka"]): float(r["U95"]) for r in czytaj_csv(c / "scena" / "u95_dyskretyzacji.csv")}
    kol = {"H1": "#9aa5b1", "B": "#111111", "H3": "#1f77b4", "T1": "#d8a657", "T3": "#c0392b"}
    opis = {"H1": "h 0,113 m", "B": "P1 K15.3b (h 0,08 m, Δt 10 µs)", "H3": "h 0,057 m", "T1": "Δt 20 µs", "T3": "Δt 5 µs"}
    W["zbieznosc"] = {"jednostka": "kPa", "serie": {}}
    for i, sid in enumerate(("S1_wyl", "S2_luk", "S3_panel", "PANEL")):
        a = fig.add_axes([0.04 + (i % 2) * 0.245, 0.69 - (i // 2) * 0.235, 0.21, 0.18])
        for r in ("H1", "T1", "T3", "H3", "B"):
            t = np.array([float(x["t_s"]) for x in se[r]])
            v = np.array([float(x[f"{sid}_rise_Pa"]) for x in se[r]]) / 1e3
            m = (t > 0) & (t <= 0.05 + 1e-12)
            a.plot(t[m] * 1e3, v[m], color=kol[r], lw=1.8 if r == "B" else 0.9, label=opis[r])
            W["zbieznosc"]["serie"][f"{sid} {r}"] = {"t": t[m], "v": v[m], "zrodlo": f"{R_K153C}/scena/t09_{r}.csv {sid}_rise_Pa"}
            if r == "B":
                zak = float(v[m].max() - v[m].min())
                u = u95[(sid, "krzywa")] * zak
                a.fill_between(t[m] * 1e3, v[m] - u, v[m] + u, color="#111111", alpha=0.18, lw=0,
                               label=f"B ± U95 krzywej ({przecinek(u95[(sid, 'krzywa')] * 100, '{:.2f}')}% zakresu)")
        wer = f"oś h {o[f'h|{sid}|pik']['werdykt']}/{o[f'h|{sid}|impuls']['werdykt']}, oś Δt {o[f'czas|{sid}|pik']['werdykt']}/{o[f'czas|{sid}|impuls']['werdykt']}"
        a.set_title(f"{sid}: T09 {wer} (pik/impuls)", fontsize=9)
        a.set_xlabel("t [ms]", fontsize=8), a.set_ylabel("p − p₀ [kPa]", fontsize=8), a.grid(alpha=0.3), a.tick_params(labelsize=7)
        _os_przecinek(a)
        if i == 0:
            a.legend(fontsize=6.5, loc="upper left")
    fig.text(0.04, 0.955, _zawin(f"Zbieżność sond V3 ({R_K153C}, okno 0–50 ms): T09 {rc['werdykt']} (D-V3-T09 v1). "
                                 f"Uwaga: {PASMO_BLOCKED}.", 120), fontsize=9.5, va="top")
    # u(t) poziomów T09 i różnice
    rb = _J(runs / R_K154B / "results.json")
    P = rb["kontrole"]["poziomy"]
    ser = {}
    for k, p in P.items():
        d = runs / R_K154B / "T09" / k
        od = A4.odczyt_dyn(d, f"t09_{k}", int(p["wezel_P"]), None, None)
        ser[k] = (np.array(od["t_s"]), np.array(od["u_c_m"]) * 1e3)
    opis_u = {"h1": "28×40 (FEA_B), Δt 0,1 ms", "h2": "40×56 (FEA_S), Δt 0,1 ms", "h3": "56×80 (FEA_S2), Δt 0,1 ms",
              "dt1": "40×56, Δt 0,2 ms", "dt3": "40×56, Δt 0,05 ms"}
    a = fig.add_axes([0.55, 0.69, 0.43, 0.22])
    W["u_T09"] = {"jednostka": "mm", "serie": {}}
    for k, (t, v) in ser.items():
        a.plot(t * 1e3, v, lw=1.8 if k == "h2" else 0.9, label=f"{opis_u[k]}: u_max = {przecinek(v.max(), '{:.3f}')} mm")
        W["u_T09"]["serie"][k] = {"t": t, "v": v, "zrodlo": f"{R_K154B}/T09/{k}/t09_{k}.dat PUNKT u_y"}
    a.set_title(_zawin(f"u_c(t) pięciu poziomów T09 ({R_K154B}); " + sc["etykiety"]["zakres_u"], 110), fontsize=9)
    a.set_ylabel("u_c [mm]"), a.grid(alpha=0.3), a.legend(fontsize=7), _os_przecinek(a)
    b = fig.add_axes([0.55, 0.52, 0.43, 0.13])
    t2, v2 = ser["h2"]
    W["u_roznice"] = {"jednostka": "mm", "serie": {}}
    for k, (t, v) in ser.items():
        if k == "h2":
            continue
        wsp = [(x, y) for x, y in zip(t, v) if np.any(np.abs(t2 - x) <= TOL_T)]
        tt = np.array([x for x, _ in wsp])
        dv = np.array([y - v2[int(np.argmin(np.abs(t2 - x)))] for x, y in wsp])
        b.plot(tt * 1e3, dv, lw=0.9, label=f"{k} − h2")
        W["u_roznice"]["serie"][f"{k}-h2"] = {"t": tt, "v": dv, "zrodlo": f"{R_K154B}/T09 {k} i h2 (chwile wspólne, bez interpolacji)"}
    b.axvline(sc["t_u_max_ms"], color="k", lw=0.8, ls=":")
    b.set_xlabel("t [ms]"), b.set_ylabel("u − u_h2 [mm]"), b.grid(alpha=0.3), b.legend(fontsize=7, ncol=4), _os_przecinek(b)
    # ΔV/V
    pu = czytaj_csv(runs / R_K154A / "przebieg_u.csv")
    t = np.array([float(r["t_s"]) for r in pu])
    v = np.array([float(r["dV_V"]) for r in pu]) * 100
    a = fig.add_axes([0.55, 0.20, 0.43, 0.24])
    a.plot(t * 1e3, v, lw=1.2, label="ΔV/V przedziału łuku")
    a.axhline(1.0, color="k", ls="--", lw=0.9, label="próg H2: 1%")
    a.set_title(f"H2: ΔV/V z ugięcia panelu ({R_K154A}); max {przecinek(v.max(), '{:.4f}')}%; H2 dotyczy tylko panelu", fontsize=9)
    a.set_xlabel("t [ms]"), a.set_ylabel("ΔV/V [%]"), a.grid(alpha=0.3), a.legend(fontsize=7, loc="upper left"), _os_przecinek(a)
    a.set_ylim(-0.05, 1.1)
    ins = a.inset_axes([0.45, 0.22, 0.5, 0.55])
    m = (t >= 0.08 - 1e-12) & (t <= 0.1 + 1e-12)
    ins.plot(t[m] * 1e3, v[m], lw=1.0)
    ins.axhline(0.0, color="k", lw=0.5)
    ins.set_title("80–100 ms (ΔV < 0 przy u < 0)", fontsize=7), ins.tick_params(labelsize=6), _os_przecinek(ins)
    W["dV_V"] = {"jednostka": "%", "serie": {"ΔV/V": {"t": t, "v": v, "zrodlo": f"{R_K154A}/przebieg_u.csv dV_V"}}}
    # statusy
    st = czytaj_csv(runs / R_K155B / "scena" / "statusy_V3.csv", sep=";")
    a = fig.add_axes([0.03, 0.14, 0.48, 0.28])
    a.axis("off")
    a.set_title(f"Statusy EXP/NUM V3 ({R_K155B}, scena/statusy_V3.csv)", fontsize=10, loc="left")
    tekst = "\n".join(_zawin(f"wiersz {r['wiersz']} {r['test']} {r['wariant']}: {r['werdykt']} ({r['kod_M18']}) — {r['etykieta_sceny']}; "
                             f"{r['zastrzezenie_T09']}", 135) for r in st)
    a.text(0.0, 1.0, tekst, fontsize=7.8, va="top", transform=a.transAxes, linespacing=1.5)
    znane = sorted({r["przyczyna_1_znany_blad"] for r in st})
    a.text(0.0, 0.52, "ZNANY BŁĄD (przyczyna nr 1):\n" + "\n".join(_zawin(z, 135) for z in znane), fontsize=7.8, va="top",
           transform=a.transAxes, bbox=dict(boxstyle="square,pad=0.4", fc="#fff3f3", ec="darkred", lw=1.5))
    E = sc["etykiety"]["E"]
    fig.text(0.01, 0.125, "\n".join(_zawin(f"{k}: {E[k]}", 330) for k in sorted(E)), fontsize=6.8, va="top")
    fig.savefig(out / "plansza_V3.png", dpi=100)
    plt.close(fig)
    return W


def plansza_pomiar(out: Path, runs: Path, png: dict) -> None:
    """Wykresy Li (K08.1) i Tanaki E3 (K08.4) wklejone bez przetwarzania (F13); blokada przy niezgodnym SHA [K9]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(24, 10), dpi=100)
    fig.suptitle("Pomiar nałożony na symulację (wykresy odebrane, wklejone bez zmian; SHA sprawdzone)", fontsize=14)
    for i, (rel, d) in enumerate(png.items()):
        ax = fig.add_axes([0.01 + i * 0.5, 0.03, 0.48, 0.88])
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"{rel} (SHA {d['sha256'][:16] if d['sha256'] else '—'}…)", fontsize=10)
        if d["bledy"]:
            _ramka_blokady(ax, "BLOKADA " + d["bledy"][0]["kod"] + ": " + d["bledy"][0]["komunikat"])
            continue
        ax.imshow(mpimg.imread(runs / rel), interpolation="none")
    fig.savefig(out / "plansza_pomiar.png", dpi=100)
    plt.close(fig)


# ======================= jedna klatka =======================
def klatka(runs: Path, out: Path, chwila: str = str(CHWILA), zrodlo: Path | None = None, indeks_dir: Path | None = None,
           k154a: Path | None = None, theta_stopnie: bool = False, skala_T_ciasna: bool = False, powiekszenie: float = POWIEKSZENIE_U,
           etykiety_nadpis: dict | None = None, plansze: bool = True, przes_wiersza: int = 0, run_id: str = "",
           theta_seria: dict | None = None, widoki: list[str] | None = None) -> dict:
    """Pełny potok jednej klatki: K1–K4 przed renderem (odmowa/blokada), render, K5–K12, skład. Zwraca słownik kontroli."""
    global RUNS
    RUNS = Path(runs)
    zrodlo = Path(zrodlo or runs / R_POLA)
    indeks_dir = Path(indeks_dir or runs / R_INDEKS)
    k154a = Path(k154a or runs / R_K154A)
    out.mkdir(parents=True, exist_ok=True)
    demo = _J(ROOT / KARTA_DEMO)
    cfdk = _J(ROOT / KARTA_CFD)
    global P0
    P0 = float(cfdk["fluid"]["initial_p_abs_Pa"])
    K = {}
    ids = {"pola": zrodlo.name, "indeks": indeks_dir.name, "fea": k154a.name, "etykieta_T": R_K153B, "zbieznosc": R_K153C,
           "u_T09": R_K154B, "statusy": R_K155B, "Li": R_K081, "Tanaka": R_K084}
    K["K4"] = kontrola_runid(runs, ids)
    if K["K4"]["pola"]["bledy"]:   # [K4] źródło pól: odmowa
        raise K143bError("E_RUN_ID", K["K4"]["pola"]["bledy"][0]["komunikat"])
    S = synchronizacja(indeks_dir)
    K["K1"] = kontrola_sladu(zrodlo, chwila, S)   # [K1]
    ts = K["K1"]["t_s"]
    K["K2"] = kontrola_mesh(zrodlo, indeks_dir, k154a)   # [K2]
    K["K3"] = kontrola_zegara(zrodlo, indeks_dir)   # [K3]
    blok = {}
    bl_cfd = K["K2"]["cfd"] + K["K3"]["bledy"] + K["K4"]["indeks"]["bledy"]
    if bl_cfd:
        blok["cfd"] = f"{bl_cfd[0]['kod']}: {bl_cfd[0]['komunikat']}"
    bl_fea = K["K2"]["fea"] + K["K4"]["fea"]["bledy"]
    if bl_fea:
        blok["fea"] = f"{bl_fea[0]['kod']}: {bl_fea[0]['komunikat']}"
    case = zrodlo / "cfd" / "P1" / "case"
    sl = czytaj_csv(zrodlo / "scena" / "klatki_pol.csv")
    sk = skale(case, [r["chwila"] for r in sl], P0,
               klucz=tuple((r["chwila"], r["sha256_p"], r["sha256_T"], r["sha256_U"]) for r in sl))   # [S1]
    if skala_T_ciasna:
        sk["T"] = [sk["surowe"]["T"][0], sk["surowe"]["T"][1]]
    ser = serie_klatki(zrodlo, S, k154a, P0)
    if theta_seria is not None:
        ser["theta"]["θ klapy"] = theta_seria
    K["K5"] = kontrola_kursora(ser, S, zrodlo, k154a, ts, P0, przes_wiersza)   # [K5]
    if theta_seria is not None:
        K["K5"]["bledy"] = [b for b in K["K5"]["bledy"] if b["kontrola"] != "θ klapy"]
        ser["theta"]["θ klapy"].pop("blokada", None)
    th_s = ser["theta"]["θ klapy"]
    theta = wartosc_w(th_s["t"], th_s["v"], ts)
    if theta is None:
        raise K143bError("E_BRAK_PROBKI", f"brak próbki θ w t = {ts} s (bez uzupełniania)")
    theta_rad = math.radians(theta)
    u_s = ser["u"]["u_c środka panelu"]
    uc = wartosc_w(u_s["t"], u_s["v"], ts)
    sc = {"run_id": run_id or out.name, "chwila": chwila, "t_s": ts, "run_pola": zrodlo.name, "run_indeksu": indeks_dir.name,
          "run_fea": k154a.name, "mesh_cfd": K["K2"]["mesh_id_cfd"], "mesh_fea": K["K2"]["mesh_id_fea"],
          "zegar": _J(indeks_dir / "indeks.json")["zegar"]["nazwa_krotka"], "zrodlo_mocy": cfdk["scenariusz_mocy"],
          "kp": float(cfdk["kp"]["wartosc"]), "theta_deg": theta, "u_c_mm": uc if uc is not None else float("nan"),
          "skale": sk, "n_chwil_w_etykiecie": len(sl) - 1, "powiekszenie_u": POWIEKSZENIE_U}
    E = etykiety(runs)
    if etykiety_nadpis:
        E.update(etykiety_nadpis)
    sc["etykiety"] = E
    st = czytaj_csv(runs / R_K155B / "scena" / "statusy_V3.csv", sep=";")
    sc["statusy"] = {r["wiersz"]: {k: r[k] for k in ("test", "wariant", "werdykt", "kod_M18", "przyczyna_1_znany_blad",
                                                       "etykieta_sceny", "zastrzezenie_T09")} for r in st}
    sc["statusy_krotko"] = "; ".join(f"w. {r['wiersz']} {r['test']} {r['wariant']}: {r['werdykt']}" for r in st) + \
        f" (K15.5b; T09 sond V3 BLOCKED, D-V3-T09 v1; znany FAIL K15.3b, wiersze 158–159)"
    sc["znany_blad_krotko"] = st[0]["przyczyna_1_znany_blad"]
    K["K10"] = kontrola_etykiet(sc, runs, len(sl) - 1)   # [K10]
    if K["K10"]["bledy"]:
        raise K143bError("E_ETYKIETA", K["K10"]["bledy"][0]["komunikat"])
    od = None
    if not blok.get("cfd"):
        theta_rys = theta if theta_stopnie else theta_rad
        od = render_3d(zrodlo, chwila, out, sk, theta_rys, demo, cfdk, k154a, widoki or [v["nazwa"] for v in WIDOKI],
                       panel=not blok.get("fea"), skala_powiekszenia=powiekszenie)
        K["K6"] = kontrola_klapy(od["klapa"], theta_rad, demo)   # [K6]
        K["K6"]["geometria_chwil"] = {}
        for tt in (0.035, 0.05, 0.07, 0.09):
            x = wartosc_w(ser["theta"]["θ klapy"]["t"], ser["theta"]["θ klapy"]["v"], tt)
            if x is not None:
                pk = klapa_punkty(math.radians(x), demo, float(_J(ROOT / "inputs/przypadki/V3-DEMO/zawias_B3.json")["L_m"]))
                K["K6"]["geometria_chwil"][str(tt)] = {"theta_deg": x, "kat_rysunku_deg": kat_z_punktow(pk),
                                                       "krawedz_swobodna_yz": pk["point2"][1:]}
        K["K7"] = kontrola_barw(od, widoki or [v["nazwa"] for v in WIDOKI])   # [K7]
        K["K8"] = kontrola_pola(case, chwila, out / "pv_pola.npz",
                                {"p": P0, "T": float(cfdk["fluid"]["initial_T_K"])})   # [K8]
        if od.get("panel") and uc is not None:
            skala_u = float(np.nanmax(u_s["v"]) - np.nanmin(u_s["v"])) / 1e3
            K["K12"] = kontrola_panelu(od["panel"], uc / 1e3, skala_u)   # [K12]
        sc["barwy"] = K["K7"]["widoki"]
        sc["sondy_poza_kadrem"] = od["sondy_poza_kadrem"]
        sc["odczyt_potoku"] = od
    sc["blokady"] = blok
    for k in ("K6", "K7", "K8", "K12"):
        if k in K and K[k]["bledy"]:
            for p in out.glob("widok_*.png"):   # odmowa po renderze: bez PNG (spec. §8)
                p.unlink()
            raise K143bError(K[k]["bledy"][0]["kod"], K[k]["bledy"][0]["komunikat"])
    sc.setdefault("barwy", {n: {"barwa_ponizej": "—", "barwa_powyzej": "—"} for n in ("T", "dp", "U")})
    sc.setdefault("sondy_poza_kadrem", ["S4_otoczenie"])
    sc["t_u_max_ms"] = _J(runs / R_K154B / "results.json")["wyniki"]["t_u_max_s"] * 1e3
    if widoki is None:
        sklad_klatki(out, sc, ser, ts, blok)
    wyk = {"klatka_p": {"jednostka": "kPa", "serie": ser["p"]}, "klatka_T": {"jednostka": "K", "serie": ser["T"]},
           "klatka_theta": {"jednostka": "°", "serie": ser["theta"]}, "klatka_u": {"jednostka": "mm", "serie": ser["u"]}}
    if plansze:
        K["K9"] = kontrola_png()   # [K9]
        wyk.update(plansza_V3(out, runs, sc))
        plansza_pomiar(out, runs, K["K9"])
    K["K11"] = {"n_punktow": wykresy_dane(out / "wykresy_dane.csv", wyk)}   # [K11]
    (out / "scena.json").write_text(json.dumps(sc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return K


# ======================= przypadki X, T48-P =======================
def _kopia_przebiegu(src: Path, dst: Path, pliki: list[str], linki: list[str]) -> Path:
    """Kopia wybranych plików przebiegu (mutowane), reszta katalogów jako odwołania przez kopię drzewa bez dużych danych."""
    dst.mkdir(parents=True, exist_ok=True)
    for rel in pliki:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, dst / rel)
    for rel in linki:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        if (src / rel).is_dir():
            shutil.copytree(src / rel, dst / rel)
        else:
            shutil.copyfile(src / rel, dst / rel)
    return dst


def _korzen_x(runs: Path, d: Path, kopiuj: dict) -> Path:
    """Korzeń przebiegów dla przypadku X: INDEX.jsonl + dowiązania katalogów (kopie tylko mutowanych przebiegów)."""
    root = d / "korzen"
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(runs / "INDEX.jsonl", root / "INDEX.jsonl")
    for rid in (R_POLA, R_INDEKS, R_K153B, R_K153C, R_K154A, R_K154B, R_K155B, R_K081, R_K084):
        if rid in kopiuj:
            continue
        lnk = root / rid
        if not lnk.exists():
            subprocess.run(["cmd", "/c", "mklink", "/J", str(lnk), str(runs / rid)], capture_output=True)
    for rid, fn in kopiuj.items():
        fn(runs / rid, root / rid)
    return root


def _kopia_pol(src: Path, dst: Path, chwile_dod: list[str], mut=None):
    """Kopia przebiegu pól K14.3a: results.json, scena/, księga, polyMesh, postProcessing, chwile 0 i t* (bez 100 chwil)."""
    for rel in ["results.json", "scena/klatki_pol.csv", "scena/przebiegi.csv", "scena/klapa.csv", "cfd/P1/ksiega.csv",
                "cfd/P1/case/postProcessing.tar.gz"]:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, dst / rel)
    for rel in ["cfd/P1/case/constant", "cfd/P1/case/system"] + [f"cfd/P1/case/{c}" for c in ["0"] + chwile_dod]:
        shutil.copytree(src / rel, dst / rel)
    for r in czytaj_csv(src / "scena/klatki_pol.csv"):   # pozostałe chwile śladu: dowiązania (tylko odczyt skal S1)
        c = r["chwila"]
        if c not in ["0"] + chwile_dod:
            subprocess.run(["cmd", "/c", "mklink", "/J", str(dst / "cfd/P1/case" / c), str(src / "cfd/P1/case" / c)], capture_output=True)
    if mut:
        mut(dst)


def przypadki_x(runs: Path, out: Path, chwila: str) -> dict:
    """X1–X12 (spec. §8–§9)."""
    X = {}
    xd = out / "X"
    tst = str(CHWILA)

    def uruchom(nazwa, oczek, **kw):
        d = xd / nazwa
        d.mkdir(parents=True, exist_ok=True)
        try:
            K = klatka(kw.pop("korzen", runs), d / "klatka", chwila=kw.pop("chwila", chwila), plansze=False, run_id=f"{out.name}/X/{nazwa}", **kw)
            kody = sorted({b["kod"] for k in K.values() if isinstance(k, dict) for b in k.get("bledy", [])} |
                          ({K["K2"]["cfd"][0]["kod"]} if K["K2"]["cfd"] else set()) | ({K["K2"]["fea"][0]["kod"]} if K["K2"]["fea"] else set()) |
                          {b["kod"] for b in K["K5"]["bledy"]} | {b["kod"] for b in K["K3"]["bledy"]})
            wynik = {"odmowa": False, "kody": kody, "png": sorted(p.name for p in (d / "klatka").glob("*.png"))}
        except K143bError as e:
            kody = [e.kod]
            wynik = {"odmowa": True, "kody": kody, "komunikat": str(e), "png": sorted(p.name for p in (d / "klatka").glob("*.png"))}
        wynik.update(oczekiwany=oczek, status="PASS" if oczek in wynik["kody"] else "FAIL")
        blokada = oczek in ("E_MESH_ID", "E_ZEGAR", "E_WARTOSC", "E_SHA")   # spec. §8: blokada = PNG z ramką; reszta = odmowa bez PNG
        if (blokada and (wynik["odmowa"] or not wynik["png"])) or (not blokada and (not wynik["odmowa"] or wynik["png"])):
            wynik["status"] = "FAIL"
        X[nazwa] = wynik
        (d / "X.json").write_text(json.dumps(wynik, ensure_ascii=False, indent=1), encoding="utf-8")

    uruchom("X1", "E_BRAK_CHWILI", chwila="0.0205")

    def x2(dst):
        p = dst / "cfd/P1/case" / tst / "T"
        b = bytearray(p.read_bytes())
        k = b.index(b"internalField") + 40
        b[k] = ord("7") if b[k] != ord("7") else ord("8")
        p.write_bytes(bytes(b))
    root = _korzen_x(runs, xd / "X2", {R_POLA: lambda s, d: _kopia_pol(s, d, [tst], x2)})
    uruchom("X2", "E_SLAD", korzen=root)

    def x3(dst):
        shutil.copytree(runs / R_INDEKS, dst)
        p = dst / "indeks.json"
        I = _J(p)
        m = I["widoki"]["POLE_p"]["mesh_id_z_plikow"]
        I["widoki"]["POLE_p"]["mesh_id_z_plikow"] = m[:-1] + ("0" if m[-1] != "0" else "1")
        p.write_text(json.dumps(I, ensure_ascii=False, indent=1), encoding="utf-8")
    root = _korzen_x(runs, xd / "X3", {R_INDEKS: lambda s, d: x3(d)})
    uruchom("X3", "E_MESH_ID", korzen=root)

    def x4(dst):
        p = dst / "cfd/P1/ksiega.csv"
        L = p.read_text(encoding="utf-8").splitlines()
        h = L[0].split(",")
        iq, it = h.index("Q_J"), h.index("t_od")
        for j in range(1, len(L)):
            c = L[j].split(",")
            if float(c[iq]) > 0:
                c[iq] = "0.0"
                L[j] = ",".join(c)
                break
        p.write_text("\n".join(L) + "\n", encoding="utf-8")
        _ = it
    root = _korzen_x(runs, xd / "X4", {R_POLA: lambda s, d: _kopia_pol(s, d, [tst], x4)})
    uruchom("X4", "E_ZEGAR", korzen=root)

    uruchom("X5", "E_RUN_ID", zrodlo=runs / "K14.3a-DEV-20261217T133623")

    def x6(dst):
        shutil.copytree(runs / R_INDEKS, dst)
        p = dst / "synchronizacja.csv"
        L = p.read_text(encoding="utf-8").splitlines()
        hdr = L[1].split(",")
        for j in range(2, len(L)):
            r = next(csv.reader([L[j]]))
            if r[hdr.index("widok")] == "KLAPA" and abs(float(r[hdr.index("t_s")]) - CHWILA) <= TOL_T:
                r[hdr.index("wartosc")] = repr(float(r[hdr.index("wartosc")]) + math.radians(1.0))
                import io
                s = io.StringIO()
                csv.writer(s, lineterminator="").writerow(r)
                L[j] = s.getvalue()
        p.write_text("\n".join(L) + "\n", encoding="utf-8")
    root = _korzen_x(runs, xd / "X6", {R_INDEKS: lambda s, d: x6(d)})
    uruchom("X6", "E_WARTOSC", korzen=root)

    uruchom("X7", "E_KLAPA", theta_stopnie=True, widoki=["dp"])
    uruchom("X8", "E_SKALA", skala_T_ciasna=True, widoki=["T"])

    def x9(dst):
        p = dst / "cfd/P1/case" / tst / "p"
        s = p.read_text(encoding="utf-8")
        k = s.index("(", s.index("internalField")) + 1
        e = s.index("\n", k + 1)
        v = s[k:e].split()
        w = s[:k] + s[k:e].replace(v[0], repr(float(v[0]) * 2), 1) + s[e:]
        p.write_text(w, encoding="utf-8")
        sl = dst / "scena/klatki_pol.csv"
        L = sl.read_text(encoding="utf-8").splitlines()
        h = L[0].split(",")
        for j in range(1, len(L)):
            c = L[j].split(",")
            if c[h.index("chwila")] == tst:
                c[h.index("sha256_p")] = _sha(p)
                L[j] = ",".join(c)
        sl.write_text("\n".join(L) + "\n", encoding="utf-8")
    root = _korzen_x(runs, xd / "X9", {R_POLA: lambda s, d: _kopia_pol(s, d, [tst], x9)})
    uruchom("X9", "E_POLE", korzen=root, widoki=["dp"])

    # X10: osadzony PNG z jednym zmienionym bajtem — kontrola K9 na kopii korzenia
    def x10(dst):
        shutil.copytree(runs / R_K084, dst, ignore=shutil.ignore_patterns("cfd", "case*", "*.tar.gz"))
        # jeden bajt tekstu bloku tEXt („Software”) zmieniony i CRC bloku przeliczone: obraz nadal poprawny, inny SHA — wykrywa
        # go tylko K9 (bajt w danych IDAT psuł dekodowanie, więc bez K9 przebieg padał zamiast pokazać obraz; mutacja Z10)
        import struct
        import zlib
        p = dst / "K08_4.png"
        b = bytearray(p.read_bytes())
        i = 8
        while b[i + 4:i + 8] != b"tEXt":
            i += 12 + struct.unpack(">I", b[i:i + 4])[0]
        n = struct.unpack(">I", b[i:i + 4])[0]
        b[i + 8 + n - 1] ^= 0x01
        b[i + 8 + n:i + 12 + n] = struct.pack(">I", zlib.crc32(bytes(b[i + 4:i + 8 + n])) & 0xFFFFFFFF)
        p.write_bytes(bytes(b))
    root = _korzen_x(runs, xd / "X10", {R_K084: lambda s, d: x10(d)})
    global RUNS
    RUNS = root
    k9 = kontrola_png()
    RUNS = runs
    d = xd / "X10"
    plansza_pomiar(d, root, k9)
    kody = sorted({b["kod"] for v in k9.values() for b in v["bledy"]})
    X["X10"] = {"odmowa": False, "kody": kody, "oczekiwany": "E_SHA", "status": "PASS" if "E_SHA" in kody else "FAIL",
                "png": ["plansza_pomiar.png"]}
    (d / "X.json").write_text(json.dumps(X["X10"], ensure_ascii=False, indent=1), encoding="utf-8")

    def x11(dst):
        shutil.copytree(runs / R_K153B, dst, ignore=shutil.ignore_patterns("cfd", "scena"))
        p = dst / "results.json"
        R = _J(p)
        R["kontrole"]["K13"]["etykieta_T"] = R["kontrole"]["K13"]["etykieta_T"] + " (zmienione)"
        p.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    root = _korzen_x(runs, xd / "X11", {R_K153B: lambda s, d: x11(d)})
    uruchom("X11", "E_ETYKIETA", korzen=root, etykiety_nadpis={"T": etykiety(runs)["T"]})
    uruchom("X12", "E_PANEL", powiekszenie=10.0, widoki=["dp"])
    return X


def tech_t48(runs: Path, out: Path) -> dict:
    """T48-P: syntetyczna seria θ (0, 10, 30 ms → 0°, 5°, 15° w radianach) na polach K14.3a; żądanie 20 ms i obcy run_id → odmowa."""
    d = out / "tech_T48"
    t = np.array([0.0, 0.01, 0.03])
    th = np.radians([0.0, 5.0, 15.0])
    seria = {"t": t, "v": np.degrees(th), "zrodlo": f"{out.name}/tech_T48 (TECH syntetyczny, radiany)", "run_id": out.name}
    (d).mkdir(parents=True, exist_ok=True)
    with open(d / "seria_theta.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "sensor_id", "t_s", "theta_rad"])
        for a, b in zip(t, th):
            w.writerow([out.name, "KLAPA", repr(float(a)), repr(float(b))])
    P = {}
    for c, kat in (("0", 0.0), ("0.01", 5.0), ("0.03", 15.0)):
        try:
            K = klatka(runs, d / f"P_{c}", chwila=c, plansze=False, run_id=f"{out.name}/tech_T48/P_{c}", theta_seria=copy.deepcopy(seria),
                       widoki=["dp"])
            P[c] = {"kat_potok_deg": K["K6"]["kat_potok_deg"], "oczekiwany_deg": kat,
                    "status": "PASS" if abs(K["K6"]["kat_potok_deg"] - kat) <= TOL_THETA_DEG and (d / f"P_{c}" / "widok_dp.png").is_file()
                    else "FAIL", "sonda": "S3_panel", "skala_dp_kPa": _J(d / f"P_{c}" / "scena.json")["skale"]["dp_kPa"]}
        except K143bError as e:
            P[c] = {"status": "FAIL", "kod": e.kod, "komunikat": str(e)}
    Xr = {}
    try:
        klatka(runs, d / "X_0.02", chwila="0.02", plansze=False, theta_seria=copy.deepcopy(seria), widoki=["dp"])
        Xr["X_20ms"] = {"status": "FAIL", "kod": None}
    except K143bError as e:
        Xr["X_20ms"] = {"status": "PASS" if e.kod == "E_BRAK_PROBKI" and not list((d / "X_0.02").glob("*.png")) else "FAIL", "kod": e.kod}
    try:
        klatka(runs, d / "X_obcy", zrodlo=runs / "K14.3a-DEV-20261217T133623", plansze=False, theta_seria=copy.deepcopy(seria), widoki=["dp"])
        Xr["X_obcy_run_id"] = {"status": "FAIL", "kod": None}
    except K143bError as e:
        Xr["X_obcy_run_id"] = {"status": "PASS" if e.kod == "E_RUN_ID" and not list((d / "X_obcy").glob("*.png")) else "FAIL", "kod": e.kod}
    r = {"P": P, "X": Xr, "status": "PASS" if all(v["status"] == "PASS" for v in list(P.values()) + list(Xr.values())) else "FAIL"}
    (d / "T48_P.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    return r


# ======================= przebieg =======================
RUNS = ROOT / "runs"


def run(runs: Path = ROOT / "runs", dev: bool = False, chwila: str = str(CHWILA), wyjscie: Path | None = None) -> Path:
    """Przebieg K14.3b. dev=True: katalog K14.3b-DEV-<czas> (bez INDEX). wyjscie: katalog nadrzędny (test P: tmp)."""
    global RUNS
    runs = Path(runs)
    RUNS = runs
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    rid = f"K14.3b-DEV-{t0:%Y%m%dT%H%M%S}" if dev else f"K14.3b-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(wyjscie or runs) / rid
    out.mkdir(parents=True, exist_ok=False)
    wej = [SPEC_REL, KARTA_DEMO, KARTA_CFD, "inputs/przypadki/V3-DEMO/zawias_B3.json", EH_JSON]
    res = {"run_id": rid, "stage": "K14", "increment": "K14.3b (C2b) klatka statyczna sceny V3", "rodzaj": "DEV" if dev else "TECH",
           "etykieta": "pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4); TECH, EXP BLOCKED",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(), "dev": dev, "chwila": chwila,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k14_3b"] + sys.argv[1:]),
           "spec": {"file": SPEC_REL, "sha256": _sha(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: _sha(ROOT / r) for r in wej},
           "przebiegi_wejscia": {"pola": R_POLA, "indeks": R_INDEKS, "etykieta_T": R_K153B, "zbieznosc": R_K153C, "fea": R_K154A,
                                 "u_T09": R_K154B, "statusy": R_K155B, "Li": R_K081, "Tanaka": R_K084},
           "pliki_zrodel_sha256": {f"{R_POLA}/scena/klatki_pol.csv": _sha(runs / R_POLA / "scena/klatki_pol.csv"),
                                   f"{R_INDEKS}/indeks.json": _sha(runs / R_INDEKS / "indeks.json"),
                                   f"{R_INDEKS}/synchronizacja.csv": _sha(runs / R_INDEKS / "synchronizacja.csv"),
                                   f"{R_K155B}/scena/statusy_V3.csv": _sha(runs / R_K155B / "scena/statusy_V3.csv")}}
    try:
        K = klatka(runs, out, chwila=chwila, run_id=rid)
        res["kontrole"] = K
        res["status_klatki"] = "PASS"
    except K143bError as e:
        res["kontrole"] = {}
        res["status_klatki"] = "FAIL"
        res["blad"] = {"kod": e.kod, "komunikat": str(e)}
    res["X"] = przypadki_x(runs, out, chwila)
    res["T48_P"] = tech_t48(runs, out)
    K = res["kontrole"]
    ok = lambda k: k in K and not K[k].get("bledy")
    res["T17"] = "PASS" if res["status_klatki"] == "PASS" and all(ok(k) for k in ("K6", "K7", "K8", "K12")) and not K["K2"]["cfd"] \
        and not K["K2"]["fea"] and not K["K3"]["bledy"] and not K["K5"]["bledy"] and not K["K10"]["bledy"] else "FAIL"
    x_ok = all(v["status"] == "PASS" for v in res["X"].values())
    res["T48"] = "PASS" if res["T17"] == "PASS" and x_ok and res["T48_P"]["status"] == "PASS" and \
        all(not v["bledy"] for v in K.get("K4", {}).values()) and all(not v["bledy"] for v in K.get("K9", {}).values()) else "FAIL"
    res["X_n_ok"] = f"{sum(v['status'] == 'PASS' for v in res['X'].values())}/{len(res['X'])}"
    res["pliki_sha256"] = {p.name: _sha(p) for p in sorted(out.glob("*")) if p.is_file() and p.suffix in (".png", ".csv", ".json")}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chwila", default=str(CHWILA))
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    out = run(Path(a.runs), dev=a.dev, chwila=a.chwila)
    R = _J(out / "results.json")
    print(json.dumps({k: R.get(k) for k in ("run_id", "status_klatki", "T17", "T48", "X_n_ok", "blad")} |
                     {"T48_P": R["T48_P"]["status"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

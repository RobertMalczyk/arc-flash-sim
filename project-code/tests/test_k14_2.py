"""K14.2 (C1) — synchronizacja widoków przypadku V3 na wspólnym zegarze CFD K15.3b P1: pola p, T, U, sondy S1–S4, θ(t), siły, u
(T48, T16, T47). Kryteria: raporty/K14_2_specyfikacja.md §12 z uzupełnieniem 1. Wzorce czytane wyłącznie tutaj:
tests/fixtures/K14_2_wzorzec.json (tools/wzorce_K14_2.py, bez importu arcflash). Odczyt niezależny: parsery testów K12.3 (mesh_id
polyMesh), K15.4a (polyMesh, płat, amplituda, *CLOAD, .dat, VTU, PVD) i własne (pola OpenFOAM, cellZones, funkcje solvera
z postProcessing.tar.gz, CSV K14.2, sondy_cisnienia.csv, sensor.json, historia, księga, treść INP).
Testy G, X, T48 i R wołają kod (arcflash.k14_2) na plikach zapisanych w przebiegu; pozostałe go nie importują."""
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest

from tests.test_k12_3 import mesh_id_cfd
from tests.test_k15_4a import _foam_lista, amplituda, cload, plat, pvd, u_c, vtu

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K14_2_wzorzec.json").read_text(encoding="utf-8"))
SPEC, UZUP = "raporty/K14_2_specyfikacja.md", "raporty/K14_2_specyfikacja_uzupelnienie.md"
UZUP2 = "raporty/K14_2_specyfikacja_uzupelnienie_2.md"
UZUP3 = "raporty/K14_2_specyfikacja_uzupelnienie_3.md"
KARTA = "inputs/fixture_TECH/K14_2/karta_K14_2.json"
K153B, K153C, K154A = "K15.3b-20261215T141402-1e058d57", "K15.3c-20261216T074758-02280148", "K15.4a-20261216T114509-f732f38d"
K154B, K152B = "K15.4b-20261216T142607-d2219541", "K15.2b-20261214T193740-dae5b225"
WIDOKI = ["POLE_p", "POLE_T", "POLE_U", "SONDA_S1_wyl", "SONDA_S2_luk", "SONDA_S3_panel", "SONDA_S4_otoczenie", "KLAPA", "SILY", "PANEL_U"]
SONDY = {"SONDA_S1_wyl": "S1_wyl", "SONDA_S2_luk": "S2_luk", "SONDA_S3_panel": "S3_panel", "SONDA_S4_otoczenie": "S4_otoczenie"}
MESH_B3, MESH_FEA = "V3-DEMO:CFD_h008_B3:d3fc88ac1daad808", "V3-DEMO:FEA_panel_40x56:d33d9bac159829d9"
MESH_FEA_B, MESH_B2 = "V3-DEMO:FEA_panel_h0025:fc30a76900974d3b", "V3-DEMO:CFD_h008:cc6868945f8eee54"
PUNKT, H = np.array([0.4572, 2.0193, 1.143]), 0.0025
TOL_T = 1e-9
OKNO = (0.0, 0.1)
SB = set(SONDY)
X_OCZEK = {  # spec. §10 z uzupełnieniem 1 (U1, U2): zablokowane widoki → (kody, kontrole) i liczba klatek
    "X1": ({"PANEL_U": ({"E_MESH_ID"}, {"deklaracja"})}, 11),
    "X2": ({"SILY": ({"E_MESH_ID"}, {"deklaracja", "tablica", "lancuch"}), "PANEL_U": ({"E_MESH_ID"}, {"deklaracja", "tablica", "lancuch"})}, 11),
    "X3": ({"POLE_T": ({"E_MESH_ID"}, {"deklaracja"})}, 101),
    "X4": ({"PANEL_U": ({"E_ZEGAR"}, {"siatka", "pvd", "wartosc"})}, 11),
    "X5": ({"SILY": ({"E_ZEGAR"}, {"wartosc"})}, 101),
    "X6": ({"SILY": ({"E_ZEGAR"}, {"znacznik"}), "PANEL_U": ({"E_ZEGAR"}, {"znacznik"})}, 11),
    "X7": ({n: ({"E_RUN_ID"}, {"results_run_id"}) for n in SONDY}, 101),
    "X8": ({"KLAPA": ({"E_RUN_ID"}, {"index"})}, 101),
    "X9": ({}, 102),
    "X10": ({"KLAPA": ({"E_ZEGAR"}, {"ksiega"})}, 101),
    "X11": ({n: ({"E_MESH_ID", "E_ZEGAR"}, {"lancuch", "wartosc"}) for n in SONDY}, 101),
    "X12": ({"SONDA_S3_panel": ({"E_SONDA"}, {"polozenie"})}, 101),
    # uzupełnienie 2 (V2)
    "X13": ({"PANEL_U": ({"E_ZEGAR"}, {"wartosc"})}, 11),
    "X14": ({"KLAPA": ({"E_ZEGAR"}, {"siatka", "ksiega"})}, 101),
    "X15": ({"SILY": ({"E_ZEGAR"}, {"znacznik"}), "PANEL_U": ({"E_ZEGAR"}, {"znacznik"})}, 11),
    "X16": ({n: ({"E_MESH_ID"}, {"lancuch"}) for n in SONDY}, 101),
    # uzupełnienie 3 (V6)
    "X17": ({"PANEL_U": ({"E_ZEGAR"}, {"wartosc"})}, 11),
    "X18": ({"PANEL_U": ({"E_ZEGAR"}, {"wartosc"})}, 11),
    # K14.2b (spec. raporty/K15_5b_specyfikacja.md B4)
    "X19": ({"PANEL_U": ({"E_ZEGAR"}, {"wartosc"})}, 11),
    "X20": ({"PANEL_U": ({"E_MESH_ID"}, {"lancuch"})}, 11),
}
SPEC_B = "raporty/K15_5b_specyfikacja.md"
# K14.2b: komunikaty PANEL_U (przypadek rozdzielający: X2 też daje E_MESH_ID lancuch, ale bez „pliki_sha256”)
X_KOM = {"X19": ["u_c wobec u_y PUNKT ccx/dyn/dyn.dat: brak bloku .dat albo wartości u_c w chwilach [0.05] s (1)"],
         "X20": [f"PANEL_U: pliki_sha256[przebieg_u.csv, ccx/dyn/dyn.dat] w {K154A}/results.json ≠ SHA czytanego pliku"]}


def ZR() -> Path:
    return Path(os.environ.get("ARCFLASH_RUNS") or (ROOT / "runs"))


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def csv_k14(path: Path) -> tuple[dict, list[dict]]:
    L = Path(path).read_text(encoding="utf-8").splitlines()
    assert L[0].startswith("# meta ")
    return json.loads(L[0][7:]), list(csv.DictReader(L[1:]))


def sciezka(s: str, out: Path) -> Path:
    return Path(s.replace("<korzen>", str(ZR())).replace("<przebieg>", str(out)))


def wiersze(p: Path, sep: str = ",") -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


CASE = ZR() / K153B / "cfd/P1/case"
P1 = ZR() / K153B / "cfd/P1"
D4 = ZR() / K154A
D3C = ZR() / K153C


# ---------- odczyt niezależny: OpenFOAM ----------
def _cache(f):
    pam = {}

    def g(*a):
        if a not in pam:
            pam[a] = f(*a)
        return pam[a]
    return g


@_cache
def chwile() -> dict:
    """{chwila: t_solver} katalogów zapisu (uniform/time; 0 → 0)."""
    out = {}
    for d in CASE.iterdir():
        if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name):
            out[d.name] = 0.0 if float(d.name) == 0 else float(re.search(r"^\s*value\s+(\S+)\s*;", (d / "uniform/time").read_text(encoding="utf-8"), re.M).group(1))
    return out


@_cache
def pole(c: str, nazwa: str) -> np.ndarray:
    s = (CASE / c / nazwa).read_text(encoding="utf-8")
    i = s.index("internalField")
    mu = re.match(r"internalField\s+uniform\s+(\([^)]*\)|[-0-9.eE+]+)\s*;", s[i:])
    if mu:
        v = mu.group(1)
        return np.array([float(x) for x in v.strip("()").split()]) if v.startswith("(") else np.array([float(v)])
    w, _ = _foam_lista(s, i)
    return np.array([[float(x) for x in e.strip("()").split()] for e in w]) if w[0].startswith("(") else np.array([float(x) for x in w])


@_cache
def strefa(nazwa: str) -> np.ndarray:
    s = (CASE / "constant/polyMesh/cellZones").read_text(encoding="utf-8")
    m = re.search(nazwa + r"\s*\{\s*type\s+cellZone\s*;\s*cellLabels\s+List<label>", s)
    w, _ = _foam_lista(s, m.end())
    return np.array([int(x) for x in w])


def p0_zegara() -> float:
    pl = plat(CASE)
    p = pole("0", "p")
    return float(p[0]) if p.size == 1 else float(np.sum(p[pl["own"]] * pl["A"]) / pl["A"].sum())


def pbar_panelu(c: str) -> float:
    pl = plat(CASE)
    assert re.search(r"panel_y_max\s*\{\s*type\s+zeroGradient;\s*\}", (CASE / c / "p").read_text(encoding="utf-8"))
    p = pole(c, "p")
    pf = np.full(len(pl["A"]), p[0]) if p.size == 1 else p[pl["own"]]
    return float(np.sum(pf * pl["A"]) / pl["A"].sum())


def T_luku(c: str) -> float:
    i = strefa("przedzial_luku")
    V = pole("0", "V")[i]
    T = pole(c, "T")
    T = np.full(i.size, T[0]) if T.size == 1 else T[i]
    return float(np.sum(T * V) / V.sum())


def U_max(c: str) -> float:
    U = pole(c, "U")
    return float(np.max(np.linalg.norm(np.atleast_2d(U), axis=1)))


@_cache
def funkcje() -> dict:
    """{obiekt: {'kol': [...], 'w': {t_us: [wartości]}, 'naglowki': [...], 'area': A}} z postProcessing.tar.gz (wszystkie starty)."""
    out = {}
    with tarfile.open(CASE / "postProcessing.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            cz = m.name.split("/")
            if not (m.isfile() and len(cz) == 4) or cz[1] not in ("panel", "przedzial_luku_sr", "sondy", "klapa_luk_phi"):
                continue
            if cz[1] == "sondy" and cz[3] != "p":
                continue
            o = out.setdefault(cz[1], {"w": {}, "naglowki": [], "kol": None})
            pz = []
            for ln in tf.extractfile(m).read().decode("utf-8").splitlines():
                mp = re.match(r"#\s*Probe\s+\d+\s*\(([^)]*)\)", ln)
                ma = re.match(r"#\s*Area\s*:\s*(\S+)", ln)
                if mp:
                    pz.append([float(x) for x in mp.group(1).split()])
                elif ma:
                    o["area"] = float(ma.group(1))
                elif ln.startswith("# Time"):
                    o["kol"] = [x.strip() for x in ln[1:].split("\t") if x.strip()]
                elif ln.strip() and not ln.startswith("#"):
                    v = ln.split()
                    o["w"][int(round(float(v[0]) * 1e6))] = [float(x) for x in v[1:]]
            if pz:
                o["naglowki"].append(pz)
    return out


@_cache
def zegar_ref() -> dict:
    f = funkcje()
    p0 = p0_zegara()
    t = sorted(f["panel"]["w"])
    assert len(t) == 10000 and all(set(f[o]["w"]) == set(t) for o in ("przedzial_luku_sr", "sondy", "klapa_luk_phi"))
    A = f["panel"]["area"]
    jt = f["przedzial_luku_sr"]["kol"].index("volAverage(T)") - 1
    dp = np.array([0.0] + [f["panel"]["w"][k][0] - p0 for k in t])
    s0 = float(pole("0", "p")[0] - p0) if pole("0", "p").size == 1 else math.nan
    return {"t": np.array([0.0] + [k / 1e6 for k in t]), "dp": dp, "F": dp * A, "A": A, "p0": p0,
            "T": np.array([T_luku("0")] + [f["przedzial_luku_sr"]["w"][k][jt] for k in t]),
            "S": np.array([[s0] * 4] + [[x - p0 for x in f["sondy"]["w"][k]] for k in t]),
            "m": np.array([math.nan] + [abs(f["klapa_luk_phi"]["w"][k][0]) for k in t]), "naglowki": f["sondy"]["naglowki"]}


def ref_w(t: float, v: np.ndarray) -> float:
    z = zegar_ref()
    i = int(np.argmin(np.abs(z["t"] - t)))
    assert abs(z["t"][i] - t) <= TOL_T, t
    return float(v[i])


def inp_mesh(path: Path, prefiks: str | None = None) -> str:
    raw = Path(path).read_bytes()
    nl = raw.index(b"\n")
    nag = raw[:nl].decode()
    assert nag.startswith("** mesh_id = ")
    pre = prefiks or nag[len("** mesh_id = "):].strip().rsplit(":", 1)[0]
    return f"{pre}:{hashlib.sha256(raw[nl + 1:]).hexdigest()[:16]}"


@_cache
def sondy_csv() -> dict:
    out = {}
    for r in wiersze(D3C / "sondy_cisnienia.csv", ";"):
        out.setdefault(r["sensor_id"], {})[int(round(float(r["t_s"]) * 1e6))] = r
    return out


def F_y() -> dict:
    t, a = amplituda(D4 / "ccx/dyn/obciazenie_amp.inp", "DP")
    rows, o = cload(D4 / "ccx/dyn/obciazenie_cload.inp")
    assert o == {"AMPLITUDE": "DP"}
    Fy = sum(v for _, dof, v in rows if dof == 2)
    return {int(round(x * 1e6)): y * Fy for x, y in zip(t, a)}


def niezalezna(n: str, t: float) -> float:
    k = int(round(t * 1e6))
    if n.startswith("POLE_"):
        c = [c for c, tt in chwile().items() if abs(tt - t) <= TOL_T]
        assert len(c) == 1, (n, t)
        return {"POLE_p": lambda: pbar_panelu(c[0]) - p0_zegara(), "POLE_T": lambda: T_luku(c[0]), "POLE_U": lambda: U_max(c[0])}[n]()
    if n in SONDY:
        j = [i for i, h in enumerate(zegar_ref()["naglowki"][0]) if np.linalg.norm(np.array(h) - J(D3C / "sensor.json")["sondy"][SONDY[n]]["naglowek_m"]) <= 1e-9]
        assert len(j) == 1
        return ref_w(t, zegar_ref()["S"][:, j[0]])
    if n == "KLAPA":
        h = [r for r in wiersze(P1 / "historia.csv") if abs(float(r["t_s"]) - t) <= TOL_T]
        assert len(h) == 1
        return float(h[0]["theta_rad"])
    if n == "SILY":
        return F_y()[k]
    U = {int(round(x * 1e6)): y for x, y in u_c(D4, "dyn")}
    return U[k]


def _wiersze(out: Path):
    return csv_k14(out / "synchronizacja.csv")


# ---------- W ----------
def test_W0_wzorce():
    assert WZ["n_klatek"] == len(WZ["klatki_s"]) == 101 and WZ["n_ok"] == 735 and WZ["n_brak"] == 275
    assert WZ["ok"] == {"POLE_p": 11, "POLE_T": 11, "POLE_U": 11, "PANEL_U": 100, "KLAPA": 101, "SILY": 101, "SONDA_S1_wyl": 100,
                        "SONDA_S2_luk": 100, "SONDA_S3_panel": 100, "SONDA_S4_otoczenie": 100}
    assert len(WZ["klatki_X9_s"]) == 102 and WZ["klatki_T48_s"] == [0.0, 0.01, 0.02, 0.03]
    u = WZ["usterki"]
    assert u["X4_krotnosc_tol"] > 10 and u["X5_krotnosc_tol"] > 10 and all(v["krotnosc_tol"] > 10 for v in u["X11"].values())


def test_W1_wejscia_specyfikacja_wersje(k142_run):
    out, r = k142_run
    assert r["spec"]["file"] == SPEC and r["spec"]["sha256"] == shaf(ROOT / SPEC)
    assert r["spec"]["uzupelnienie"] == {"file": UZUP, "sha256": shaf(ROOT / UZUP)}
    assert r["spec"]["uzupelnienie_2"] == {"file": UZUP2, "sha256": shaf(ROOT / UZUP2)}
    assert r["spec"]["uzupelnienie_3"] == {"file": UZUP3, "sha256": shaf(ROOT / UZUP3)}
    assert r["spec"]["K14_2b"] == {"file": SPEC_B, "sha256": shaf(ROOT / SPEC_B), "czesc": "B (P1, P2, X19, X20)"}
    assert r["wejscia_sha256"] == {KARTA: shaf(ROOT / KARTA), "arcflash/k14_2.py": shaf(ROOT / "arcflash/k14_2.py")}
    assert shaf(out / "karta.json") == shaf(ROOT / KARTA)
    assert len(r["code_sha256"]) == 64 and r["run_id"].startswith("K14.2-") and r["run_id"].endswith(r["code_sha256"][:8])
    assert {"python", "numpy", "matplotlib"} <= set(r["env"])
    idx = {}
    for ln in (ZR() / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            idx[d["run_id"]] = d.get("status")
    assert set(r["zrodla"]) == {K153B, K153C, K154A, K154B, K152B}
    for rid, z in r["zrodla"].items():
        assert str(idx.get(rid)).startswith("ODEBRANY") and z["status_index"] == idx[rid] and z["results_sha256"] == shaf(ZR() / rid / "results.json")


# ---------- S ----------
def natywne() -> dict:
    t_pole = sorted(chwile().values())
    nat = {n: t_pole for n in ("POLE_p", "POLE_T", "POLE_U")}
    nat["PANEL_U"] = sorted(t for _, t in pvd(D4 / "scena/przebieg.pvd"))
    for n, s in SONDY.items():
        nat[n] = sorted(k / 1e6 for k in sondy_csv()[s])
    nat["KLAPA"] = [float(r["t_s"]) for r in wiersze(P1 / "historia.csv")]
    nat["SILY"] = sorted(k / 1e6 for k in F_y())
    return nat


def test_S1_klatki_i_slad_zrodla(k142_run):
    out, _ = k142_run
    meta, R = _wiersze(out)
    nat = natywne()
    zn = float([r for r in wiersze(P1 / "ksiega.csv") if float(r["Q_J"]) > 0][0]["t_od"])
    assert zn == 0.0
    suma = []
    for t in sorted(t for n in ("POLE_p", "PANEL_U") for t in nat[n] if OKNO[0] - TOL_T <= t <= OKNO[1] + TOL_T):
        if not suma or t - suma[-1] > TOL_T:
            suma.append(t)
    kl = sorted({(int(w["klatka"]), float(w["t_s"])) for w in R})
    tk = [t for _, t in kl]
    assert [i for i, _ in kl] == list(range(len(kl))) and all(b > a for a, b in zip(tk, tk[1:]))
    assert len(tk) == len(suma) == WZ["n_klatek"] and np.max(np.abs(np.array(tk) - suma)) <= TOL_T
    assert np.max(np.abs(np.array(tk) - WZ["klatki_s"])) <= TOL_T
    assert len(R) == len(tk) * len(WIDOKI) and all({w["widok"] for w in R if float(w["t_s"]) == t} == set(WIDOKI) for t in tk)
    ile = {n: {s: sum(1 for w in R if w["widok"] == n and w["status"] == s) for s in ("OK", "BRAK_PROBKI", "BLOKADA")} for n in WIDOKI}
    assert {n: v["OK"] for n, v in ile.items()} == WZ["ok"] and {n: v["BRAK_PROBKI"] for n, v in ile.items()} == WZ["brak"]
    assert all(v["BLOKADA"] == 0 for v in ile.values())
    for w in R:
        assert w["zrodlo_run_id"] and w["widok"] and w["status"] in ("OK", "BRAK_PROBKI", "BLOKADA"), w
        ma = any(abs(t - zn - float(w["t_s"])) <= TOL_T for t in nat[w["widok"]])
        if w["status"] == "OK":
            assert ma and abs(float(w["t_zrodla_s"]) - zn - float(w["t_s"])) <= TOL_T, w
            assert w["mesh_id"] and w["etykieta_zrodla"] and w["wartosc"] != "" and w["plik_klatki"] and w["plik_wartosci"], w
            assert w["jednostka"] and w["operator"], w
        else:
            assert not ma and w["wartosc"] == "" and w["t_zrodla_s"] == "" and w["plik_klatki"] == "" and w["sha256_klatki"] == "", w
    sha = {}
    for w in R:
        if w["status"] == "OK":
            p = sciezka(w["plik_klatki"], out)
            sha.setdefault(p, shaf(p))
            assert sha[p] == w["sha256_klatki"], w


def test_S2_mesh_id_z_plikow(k142_run):
    out, _ = k142_run
    _, R = _wiersze(out)
    karta = J(ROOT / KARTA)["widoki"]
    b3 = mesh_id_cfd(CASE, "V3-DEMO:CFD_h008_B3")
    fea = inp_mesh(D4 / "ccx/dyn/fea.inp")
    assert b3 == MESH_B3 and fea == MESH_FEA and mesh_id_cfd(ZR() / K152B / "CFD/case", "V3-DEMO:CFD_h008") == MESH_B2
    exp = {n: (fea if n in ("SILY", "PANEL_U") else b3) for n in WIDOKI}
    for n in WIDOKI:
        assert karta[n]["mesh_id"] == exp[n], n
    for w in R:
        if w["status"] == "OK":
            assert w["mesh_id"] == exp[w["widok"]], w
    for p in ("ccx/dyn/obciazenie_amp.inp", "ccx/dyn/obciazenie_cload.inp"):
        assert [ln for ln in (D4 / p).read_text(encoding="utf-8").splitlines() if ln.startswith("** mesh_id = ")] == [f"** mesh_id = {fea}"]
    pa = J(D4 / "siatki/FEA_S/para.json")
    assert pa["FEA"]["mesh_id"] == fea and pa["CFD"]["mesh_id"] == MESH_B2
    a, b = plat(CASE), plat(ZR() / K152B / "CFD/case")
    assert np.array_equal(a["own"], b["own"]) and np.max(np.abs(a["A"] - b["A"])) == 0.0


def test_S3_wartosci_wobec_odczytu_niezaleznego(k142_run):
    out, _ = k142_run
    _, R = _wiersze(out)
    for n in WIDOKI:
        ok = [w for w in R if w["widok"] == n and w["status"] == "OK"]
        x = np.array([float(w["wartosc"]) for w in ok])
        y = np.array([niezalezna(n, float(w["t_s"])) for w in ok])
        skala = float(np.max(np.abs(y)))
        assert skala > 0 and np.max(np.abs(x - y)) <= 1e-9 * skala, (n, float(np.max(np.abs(x - y))), skala)
        if n in SONDY:                                   # w chwilach zapisu także komórka pola − p₀
            kom = J(D3C / "sensor.json")["sondy"][SONDY[n]]["komorka"]
            for w in ok:
                c = [c for c, tt in chwile().items() if abs(tt - float(w["t_s"])) <= TOL_T]
                if c:
                    p = pole(c[0], "p")
                    assert abs((p[kom] if p.size > 1 else p[0]) - p0_zegara() - float(w["wartosc"])) <= 1e-9 * skala, w
        if n == "PANEL_U":                               # wartość wobec VTU klatki: średnia 2 węzłów rozwiniętych przy środku
            for w in ok:
                v = vtu(sciezka(w["plik_klatki"], out))
                d = np.minimum(np.linalg.norm(v["punkty"] - (PUNKT + [0, H / 2, 0]), axis=1), np.linalg.norm(v["punkty"] - (PUNKT - [0, H / 2, 0]), axis=1))
                m = d <= 1e-6
                assert m.sum() == 2, (w, int(m.sum()))
                assert abs(float(np.mean(v["PD"]["U"][m, 1])) - float(w["wartosc"])) <= 1e-3 * skala, w


def test_S4_zegar_wzorcowy(k142_run):
    out, _ = k142_run
    meta, R = csv_k14(out / "zegar_wzorcowy.csv")
    z = zegar_ref()
    assert meta["A_m2"] == z["A"] and meta["p0_Pa"] == pytest.approx(z["p0"], abs=1e-9) and meta["polozenia_sond_m"] == z["naglowki"][0]
    t = np.array([float(w["t_s"]) for w in R])
    assert len(R) == len(z["t"]) == 10001 and np.max(np.abs(t - z["t"])) <= TOL_T
    kol = [("dp_ref_Pa", z["dp"]), ("F_ref_N", z["F"]), ("T_luk_ref_K", z["T"])] + [(f"sonda{j}_ref_Pa", z["S"][:, j]) for j in range(4)]
    for k, ref in kol + [("mdot_klapa_ref_kg_s", z["m"])]:
        x = np.array([float(w[k]) if w[k] != "" else math.nan for w in R])
        assert np.array_equal(np.isnan(x), np.isnan(ref)), k
        mm = ~np.isnan(ref)
        assert np.max(np.abs(x[mm] - ref[mm])) <= 1e-9 * np.max(np.abs(ref[mm])), k
    assert R[0]["mdot_klapa_ref_kg_s"] == ""


def test_S5_T16_T47_sondy_i_klapa(k142_run):
    out, _ = k142_run
    _, R = _wiersze(out)
    sj = J(D3C / "sensor.json")["sondy"]
    C = pole("0", "C")
    nag = zegar_ref()["naglowki"]
    assert all(np.array_equal(np.array(h), np.array(nag[0])) for h in nag)
    for n, s in SONDY.items():
        ok = [w for w in R if w["widok"] == n and w["status"] == "OK"]
        assert len(ok) == 100
        pm = np.array(sj[s]["punkt_m"])
        assert np.linalg.norm(C[sj[s]["komorka"]] - pm) <= 1e-9, n
        j = [i for i, h in enumerate(nag[0]) if np.linalg.norm(np.array(h) - sj[s]["naglowek_m"]) <= 1e-9]
        assert len(j) == 1, n
        for w in ok:
            src = sondy_csv()[s][int(round(float(w["t_zrodla_s"]) * 1e6))]
            assert w["operator"] == sj[s]["operator"] == "wartosc_komorki" and w["typ_obserwacji"] == sj[s]["typ_obserwacji"] == "wartosc_lokalna", w
            assert w["odniesienie"] == src["odniesienie_rise"] and "p₀" in w["odniesienie"], w
            assert w["t_s"] and w["plik_wartosci"].endswith(f"{K153C}/sondy_cisnienia.csv") and int(w["komorka"]) == sj[s]["komorka"], w
            assert np.max(np.abs(np.array([float(v) for v in w["polozenie_m"].split()]) - pm)) <= 1e-9, w
    H_ = {round(float(r["t_s"]), 9): float(r["theta_rad"]) for r in wiersze(P1 / "historia.csv")}
    for w in (w for w in R if w["widok"] == "KLAPA" and w["status"] == "OK"):
        assert w["operator"] == "historia_przyjeta_M12" and float(w["wartosc"]) == H_[round(float(w["t_zrodla_s"]), 9)], w
        assert w["plik_wartosci"].endswith(f"{K153B}/cfd/P1/historia.csv"), w


def test_S6_skale_stale(k142_run):
    out, _ = k142_run
    sk = J(out / "indeks.json")["skale"]
    ch = [c for c, t in chwile().items() if OKNO[0] - TOL_T <= t <= OKNO[1] + TOL_T]
    p = np.concatenate([np.atleast_1d(pole(c, "p")) for c in ch])
    T = np.concatenate([np.atleast_1d(pole(c, "T")) for c in ch])
    U = np.concatenate([np.linalg.norm(np.atleast_2d(pole(c, "U")), axis=1) for c in ch])
    uc = [y for x, y in u_c(D4, "dyn") if x <= OKNO[1] + TOL_T]
    for k, v, j in (("p", p, "Pa"), ("T", T, "K"), ("U", U, "m/s"), ("u_c", np.array(uc), "m")):
        s = max(abs(v.min()), abs(v.max()))
        assert sk[k]["jednostka"] == j and abs(sk[k]["min"] - v.min()) <= 1e-9 * s and abs(sk[k]["max"] - v.max()) <= 1e-9 * s, k
    assert len(sk["p"]["klatki_s"]) == 11 and len(sk["u_c"]["klatki_s"]) == 100


def test_K_spojnosc_z_zegarem_wzorcowym(k142_run):
    out, r = k142_run
    z = zegar_ref()
    sp = r["P"]["spojnosc"]
    m = (z["t"] >= -TOL_T) & (z["t"] <= OKNO[1] + TOL_T)

    def spr(n, pary, ref):
        sk = float(np.nanmax(np.abs(ref[m])))
        o = max(abs(x - ref_w(t, ref)) for t, x in pary)
        assert abs(sp[n]["skala"] - sk) <= 1e-9 * sk and abs(sp[n]["max_odchylenie"] - o) <= 1e-9 * sk, n
        assert sp[n]["max_odchylenie"] <= sp[n]["tol"] == pytest.approx(1e-3 * sk, rel=1e-12), n

    spr("POLE_p", [(t, pbar_panelu(c) - p0_zegara()) for c, t in chwile().items()], z["dp"])
    spr("POLE_T", [(t, T_luku(c)) for c, t in chwile().items()], z["T"])
    for n, s in SONDY.items():
        j = sp[n]["kolumna_sond_solvera"]
        assert np.linalg.norm(np.array(z["naglowki"][0][j]) - J(D3C / "sensor.json")["sondy"][s]["naglowek_m"]) <= 1e-9
        spr(n, [(k / 1e6, float(v["p_rise_Pa"])) for k, v in sondy_csv()[s].items()], z["S"][:, j])
    spr("SILY", list((k / 1e6, v) for k, v in F_y().items()), z["F"])
    spr("PANEL_U", [(float(w["t_s"]), float(w["F_zadana_N"])) for w in wiersze(D4 / "scena/indeks_czasu.csv")], z["F"])
    spr("KLAPA", [(float(w["t_do"]), abs(float(w["mdot_e"]))) for w in wiersze(P1 / "ksiega.csv")], z["m"])
    assert sp["POLE_U"] is None
    su = J(out / "indeks.json")["widoki"]["PANEL_U"]["spojnosc_u"]       # uzupełnienie 2, V1: F_y_N wiersza u_c
    Fu = {round(float(w["t_s"]), 9): float(w["F_y_N"]) for w in wiersze(D4 / "przebieg_u.csv")}
    sk = float(np.nanmax(np.abs(z["F"][m])))
    o = max(abs(Fu[round(float(w["t_s"]), 9)] - ref_w(float(w["t_s"]), z["F"])) for w in wiersze(D4 / "scena/indeks_czasu.csv"))
    assert abs(su["skala"] - sk) <= 1e-9 * sk and abs(su["max_odchylenie"] - o) <= 1e-9 * sk and su["max_odchylenie"] <= su["tol"]
    sd = J(out / "indeks.json")["widoki"]["PANEL_U"]["spojnosc_u_dat"]  # uzupełnienie 3, V5: u_c wobec u_y PUNKT dyn.dat
    ud = {round(t, 9): u for t, u in u_c(D4, "dyn")}
    sku = max(abs(u) for t, u in ud.items() if t <= OKNO[1] + TOL_T)
    U = {round(float(w["t_s"]), 9): float(w["u_c_m"]) for w in wiersze(D4 / "przebieg_u.csv")}
    ts = [round(float(w["t_s"]), 9) for w in wiersze(D4 / "scena/indeks_czasu.csv")]
    od = max(abs(U[t] - ud[t]) for t in ts)
    assert sd["n_chwil"] == len(ts) and sd["skala"] == pytest.approx(sku, rel=1e-12, abs=0)
    assert abs(sd["max_odchylenie"] - od) <= 1e-12 * sku and sd["max_odchylenie"] <= sd["tol"] == pytest.approx(1e-9 * sku, rel=1e-12, abs=0)


# ---------- G ----------
def _linie(fig) -> dict:
    out = {}
    for ax in fig.axes:
        for ln in ax.get_lines():
            lab = ln.get_label()
            if not lab.startswith("_"):
                out[lab.split()[0] if not lab.startswith("REF") else " ".join(lab.split()[:2])] = (np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float))
    return out


MN = {n: (180.0 / math.pi if n == "KLAPA" else 1e3 if n == "PANEL_U" else 1.0) for n in WIDOKI}


def _linie_rowne_csv(L, R, widoki):
    for n in widoki:
        ok = [w for w in R if w["widok"] == n and w["status"] == "OK"]
        x, y = L[n]
        yy = np.array([float(w["wartosc"]) * MN[n] for w in ok])
        assert len(x) == len(ok) and np.max(np.abs(x - [float(w["t_s"]) * 1e3 for w in ok])) <= 1e-9, n
        assert np.max(np.abs(y - yy)) <= 1e-9 * np.max(np.abs(yy)), n


def test_G_wykres_z_CSV(k142_run, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from arcflash import k14_2
    out, r = k142_run
    png = out / "K14_2_wykres.png"
    assert r["wykres"]["sha256"] == shaf(png) and r["wykres"]["zrodla"] == ["synchronizacja.csv", "zegar_wzorcowy.csv"]
    k = tmp_path / "kopia"
    k.mkdir()
    for f in ("synchronizacja.csv", "zegar_wzorcowy.csv"):
        shutil.copyfile(out / f, k / f)
    monkeypatch.setenv("ARCFLASH_RUNS", str(tmp_path / "brak_przebiegow"))
    k14_2.wykres(k, png=tmp_path / "a.png")
    assert (tmp_path / "a.png").read_bytes() == png.read_bytes()
    meta, R = csv_k14(out / "synchronizacja.csv")
    _, Z = csv_k14(out / "zegar_wzorcowy.csv")
    fig = k14_2.rysuj(k / "synchronizacja.csv", k / "zegar_wzorcowy.csv")
    L = _linie(fig)
    assert set(L) == set(WIDOKI) | {"REF Δp̄", "REF T̄", "REF F"}, sorted(L)
    _linie_rowne_csv(L, R, WIDOKI)
    tz = np.array([float(w["t_s"]) for w in Z]) * 1e3
    for lab, kol in (("REF Δp̄", "dp_ref_Pa"), ("REF T̄", "T_luk_ref_K"), ("REF F", "F_ref_N")):
        v = np.array([float(w[kol]) for w in Z])
        assert np.max(np.abs(L[lab][0] - tz)) <= 1e-9 and np.max(np.abs(L[lab][1] - v)) <= 1e-9 * np.max(np.abs(v)), lab
    tyt = fig._suptitle.get_text()
    assert r["run_id"] in tyt and all(x in tyt for x in (K153B, K153C, K154A))
    for n in WIDOKI:
        lab = [ln.get_label() for ax in fig.axes for ln in ax.get_lines() if ln.get_label().startswith(n + " ")][0]
        assert meta["widoki"][n]["mesh_id_z_plikow"].split(":")[-1] in lab and meta["widoki"][n]["run_id"][-8:] in lab
    plt.close(fig)
    L2 = (k / "synchronizacja.csv").read_text(encoding="utf-8").splitlines()
    i = next(j for j, ln in enumerate(L2) if ln.startswith("50,0.05,POLE_p,OK"))
    c = next(csv.reader([L2[i]]))
    c[13] = repr(float(c[13]) + 1000.0)                  # widoczna zmiana jednej wartości (skala osi ok. 12 kPa)
    b = io.StringIO()
    csv.writer(b, lineterminator="").writerow(c)
    L2[i] = b.getvalue()
    (k / "synchronizacja.csv").write_text("\n".join(L2) + "\n", encoding="utf-8")
    k14_2.wykres(k, png=tmp_path / "b.png")
    assert (tmp_path / "b.png").read_bytes() != png.read_bytes()
    for x in ("X1", "X7"):                              # widok zablokowany bez linii i w ramce, pozostałe = CSV
        zab = set(X_OCZEK[x][0])
        fx = k14_2.rysuj(out / f"bledne/{x}/synchronizacja.csv", out / f"bledne/{x}/zegar_wzorcowy.csv")
        Lx = _linie(fx)
        _, RX = csv_k14(out / f"bledne/{x}/synchronizacja.csv")
        assert not (zab & set(Lx)) and set(Lx) - {"REF Δp̄", "REF T̄", "REF F"} == set(WIDOKI) - zab, x
        assert all(any(t.get_text().startswith(f"{n}: BLOKADA") for ax in fx.axes for t in ax.texts) for n in zab), x
        _linie_rowne_csv(Lx, RX, set(WIDOKI) - zab)
        plt.close(fx)


# ---------- T48 (przypadek TECH syntetyczny, Katalog) ----------
def test_T48_syntetyczny(k142_run):
    from arcflash import k14_2
    out, r = k142_run
    kr = out / "tech_T48/korzen_P/SYN-K14.2-T48/cfd/P1"
    H_ = wiersze(kr / "historia.csv")
    assert len(H_) == 3
    for h, (t, deg) in zip(H_, ((0.0, 0.0), (0.01, 5.0), (0.03, 15.0))):
        assert abs(float(h["t_s"]) - t) <= TOL_T and float(h["theta_rad"]) == math.radians(deg), h
    for nm in ("P", "X"):
        S = k14_2.synchronizuj(J(out / f"tech_T48/karta_{nm}.json"), out)
        meta, R = csv_k14(out / f"tech_T48/{nm}/synchronizacja.csv")
        for zb in (R, [{k: ("" if v is None else str(v)) for k, v in w.items()} for w in S["wiersze"]]):
            tk = sorted({float(w["t_s"]) for w in zb})
            assert tk == WZ["klatki_T48_s"] and len(zb) == 12, nm
            for w in zb:
                if w["status"] == "OK":
                    assert w["plik_klatki"] and w["sha256_klatki"] and w["mesh_id"] == MESH_B3 and w["etykieta_zrodla"], w
                    assert shaf(sciezka(w["plik_klatki"], out)) == w["sha256_klatki"], w
                else:
                    assert w["wartosc"] == "" and w["plik_klatki"] == "", w
            K = {round(float(w["t_s"]), 9): w for w in zb if w["widok"] == "KLAPA"}
            if nm == "P":
                for t, deg in ((0.0, 0.0), (0.01, 5.0), (0.03, 15.0)):
                    v = float(K[t]["wartosc"])
                    assert K[t]["status"] == "OK" and abs(math.degrees(v) - deg) <= 0.5 and abs(v - math.radians(deg)) <= 1e-12, K[t]
                assert K[0.02]["status"] == "BRAK_PROBKI" and K[0.02]["wartosc"] == "" and K[0.02]["kody"] == "E_BRAK_PROBKI"
                w10 = [w for w in zb if w["widok"] == "POLE_p" and abs(float(w["t_s"]) - 0.01) <= TOL_T][0]
                assert w10["status"] == "OK" and w10["plik_klatki"].endswith(f"{K153B}/cfd/P1/case/0.01/p") and w10["jednostka"] == "Pa"
                s3 = [w for w in zb if w["widok"] == "SONDA_S3_panel" and abs(float(w["t_s"]) - 0.01) <= TOL_T][0]
                assert s3["status"] == "OK" and len(s3["polozenie_m"].split()) == 3
                assert {w["status"] for w in zb if w["widok"] == "POLE_p"} == {"OK"}
            else:
                assert all(w["status"] == "BLOKADA" and w["kody"] == "E_RUN_ID" and w["wartosc"] == "" for w in K.values())
                assert {w["status"] for w in zb if w["widok"] == "POLE_p"} == {"OK"}
                assert [w["status"] for w in sorted((w for w in zb if w["widok"] == "SONDA_S3_panel"), key=lambda w: float(w["t_s"]))] == \
                    ["BRAK_PROBKI", "OK", "OK", "OK"]
        ind = J(out / f"tech_T48/{nm}/indeks.json")
        assert ind["skale"]["p"]["jednostka"] == "Pa" and set(ind["skale"]) == {"p"}
        exp_k = {"KLAPA": (["E_RUN_ID"], ["results_run_id"])} if nm == "X" else {}
        for zr in (S["widoki"], ind["widoki"], r["T48"][nm]["widoki"]):
            assert {n: (v["kody"], v["kontrole"]) for n, v in zr.items() if v["status"] != "OK"} == exp_k, nm
    assert [(w["t_s"], w["status"]) for w in r["T48"]["P"]["klapa"]] == [(0.0, "OK"), (0.01, "OK"), (0.02, "BRAK_PROBKI"), (0.03, "OK")]


# ---------- X ----------
@pytest.mark.parametrize("x", list(X_OCZEK))
def test_X_przypadki_bledne(k142_run, x):
    from arcflash import k14_2
    out, r = k142_run
    blok, nk = X_OCZEK[x]
    S = k14_2.synchronizuj(J(out / "bledne" / x / "karta.json"), out)
    ind = J(out / "bledne" / x / "indeks.json")
    for zrodlo in (S["widoki"], ind["widoki"], r["X"][x]["widoki"]):
        for n in WIDOKI:
            v = zrodlo[n]
            if n in blok:
                assert v["status"] == "BLOKADA" and set(v["kody"]) == blok[n][0] and set(v["kontrole"]) == blok[n][1], (n, v)
            else:
                assert v["status"] == "OK" and v["kody"] == [] and v["kontrole"] == [], (n, v)
    assert S["n_klatek"] == ind["n_klatek"] == r["X"][x]["n_klatek"] == nk
    kom_s, kom_r = S["widoki"]["PANEL_U"]["komunikaty"], r["X"][x]["komunikaty"].get("PANEL_U", [])
    assert kom_s == kom_r, (kom_s, kom_r)
    if x in X_KOM:  # K14.2b: komunikat wskazuje właściwą kontrolę (P1 albo P2), dokładnie jeden
        assert len(kom_s) == 1 and all(m in kom_s[0] for m in X_KOM[x]), kom_s
    else:           # nowa kontrola SHA plików u(t) nie nakłada się na pozostałe przypadki
        assert not any("pliki_sha256[" in m for m in kom_s), kom_s
    kr = out / "bledne" / x / "korzen" / K154A
    if x in ("X19", "X20"):  # kopie odczytane niezależnie: zmieniony wiersz t = 0,05 s i zapis pliki_sha256
        u = {round(float(w["t_s"]), 9): w for w in wiersze(kr / "przebieg_u.csv")}
        rk, r4 = J(kr / "results.json"), J(ZR() / K154A / "results.json")
        assert u[0.05]["u_c_m"] == ("nan" if x == "X19" else "0.00461")
        dat = (kr / "ccx/dyn/dyn.dat").read_text(encoding="utf-8")
        assert ("4.610000E-03" in dat) == (x == "X20") and dat.count("4.609970E-03") == (1 if x == "X19" else 0) + \
            (ZR() / K154A / "ccx/dyn/dyn.dat").read_text(encoding="utf-8").count("4.609970E-03") - 1
        if x == "X19":
            assert rk["pliki_sha256"]["przebieg_u.csv"] == shaf(kr / "przebieg_u.csv") != r4["pliki_sha256"]["przebieg_u.csv"]
            assert rk["pliki_sha256"]["ccx/dyn/dyn.dat"] == shaf(kr / "ccx/dyn/dyn.dat")
        else:
            assert rk["pliki_sha256"] == r4["pliki_sha256"]
            assert shaf(kr / "przebieg_u.csv") != r4["pliki_sha256"]["przebieg_u.csv"]
            assert shaf(kr / "ccx/dyn/dyn.dat") != r4["pliki_sha256"]["ccx/dyn/dyn.dat"]
    elif kr.is_dir():        # pozostałe kopie K15.4a: pełny results.json producenta (K14.2b B3)
        assert J(kr / "results.json")["run_id"] == K154A and "pliki_sha256" in J(kr / "results.json")
    _, RP = _wiersze(out)
    _, RX = csv_k14(out / "bledne" / x / "synchronizacja.csv")
    p = {(round(float(w["t_s"]), 9), w["widok"]): w for w in RP}
    for zbior in (RX, [{k: ("" if v is None else str(v)) for k, v in w.items()} for w in S["wiersze"]]):
        assert len(zbior) == nk * len(WIDOKI)
        for w in zbior:
            if w["widok"] in blok:
                assert w["status"] == "BLOKADA" and w["wartosc"] == "" and w["mesh_id"] == "" and w["plik_klatki"] == "", w
                continue
            key = (round(float(w["t_s"]), 9), w["widok"])
            if key in p:
                assert w["status"] == p[key]["status"] and (w["status"] != "OK" or float(w["wartosc"]) == float(p[key]["wartosc"])), w
            else:
                assert x == "X9" and abs(float(w["t_s"]) - 0.0125) <= TOL_T, w
                assert w["status"] == ("OK" if w["widok"] in SB | {"SILY"} else "BRAK_PROBKI"), w
                assert (w["wartosc"] != "") == (w["status"] == "OK"), w


# ---------- B, R, RAPORT ----------
def test_B_zakresy_i_etykiety(k142_run):
    out, _ = k142_run
    z = {d["klucz"]: d for d in J(out / "indeks.json")["zakresy"]}
    assert set(z) == {"EXP_V3", "T09_SONDY_V3", "ZAKRES_U", "ETYKIETA_T", "ETYKIETA_V3"} | {f"E{i}" for i in range(1, 9)}
    assert {k: d["status"] for k, d in z.items() if d["status"] != "ETYKIETA"} == {"EXP_V3": "BLOCKED", "T09_SONDY_V3": "BLOCKED", "ZAKRES_U": "ZAKRES"}
    for k in ("EXP_V3", "T09_SONDY_V3"):
        assert z[k]["powod"] and z[k]["warunek"], k
    assert all(s in z["EXP_V3"]["powod"] for s in ("D01 v2", "K15.1", "K15.5")) and "K15.5b" in z["EXP_V3"]["warunek"]
    assert "E_NIEUPORZADKOWANA" in z["T09_SONDY_V3"]["powod"] and "D-V3-T09 v1" in z["T09_SONDY_V3"]["warunek"]
    assert "47 ms" in z["ZAKRES_U"]["powod"] and "60 ms" in z["ZAKRES_U"]["powod"]
    r4, r3 = J(ZR() / K154B / "results.json"), J(ZR() / K153B / "results.json")
    for i in range(1, 9):
        assert z[f"E{i}"]["tekst"] == r4["etykiety"][f"E{i}"] and z[f"E{i}"]["zrodlo"] == {"run_id": K154B, "sciezka": f"etykiety.E{i}"}
    assert z["ETYKIETA_T"]["tekst"] == r3["kontrole"]["K13"]["etykieta_T"] and z["ETYKIETA_V3"]["tekst"] == r3["etykieta"]
    assert z["T09_SONDY_V3"]["tekst"] == J(ZR() / K153C / "results.json")["T09_wiersz"]
    meta, _ = _wiersze(out)
    assert {d["klucz"]: d["status"] for d in meta["zakresy"]} == {k: d["status"] for k, d in z.items()}


def test_R_powtorzenie_bajtowe(k142_run, tmp_path):
    from arcflash import k14_2
    out, r = k142_run
    S = k14_2.synchronizuj(J(out / "karta.json"), out)
    k14_2.zapisz(S, tmp_path, r["run_id"])
    for f in ("synchronizacja.csv", "zegar_wzorcowy.csv", "indeks.json"):
        assert (tmp_path / f).read_bytes() == (out / f).read_bytes(), f
        assert r["P"]["pliki_sha256"][f] == shaf(out / f)


def test_RAPORT_liczby_results(k142_run):
    out, r = k142_run
    _, R = _wiersze(out)
    P = r["P"]
    assert (P["n_klatek"], P["n_ok"], P["n_brak"], P["n_blokada"]) == (len({w["t_s"] for w in R}), sum(w["status"] == "OK" for w in R),
                                                                       sum(w["status"] == "BRAK_PROBKI" for w in R), sum(w["status"] == "BLOKADA" for w in R))
    assert (P["n_klatek"], P["n_ok"], P["n_brak"], P["n_blokada"]) == (WZ["n_klatek"], WZ["n_ok"], WZ["n_brak"], 0)
    assert P["statusy"] == {n: {s: sum(1 for w in R if w["widok"] == n and w["status"] == s) for s in ("OK", "BRAK_PROBKI", "BLOKADA")} for n in WIDOKI}
    ind = J(out / "indeks.json")
    assert {n: v["status"] for n, v in P["widoki"].items()} == {n: v["status"] for n, v in ind["widoki"].items()} == {n: "OK" for n in WIDOKI}
    assert P["spojnosc"] == {n: v["spojnosc"] for n, v in ind["widoki"].items()}
    for x in X_OCZEK:
        ix = J(out / "bledne" / x / "indeks.json")
        _, RX = csv_k14(out / "bledne" / x / "synchronizacja.csv")
        assert (r["X"][x]["n_klatek"], r["X"][x]["n_ok"], r["X"][x]["n_brak"], r["X"][x]["n_blokada"]) == \
            (ix["n_klatek"], ix["n_ok"], ix["n_brak"], ix["n_blokada"]) == \
            (len({w["t_s"] for w in RX}), sum(w["status"] == "OK" for w in RX), sum(w["status"] == "BRAK_PROBKI" for w in RX), sum(w["status"] == "BLOKADA" for w in RX)), x
    for nm in ("P", "X"):
        _, RT = csv_k14(out / f"tech_T48/{nm}/synchronizacja.csv")
        assert r["T48"][nm]["n_ok"] == sum(w["status"] == "OK" for w in RT) and r["T48"][nm]["n_klatek"] == 4, nm
        assert [(w["t_s"], w["status"], w["wartosc_rad"]) for w in r["T48"][nm]["klapa"]] == \
            [(float(w["t_s"]), w["status"], float(w["wartosc"]) if w["wartosc"] else "") for w in RT if w["widok"] == "KLAPA"], nm

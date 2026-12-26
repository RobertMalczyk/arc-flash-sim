"""K06.1 — T43 CFD Solver Adapter (M10, F06) + T07/T54 (TECH CFD, V1) + T32 (V1) na REF-BOX.
Kryteria: raporty/K06_1_specyfikacja.md. Wzorzec czytany wyłącznie tutaj: tests/fixtures/K06_1_wzorzec.json (rachunek ręczny).
Testy przeliczają wielkości z plików na dysku własnymi parserami (pola, polyMesh, uniform/time, postProcessing, CSV 0D);
adapter arcflash/wyniki_cfd.py jest tu tylko badanym obiektem (B: ponowny eksport kopii błędnych)."""
import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from arcflash import verify, wyniki_cfd
from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K06_1_wzorzec.json").read_text(encoding="utf-8"))
PR = WZ["progi"]
POWER = ROOT / "inputs/startowe/models/REF-BOX/power.csv"
PANEL = "panel_x_max"


def rel(a, b):
    return abs(a - b) / abs(b)


# ---------------- niezależne parsery plików OpenFOAM (ascii) ----------------
def _bez_kom(s: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", s, flags=re.S))


def _wymiary(path: Path) -> str:
    m = re.search(r"dimensions\s+\[([^\]]*)\]", _bez_kom(path.read_text(encoding="utf-8")))
    return "[" + " ".join(m.group(1).split()) + "]"


def _pole(path: Path, n: int) -> np.ndarray:
    s = _bez_kom(path.read_text(encoding="utf-8"))
    m = re.search(r"internalField\s+uniform\s+(\([^)]*\)|\S+?)\s*;", s)
    if m:
        v = np.array(m.group(1).strip("()").split(), float)
        return np.tile(v, (n, 1)) if v.size > 1 else np.full(n, v[0])
    m = re.search(r"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", s)
    k = int(m.group(2))
    assert k == n, f"{path}: {k} ≠ {n}"
    body = s[m.end():]
    if m.group(1) == "vector":
        w = re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)", body)[:n]
        return np.array(w, float)
    return np.array(body[:body.index(")")].split(), float)


def _uniform_time(case: Path, c: str) -> float:
    m = re.search(r"^\s*value\s+(\S+)\s*;", _bez_kom((case / c / "uniform" / "time").read_text(encoding="utf-8")), re.M)
    return float(m.group(1))


def _lista(path: Path):
    s = _bez_kom(path.read_text(encoding="utf-8"))
    s = s[s.index("}") + 1:]                                 # za nagłówkiem FoamFile
    m = re.search(r"(\d+)\s*\(", s)
    return int(m.group(1)), s[m.end():]


def _punkty(pm: Path) -> np.ndarray:
    n, body = _lista(pm / "points")
    return np.array(re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)", body)[:n], float)


def _sciany(pm: Path) -> list:
    n, body = _lista(pm / "faces")
    return [[int(x) for x in g.split()] for g in re.findall(r"\d+\(([\d\s]+)\)", body)[:n]]


def _etykiety(pm: Path, nazwa: str) -> np.ndarray:
    n, body = _lista(pm / nazwa)
    return np.array(body[:body.index(")")].split(), int)[:n]


def _boundary(pm: Path) -> dict:
    s = _bez_kom((pm / "boundary").read_text(encoding="utf-8"))
    out = {}
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", s[s.index("}") + 1:]):
        nf, sf = re.search(r"nFaces\s+(\d+)", m.group(2)), re.search(r"startFace\s+(\d+)", m.group(2))
        if nf and sf:
            out[m.group(1)] = (int(sf.group(1)), int(nf.group(1)))
    return out


class Przypadek:
    def __init__(self, case: Path):
        pm = case / "constant" / "polyMesh"
        self.case = case
        self.V = _pole(case / "0" / "V", _n_V(case))
        self.n = self.V.size
        self.owner = _etykiety(pm, "owner")
        self.bnd = _boundary(pm)
        self.n_wewn = min(sf for sf, _ in self.bnd.values())
        pts, fcs = _punkty(pm), _sciany(pm)
        sf, nf = self.bnd[PANEL]
        S = []
        for f in fcs[sf:sf + nf]:
            p = pts[f]
            S.append(0.5 * sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(f) - 1)))
        self.S_panel = np.array(S)
        self.A_panel = np.linalg.norm(self.S_panel, axis=1)
        self.wl_panel = self.owner[sf:sf + nf]

    def sr(self, c: str, pole: str) -> float:
        v = _pole(self.case / c / pole, self.n)
        return float(np.sum(v * self.V) / np.sum(self.V))


def _n_V(case: Path) -> int:
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)", (case / "0" / "V").read_text(encoding="utf-8"))
    return int(m.group(1))


def _dat(path: Path) -> dict:
    nag, w = None, []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            k = ln[1:].split()
            if k and k[0] == "Time":
                nag = k
        elif ln.strip():
            w.append([float(x) for x in ln.split()])
    a = np.array(w)
    return {k: a[:, i] for i, k in enumerate(nag)}


def _w(dat: dict, kol: str, t: float) -> float:
    i = int(np.argmin(np.abs(dat["Time"] - t)))
    assert abs(dat["Time"][i] - t) <= 1e-9, f"brak wiersza t = {t} w .dat"
    return float(dat[kol][i])


# ---------------- fixture ----------------
@pytest.fixture(scope="module")
def K(k061_run):
    out, res = k061_run
    c = res["cfd"]
    assert c.get("status") == "OBLICZONE", f"CFD: {c.get('status')} {c.get('przyczyna') or c.get('komunikat')}"
    case = out / c["case"]
    return out, res, c, case, Przypadek(case)


def _chw(c):
    return {ch["chwila"]: ch for ch in c["adapter"]["chwile"]}


def _rek(c, ch, w):
    return next(r for r in c["adapter"]["rekordy"] if r["chwila"] == ch and r["wielkosc"] == w)


def _nazwa(t: float, c) -> str:
    return next(k for k in _chw(c) if abs(float(k) - t) <= 1e-12)


# ---------------- A1: odczyt pól ----------------
def test_A1_chwile_i_czas(K):
    out, res, c, case, P = K
    nazwy = sorted(_chw(c), key=float)
    assert [float(x) for x in nazwy] == pytest.approx(WZ["chwile_s"], abs=1e-12)
    dyski = sorted((d.name for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+\-]+", d.name)), key=float)
    assert dyski == nazwy
    for n in nazwy:
        assert _chw(c)[n]["status"] == "OK"
        if float(n) > 0:
            assert abs(_uniform_time(case, n) - float(n)) <= 1e-12, n
            assert _chw(c)[n]["t_s"] == pytest.approx(float(n), abs=1e-15)


def test_A1_wymiary_i_obecnosc(K):
    out, res, c, case, P = K
    for n in _chw(c):
        wlk = ("p", "T", "U") if n == "0" else tuple(WZ["jednostki_OpenFOAM"])
        for w in wlk:
            assert (case / n / w).exists(), f"{n}/{w}"
            assert _wymiary(case / n / w) == WZ["jednostki_OpenFOAM"][w], f"{n}/{w}"
            r = _rek(c, n, w)
            assert r["status"] == "OK", r
            assert r["jednostka"] and r["nosnik"]
        assert _rek(c, n, "p")["typ_cisnienia"] == "absolutne"


def test_A1_srednie_parser_i_solver(K):
    out, res, c, case, P = K
    dat = _dat(out / c["funkcje_solvera"]["srednie"]["plik"])
    for n in _chw(c):
        for w in (("p", "T") if n == "0" else ("p", "T", "rho")):
            moj = P.sr(n, w)
            assert rel(_rek(c, n, w)["wartosc"], moj) <= PR["A1_parser"], (n, w)
            if n != "0":
                assert rel(_w(dat, f"volAverage({w})", float(n)), moj) <= PR["A1_solver"], (n, w)


# ---------------- A2: spójność gazu doskonałego ----------------
def test_A2_gaz_doskonaly(K):
    out, res, c, case, P = K
    R = WZ["R_J_kgK"]
    for n in _chw(c):
        if n == "0":
            continue
        p, T, rho = (_pole(case / n / w, P.n) for w in ("p", "T", "rho"))
        assert float(np.max(np.abs(p - rho * R * T) / p)) <= PR["A2_gaz"], n


def test_A2_energia_wewnetrzna(K):
    """Δē = cᵥ·ΔT̄ między pierwszą chwilą z zapisanym e a chwilą końca źródła (0,1 s)."""
    out, res, c, case, P = K
    z_e = sorted((n for n in _chw(c) if (case / n / "e").exists()), key=float)
    a, b = z_e[0], _nazwa(WZ["t_zrodla_s"][1], c)
    assert float(a) < float(b)
    de = P.sr(b, "e") - P.sr(a, "e")
    dT = P.sr(b, "T") - P.sr(a, "T")
    assert rel(de, WZ["cv_J_kgK"] * dT) <= PR["A2_energia"]


# ---------------- A3: dane ścian ----------------
def test_A3_pole_panelu(K):
    out, res, c, case, P = K
    assert rel(float(P.A_panel.sum()), WZ["A_panelu_m2"]) <= PR["A3_pole"]
    n = P.S_panel.sum(axis=0) / P.A_panel.sum()
    assert n[0] == pytest.approx(1.0, abs=1e-9)                # normalna na zewnątrz, +x
    assert rel(c["adapter"]["platy"][PANEL]["A_m2"], WZ["A_panelu_m2"]) <= PR["A3_pole"]


def test_A3_cisnienie_sciany(K):
    out, res, c, case, P = K
    dat = _dat(out / c["funkcje_solvera"]["panel_srednia"]["plik"])
    for n in _chw(c):
        p = _pole(case / n / "p", P.n)
        assert re.search(rf"\b{PANEL}\s*\{{\s*type\s+zeroGradient", _bez_kom((case / n / "p").read_text(encoding="utf-8")))
        moj = float(np.sum(p[P.wl_panel] * P.A_panel) / P.A_panel.sum())
        r = _rek(c, n, f"p_sciany:{PANEL}")
        assert r["status"] == "OK" and r["typ_cisnienia"] == "absolutne" and r["nosnik"]
        assert rel(r["wartosc"], moj) <= PR["A3_solver"], n
        if n != "0":
            assert rel(_w(dat, "areaAverage(p)", float(n)), moj) <= PR["A3_solver"], n


def test_A3b_sciana_z_komorek_wlasciciela_pole_niejednorodne(K, tmp_path):
    """Uzupełnienie po mutacji próbnej Z5 (pole przebiegu jest jednorodne): kopia chwili 0,1 s z p = p + 1000·x_c [Pa/m];
    adapter ma czytać ścianę zeroGradient z komórek właściciela, nie ze średniej domeny. Próg A3 bez zmian."""
    out, res, c, case, P = K
    ch = _nazwa(WZ["t_zrodla_s"][1], c)
    d = tmp_path / "case"
    import shutil
    shutil.copytree(case / "constant" / "polyMesh", d / "constant" / "polyMesh")
    (d / "0").mkdir()
    shutil.copyfile(case / "0" / "V", d / "0" / "V")
    shutil.copytree(case / ch, d / ch)
    C = _pole(case / "0" / "C", P.n)
    p = _pole(case / ch / "p", P.n) + 1000.0 * C[:, 0]
    s = (case / ch / "p").read_text(encoding="utf-8")
    i0 = s.index("internalField")
    i1 = s.index("boundaryField")
    (d / ch / "p").write_text(s[:i0] + f"internalField   nonuniform List<scalar> {P.n}\n(\n" + "\n".join(repr(float(x)) for x in p)
                              + "\n)\n;\n\n" + s[i1:], encoding="utf-8", newline="\n")
    moj = float(np.sum(p[P.wl_panel] * P.A_panel) / P.A_panel.sum())
    dom = float(np.sum(p * P.V) / np.sum(P.V))
    assert rel(moj, dom) > 1e3 * PR["A3_solver"]                  # przypadek rozróżnia ścianę od domeny
    r = next(x for x in wyniki_cfd.eksport(d, ("p",), platy=(PANEL,), wybrane=[ch])["rekordy"] if x["wielkosc"] == f"p_sciany:{PANEL}")
    assert r["status"] == "OK" and rel(r["wartosc"], moj) <= PR["A3_solver"], (r, moj, dom)


# ---------------- A4: moc ----------------
def test_A4_moc(K):
    out, res, c, case, P = K
    s = verify.suma_zrodla(case, POWER, 0.5)
    assert s["n_komorek"] == P.n                                # strefa = 100% komórek
    assert all(rel(x, WZ["Q_gaz_W"]) <= PR["A4_moc"] for x in s["P_cfd_W"])
    assert rel(s["E_cfd_J"], WZ["Q_gaz_J"]) <= PR["A4_moc"]
    assert c["suma_zrodla"]["status"] == "PASS"


# ---------------- B: przypadki błędne ----------------
@pytest.mark.parametrize("klucz", list(WZ["kody_B"]))
def test_B_przypadki_bledne(K, klucz):
    out, res, c, case, P = K
    wlk, kod = WZ["kody_B"][klucz]
    b = res["bledne"][klucz]
    cb = out / b["case"]
    ch = _nazwa(WZ["t_zrodla_s"][1], c)
    # plik naprawdę zmieniony względem oryginału
    zmiana = {"B1_brak_T": lambda: not (cb / ch / "T").exists(),
              "B2_phi_objetosciowy": lambda: _wymiary(cb / ch / "phi") == "[0 3 -1 0 0 0 0]",
              "B3_brak_wpisu_panelu": lambda: PANEL not in _bez_kom((cb / ch / "p").read_text(encoding="utf-8")).split("boundaryField")[1],
              "B4_czas_niezgodny": lambda: abs(_uniform_time(cb, ch) - float(ch)) > 1e-6}[klucz]
    assert zmiana()
    for rr in (b["rekordy"], wyniki_cfd.eksport(cb, ("p", "T", "U", "rho", "e", "phi"), platy=(PANEL,), wybrane=[ch])["rekordy"]):
        odm = [r for r in rr if r["status"] == "ODMOWA"]
        assert [(r["wielkosc"], r["kod"]) for r in odm] == [(wlk, kod)], odm
        if wlk != "*":
            ok = {r["wielkosc"] for r in rr if r["status"] == "OK"}
            assert ok == {"p", "T", "U", "rho", "e", "phi", f"p_sciany:{PANEL}"} - {wlk}, ok


# ---------------- C: T07 / T32 ----------------
def _dp_dT(K, t):
    out, res, c, case, P = K
    n = _nazwa(t, c)
    return P.sr(n, "p") - P.sr("0", "p"), P.sr(n, "T") - P.sr("0", "T")


def test_C1_C2_przyrost_w_czasie(K):
    for t in WZ["chwile_s"]:
        if 0 < t <= WZ["t_zrodla_s"][1] + 1e-12:
            dp, dT = _dp_dT(K, t)
            assert rel(dp, WZ["dp_nachylenie_Pa_s"] * t) <= PR["C_dp_dT"], (t, dp)
            assert rel(dT, WZ["dT_nachylenie_K_s"] * t) <= PR["C_dp_dT"], (t, dT)


def test_C3_stan_staly_bez_zrodla(K):
    out, res, c, case, P = K
    dp1, dT1 = _dp_dT(K, WZ["t_zrodla_s"][1])
    po = [t for t in WZ["chwile_s"] if t > WZ["t_zrodla_s"][1] + 1e-12]
    assert len(po) == 5
    for t in po:
        dp, dT = _dp_dT(K, t)
        assert abs(dp - dp1) <= PR["C_dp_dT"] * WZ["dp_k_Pa"], t
        assert abs(dT - dT1) <= PR["C_dp_dT"] * WZ["dT_k_K"], t
    m = _dat(out / c["funkcje_solvera"]["masa"]["plik"])["volIntegrate(rho)"]
    assert float(np.max(np.abs(m - WZ["m0_kg"]))) / WZ["m0_kg"] <= PR["C3_masa"]


# ---------------- D: T54 ----------------
def test_D1_energia(K):
    out, res, c, case, P = K
    assert rel(res["M07"]["E_J"], WZ["E_luk_J"]) <= PR["D1_energia"]
    assert rel(res["M08"]["Q_gaz_J"], WZ["Q_gaz_J"]) <= PR["D1_energia"]
    ch = [n for n in sorted(_chw(c), key=float) if 0 < float(n) <= WZ["t_zrodla_s"][1] + 1e-12]
    e = verify.energia_pol(case, WZ["gamma"], WZ["R_J_kgK"], POWER, 0.5, ch)
    w = next(x for x in e["chwile"] if abs(x["t_s"] - WZ["t_zrodla_s"][1]) <= 1e-12)
    assert rel(w["dE_J"], WZ["Q_gaz_J"]) <= PR["D1_energia"]
    assert e["status"] == "PASS"


def test_D2_cisnienie_CFD_i_0D(K):
    out, res, c, case, P = K
    dp, _ = _dp_dT(K, WZ["t_zrodla_s"][1])
    assert rel(dp, WZ["dp_k_Pa"]) <= PR["D2_dp"]
    assert abs(P.sr(_nazwa(WZ["t_zrodla_s"][1], c), "p") - WZ["p_k_abs_Pa"]) <= PR["D2_p_abs_Pa"]
    with open(out / res["0D"]["seria"], encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    h = rows[0]
    it, ip = h.index("t_s"), h.index("p_abs_Pa")
    s = [(float(r[it]), float(r[ip])) for r in rows[1:]]
    dp0 = s[-1][1] - s[0][1]
    assert s[-1][0] == pytest.approx(WZ["t_zrodla_s"][1], abs=1e-12)
    assert rel(dp0, WZ["dp_k_Pa"]) <= PR["D2_0D"]
    assert rel(res["0D"]["dp_Pa"], dp0) <= 1e-12


def test_D3_zestawienie_i_nosniki(K):
    out, res, c, case, P = K
    z = res["zestawienie"]
    assert z
    for r in z:
        assert r["run_id"] == res["run_id"] and r["nosnik"] and r["jednostka"] in ("Pa", "K"), r
        if r["wielkosc"] == "dp_Pa":
            assert r["typ_cisnienia"] and "przyrost" in r["typ_cisnienia"], r
    t1 = WZ["t_zrodla_s"][1]
    w = {r["zrodlo"]: r["wartosc"] for r in z if r["wielkosc"] == "dp_Pa" and abs(r["t_s"] - t1) <= 1e-12}
    assert set(w) == {"wzór", "0D", "CFD pole", "CFD funkcja solvera"}
    assert rel(w["wzór"], WZ["dp_k_Pa"]) <= 1e-9
    dp, _ = _dp_dT(K, t1)
    assert rel(w["CFD pole"], dp) <= 1e-9
    assert rel(w["0D"], WZ["dp_k_Pa"]) <= PR["D2_0D"]
    with open(out / "zestawienie.csv", encoding="utf-8") as f:
        wiersze = list(csv.DictReader(f, delimiter=";"))
    assert len(wiersze) == len(z)
    assert all(x["nosnik"] and x["run_id"] == res["run_id"] for x in wiersze)


# ---------------- integralność ----------------
def test_integralnosc_wejsc_i_specyfikacji(K):
    out, res, *_ = K
    for r, h in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / r) == h, r
    assert sha256_file(ROOT / res["spec"]["file"]) == res["spec"]["sha256"]


def test_adapter_csv(K):
    out, res, c, case, P = K
    with open(out / c["adapter_csv"], encoding="utf-8") as f:
        w = list(csv.DictReader(f, delimiter=";"))
    assert len(w) == len(c["adapter"]["rekordy"])
    for a, r in zip(w, c["adapter"]["rekordy"]):
        assert a["wielkosc"] == r["wielkosc"] and a["status"] == r["status"] and a["run_id"] == res["run_id"]
        if r["status"] == "OK":
            assert float(a["wartosc"]) == r["wartosc"]

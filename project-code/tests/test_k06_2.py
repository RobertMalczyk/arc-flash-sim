"""K06.2 — T09 zbieżność osobno h i Δt (V1: pik i impuls Δp na panelu), REF-BOX z małą strefą i impulsem 2 ms.
Kryteria: raporty/K06_2_specyfikacja.md. Wzorzec czytany wyłącznie tutaj: tests/fixtures/K06_2_wzorzec.json (rachunek ręczny).
Testy liczą wielkości z plików na dysku własnymi parserami (pola, polyMesh, cellZones, fvOptions, controlDict, log, postProcessing).
Kod projektu jest tu badanym obiektem: zbieznosc (ponowna analiza zapisanych biegów), wyniki_cfd (ściana na polu niejednorodnym),
k06_2.przygotuj_bieg (odtworzenie słowników). Dzięki temu mutacje kodu wykrywa się na zapisanym przebiegu, bez nowego biegu solvera."""
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from arcflash import cfd, energia, k06_2, luk, wyniki_cfd, zbieznosc
from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K06_2_wzorzec.json").read_text(encoding="utf-8"))
PR = WZ["progi"]
POWER = ROOT / "inputs/fixture_TECH/T09/power_puls.csv"
PANEL = "panel_x_max"
DAT = "postProcessing/panel_srednia/0/surfaceFieldValue.dat"


def rel(a, b):
    return abs(a - b) / abs(b)


# ---------------- niezależne parsery plików OpenFOAM (ascii) ----------------
def _bez_kom(s: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", s, flags=re.S))


def _pole(path: Path) -> np.ndarray:
    s = _bez_kom(path.read_text(encoding="utf-8"))
    m = re.search(r"internalField\s+uniform\s+(\S+?)\s*;", s)
    if m:
        return np.array([float(m.group(1))])
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", s)
    body = s[m.end():]
    v = np.array(body[:body.index(")")].split(), float)
    assert v.size == int(m.group(1)), path
    return v


def _lista(path: Path):
    s = _bez_kom(path.read_text(encoding="utf-8"))
    s = s[s.index("}") + 1:]
    m = re.search(r"(\d+)\s*\(", s)
    return int(m.group(1)), s[m.end():]


def _etykiety(pm: Path, nazwa: str) -> np.ndarray:
    n, body = _lista(pm / nazwa)
    return np.array(body[:body.index(")")].split(), int)[:n]


def _punkty(pm: Path) -> np.ndarray:
    n, body = _lista(pm / "points")
    return np.array(re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)", body)[:n], float)


def _sciany(pm: Path, od: int, ile: int) -> list:
    n, body = _lista(pm / "faces")
    return [[int(x) for x in g.split()] for g in re.findall(r"\d+\(([\d\s]+)\)", body)[od:od + ile]]


def _boundary(pm: Path) -> dict:
    s = _bez_kom((pm / "boundary").read_text(encoding="utf-8"))
    out = {}
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", s[s.index("}") + 1:]):
        nf, sf = re.search(r"nFaces\s+(\d+)", m.group(2)), re.search(r"startFace\s+(\d+)", m.group(2))
        if nf and sf:
            out[m.group(1)] = (int(sf.group(1)), int(nf.group(1)))
    return out


def _strefa(pm: Path, nazwa: str) -> np.ndarray:
    s = _bez_kom((pm / "cellZones").read_text(encoding="utf-8"))
    m = re.search(rf"{nazwa}\s*\{{\s*type\s+cellZone\s*;\s*cellLabels\s+List<label>\s*(\d+)\s*\(", s)
    body = s[m.end():]
    v = np.array(body[:body.index(")")].split(), int)
    assert v.size == int(m.group(1))
    return v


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


def _controldict(case: Path) -> dict:
    s = _bez_kom((case / "system" / "controlDict").read_text(encoding="utf-8"))
    return {k: float(re.search(rf"^\s*{k}\s+([^;\s]+)\s*;", s, re.M).group(1)) for k in ("deltaT", "endTime", "writeInterval")}


def _fvoptions(case: Path) -> tuple[str, np.ndarray, np.ndarray]:
    s = _bez_kom((case / "constant" / "fvOptions").read_text(encoding="utf-8"))
    strefa = re.search(r"cellZone\s+(\w+)\s*;", s).group(1)
    assert re.search(r"volumeMode\s+specific\s*;", s)
    tab = re.search(r"table\s*\((.*)\)\s*;", s, re.S).group(1)
    pary = np.array(re.findall(r"\(\s*(\S+)\s+(\S+)\s*\)", tab), float)
    return strefa, pary[:, 0], pary[:, 1]


def _moc() -> tuple[np.ndarray, np.ndarray]:
    a = np.loadtxt(POWER, delimiter=",", skiprows=1)
    return a[:, 0], a[:, 1]


def _pik_impuls(t, dp, okno):
    w = (t > okno[0]) & (t <= okno[1] + 1e-9)
    tt, pp = t[w], dp[w]
    tc, pc = np.r_[okno[0], tt], np.r_[0.0, np.maximum(pp, 0.0)]
    return float(pp.max()), float(np.trapezoid(pc, tc))


def _eps_upo(f):
    d12, d23 = f[1] - f[0], f[2] - f[1]
    szum = abs(d12) <= PR["szum"] * abs(f[2]) and abs(d23) <= PR["szum"] * abs(f[2])
    return abs(d23) / abs(f[2]), szum or abs(d23) < abs(d12)


# ---------------- przebieg ----------------
@pytest.fixture(scope="module")
def K(k062_run):
    out, res = k062_run
    cases = {k: out / b["case"] for k, b in res["biegi"].items()}
    return out, res, cases


def _p0(case: Path) -> float:
    v = _pole(case / "0" / "p")
    assert v.size == 1, "0/p niejednorodne"
    return float(v[0])


# ---------------- integralność ----------------
def test_integralnosc_wejsc_i_specyfikacji(K):
    out, res, _ = K
    for r, h in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / r) == h, r
    assert sha256_file(ROOT / res["spec"]["file"]) == res["spec"]["sha256"]
    assert res["rodzaj"] == "TECH" and res["okno_s"] == WZ["okno_s"]
    assert set(res["biegi"]) == set(WZ["biegi"])


# ---------------- G: rodzina siatek, jedna oś naraz ----------------
def test_G_rodzina_siatek_i_jedna_os(K):
    out, res, cases = K
    n, opis = {}, {}
    for k, case in cases.items():
        pm = case / "constant" / "polyMesh"
        V = _pole(case / "0" / "V")
        n[k] = V.size
        assert res["biegi"][k]["import"]["checkMesh"]["n_komorek"] == V.size, k        # zapis wyników = pliki
        assert res["biegi"][k]["import"]["checkMesh"]["mesh_ok"], k
        assert rel(V.sum(), WZ["V_m3"]) <= PR["geometria"], k
        assert rel(V[_strefa(pm, "strefa_luku")].sum(), WZ["V_strefy_m3"]) <= PR["geometria"], k
        sf, nf = _boundary(pm)[PANEL]
        pts = _punkty(pm)
        A = sum(np.linalg.norm(0.5 * sum(np.cross(pts[f][i] - pts[f][0], pts[f][i + 1] - pts[f][0]) for i in range(1, len(f) - 1)))
                for f in _sciany(pm, sf, nf))
        assert rel(A, WZ["A_panelu_m2"]) <= PR["geometria"], k
        siatka, krok = WZ["biegi"][k]
        assert res["biegi"][k]["siatka"] == siatka and res["biegi"][k]["krok"] == krok
        cd = _controldict(case)
        assert cd["deltaT"] == WZ["dt_s"][krok], (k, cd)
        assert cd["endTime"] == WZ["okno_s"][1]
        opis[k] = (cd["deltaT"], (pm / "owner").read_bytes())
    h = WZ["os_h"]
    assert len({opis[k][0] for k in h}) == 1, "oś h: różne Δt"
    assert n[h[0]] < n[h[1]] < n[h[2]]
    for a, b in ((h[0], h[1]), (h[1], h[2])):
        r = (n[b] / n[a]) ** (1 / 3)
        assert PR["r_min"] <= r <= PR["r_max"], (a, b, r)
    d = WZ["os_dt"]
    assert len({opis[k][1] for k in d}) == 1, "oś Δt: różne siatki"
    assert opis[d[0]][0] > opis[d[1]][0] > opis[d[2]][0]


# ---------------- S: stabilność i reszty ----------------
def test_S_stabilnosc_i_reszty(K):
    out, res, cases = K
    for k, case in cases.items():
        s = (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
        assert re.search(r"^End\s*$", s, re.M), f"{k}: brak End"
        kroki = len(re.findall(r"^Time = ", s, re.M))
        assert abs(kroki - WZ["n_krokow"][WZ["biegi"][k][1]]) <= 1, (k, kroki)
        fin = [float(x) for x in re.findall(r"Final residual = ([^,\s]+),", s)]
        assert fin and all(math.isfinite(x) and x <= PR["reszta"] for x in fin), (k, max(fin))
        d = _dat(case / DAT)
        assert np.all(np.isfinite(d["areaAverage(p)"]))
        assert abs(d["Time"].size - kroki) <= 1, (k, d["Time"].size, kroki)
        assert d["Time"][-1] >= WZ["okno_s"][1] - 1e-9
        for t in WZ["chwile_zapisu_s"]:
            c = next(x for x in case.iterdir() if x.is_dir() and re.fullmatch(r"[0-9.e\-]+", x.name) and abs(float(x.name) - t) < 1e-12)
            assert _pole(c / "p").min() > 0 and _pole(c / "T").min() > 0, (k, t)
        assert res["biegi"][k]["status"] == "OBLICZONE"


# ---------------- E: bilans każdego biegu ----------------
def test_E_bilans(K):
    out, res, cases = K
    t_p, P = _moc()
    assert abs(np.trapezoid(P, t_p) - WZ["E_luk_J"]) <= 1e-9
    for k, case in cases.items():
        pm = case / "constant" / "polyMesh"
        strefa, t, q = _fvoptions(case)
        Vs = _pole(case / "0" / "V")[_strefa(pm, strefa)].sum()
        P_cfd = q * Vs
        Q_ref = WZ["kp"] * np.interp(t, t_p, P)
        assert np.max(np.abs(P_cfd - Q_ref)) / np.max(Q_ref) <= PR["E_moc"], k
        E = float(np.sum(0.5 * (P_cfd[1:] + P_cfd[:-1]) * np.diff(t)))
        assert rel(E, WZ["Q_gaz_J"]) <= PR["E_moc"], (k, E)
        sr = _dat(case / "postProcessing/srednie/0/volFieldValue.dat")
        w = sr["Time"] >= WZ["t_zrodla_s"][1] - 1e-12
        dp = sr["volAverage(p)"][w] - _p0(case)
        assert np.max(np.abs(dp - WZ["dp_sr_po_zrodle_Pa"])) / WZ["dp_sr_po_zrodle_Pa"] <= PR["E_dp"], (k, dp.min(), dp.max())
        m = _dat(case / "postProcessing/masa/0/volFieldValue.dat")["volIntegrate(rho)"]
        assert (m.max() - m.min()) / m[0] <= PR["E_masa"], k


# ---------------- N: pole niejednorodne ----------------
def test_N_pole_niejednorodne(K):
    out, res, cases = K
    p = _pole(cases["h3_dt3"] / "0.001" / "p")
    assert p.size > 1 and p.max() - p.min() >= PR["N_Pa"], p.max() - p.min()


# ---------------- W: pochodzenie serii i metryk ----------------
def test_Wa_seria_panelu_parser(K):
    out, res, cases = K
    for k, case in cases.items():
        d = _dat(case / DAT)
        z = res["biegi"][k]["funkcje_solvera"]["panel_srednia"]
        assert len(z["Time"]) == d["Time"].size
        assert np.max(np.abs(np.asarray(z["areaAverage(p)"]) - d["areaAverage(p)"])) <= PR["W_parser"] * WZ["p0_Pa"], k
        assert np.max(np.abs(np.asarray(z["Time"]) - d["Time"])) <= 1e-15, k


def test_Wb_sciana_adapter_wobec_solvera(K):
    """Na polu niejednorodnym: średnia p ściany z adaptera (komórki właścicieli, wywołanie bieżącego kodu) = areaAverage solvera
    w każdej chwili zapisu; zapisany rekord = świeży eksport. Do tego niezależny rachunek testu z polyMesh."""
    out, res, cases = K
    for k, case in cases.items():
        d = _dat(case / DAT)
        eks = wyniki_cfd.eksport(case, ("p",), platy=(PANEL,), wybrane=[c["chwila"] for c in res["biegi"][k]["adapter"]["chwile"]
                                                                       if c["chwila"] != "0"])
        zap = {(r["chwila"], r["wielkosc"]): r for r in res["biegi"][k]["adapter"]["rekordy"]}
        pm = case / "constant" / "polyMesh"
        sf, nf = _boundary(pm)[PANEL]
        wl = _etykiety(pm, "owner")[sf:sf + nf]
        pts = _punkty(pm)
        A = np.array([np.linalg.norm(0.5 * sum(np.cross(pts[f][i] - pts[f][0], pts[f][i + 1] - pts[f][0]) for i in range(1, len(f) - 1)))
                      for f in _sciany(pm, sf, nf)])
        for r in eks["rekordy"]:
            if r["wielkosc"] != f"p_sciany:{PANEL}":
                continue
            assert r["status"] == "OK", r
            i = int(np.argmin(np.abs(d["Time"] - r["t_s"])))
            assert abs(d["Time"][i] - r["t_s"]) <= 1e-9
            assert rel(r["wartosc"], d["areaAverage(p)"][i]) <= PR["W_solver"], (k, r["chwila"])
            assert zap[(r["chwila"], r["wielkosc"])]["wartosc"] == r["wartosc"], (k, r["chwila"])
            pc = _pole(case / r["chwila"] / "p")
            assert rel(float(np.sum(pc[wl] * A) / A.sum()), d["areaAverage(p)"][i]) <= PR["W_solver"], (k, r["chwila"])


def test_Wc_pik_impuls_i_ocena_osi(K):
    """Pik i impuls z surowego pliku (parser testu, p₀ z 0/p) = zapis wyników = świeża analiza zbieznosc; ε₂₃ i uporządkowanie
    przeliczone tutaj = zapis = świeża ocena osi."""
    out, res, cases = K
    f = {}
    for k, case in cases.items():
        d = _dat(case / DAT)
        pik, imp = _pik_impuls(d["Time"], d["areaAverage(p)"] - _p0(case), WZ["okno_s"])
        f[k] = (pik, imp)
        for zr in (res["biegi"][k]["metryki"], zbieznosc.metryki_biegu(case, WZ["okno_s"])):
            assert rel(zr["pik_Pa"], pik) <= PR["W_analiza"], (k, zr["pik_Pa"], pik)
            assert rel(zr["impuls_Pa_s"], imp) <= PR["W_analiza"], (k, zr["impuls_Pa_s"], imp)
            assert zr["p0_Pa"] == WZ["p0_Pa"]
    for os_, ids, lim in (("h", WZ["os_h"], PR["H"]), ("dt", WZ["os_dt"], PR["T"])):
        swieza = zbieznosc.ocena_biegow(os_, [(i, cases[i]) for i in ids], WZ["okno_s"], lim)
        for j, met in enumerate(("pik", "impuls")):
            eps, upo = _eps_upo([f[i][j] for i in ids])
            for o in (res["osie"][os_][met], swieza[met]):
                assert abs(o["eps23"] - eps) <= PR["W_analiza"] * abs(eps) + 1e-15, (os_, met, o["eps23"], eps)
                assert o["uporzadkowana"] == upo and o["limit"] == lim


def test_Wd_definicja_piku_i_impulsu():
    """Warstwa definicji (T22) osobno: na danych CFD Δp ≈ 0 przed dotarciem fali, więc odcinek od t₀ do pierwszej próbki
    nie zmienia impulsu (mutacja Z1 próbnie niewykryta). Seria kontrolna (okno 0–2 ms): Δp = 100 / −40 / 100 Pa w 1 / 1,5 / 2 ms,
    z punktem (0; 0) i max(Δp, 0): impuls = 0,05 + 0,025 + 0,025 = 0,1 Pa·s (bez punktu startowego 0,05); pik 100 Pa w 1 ms."""
    m = zbieznosc.pik_impuls([0.001, 0.0015, 0.002], [100.0, -40.0, 100.0], (0.0, 0.002))
    t, dp = np.array([0.0, 0.001, 0.0015, 0.002]), np.array([0.0, 100.0, 0.0, 100.0])
    assert abs(m["impuls_Pa_s"] - float(np.trapezoid(dp, t))) <= 1e-15
    assert abs(m["impuls_Pa_s"] - 0.1) <= 1e-15 and m["pik_Pa"] == 100.0 and m["t_piku_s"] == 0.001
    with pytest.raises(zbieznosc.ZbieznoscError) as e:
        zbieznosc.pik_impuls([0.001, 0.0015], [1.0, 2.0], (0.0, 0.002))
    assert e.value.kod == "E_OKNO"


# ---------------- H, T: kryteria T09 ----------------
def _kryterium(K, os_, ids, lim):
    out, res, cases = K
    for j, met in enumerate(("pik", "impuls")):
        f = []
        for i in ids:
            d = _dat(cases[i] / DAT)
            f.append(_pik_impuls(d["Time"], d["areaAverage(p)"] - _p0(cases[i]), WZ["okno_s"])[j])
        eps, upo = _eps_upo(f)
        assert upo, f"oś {os_}, {met}: sekwencja nieuporządkowana {f}"
        assert eps <= lim, f"oś {os_}, {met}: ε₂₃ = {eps:.4%} > {lim:.0%} ({f})"
        assert res["osie"][os_][met]["werdykt"] == "PASS"


def test_H_zbieznosc_h(K):
    _kryterium(K, "h", WZ["os_h"], PR["H"])


def test_T_zbieznosc_dt(K):
    _kryterium(K, "dt", WZ["os_dt"], PR["T"])


# ---------------- X: przypadki błędne i graniczne ----------------
def test_X_przypadki_bledne(K):
    out, res, cases = K
    b = res["bledne"]
    for k in ("X1", "X2"):
        x = WZ["X"][k]
        lim = PR["H"] if x["os"] == "h" else PR["T"]
        sw = zbieznosc.ocena_osi(x["f"], lim, 1.4, 1.4)
        for o in (b[k], sw):
            assert o["werdykt"] == x["werdykt"] and o["kod"] == x["kod"], (k, o)
    for k in ("X3", "X4", "X5"):
        assert b[k]["odmowa"] and b[k]["kod"] == WZ["X"][k]["kod"], (k, b[k])
    x3 = out / b["X3"]["case"]
    assert _controldict(x3)["deltaT"] == WZ["dt_s"]["dt2"]
    with pytest.raises(zbieznosc.ZbieznoscError) as e:
        zbieznosc.ocena_biegow("h", [("X3", x3), ("h2_dt3", cases["h2_dt3"]), ("h3_dt3", cases["h3_dt3"])], WZ["okno_s"], PR["H"])
    assert e.value.kod == "E_OS"
    x4 = out / b["X4"]["case"]
    assert _dat(x4 / DAT)["Time"][-1] < WZ["okno_s"][1] - 1e-6
    x5 = out / b["X5"]["case"]
    assert _pole(x5 / "0" / "p").size > 1
    for c, kod in ((x4, "E_OKNO"), (x5, "E_ODNIESIENIE")):
        with pytest.raises(zbieznosc.ZbieznoscError) as e:
            zbieznosc.metryki_biegu(c, WZ["okno_s"])
        assert e.value.kod == kod


# ---------------- P: przygotowanie odtwarzalne ----------------
def test_P_przygotowanie_odtwarzalne(K, tmp_path):
    out, res, cases = K
    owner = json.loads((ROOT / k06_2.OWNER_REL).read_text(encoding="utf-8"))
    tech = json.loads((ROOT / k06_2.TECH_REL).read_text(encoding="utf-8"))
    m07 = luk.replay_karta(out / "karta_mocy" / "case.json")
    rozd = energia.rozdziel(m07, float(owner["source"]["kp"]), tech["strefa"]["nazwa"], tech["kp_zrodlo"])
    for b in tech["biegi"]:
        src = cases[b["id"]]
        d = tmp_path / b["id"]
        shutil.copytree(src / "constant" / "polyMesh", d / "constant" / "polyMesh")
        (d / "0").mkdir()
        shutil.copyfile(src / "0" / "V", d / "0" / "V")
        k06_2.przygotuj_bieg(d, owner, tech, b, rozd, ru=cfd.RU_SI)   # K06.6: konwencja R_u biegów odebranych
        for f in ("system/controlDict", "constant/fvOptions", "0/p", "constant/thermophysicalProperties"):   # K06.6: także gaz
            assert (d / f).read_bytes() == (src / f).read_bytes(), (b["id"], f)


def test_wyniki_csv(K):
    out, res, cases = K
    w = (out / "zbieznosc.csv").read_text(encoding="utf-8").splitlines()
    assert len(w) == 1 + len(cases)
    for ln in w[1:]:
        k = ln.split(";")
        assert k[0] == res["run_id"] and k[1] in cases and float(k[6]) == res["biegi"][k[1]]["metryki"]["pik_Pa"]

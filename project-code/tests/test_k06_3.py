"""K06.3 — T30 propagacja fali w długim kanale (TECH, V1): mały impuls ciśnienia bez źródła, dwie sondy przed odbiciem.
Kryteria: raporty/K06_3_specyfikacja.md. Wzorzec czytany wyłącznie tutaj: tests/fixtures/K06_3_wzorzec.json (rachunek ręczny,
c₀ = √(γRT₀), L/c₀). Testy liczą wielkości z plików na dysku własnymi parserami (pola, controlDict, log, probes, volFieldValue).
Kod projektu jest badanym obiektem: fala (ponowna analiza zapisanych sond, kontrole planu), k06_3.przygotuj_bieg (odtworzenie
plików przypadku), cfd.zapisz_gaz. Mutacje kodu wykrywa się więc na zapisanym przebiegu, bez nowego biegu solvera."""
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from arcflash import cfd, fala, k06_3
from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K06_3_wzorzec.json").read_text(encoding="utf-8"))
TOL = WZ["tol"]
OWNER = json.loads((ROOT / k06_3.OWNER_REL).read_text(encoding="utf-8"))
TECH = json.loads((ROOT / k06_3.TECH_REL).read_text(encoding="utf-8"))
P0 = float(OWNER["fluid"]["initial_p_abs_Pa"])
SONDY = "postProcessing/sondy/0"


def rel(a, b):
    return abs(a - b) / abs(b)


# ---------------- niezależne parsery plików OpenFOAM (ascii) ----------------
def _bez_kom(s: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", s, flags=re.S))


def _skalar(path: Path) -> np.ndarray:
    s = _bez_kom(path.read_text(encoding="utf-8"))
    m = re.search(r"internalField\s+uniform\s+(\S+?)\s*;", s)
    if m:
        return np.array([float(m.group(1))])
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", s)
    body = s[m.end():]
    v = np.array(body[:body.index(")")].split(), float)
    assert v.size == int(m.group(1)), path
    return v


def _wektor(path: Path) -> np.ndarray:
    s = _bez_kom(path.read_text(encoding="utf-8"))
    m = re.search(r"internalField\s+uniform\s+\(([^)]*)\)\s*;", s)
    if m:
        return np.array([m.group(1).split()], float)
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", s)
    body = s[m.end():s.index("boundaryField")]
    v = np.array(re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)", body), float)
    assert v.shape[0] == int(m.group(1)), path
    return v


def _sondy(case: Path, pole: str) -> tuple[list, np.ndarray, np.ndarray]:
    """Plik probes: położenia z linii '# Probe i (x y z)', czas, wartości [n × k] lub [n × k × 3]."""
    poz, t, v = [], [], []
    for ln in (case / SONDY / pole).read_text(encoding="utf-8").splitlines():
        if ln.startswith("# Probe"):
            poz.append([float(x) for x in ln[ln.index("(") + 1:ln.index(")")].split()])
        elif ln.strip() and not ln.startswith("#"):
            liczby = [float(x) for x in re.findall(r"[-+0-9.eE]+", ln)]
            t.append(liczby[0])
            v.append(liczby[1:])
    a = np.array(v)
    return poz, np.array(t), (a.reshape(len(t), len(poz), 3) if pole == "U" else a)


def _controldict(case: Path) -> dict:
    s = _bez_kom((case / "system" / "controlDict").read_text(encoding="utf-8"))
    return {k: float(re.search(rf"^\s*{k}\s+([^;\s]+)\s*;", s, re.M).group(1)) for k in ("deltaT", "endTime", "writeInterval")}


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


def _chwile(case: Path) -> list[str]:
    out = []
    for d in case.iterdir():
        try:
            if d.is_dir() and float(d.name) > 0:
                out.append(d.name)
        except ValueError:
            pass
    return sorted(out, key=float)


def _piki(case: Path, okno) -> dict:
    """Niezależny rachunek testu z surowych plików: pik Δp każdej sondy w (t₀; t₁], u_x w tej chwili, Δt_AB."""
    poz, t, p = _sondy(case, "p")
    _, tu, U = _sondy(case, "U")
    assert np.array_equal(t, tu)
    w = np.flatnonzero((t > okno[0]) & (t <= okno[1] + 1e-9))
    wy = {}
    for j, sid in enumerate(("S_A", "S_B")):
        i = w[int(np.argmax(p[w, j]))]
        wy[sid] = {"t": float(t[i]), "dp": float(p[i, j] - P0), "ux": float(U[i, j, 0]), "x": poz[j][0]}
    wy["dt_AB"] = wy["S_B"]["t"] - wy["S_A"]["t"]
    return wy


# ---------------- przebieg ----------------
@pytest.fixture(scope="module")
def K(k063_run):
    out, res = k063_run
    cases = {k: out / b["case"] for k, b in res["biegi"].items()}
    return out, res, cases


def _bieg(k):
    return next(b for b in TECH["biegi"] if b["id"] == k)


# ---------------- integralność ----------------
def test_integralnosc_wejsc_i_specyfikacji(K):
    out, res, cases = K
    for r, h in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / r) == h, r
    assert sha256_file(ROOT / res["spec"]["file"]) == res["spec"]["sha256"]
    assert res["rodzaj"] == "TECH" and res["okno_s"] == [0.0, WZ["t1_s"]]
    assert set(cases) == {"plus", "minus"}
    assert all(b["status"] == "OBLICZONE" for b in res["biegi"].values())


# ---------------- G: siatka i sondy ----------------
def test_G_siatka_i_sondy(K):
    out, res, cases = K
    for k, case in cases.items():
        V = _skalar(case / "0" / "V")
        assert V.size == WZ["n_komorek"] and rel(V.sum(), WZ["V_m3"]) <= TOL["V"], k
        assert res["biegi"][k]["import"]["checkMesh"]["n_komorek"] == V.size and res["biegi"][k]["import"]["checkMesh"]["mesh_ok"]
        Cx = _skalar(case / "0" / "Cx")
        xs = np.unique(np.round(Cx, 9))
        assert xs.size == 400 and np.allclose(np.diff(xs), WZ["h_x_m"], rtol=0, atol=1e-9), k
        C = np.column_stack([_skalar(case / "0" / f"C{a}") for a in "xyz"])
        for pole in ("p", "U"):
            poz, t, v = _sondy(case, pole)
            assert len(poz) == 2 and v.shape[1] == 2, (k, pole)
            for j, s in enumerate(TECH["sondy"]):
                assert np.max(np.abs(np.array(poz[j]) - s["xyz_m"])) <= TOL["sonda_m"], (k, pole, poz[j])
        for s in TECH["sondy"]:
            d = np.linalg.norm(C - np.array(s["xyz_m"]), axis=1)
            assert d.min() <= TOL["srodek_m"] and np.sum(d <= 0.004) == 1, (k, s["sensor_id"])      # jedna komórka, środek w punkcie


# ---------------- S: stabilność, reszty, masa ----------------
def test_S_stabilnosc_reszty_masa(K):
    out, res, cases = K
    for k, case in cases.items():
        s = (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
        assert re.search(r"^End\s*$", s, re.M), f"{k}: brak End"
        kroki = len(re.findall(r"^Time = ", s, re.M))
        assert abs(kroki - WZ["n_krokow"]) <= 1, (k, kroki)
        fin = {}
        for pole, f in re.findall(r"Solving for (\w+), Initial residual = \S+, Final residual = ([^,\s]+),", s):
            fin[pole] = max(fin.get(pole, 0.0), float(f))
        assert {"p", "Ux", "Uy", "Uz", "e"} <= set(fin), (k, fin)
        assert all(math.isfinite(v) and v <= TOL["reszty"] for v in fin.values()), (k, fin)
        for pole in ("p", "U"):
            assert np.all(np.isfinite(_sondy(case, pole)[2])), (k, pole)
        for c in _chwile(case):
            assert _skalar(case / c / "p").min() > 0 and _skalar(case / c / "T").min() > 0, (k, c)
        m = _dat(case / "postProcessing/masa/0/volFieldValue.dat")["volIntegrate(rho)"]
        assert np.max(np.abs(m - m[0])) / m[0] <= TOL["masa"], k
        assert [float(c) for c in _chwile(case)] == WZ["chwile_zapisu"], k


# ---------------- N: warunek początkowy ----------------
def test_N_warunek_poczatkowy(K):
    out, res, cases = K
    imp, g = TECH["impuls"], float(OWNER["fluid"]["gamma"])
    T0 = float(OWNER["fluid"]["initial_T_K"])
    for k, case in cases.items():
        x = _skalar(case / "0" / "Cx")
        p_wz = P0 + imp["A_Pa"] * np.exp(-((x - _bieg(k)["x0_m"]) ** 2) / (2 * imp["sigma_m"] ** 2))
        p = _skalar(case / "0" / "p")
        assert np.max(np.abs(p - p_wz) / p_wz) <= TOL["N"], k
        T = _skalar(case / "0" / "T")
        assert np.max(np.abs(T - T0 * (p_wz / P0) ** ((g - 1) / g)) / T0) <= TOL["N"], k
        assert np.all(_wektor(case / "0" / "U") == 0.0), k
        assert not (case / "constant" / "fvOptions").exists(), f"{k}: powietrze bez źródła"
        assert rel(p.max() - P0, imp["A_Pa"]) <= 0.01, k            # środek najbliższej komórki 0,005 m od x₀


# ---------------- P: przygotowanie odtwarzalne ----------------
def test_P_przygotowanie_odtwarzalne(K, tmp_path):
    out, res, cases = K
    for k, src in cases.items():
        d = tmp_path / k
        shutil.copytree(src / "constant" / "polyMesh", d / "constant" / "polyMesh")
        (d / "0").mkdir()
        for f in ("Cx", "Cy", "Cz", "V"):
            shutil.copyfile(src / "0" / f, d / "0" / f)
        k06_3.przygotuj_bieg(d, OWNER, TECH, _bieg(k), ru=cfd.RU_SI)   # K06.6: konwencja R_u biegów odebranych
        for f in ("system/controlDict", "0/p", "0/T", "0/U", "constant/thermophysicalProperties"):
            assert (d / f).read_bytes() == (src / f).read_bytes(), (k, f)


# ---------------- W: pochodzenie serii ----------------
def test_Wa_serie_sond_parser_niezalezny(K):
    out, res, cases = K
    for k, case in cases.items():
        s = fala.czytaj_sondy(case)
        poz, t, p = _sondy(case, "p")
        _, _, U = _sondy(case, "U")
        assert np.array_equal(s["t"], t) and np.allclose(s["polozenia"], poz, rtol=0, atol=0)
        assert np.max(np.abs(s["p"] - p) / p) <= TOL["Wa"], k
        assert np.max(np.abs(s["U"] - U)) <= TOL["Wa"], k


def test_Wb_sondy_rowne_komorkom_pol(K):
    out, res, cases = K
    for k, case in cases.items():
        poz, t, p = _sondy(case, "p")
        _, _, U = _sondy(case, "U")
        C = np.column_stack([_skalar(case / "0" / f"C{a}") for a in "xyz"])
        n = 0
        for c in _chwile(case):
            i = int(np.argmin(np.abs(t - float(c))))
            assert abs(t[i] - float(c)) <= 1e-12, (k, c)
            pf, Uf = _skalar(case / c / "p"), _wektor(case / c / "U")
            for j in range(2):
                kom = int(np.argmin(np.linalg.norm(C - np.array(poz[j]), axis=1)))
                assert abs(p[i, j] - pf[kom]) / pf[kom] <= TOL["Wb_p"], (k, c, j)
                assert abs(U[i, j, 0] - Uf[kom, 0]) <= TOL["Wb_U"], (k, c, j)
                n += 1
        assert n == 2 * len(WZ["chwile_zapisu"]), (k, n)
        # zapis runnera (adapter wyniki_cfd) zgodny z tym samym rachunkiem
        for r in res["biegi"][k]["sondy_vs_pola"]:
            assert abs(r["p_sonda_Pa"] - r["p_pole_Pa"]) / r["p_pole_Pa"] <= TOL["Wb_p"] and abs(r["ux_sonda_m_s"] - r["ux_pole_m_s"]) <= TOL["Wb_U"]


def test_Wc_przelot_z_surowego_pliku(K):
    out, res, cases = K
    for k, case in cases.items():
        wz = _piki(case, res["okno_s"])
        for zrodlo, pr in (("results", res["biegi"][k]["przelot"]), ("fala.przelot", fala.przelot(case, TECH, OWNER["fluid"]))):
            assert abs(pr["dt_AB_s"] - wz["dt_AB"]) <= TOL["Wc_s"], (k, zrodlo, pr["dt_AB_s"], wz["dt_AB"])
            assert pr["kierunek"] == ("+x" if wz["dt_AB"] > 0 else "-x"), (k, zrodlo)
            assert pr["L_sond_m"] == wz["S_B"]["x"] - wz["S_A"]["x"], (k, zrodlo)
            for sid in ("S_A", "S_B"):
                s = pr["sondy"][sid]
                assert abs(s["t_piku_s"] - wz[sid]["t"]) <= TOL["Wc_s"], (k, zrodlo, sid)
                assert abs(s["dp_piku_Pa"] - wz[sid]["dp"]) <= 1e-9 and abs(s["ux_przy_piku_m_s"] - wz[sid]["ux"]) <= 1e-12, (k, zrodlo, sid)


# ---------------- O: okno przed odbiciem ----------------
def test_O_okno_przed_odbiciem(K):
    out, res, cases = K
    t1 = res["okno_s"][1]
    for k, case in cases.items():
        wz = _piki(case, res["okno_s"])
        for sid in ("S_A", "S_B"):
            assert t1 <= WZ["t_odb_s"][k][sid] - WZ["margines_s"], (k, sid)
            assert WZ["dotarcie_s"][k][sid] + WZ["margines_s"] <= t1, (k, sid)
            assert 0 < wz[sid]["t"] <= t1
            assert abs(wz[sid]["t"] - WZ["dotarcie_s"][k][sid]) <= WZ["margines_s"], (k, sid, wz[sid]["t"])   # pik tej fali, nie innej


# ---------------- C: czas przelotu ----------------
def test_C_czas_przelotu(K):
    out, res, cases = K
    for k, case in cases.items():
        wz = _piki(case, res["okno_s"])
        e = abs(abs(wz["dt_AB"]) - abs(WZ["dt_AB_s"][k])) / abs(WZ["dt_AB_s"][k])
        assert e <= WZ["limit_C"], (k, wz["dt_AB"], WZ["dt_AB_s"][k], e)
        assert abs(res["biegi"][k]["przelot"]["dt_AB_s"] - wz["dt_AB"]) <= TOL["Wc_s"]


# ---------------- K: kierunek ----------------
def test_K_kierunek_i_impedancja(K):
    out, res, cases = K
    for k, case in cases.items():
        wz = _piki(case, res["okno_s"])
        assert res["biegi"][k]["przelot"]["kierunek"] == WZ["kierunek"][k], k
        znak = 1.0 if WZ["kierunek"][k] == "+x" else -1.0
        assert znak * wz["dt_AB"] > 0, (k, wz["dt_AB"])
        lo, hi = WZ["Z_zakres"][k]
        for sid in ("S_A", "S_B"):
            assert znak * wz[sid]["ux"] > 0, (k, sid, wz[sid]["ux"])
            Z = WZ["rho0c0_Pa_s_m"] * wz[sid]["ux"] / wz[sid]["dp"]
            assert lo <= Z <= hi, (k, sid, Z)


# ---------------- X: przypadki błędne ----------------
def test_X_przypadki_bledne(K, tmp_path):
    out, res, cases = K
    b = res["bledne"]
    for x, kod in WZ["X"].items():
        assert b[x]["odmowa"] and b[x]["kod"] == kod, (x, b[x])
    assert b["X1"]["starty_solvera"] == 0 and b["X1"]["pliki_przypadku"] == []
    plus = _bieg("plus")
    # ponowne wywołanie badanego kodu (mutacje kodu na zapisanym przebiegu)
    t1 = dict(TECH, sondy=[TECH["sondy"][0], dict(TECH["sondy"][1], xyz_m=[4.2, 0.005, 0.005])])
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    with pytest.raises(fala.FalaError) as e:
        k06_3.przygotuj_bieg(tmp_path, OWNER, t1, plus)
    assert e.value.kod == "E_SONDA_POZA_DOMENA" and len(cfd.WYWOLANIA_SOLVERA) == n0 and not any(tmp_path.rglob("*"))
    with pytest.raises(fala.FalaError) as e:
        fala.okno_przed_odbiciem(TECH["kanal"], OWNER["fluid"], plus["x0_m"], TECH["impuls"]["sigma_m"], TECH["sondy"], [0.0, 0.01],
                                 TECH["margines_odbicia_sigma"])
    assert e.value.kod == "E_ODBICIE"
    for x in ("X3", "X4"):
        with pytest.raises(fala.FalaError) as e:
            fala.przelot(out / b[x]["case"], TECH, OWNER["fluid"])
        assert e.value.kod == WZ["X"][x], x


# ---------------- R: zapis gazu po wydzieleniu z cfd.przygotuj ----------------
def test_R_zapisz_gaz_bajtowo(K, tmp_path):
    out, res, cases = K
    cfd.zapisz_gaz(tmp_path, OWNER, ru=cfd.RU_SI)   # K06.6: konwencja R_u biegów odebranych
    nowy = (tmp_path / "constant" / "thermophysicalProperties").read_bytes()
    for case in cases.values():
        assert (case / "constant" / "thermophysicalProperties").read_bytes() == nowy
    k061 = ROOT / "runs/K06.1-20261207T151605-b6d7b003/cfd/case/constant/thermophysicalProperties"
    if not k061.exists():
        pytest.skip("brak zapisanego przypadku K06.1")
    assert k061.read_bytes() == nowy                                 # ten sam tekst co przed wydzieleniem (K06.1, REF-BOX)


def test_wyniki_csv(K):
    out, res, cases = K
    w = (out / "przelot.csv").read_text(encoding="utf-8").splitlines()
    assert len(w) == 1 + 2 * len(cases)
    for ln in w[1:]:
        k = ln.split(";")
        pr = res["biegi"][k[1]]["przelot"]
        assert k[0] == res["run_id"] and float(k[4]) == pr["sondy"][k[2]]["t_piku_s"] and float(k[7]) == pr["dt_AB_s"] and k[8] == pr["kierunek"]

"""K12.3 — pełny transfer T54 V3 z pola ściennego K06.1 (para K06.1 ↔ FEA, M10 → M12 → M13 → CCX) i T39 w K12 (TECH V3).
Kryteria: raporty/K12_3_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K12_3_wzorzec.json (tools/wzorce_K12_3.py,
bez importu arcflash). Odczyt niezależny: polyMesh parserem testu K12.1, INP/karty/.dat parserami testu K12.2, a pola p, uniform/time,
fvOptions, surfaceFieldValue.dat i mesh_id polyMesh własnymi parserami w tym pliku. Przypadki X i R wołają kod (arcflash.k12_3.wywolaj)
na wejściach zapisanych w przebiegu, w kopii katalogu."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from tests.test_k12_1 import plat_cfd
from tests.test_k12_2 import dat, inp, karty, sily

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K12_3_wzorzec.json").read_text(encoding="utf-8"))
PR = WZ["progi"]
T54 = WZ["T54"]
O = np.array(WZ["O_m"])
G = np.array(WZ["siatka_s"])
K061 = ROOT / "inputs/fixture_TECH/K12_3/K06_1"
CASE = K061 / "cfd/case"
T37 = ROOT / "inputs/fixture_TECH/K12_1/T37"
INP = {"R": T37 / "FEA/FEA_R.inp", "B": T37 / "FEA/FEA_B.inp"}
ZRODLO_RUN = ROOT / "runs/K06.1-20261207T151605-b6d7b003"
P = ["P_B", "P_R"]
JOB = "k12_3"


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------- parsery niezależne ----------
def _foam(path: Path) -> str:
    s = Path(path).read_text(encoding="utf-8", errors="replace")
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    return re.sub(r"//.*", "", s)


def mesh_id_cfd(case: Path, prefiks: str) -> str:
    pm = case / "constant/polyMesh"
    sk = "".join(f"{n}={shaf(pm / n) if (pm / n).exists() else 'brak'};" for n in ("points", "faces", "owner", "neighbour", "boundary", "cellZones"))
    return f"{prefiks}:{hashlib.sha256(sk.encode()).hexdigest()[:16]}"


def lista(path: Path) -> np.ndarray:
    s = _foam(path)
    m = re.search(r"(\d+)\s*\(", s)
    v = np.array(s[m.end():s.index(")", m.end())].split(), float)
    assert v.size == int(m.group(1))
    return v


def wlasciciele(case: Path, nazwa: str = "panel_x_max") -> np.ndarray:
    own = lista(case / "constant/polyMesh/owner").astype(int)
    b = re.search(nazwa + r"\s*\{([^{}]*)\}", _foam(case / "constant/polyMesh/boundary")).group(1)
    n, st = int(re.search(r"nFaces\s+(\d+)", b).group(1)), int(re.search(r"startFace\s+(\d+)", b).group(1))
    return own[st:st + n]


def pole_p(case: Path, chwila: str, n_kom: int) -> np.ndarray:
    s = _foam(case / chwila / "p")
    i = s.index("internalField")
    mu = re.match(r"internalField\s+uniform\s+([^;\s]+)\s*;", s[i:])
    if mu:
        return np.full(n_kom, float(mu.group(1)))
    m = re.match(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", s[i:])
    v = np.array(s[i + m.end():s.index(")", i + m.end())].split(), float)
    assert v.size == int(m.group(1)) == n_kom
    return v


def czas_uniform(case: Path, chwila: str) -> float:
    return float(re.search(r"^\s*value\s+(\S+)\s*;", _foam(case / chwila / "uniform/time"), re.M).group(1))


def znacznik(case: Path) -> float:
    s = _foam(case / "constant/fvOptions")
    tab = s[s.index("table"):]
    tab = tab[:tab.index(";")]
    for t, q in re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s*\)", tab):
        if float(q) > 0:
            return float(t)
    raise AssertionError("brak q > 0")


def calka_dat(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    A, t, v = None, [], []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            if ln[1:].strip().startswith("Area"):
                A = float(ln.split(":")[1])
            continue
        if ln.strip():
            a, b = ln.split()
            t.append(float(a))
            v.append(float(b))
    return np.array(t), np.array(v), A


N_KOM = int(lista(CASE / "constant/polyMesh/owner").max()) + 1


def F_cfd(p_druga: float):
    """Niezależna całka CFD: t = 0 z 0/p (Σ p_f |S_f|), dalej areaIntegrate(p); F = ∫p dA − p_druga·A (A z nagłówka)."""
    S, _, _ = plat_cfd(CASE)
    own = wlasciciele(CASE)
    p0 = pole_p(CASE, "0", N_KOM)[own]
    t, v, A = calka_dat(CASE / "postProcessing/panel_calka/0/surfaceFieldValue.dat")
    t = np.concatenate([[0.0], t])
    v = np.concatenate([[float(np.sum(p0 * np.linalg.norm(S, axis=1)))], v])
    return t, v - p_druga * A, A


def calka_okna(t, v, a, b):
    m = (t > a) & (t < b)
    tt = np.concatenate([[a], t[m], [b]])
    return float(np.trapezoid(np.interp(tt, t, v), tt))


def z_kart(d: Path, W: dict) -> tuple[np.ndarray, np.ndarray]:
    """Σ siły z kart *AMPLITUDE × *CLOAD w chwilach siatki (wektor) — „sumować siły z kart CCX”."""
    k = karty(d)
    F = np.zeros((G.size, 3))
    for n, dof, skala, a in k["cload"]:
        pts = k["amp"][a]["p"]
        F[:, dof - 1] += skala * np.interp(G, [x for x, _ in pts], [y for _, y in pts])
        assert [x for x, _ in pts] == pytest.approx(G.tolist(), abs=1e-15)
    return F, k


def podpory_decku(d: Path) -> set:
    L = (d / f"{JOB}.inp").read_text(encoding="utf-8").splitlines()
    i = L.index("*NSET, NSET=PODPORY") + 1
    s = set()
    while not L[i].startswith("*"):
        s |= {int(v) for v in L[i].split(",")}
        i += 1
    return s


def historia(path: Path) -> dict:
    h = {}
    for c in sily(path)["w"]:
        h.setdefault((int(c[1]), int(c[2])), {})[float(c[3])] = float(c[4])
    return h


def sumy(h: dict, W: dict, tylko=None):
    F, M = {}, {}
    for (n, k), hs in h.items():
        if tylko is not None and n not in tylko:
            continue
        for t, v in hs.items():
            e = np.zeros(3)
            e[k - 1] = v
            F[t] = F.get(t, np.zeros(3)) + e
            M[t] = M.get(t, np.zeros(3)) + np.cross(W[n] - O, e)
    ts = sorted(F)
    return np.array(ts), np.array([F[t] for t in ts]), np.array([M[t] for t in ts])


def reakcje(d: Path, siatka: str):
    """Reakcja całkowita (−ΣRF + ΣF węzłów podpór z tabeli) w chwilach .dat i bilans R1 (węzły poza podporami)."""
    w = inp(INP[siatka])
    pod = podpory_decku(d)
    h = historia(d / "sily.csv")
    ts, Fw, Mw = sumy(h, w["W"], tylko=set(w["nset"]) - pod)
    _, Fp, _ = sumy(h, w["W"], tylko=pod)
    B = dat(d / f"{JOB}.dat")
    return w, pod, ts, Fw, Mw, Fp, B


def _wzg(a, b) -> float:
    return float(np.linalg.norm(np.subtract(a, b)) / np.linalg.norm(b))


# ---------- W ----------
def test_W0_wzorce_rachunek_reczny():
    assert T54["E_luk_J"] == pytest.approx(1000 * 0.1) and T54["Q_gaz_J"] == pytest.approx(0.5 * 100)
    assert T54["dp_T_Pa"] == pytest.approx(0.4 * 50 / 0.1) and T54["Fx_T_N"] == pytest.approx(200 * 0.2)
    assert T54["I_Ns"] == pytest.approx(0.5 * 40 * 0.1) and T54["p_abs_T_Pa"] == pytest.approx(100_200)
    t = WZ["T39"]
    assert (t["p_abs"], t["p_gauge"], t["p_rise"], t["dp_wall_S12"]) == (175e3, 75e3, 15e3, 10e3)
    assert t["Fx_N"] == {"G1": 2000.0, "G2": 2000.0, "G3": 2000.0, "G4": -2000.0}


def test_W1_wejscia_specyfikacja_wersje(k123_run):
    out, r = k123_run
    assert r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"])
    for k, v in r["wejscia_sha256"].items():
        assert shaf(ROOT / k) == v, k
    assert any("Version 2.22" in v for v in r["env"]["ccx"]) and r["env"]["numpy"] and r["env"]["scipy"] not in (None, "", "brak")
    assert r["rodzaj"] == "TECH" and r["wariant"] == "V3" and len(r["code_sha256"]) == 64


def test_W2_kopia_K06_1(k123_run):
    """Kopia = pochodzenie.json = pliki przebiegu K06.1 (bajtowo); brak przebiegu źródłowego = błąd testu, nie pominięcie."""
    poch = J(K061 / "pochodzenie.json")
    if not (ZRODLO_RUN / "results.json").is_file():
        pytest.fail(f"brak przebiegu źródłowego {ZRODLO_RUN}")
    assert len(poch["pliki"]) == 33
    for rel, s in poch["pliki"].items():
        assert shaf(K061 / rel) == s == shaf(ZRODLO_RUN / rel), rel


# ---------- P: para siatek wobec T37 ----------
@pytest.mark.parametrize("f", ["B", "R"])
def test_P_para_K06_1_FEA(k123_run, f):
    out, r = k123_run
    k43 = J(ROOT / "inputs/fixture_TECH/T43/case_REFBOX_CFD.json")
    mid = mesh_id_cfd(CASE, f"{k43['case_id']}:{k43['siatki'][0]['id']}")
    v = r["para"][f]
    assert v["status"] == "PRZYJETA" and not (v["bledy_eksportu_CFD"] or v["bledy_eksportu_FEA"] or v["bledy_pary"])
    p = J(out / f"para_{f}" / "para.json")
    assert v["mesh_id_CFD"] == mid and v["mesh_id_FEA"] == inp(INP[f])["mesh_id_tresci"]
    assert p["CFD"]["mesh_id"] == mid == r["mesh_id_seria"] and p["FEA"]["mesh_id"] == inp(INP[f])["mesh_id_tresci"] == inp(INP[f])["naglowek"]
    assert p["para"] == {"nazwa": "panel_x_max", "CFD": "panel_x_max", "FEA": "panel_x_max"} and p["rama"]["id"] == "REF-BOX"
    S, C, Pw = plat_cfd(CASE)
    assert len(S) == p["CFD"]["encja"]["n_scian"] == 196 and abs(np.linalg.norm(S, axis=1).sum() - 0.2) <= 1e-12
    assert np.all(S[:, 0] > 0) and np.max(np.abs(S[:, 1:])) <= 1e-15
    w = inp(INP[f])
    X = np.array([w["W"][n] for n in w["nset"]])
    bb = lambda Q: np.concatenate([Q.min(axis=0), Q.max(axis=0)])
    assert np.max(np.abs(bb(Pw) - bb(X))) <= 1e-6
    t37 = J(T37 / "przekazanie/para.json")
    assert t37["CFD"]["mesh_id"] != mid and r["para"]["T37"]["mesh_id_CFD"] == t37["CFD"]["mesh_id"]


# ---------- K1–K4: siły z kart wobec niezależnej całki CFD i wzoru ----------
@pytest.mark.parametrize("case", P)
def test_K1_K2_K3_K4_karty_wobec_CFD_i_wzoru(k123_run, case):
    out, r = k123_run
    d = out / case
    w = inp(INP[case[-1]])
    Fk, _ = z_kart(d, w["W"])
    t, F, A = F_cfd(J(d / "druga.json")["wartosc"])
    assert abs(A - 0.2) <= 1e-15 and J(d / "druga.json")["wartosc"] == T54["p_druga_Pa"]
    F_T, I_c = float(np.interp(0.1, t, F)), calka_okna(t, F, 0.0, 0.1)
    Fx_T, I_k = Fk[-1, 0], float(np.trapezoid(Fk[:, 0], G))
    assert abs(Fx_T - F_T) / F_T <= PR["K1_CFD"] and abs(Fx_T - T54["Fx_T_N"]) / T54["Fx_T_N"] <= PR["K1_wzor"], (Fx_T, F_T)
    assert abs(I_k - I_c) / I_c <= PR["K2_CFD"] and abs(I_k - T54["I_Ns"]) / T54["I_Ns"] <= PR["K2_wzor"], (I_k, I_c)
    assert np.max(np.abs(Fk[:, 1:])) <= PR["K3_N"]
    assert np.max(np.abs(Fk[:, 0] - np.interp(G, t, F))) / F_T <= PR["K4"]
    assert G[0] == 0.0 and G[-1] == pytest.approx(0.1, abs=1e-15) and G.size == 21


# ---------- K5: reakcje CCX ----------
@pytest.mark.parametrize("case", P)
def test_K5_reakcje_CCX(k123_run, case):
    out, r = k123_run
    d = out / case
    w, pod, ts, Fw, Mw, Fp, B = reakcje(d, case[-1])
    assert [b["t"] for b in B] == pytest.approx(G[1:].tolist(), abs=1e-9) and len(pod) == 36
    mx = np.max(np.linalg.norm(Fw, axis=1))
    Mx = np.max(np.linalg.norm(Mw, axis=1)) or 1.0
    Fr = [np.zeros(3)]
    for b in B:
        k = int(np.argmin(np.abs(ts - b["t"])))
        RF = sum(b["RF"].values())
        assert np.linalg.norm(RF + Fw[k]) <= PR["R1"] * mx, (b["t"], RF, Fw[k])
        M_RF = sum(np.cross(w["W"][n] - O, v) for n, v in b["RF"].items())
        assert np.linalg.norm(M_RF + Mw[k]) <= max(PR["R1"] * Mx, PR["R1"] * mx * 0.5), (b["t"], M_RF, Mw[k])
        Fr.append(-RF + Fp[k])
    Fr = np.array(Fr)
    tr = np.concatenate([[0.0], [b["t"] for b in B]])
    t, F, _ = F_cfd(J(d / "druga.json")["wartosc"])
    F_T, I_c = float(np.interp(0.1, t, F)), calka_okna(t, F, 0.0, 0.1)
    assert abs(Fr[-1, 0] - F_T) / F_T <= PR["K5"] and abs(np.trapezoid(Fr[:, 0], tr) - I_c) / I_c <= PR["K5"]
    assert np.max(np.abs(Fr[:, 1:])) <= PR["K3_N"]


# ---------- K6: łańcuch od mocy do siły w raporcie ----------
def test_K6_lancuch_w_raporcie(k123_run):
    out, r = k123_run
    L = r["lancuch"]
    for k in ("E_luk_J", "Q_gaz_J", "dp_T_Pa", "p_abs_T_Pa", "Fx_T_N", "I_Ns"):
        assert L[k] == pytest.approx(T54[k], rel=PR["K6"]), k
    zest = J(K061 / "results.json")["zestawienie"]
    dp = [z["wartosc"] for z in zest if z["wielkosc"] == "dp_Pa" and z["zrodlo"] == "CFD pole" and z["t_s"] == pytest.approx(0.1, abs=1e-12)]
    assert L["dp_CFD_K061_Pa"] == dp[0]
    t, F, _ = F_cfd(T54["p_druga_Pa"])
    assert L["F_CFD_T_N"] == pytest.approx(float(np.interp(0.1, t, F)), rel=PR["K6"])
    assert L["I_CFD_Ns"] == pytest.approx(calka_okna(t, F, 0.0, 0.1), rel=PR["K6"])
    Fk, _ = z_kart(out / "P_B", inp(INP["B"])["W"])
    assert L["Fx_T_tabela_N"] == pytest.approx(Fk[-1, 0], rel=PR["K6"])
    assert L["I_tabela_Ns"] == pytest.approx(float(np.trapezoid(Fk[:, 0], G)), rel=PR["K6"])
    w, pod, ts, Fw, Mw, Fp, B = reakcje(out / "P_B", "B")
    Fr = np.array([0.0] + [-sum(b["RF"].values())[0] + Fp[int(np.argmin(np.abs(ts - b["t"])))][0] for b in B])
    tr = np.concatenate([[0.0], [b["t"] for b in B]])
    assert L["Fx_T_reakcje_N"] == pytest.approx(Fr[-1], rel=PR["K6"])
    assert L["I_reakcje_Ns"] == pytest.approx(float(np.trapezoid(Fr, tr)), rel=PR["K6"])
    assert r["cfd"]["A_m2"] == 0.2 and r["cfd"]["n_wierszy"] == t.size
    assert r["cfd"]["Fx_T_N"] == L["F_CFD_T_N"] and r["cfd"]["I_Ns"] == L["I_CFD_Ns"]
    assert r["cfd"]["Fx_siatka_N"] == pytest.approx(np.interp(G, t, F).tolist(), rel=PR["K6"], abs=1e-12)
    for c in P:
        w = r["wyniki"][c]
        Fk, _ = z_kart(out / c, None)
        assert w["Fx_tabela_N"] == pytest.approx(Fk[:, 0].tolist(), rel=PR["K6"], abs=1e-12)
        assert w["Fx_T_tabela_N"] == pytest.approx(Fk[-1, 0], rel=PR["K6"]) and w["I_tabela_Ns"] == pytest.approx(float(np.trapezoid(Fk[:, 0], G)), rel=PR["K6"])
        assert abs(w["Fy_max_abs_N"] - np.max(np.abs(Fk[:, 1]))) <= 1e-12 and abs(w["Fz_max_abs_N"] - np.max(np.abs(Fk[:, 2]))) <= 1e-12
        _, _, ts_, _, _, Fp_, B_ = reakcje(out / c, c[-1])
        Frc = np.array([np.zeros(3)] + [-sum(b["RF"].values()) + Fp_[int(np.argmin(np.abs(ts_ - b["t"])))] for b in B_])
        assert w["Fx_reakcje_N"] == pytest.approx(Frc[:, 0].tolist(), rel=1e-9, abs=1e-12)
        assert w["Fyz_reakcje_max_abs_N"] == pytest.approx(float(np.max(np.abs(Frc[:, 1:]))), rel=1e-9, abs=1e-15)


# ---------- IM: indeks mapowania ----------
@pytest.mark.parametrize("case", P)
def test_IM_indeks_mapowania(k123_run, case):
    out, r = k123_run
    d = out / case
    L = (d / "indeks_mapowania.csv").read_text(encoding="utf-8").splitlines()
    meta = dict(l[2:].split("=", 1) for l in L if l.startswith("# ") and "=" in l)
    p = J(d / "para.json")
    assert meta["mesh_id_CFD"] == p["CFD"]["mesh_id"] and meta["mesh_id_FEA"] == p["FEA"]["mesh_id"]
    D = [l.split(",") for l in L if l and not l.startswith("#")][1:]
    S, _, _ = plat_cfd(CASE)
    s = np.zeros(len(S))
    for f, n, wv in D:
        s[int(f)] += float(wv)
    assert np.max(np.abs(s - 1.0)) <= PR["N"] * 10
    own = wlasciciele(CASE)
    pf = pole_p(CASE, "0.1", N_KOM)[own]
    Ff = (pf - J(d / "druga.json")["wartosc"])[:, None] * S
    Fn = {}
    for f, n, wv in D:
        Fn[int(n)] = Fn.get(int(n), np.zeros(3)) + float(wv) * Ff[int(f)]
    h = historia(d / "sily.csv")
    for n, v in Fn.items():
        tab = np.array([h[(n, k)][max(h[(n, k)])] for k in (1, 2, 3)])
        assert np.linalg.norm(tab - v) <= PR["U"] * np.linalg.norm(Ff.sum(axis=0)), n


# ---------- T39 w K12 ----------
G_ZNACZENIA = {"G1": (175e3, 75e3, 15e3, 10e3), "G2": (175e3, 75e3, 15e3, 10e3), "G3": (175e3, 75e3, 15e3, -10e3),
               "G4": (165e3, 165e3 - 100e3, 165e3 - 160e3, 165e3 - 175e3)}      # Katalog T39; G4: wartości K1 ↔ K2 zamienione


@pytest.mark.parametrize("g", list(G_ZNACZENIA))
def test_T39_znaczenia_cisnienia_i_obciazenie(k123_run, g):
    out, r = k123_run
    v = r["T39"][g]
    assert v["status"] == "PRZYJETY", v
    z = v["znaczenia"]
    for k, e in zip(("p_abs_Pa", "p_gauge_Pa", "p_rise_Pa", "dp_wall_Pa"), G_ZNACZENIA[g]):
        assert abs(z[k] - e) <= PR["T39_Pa"], (k, z[k], e)
    d = out / "T39" / g
    S, _, _ = plat_cfd(CASE)
    A = float(np.linalg.norm(S, axis=1).sum())
    cl = [l.split(",") for l in (d / "cload.inp").read_text(encoding="utf-8").splitlines() if l and not l.startswith("*")]
    Fx_karta = sum(float(c[2]) for c in cl if int(c[1]) == 1)
    Fx_tab = sum(float(c[4]) for c in sily(d / "sily.csv")["w"] if c[2] == "1")
    oczek = WZ["T39"]["Fx_A_Pa"][g]
    for F in (Fx_karta, Fx_tab):
        assert abs(F / A - oczek) <= PR["T39_Pa"], (F / A, oczek)
    alt = WZ["T39"]["alternatywy_Pa"]
    assert min(abs(abs(oczek) - a) for a in alt.values()) > 1000 * PR["T39_Pa"]
    dr, sc, po = J(d / "druga.json"), J(d / "sciana.json"), J(d / "pole.json")
    assert dr["typ"] == "absolutne" and "odniesienie" not in dr and po["region"] == "K1"
    assert {sc["plus"], sc["minus"]} == {"K1", "K2"} and dr["region"] == "K2"
    assert set(po["wartosci"]) == {G_ZNACZENIA[g][0]} and dr["wartosc"] == pytest.approx(G_ZNACZENIA[g][0] - oczek, abs=1e-9)
    if g == "G3":
        assert sc["plus"] == "K2" and sc["normalna"] == [-1.0, 0.0, 0.0]


def test_T39_brak_domyslnych_odniesien_w_kodzie():
    """0 domyślnych odniesień: brak stałych ciśnienia atmosferycznego w M10, M12, M13 i runnerze K12.3."""
    for f in ("mapowanie.py", "karty_ccx.py", "wyniki_cfd.py", "k12_3.py"):
        s = (ROOT / "arcflash" / f).read_text(encoding="utf-8")
        assert not re.search(r"(?<![\d.])(1e5|1\.0e5|100000(\.0)?|101325|1\.01325e5)(?![\d.])", s), f


# ---------- T: czas ----------
def test_T_czas_od_zaplonu(k123_run):
    out, r = k123_run
    tz = znacznik(CASE)
    assert r["znacznik_s"] == tz == 0.0
    s = J(out / "P_B" / "seria.json")
    assert s["czas"]["t_znacznik_s"] == tz and s["czas"]["jednostka"] == "s"
    own = wlasciciele(CASE)
    assert s["mesh_id"] == r["mesh_id_seria"] and s["typ"] == "absolutne" and s["jednostka"] == "Pa" and s["plat"] == "panel_x_max"
    for c in s["chwile"]:
        assert c["wartosci"] == pole_p(CASE, c["chwila"], N_KOM)[own].tolist(), c["chwila"]
        tt = 0.0 if c["chwila"] == "0" else czas_uniform(CASE, c["chwila"])
        assert c["t_zegar_s"] == pytest.approx(tt, abs=PR["T_s"]) and float(c["chwila"]) == pytest.approx(tt, abs=PR["T_s"])
    assert [c["t_zegar_s"] - tz for c in s["chwile"]] == pytest.approx(WZ["chwile_zrodla_s"], abs=PR["T_s"])
    assert r["siatka_s"] == pytest.approx(G.tolist(), abs=PR["T_s"])


# ---------- U: M10 na polu niejednorodnym ----------
def test_U_M10_sciany_pole_niejednorodne(tmp_path):
    from arcflash import mapowanie as M12
    from arcflash import wyniki_cfd as M10
    c = tmp_path / "case"
    for rel in ("constant/polyMesh", "0"):
        shutil.copytree(CASE / rel, c / rel)
    shutil.copytree(CASE / "0.1", c / "0.1")
    C = np.array(re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)", _foam(CASE / "0/C").split("internalField", 1)[1]), float)[:N_KOM]
    p = pole_p(CASE, "0.1", N_KOM) + 1000.0 * C[:, 1] + 3000.0 * C[:, 2]
    s = (CASE / "0.1/p").read_text(encoding="utf-8")
    i = s.index("internalField")
    j = s.index(";", i)
    blok = f"internalField   nonuniform List<scalar> \n{N_KOM}\n(\n" + "\n".join(repr(float(v)) for v in p) + "\n)\n"
    (c / "0.1/p").write_text(s[:i] + blok + s[j:], encoding="utf-8", newline="\n")
    own = wlasciciele(CASE)
    w = M10.wartosci_sciany(c, "0.1", "panel_x_max")
    assert np.max(np.abs(w["wartosci"] - p[own])) <= PR["U"] * 1e5 and np.ptp(p[own]) > 100
    se = M10.seria_scian(c, "panel_x_max", ["0", "0.1"], "X:Y:0", "CFD", 0.0, "gaz")
    assert se["chwile"][1]["wartosci"] == [float(v) for v in w["wartosci"]] and se["chwile"][1]["t_zegar_s"] == 0.1
    S, Cf, _ = plat_cfd(CASE)
    k43 = J(ROOT / "inputs/fixture_TECH/T43/case_REFBOX_CFD.json")
    mid = mesh_id_cfd(c, f"{k43['case_id']}:{k43['siatki'][0]['id']}")
    para = {**J(T37 / "przekazanie/para.json")}
    para["CFD"] = {"mesh_id": mid, "encja": {**para["CFD"]["encja"], "mesh_id": mid}}
    pole = {"mesh_id": mid, "plat": "panel_x_max", "region": "gaz", "typ": "absolutne", "jednostka": "Pa", "t_s": 0.1,
            "wartosci": se["chwile"][1]["wartosci"]}
    dr = {"region": "otoczenie_panelu", "wartosc": 100000.0, "jednostka": "Pa", "typ": "absolutne"}
    sc = {"plus": "gaz", "minus": "otoczenie_panelu", "normalna": [1.0, 0.0, 0.0]}
    wiersze, rap = M12.mapuj(c, INP["B"], para, pole, sc, dr, O)
    Ff = (p[own] - 100000.0)[:, None] * S
    Fw = np.zeros(3)
    for x in wiersze:
        Fw[x["dof"] - 1] += x["F"]
    assert _wzg(Fw, Ff.sum(axis=0)) <= PR["U"]
    Mw = np.array(rap["wezly"]["M_Nm"])
    assert _wzg(Mw, np.cross(Cf - O, Ff).sum(axis=0)) <= PR["U"] and np.linalg.norm(Mw) > 1e-3


# ---------- KI: kontrola impulsu M12 (uzupełnienie 1: zero numeryczne momentu) ----------
@pytest.mark.parametrize("case", P)
def test_KI_kontrola_impulsu_przeliczona(k123_run, case):
    out, r = k123_run
    rp = J(out / case / "raport.json")
    i = rp["impuls"]
    S, Cf, Pw = plat_cfd(CASE)
    L = float(np.linalg.norm(np.ptp(Pw, axis=0)))
    skala = max(np.linalg.norm(i["zr_M_Nms"]), 1e-6 * np.linalg.norm(i["zr_F_Ns"]) * L)
    assert i["skala_M_Nms"] == pytest.approx(skala, rel=1e-12)
    assert i["wzgl_M"] == pytest.approx(np.linalg.norm(np.subtract(i["FEA_M_Nms"], i["zr_M_Nms"])) / skala, rel=1e-9, abs=1e-18)
    assert i["wzgl_F"] <= 0.01 and i["wzgl_M"] <= 0.01


def test_KI_pole_dokladnie_jednorodne_bez_falszywej_odmowy():
    """Pole dokładnie jednorodne: moment wobec środka panelu = szum zaokrągleń (~1e-14); kontrola impulsu M nie może go
    porównywać względnie do samego szumu (fałszywe E_IMPULS — próba mutacji Z4 przed odbiorem)."""
    from arcflash import mapowanie as M12
    k43 = J(ROOT / "inputs/fixture_TECH/T43/case_REFBOX_CFD.json")
    mid = mesh_id_cfd(CASE, f"{k43['case_id']}:{k43['siatki'][0]['id']}")
    S, _, _ = plat_cfd(CASE)
    para = {**J(T37 / "przekazanie/para.json")}
    para["CFD"] = {"mesh_id": mid, "encja": {**para["CFD"]["encja"], "mesh_id": mid}}
    seria = {"mesh_id": mid, "plat": "panel_x_max", "region": "gaz", "typ": "absolutne", "jednostka": "Pa",
             "czas": {"zegar": "CFD", "jednostka": "s", "t_znacznik_s": 0.0},
             "chwile": [{"t_zegar_s": 0.01 * k, "wartosci": [100000.0 + 20.0 * k] * len(S)} for k in range(11)]}
    dr = {"region": "otoczenie_panelu", "wartosc": 100000.0, "jednostka": "Pa", "typ": "absolutne"}
    sc = {"plus": "gaz", "minus": "otoczenie_panelu", "normalna": [1.0, 0.0, 0.0]}
    w, rap = M12.mapuj_historie(CASE, INP["B"], para, seria, sc, dr, O, G.tolist(), 0.01)
    assert rap["impuls"]["FEA_F_Ns"][0] == pytest.approx(2.0, rel=1e-12) and rap["impuls"]["wzgl_M"] <= 1e-6


# ---------- N: dwie siatki FEA ----------
def test_N_dwie_siatki_FEA(k123_run):
    out, r = k123_run
    hb, hr = historia(out / "P_B/sily.csv"), historia(out / "P_R/sily.csv")
    wb, wr = inp(INP["B"]), inp(INP["R"])
    kb = {tuple(np.round(wb["W"][n], 9)): n for n in wb["nset"]}
    for n in wr["nset"]:
        m = kb[tuple(np.round(wr["W"][n], 9))]
        for k in (1, 2, 3):
            a, b = hr[(n, k)], hb[(m, k)]
            assert max(abs(a[t] - b[t]) for t in a) <= PR["N"] * T54["Fx_T_N"], (n, m, k)
    Bb, Br = dat(out / "P_B" / f"{JOB}.dat"), dat(out / "P_R" / f"{JOB}.dat")
    for x, y in zip(Bb, Br):
        assert np.linalg.norm(sum(x["RF"].values()) - sum(y["RF"].values())) <= PR["N_RF"] * T54["Fx_T_N"]


# ---------- I: karty = tabela ----------
@pytest.mark.parametrize("case", P)
def test_I_karty_rowne_tabeli(k123_run, case):
    out, r = k123_run
    d = out / case
    _, k = z_kart(d, None)
    h = historia(d / "sily.csv")
    assert len(k["cload"]) == len(h) == 3 * len(inp(INP[case[-1]])["nset"])
    for n, dof, skala, a in k["cload"]:
        assert skala == 1.0 and a == f"F{n}_{dof}" and k["amp"][a]["tt"] == "TOTALTIME"
        assert [y for _, y in k["amp"][a]["p"]] == [h[(n, dof)][t] for t in sorted(h[(n, dof)])]
    assert k["nag"]["obciazenie_amp.inp"]["mesh_id"] == J(d / "para.json")["FEA"]["mesh_id"]


# ---------- R: odtworzenie ----------
@pytest.mark.parametrize("case", ["P_B", "T39/G1"])
def test_R_odtworzenie_z_wejsc(k123_run, case, tmp_path):
    from arcflash.k12_3 import wywolaj
    out, r = k123_run
    pliki = ("sily.csv", "obciazenie_amp.inp", "obciazenie_cload.inp", f"{JOB}.inp") if case == "P_B" else ("sily.csv", "cload.inp")
    shutil.copytree(out / case, tmp_path / case, ignore=shutil.ignore_patterns(*pliki, "raport.json", "reakcje.json", f"{JOB}.*",
                                                                                "fea.inp", "indeks_mapowania.csv"))
    v = wywolaj(J(out / case / "wywolanie.json"), tmp_path)
    assert v["status"] == "PRZYJETY", v
    for f in pliki:
        assert (tmp_path / case / f).read_bytes() == (out / case / f).read_bytes(), f


# ---------- X ----------
@pytest.mark.parametrize("x", list(WZ["X_kody"]))
def test_X_odmowa(k123_run, x, tmp_path):
    from arcflash.k12_3 import wywolaj
    out, r = k123_run
    v = r["bledne"][x]
    assert v["status"] == "ODMOWA" and v["kody"] == WZ["X_kody"][x] and v["warstwa"] == WZ["X_warstwa"][x], v
    assert v["pliki_wyjscia"] == []
    shutil.copytree(out / "bledne" / x, tmp_path / "bledne" / x, ignore=shutil.ignore_patterns("mapa_*.json"))
    if v["warstwa"] == "M13":                          # tylko X2b czyta wyjście P_B; przypadki M12/M04 go nie potrzebują
        (tmp_path / "P_B").mkdir()
        shutil.copyfile(out / "P_B" / "sily.csv", tmp_path / "P_B" / "sily.csv")
    v2 = wywolaj(J(out / "bledne" / x / "wywolanie.json"), tmp_path)
    assert v2["status"] == "ODMOWA" and v2["kody"] == WZ["X_kody"][x], v2
    wyj = ("para.json",) if v["warstwa"] == "M04" else ("sily.csv", "obciazenie_amp.inp", "obciazenie_cload.inp", f"{JOB}.dat")
    assert not any((tmp_path / "bledne" / x / f).exists() for f in wyj)


def test_X1b_zamiana_strony_po_M12_bez_PASS(k123_run, tmp_path):
    """Tabela z odwróconym znakiem: M13 i CCX przyjmują (formalnie poprawne), K1 z kart: Fₓ(0,1) = −F_CFD → FAIL."""
    from arcflash.k12_3 import wywolaj
    out, r = k123_run
    v = r["bledne"]["X1b"]
    assert v["status"] == "PRZYJETY" and v["ccx_status"] == "OK", v
    shutil.copytree(out / "bledne/X1b", tmp_path / "bledne/X1b", ignore=shutil.ignore_patterns(f"{JOB}.*", "obciazenie_*", "reakcje.json", "fea.inp"))
    assert wywolaj(J(out / "bledne/X1b/wywolanie.json"), tmp_path)["status"] == "PRZYJETY"
    t, F, _ = F_cfd(T54["p_druga_Pa"])
    F_T = float(np.interp(0.1, t, F))
    for base in (out, tmp_path):
        Fk, _ = z_kart(base / "bledne/X1b", None)
        assert Fk[-1, 0] < 0 and abs(Fk[-1, 0] - F_T) / F_T > 100 * PR["K1_CFD"], Fk[-1, 0]
        B = dat(base / "bledne/X1b" / f"{JOB}.dat")
        assert sum(B[-1]["RF"].values())[0] > 0            # reakcja ma przeciwny zwrot niż dla P_B


def test_X_wejscia_usterek(k123_run):
    out, r = k123_run
    sc, s1 = J(out / "P_B/sciana.json"), J(out / "bledne/X1a/sciana.json")
    assert (s1["plus"], s1["minus"]) == (sc["minus"], sc["plus"]) and s1["normalna"] == sc["normalna"]
    assert J(out / "bledne/X2a/wywolanie.json")["inp"].endswith("FEA_R.inp") and J(out / "bledne/X2a/para.json") == J(out / "P_B/para.json")
    assert J(out / "bledne/X2b/wywolanie.json")["inp"].endswith("FEA_R.inp")
    assert (out / "bledne/X2b/sily_wejscie.csv").read_bytes() == (out / "P_B/sily.csv").read_bytes()
    assert J(out / "bledne/X2c/para.json") == J(T37 / "przekazanie/para.json")
    assert J(out / "bledne/X2c/seria.json") == J(out / "P_B/seria.json")
    assert J(out / "bledne/X2d/wywolanie.json")["plat_cfd"] == "sciany"
    d0 = J(out / "P_B/druga.json")
    assert "typ" not in J(out / "bledne/X3a/druga.json") and J(out / "bledne/X3a/druga.json")["wartosc"] == d0["wartosc"]
    assert J(out / "bledne/X3b/druga.json")["typ"] == "wzgledem_otoczenia" and "odniesienie" not in J(out / "bledne/X3b/druga.json")
    assert J(out / "bledne/X3c/druga.json")["odniesienie"] == "ATM"
    assert "region" not in J(out / "bledne/X3d/druga.json")
    h1, hb = historia(out / "bledne/X1b/sily_wejscie.csv"), historia(out / "P_B/sily.csv")
    assert all(h1[k][t] == -hb[k][t] for k in hb for t in hb[k])


def test_obraz(k123_run):
    out, r = k123_run
    p = out / "K12_3_przebieg.png"
    assert p.is_file() and p.stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()

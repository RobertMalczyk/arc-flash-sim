"""K06.7 — T07 (+T16, T47): CFD zbiornika Li E1 zasilany mocą z K03.4. Kryteria: raporty/K06_7_specyfikacja.md (K1–K13, X1–X6, T1–T5).
Odczyt niezależny: test czyta ORYGINAŁ P(t) z przebiegu K03.4, V z results.json K01 i 0D z K04.4 (SHA wobec stałych spec.), sam liczy
∫P dt (trapezy, math.fsum), wzorzec Δp_wz = (γ−1)·kₚ·∫P dt/V, ΔT_wz = Δp_wz·T₀/p₀, własnym parserem czyta pola p, T, ρ, objętości
komórek, strefę, fvOptions, serie funkcji solvera i plik probes. Ściany i właścicieli z polyMesh czyta przez arcflash.encje (K05.3),
nie przez badany kod k06_7. Testy wywołują też badany kod na danych z dysku (mutacje kodu na zapisanym przebiegu).
Stałe γ, R, p₀, T₀, kₚ, p_otoczenia, D, L, położenia sond — ze spec. §3, nie z results ani karty. Brak źródła → pytest.fail."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K06_7_specyfikacja.md"
CARD_REL = "inputs/przypadki/LI-CYL-CFD-E1/case.json"
CARD0D_REL, CARD0D_SHA = "inputs/przypadki/LI-CYL-0D-E1/case.json", "e8db35fb243c490cd214eaa0d26401d09f127cef0d4e489ddf8127d4b9b36032"
K034 = "runs/K03.4-20261211T131144-877b81b9"
K044 = "runs/K04.4-20261211T141305-728d7fed"
K01 = "runs/K01-20261206T183942-d21c9731"
P_CSV, P_CSV_SHA = f"{K034}/wejscie_P5/P_LI-E1.csv", "568a91696a182ed3c836f5d0cbd86562203743068dfc1c778915b62f0c4feb74"
P_JSON, P_JSON_SHA = f"{K034}/wejscie_P5/P_LI-E1.json", "34eccc592496f38a8d35dd4b7cab7d7fdee3d348448fd529132de8c5b7541fce"
K01_RES, K01_SHA = f"{K01}/results.json", "988a9d6b68c0e5bccdd61115e0466bd2b02b58d236cb914a8ec7d37f4bdb1806"
CIS0D, CIS0D_SHA = f"{K044}/0D/cisnienia.csv", "03a8c0751ceff706765752d353cf802204c1778d1cde582fab0b53c9acf3b7f2"
SER0D, SER0D_SHA = f"{K044}/0D/serie_gaz.csv", "9b0f7f03a7b420300b68c1db9eb00e85be1282b6159985fde144c922cfd2d0d0"
LICYL, LICYL_SHA = "inputs/startowe/models/LI-CYL/case.json", "cbc313aa114e564cb8dcbbd6fb29e30fffb11719bdb9fce3f121c07e67ee78de"
LI2017, LI2017_SHA = "zrodla/karty_prob/LI2017.json", "6c78e0a9374c2aadd00a41a0a055ce0a5760b75699f14d78c533173918c981fe"
# spec. §3, §5 (karta 0D K04.4: założenia z etykietą; start M01)
GAMMA, R, P0, T0, KP, P_OT = 1.4, 287.0, 101325.0, 293.15, 0.5, 101325.0
D_M, L_M = 0.7, 0.8
DT, ZAPIS, N_KROKOW, T_K, N_REK = 1e-5, 200, 6628, 0.06628, 6629
H, A_STREFY, SRODEK = 0.04, 0.27, (0.4, 0.0, 0.0)
BOKI, T_MAX_REG = (0.10, 0.20, 0.25, 0.27, 0.30), 2000.0
RU_SOLVERA = 1e3 * 6.0221417930e+23 * 1.38065e-23
SONDY = {"S1": ((0.8, 0.0, 0.03), "denko_B"), "S2": ((0.8, 0.0, 0.33), "denko_B"), "S3": ((0.4, 0.0, 0.35), "plaszcz"),
         "S4": ((0.6, 0.0, 0.35), "plaszcz"), "S5": ((0.4, -0.35, 0.0), "plaszcz"), "S6": ((0.4, 0.35, 0.0), "plaszcz")}
SCIANY = {"denko_A": ("x", 0.0, (-1.0, 0.0, 0.0)), "denko_B": ("x", 0.8, (1.0, 0.0, 0.0))}
LIMIT, LIMIT_V, LIMIT_A, LIMIT_M, LIMIT_T16, LIMIT_T47 = 0.02, 0.01, 0.01, 0.005, 0.01, 1.0
TOL_POZ, TOL_T, TOL_STR, TOL_SER = 1e-9, 1e-9, 1e-9, 1e-9
ETYK = "publikacja nie podaje"


def shaf(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def csv_kol(p):
    L = [ln for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if L[0].startswith("#"):
        L = L[1:]
    head = L[0].split(",")
    d = np.array([[float(x) for x in ln.split(",")] for ln in L[1:]])
    return {h: d[:, i] for i, h in enumerate(head)}


def cum_trapz(t, y):
    out, parts = [0.0], []
    for k in range(len(t) - 1):
        parts.append(0.5 * (y[k] + y[k + 1]) * (t[k + 1] - t[k]))
        out.append(math.fsum(parts))
    return np.array(out)


def pole(path, n):
    """Własny odczyt internalField (uniform albo nonuniform List<scalar>)."""
    s = Path(path).read_text(encoding="utf-8", errors="replace")
    i = s.index("internalField")
    m = re.match(r"internalField\s+uniform\s+([^;\s]+)\s*;", s[i:])
    if m:
        return np.full(n, float(m.group(1)))
    m = re.match(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", s[i:])
    assert m and int(m.group(1)) == n, path
    j = i + m.end()
    v = np.array(s[j:s.index(")", j)].split(), float)
    assert v.size == n, path
    return v


def strefa_kom(case, nazwa):
    s = (Path(case) / "constant/polyMesh/cellZones").read_text(encoding="utf-8")
    m = re.search(rf"\b{nazwa}\s*\{{[^{{}}]*?cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", s, re.S)
    v = np.array(m.group(2).split(), dtype=np.int64)
    assert v.size == int(m.group(1))
    return v


def seria_dat(path):
    nag, w = None, []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            k = ln.lstrip("#").split()
            if k and k[0] == "Time":
                nag = k
        elif ln.strip():
            w.append([float(x) for x in ln.split()])
    a = np.array(w)
    return {k: a[:, i] for i, k in enumerate(nag)}


def probes_p(path):
    poz, rows = [], []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"#\s*Probe\s+\d+\s*\(([^)]*)\)", ln)
        if m:
            poz.append([float(x) for x in m.group(1).split()])
        elif ln.strip() and not ln.startswith("#"):
            rows.append([float(x) for x in ln.split()])
    a = np.array(rows)
    return np.array(poz), a[:, 0], a[:, 1:]


def zamrozone() -> dict:
    sha = {}
    for ln in (ROOT / "rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e.get("zadanie") == "K06.7" and "sha256" in e:
                sha.update(e["sha256"])
    return sha


def index_status(run_id):
    st = None
    for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e["run_id"] == run_id:
                st = e["status"]
    return st


# ---------- fikstury ----------
@pytest.fixture(scope="module")
def run(k067_run):
    out, r = k067_run
    assert r.get("blad") is None, r.get("blad")
    return out, r


@pytest.fixture(scope="module")
def wz():
    for rel in (P_CSV, K01_RES, CIS0D, SER0D, LICYL, CARD0D_REL):
        if not (ROOT / rel).is_file():
            pytest.fail(f"brak pliku źródłowego {rel}")
    assert shaf(ROOT / P_CSV) == P_CSV_SHA and shaf(ROOT / K01_RES) == K01_SHA and shaf(ROOT / CIS0D) == CIS0D_SHA
    s = csv_kol(ROOT / P_CSV)
    t, P = s["t_lok_s"], s["P_W"]
    E = cum_trapz(t, P)
    V = json.loads((ROOT / K01_RES).read_text(encoding="utf-8"))["readback_A_step"]["V_m3"]
    c0 = csv_kol(ROOT / CIS0D)
    assert np.array_equal(c0["t_s"], t)
    return {"t": t, "P": P, "E": E, "V": V, "dp": (GAMMA - 1) * KP * E / V, "c0": c0}


@pytest.fixture(scope="module")
def cfdd(run):
    """Własne odczyty przypadku: V komórek, strefa, chwile zapisu, p̄, T̄ₘ, m z pól, serie srednie/masa."""
    out, _ = run
    case = out / "cfd" / "case"
    if not (case / "0" / "V").is_file():
        pytest.fail(f"brak przypadku CFD {case}")
    Vtxt = (case / "0" / "V").read_text(encoding="utf-8")
    n = int(re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)", Vtxt).group(1))
    V = pole(case / "0" / "V", n)
    chw = sorted([d.name for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.e\-]+", d.name) and float(d.name) > 0], key=float)
    sr = {}
    for c in chw:
        p, T, rho = (pole(case / c / f, n) for f in ("p", "T", "rho"))
        m = float(np.sum(rho * V))
        sr[c] = {"t": float(c), "p_sr": float(np.sum(p * V) / np.sum(V)), "T_m": float(np.sum(rho * T * V) / m), "m": m, "p": p}
    return {"case": case, "n": n, "V": V, "V_h": float(np.sum(V)), "chw": chw, "sr": sr,
            "srednie": seria_dat(case / "postProcessing/srednie/0/volFieldValue.dat"),
            "masa": seria_dat(case / "postProcessing/masa/0/volFieldValue.dat")}


def _R_s(case):
    s = (Path(case) / "constant/thermophysicalProperties").read_text(encoding="utf-8")
    return RU_SOLVERA / float(re.search(r"molWeight\s+([^;\s]+)\s*;", s).group(1))


def _wiersz(t_ser, t):
    k = int(np.argmin(np.abs(t_ser - t)))
    assert abs(t_ser[k] - t) <= TOL_T, (t, t_ser[k])
    return k


# ---------- testy ----------
def test_W_spec_srodowisko_obraz(run):
    out, r = run
    zam = zamrozone()
    assert r["spec"]["sha256"] == shaf(ROOT / SPEC_REL) == zam[SPEC_REL], "spec. inna niż zarejestrowana przed przebiegiem"
    assert shaf(out / "wejscia/case_CFD.json") == zam[CARD_REL], "karta CFD inna niż zarejestrowana"
    for k in ("python", "numpy", "gmsh", "matplotlib", "openfoam"):
        assert r["env"].get(k), k
    assert "v2312" in r["env"]["openfoam"]
    assert r["audyt_otwarc"]["pod_tests"] == [] and r["audyt_otwarc"]["oracle"] == [] and r["kontrole"]["K13"]["status"] == "PASS"
    assert not any(p.startswith("tests/") or "technical-oracles" in p for p in r["audyt_otwarc"]["pliki"])
    assert r["status"] == "PASS" and all(r["kontrole"][f"K{i}"]["status"] == "PASS" for i in range(1, 14))
    assert not (out / "wykres_blad.txt").exists()
    from PIL import Image
    im = Image.open(out / "K06_7_cfd.png")
    assert im.size[0] >= 1500 and im.size[1] >= 900
    for o in ("O1_T_V", "O2_T", "O3_rozbicie", "O4_sondy"):
        assert o in r["obserwacje"], o


def test_K1_wejscia(run):
    out, r = run
    w = out / "wejscia"
    pary = {"P_LI-E1.csv": (P_CSV, P_CSV_SHA), "P_LI-E1.json": (P_JSON, P_JSON_SHA), "K01_results.json": (K01_RES, K01_SHA),
            "cisnienia.csv": (CIS0D, CIS0D_SHA), "serie_gaz.csv": (SER0D, SER0D_SHA), "LI-CYL_case.json": (LICYL, LICYL_SHA),
            "LI2017.json": (LI2017, LI2017_SHA), "case_0D.json": (CARD0D_REL, CARD0D_SHA), "case_CFD.json": (CARD_REL, None)}
    for kop, (rel, sha) in pary.items():
        if not (ROOT / rel).is_file():
            pytest.fail(f"brak pliku źródłowego {rel}")
        assert shaf(w / kop) == shaf(ROOT / rel), kop
        assert r["wejscia_sha256"][rel] == r["wejscia_sha256_po"][rel] == shaf(ROOT / rel), rel
        if sha:
            assert shaf(ROOT / rel) == sha, rel
    kc = json.loads((w / "case_CFD.json").read_text(encoding="utf-8"))
    assert kc["karta_0D"]["plik"] == CARD0D_REL and kc["karta_0D"]["sha256"] == CARD0D_SHA
    assert index_status("K03.4-20261211T131144-877b81b9") == "ODEBRANY" and index_status("K04.4-20261211T141305-728d7fed") == "ODEBRANY"
    assert index_status("K01-20261206T183942-d21c9731") == "ODEBRANY_TECH"
    assert r["kontrole"]["K1"]["status"] == "PASS"


def test_K2_karta(run, wz):
    out, r = run
    from arcflash import k06_7
    kc = json.loads((out / "wejscia/case_CFD.json").read_text(encoding="utf-8"))
    txt = json.dumps(kc)
    for k in ('"gamma"', '"kp"', '"initial_p_abs_Pa"', '"V_m3"', '"diameter_m"', '"length_m"'):
        assert k not in txt, f"karta CFD powtarza dane 0D: {k}"
    st = kc["strefa"]
    assert st["bok_m"] == A_STREFY and tuple(st["srodek_m"]) == SRODEK and st["pochodzenie"]["rozmiar"]["etykieta"] == ETYK
    assert tuple(st["pochodzenie"]["rozmiar"]["boki_m"]) == BOKI and st["pochodzenie"]["rozmiar"]["T_max_K"] == T_MAX_REG
    lista = {s["sensor_id"]: s for s in kc["sondy"]["lista"]}
    assert set(lista) == set(SONDY) and kc["sondy"]["etykieta"]
    for sid, (xyz, sc) in SONDY.items():
        assert tuple(lista[sid]["slad_m"]) == xyz and lista[sid]["sciana"] == sc and lista[sid]["pochodzenie"], sid
        r_ = math.hypot(xyz[1], xyz[2])
        assert (sc == "plaszcz" and abs(r_ - D_M / 2) < 1e-12 and 0 < xyz[0] < L_M) or (sc == "denko_B" and xyz[0] == L_M and r_ < D_M / 2)
    # strefa w walcu (narożniki)
    a = A_STREFY / 2
    for i in range(8):
        c = [SRODEK[k] + (a if (i >> k) & 1 else -a) for k in range(3)]
        assert 0 <= c[0] <= L_M and math.hypot(c[1], c[2]) <= D_M / 2
    # reguła rozmiaru strefy: szacunek T strefy jednorodnej (własny) i badany kod
    t, Q, p = wz["t"], KP * wz["P"], wz["c0"]["p_abs_Pa"]
    f = Q / p
    I = cum_trapz(t, f)
    K2 = r["kontrole"]["K2"]
    Tmax = {}
    for b in BOKI:
        with np.errstate(over="ignore"):
            T = T0 * (p / P0) ** ((GAMMA - 1) / GAMMA) * np.exp((GAMMA - 1) / (GAMMA * b ** 3) * I)
        Tk = k06_7.szacunek_T_strefy(t, Q, p, b ** 3, T0, P0, GAMMA)
        Tmax[b] = float(np.max(T))
        if np.isfinite(Tmax[b]):
            assert abs(float(np.max(Tk)) / Tmax[b] - 1) <= 1e-9, b
            assert abs(K2["szacunek_T_strefy"][f"{b:g}"]["T_max_K"] / Tmax[b] - 1) <= 1e-9, b
    assert min(b for b in BOKI if Tmax[b] <= T_MAX_REG) == A_STREFY == K2["bok_z_reguly_m"]
    assert abs(Tmax[A_STREFY] - 1701.52) < 0.01
    assert K2["status"] == "PASS"


def test_K3_siatka(run, cfdd):
    out, r = run
    K3 = r["kontrole"]["K3"]
    V_an = math.pi * (D_M / 2) ** 2 * L_M
    assert abs(cfdd["V_h"] / V_an - 1) <= LIMIT_V
    assert abs(K3["V_odczyty_m3"]["suma_komorek"] / cfdd["V_h"] - 1) <= 1e-12
    for k, v in K3["V_odczyty_m3"].items():
        assert v is not None and abs(v / V_an - 1) <= LIMIT_V, k
    A_an = {"denko_A": math.pi * (D_M / 2) ** 2, "denko_B": math.pi * (D_M / 2) ** 2, "plaszcz": math.pi * D_M * L_M}
    for nm, a in A_an.items():
        pl = K3["pola"][nm]
        assert abs(pl["analityczne_m2"] / a - 1) <= 1e-12 and abs(pl["parser_m2"] / a - 1) <= LIMIT_A, nm
        assert abs(pl["patchIntegrate_m2"] / a - 1) <= LIMIT_A, nm
        o = K3["orientacja"][nm]
        assert o["n_scian"] > 0 and o["n_zgodnych"] == o["n_scian"], nm
    kom = strefa_kom(cfdd["case"], "strefa_luku")
    Vz = float(np.sum(cfdd["V"][kom]))
    assert abs(Vz / A_STREFY ** 3 - 1) <= TOL_STR and abs(K3["strefa"]["V_m3"] / Vz - 1) <= 1e-12
    assert K3["checkMesh"]["mesh_ok"] and K3["pokrycie"]["komorki_bez_strefy"] == 0
    assert r["wynik"]["n_komorek"] == cfdd["n"] and abs(r["wynik"]["V_siatki_m3"] / cfdd["V_h"] - 1) <= 1e-12
    assert K3["status"] == "PASS"


def test_K4_zrodlo_okno(run, wz, cfdd):
    out, r = run
    from arcflash import k06_7
    case = cfdd["case"]
    s = (case / "constant/fvOptions").read_text(encoding="utf-8")
    g = lambda k: float(re.search(rf"\b{k}\s+([^;\s]+)\s*;", s).group(1))
    assert abs(g("timeStart")) <= 1e-12 and abs(g("duration") - (T_K + 0.5 * DT)) <= 1e-12
    assert re.search(r"cellZone\s+strefa_luku\s*;", s) and re.search(r"volumeMode\s+specific\s*;", s)
    tab = np.array(re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s*\)", s[s.index("table"):]), float)
    assert tab.shape == (N_REK, 2) and np.allclose(tab[:, 0], wz["t"], rtol=0, atol=1e-15) and tab[-1, 0] == T_K
    Vz = float(np.sum(cfdd["V"][strefa_kom(case, "strefa_luku")]))
    assert np.max(np.abs(tab[:, 1] * Vz - KP * wz["P"])) <= 1e-9 * np.max(np.abs(KP * wz["P"]))
    log = (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    assert len(re.findall(r"^Time = ", log, re.M)) == N_KROKOW and re.search(r"^End\s*$", log, re.M)
    assert re.search(r"^endTime\s+0\.06628;", (case / "system/controlDict").read_text(encoding="utf-8"), re.M)
    assert abs(cfdd["srednie"]["Time"][-1] - T_K) <= TOL_T
    assert abs(_R_s(case) / R - 1) <= 1e-9
    ok = k06_7.okno_zrodla(case / "constant/fvOptions", T_K, DT)
    assert ok["ok"] and ok["n_wezlow"] == N_REK
    K4 = r["kontrole"]["K4"]
    assert K4["suma_zrodla"]["e_P"] <= 0.005 and K4["suma_zrodla"]["e_E"] <= 0.005 and K4["n_krokow"] == N_KROKOW
    assert K4["status"] == "PASS"


def _chwile(cfdd):
    return [cfdd["sr"][c]["t"] for c in cfdd["chw"]] + [T_K]


def test_K5_T07_dp(run, wz, cfdd):
    out, r = run
    from arcflash import k06_7
    chw = cfdd["chw"]
    assert len(chw) == N_KROKOW // ZAPIS and abs(float(chw[0]) - ZAPIS * DT) <= 1e-12
    t_ch = _chwile(cfdd)
    ss = cfdd["srednie"]
    dp_cfd = [cfdd["sr"][c]["p_sr"] - P0 for c in chw] + [float(ss["volAverage(p)"][_wiersz(ss["Time"], T_K)]) - P0]
    rows = r["wynik"]["zestawienie"]
    assert len(rows) == len(t_ch)
    for j, t in enumerate(t_ch):
        k = int(np.argmin(np.abs(wz["t"] - t)))
        assert abs(wz["t"][k] - t) <= TOL_T
        e = abs(dp_cfd[j] - wz["dp"][k]) / wz["dp"][k]
        assert e <= LIMIT, (t, e)
        assert abs(rows[j]["dp_Pa"] - dp_cfd[j]) <= 1e-12 * P0 and abs(rows[j]["dp_wz_Pa"] / wz["dp"][k] - 1) <= 1e-12, t
        if j < len(chw):
            ps = float(ss["volAverage(p)"][_wiersz(ss["Time"], t)])
            assert abs(ps / cfdd["sr"][chw[j]]["p_sr"] - 1) <= TOL_SER, t
    sp = k06_7.srednie_pol(cfdd["case"], chw[:3] + chw[-2:], cfdd["n"], cfdd["V"])
    for c, v in sp.items():
        assert abs(v["p_sr_Pa"] / cfdd["sr"][c]["p_sr"] - 1) <= 1e-13, c
    w = k06_7.wzorzec(wz["t"], wz["P"], KP, GAMMA, wz["V"], T0, P0, t_ch)
    idx = [int(np.argmin(np.abs(wz["t"] - t))) for t in t_ch]
    assert np.max(np.abs(w["dp_Pa"] / wz["dp"][idx] - 1)) <= 1e-12
    K5 = r["kontrole"]["K5"]
    assert abs(K5["max_e_wz"] - max(abs(a - wz["dp"][i]) / wz["dp"][i] for a, i in zip(dp_cfd, idx))) <= 1e-12
    assert K5["status"] == "PASS"


def test_K6_CFD_a_0D(run, wz, cfdd):
    out, r = run
    c0 = wz["c0"]
    rows = r["wynik"]["zestawienie"]
    for j, t in enumerate(_chwile(cfdd)):
        k = int(np.argmin(np.abs(c0["t_s"] - t)))
        assert abs(c0["t_s"][k] - t) <= TOL_T
        e = abs(rows[j]["dp_Pa"] - c0["p_rise_Pa"][k]) / c0["p_rise_Pa"][k]
        assert e <= LIMIT and abs(rows[j]["dp_0D_Pa"] - c0["p_rise_Pa"][k]) <= 1e-9 and abs(rows[j]["e_0D"] - e) <= 1e-12, t
    assert r["kontrole"]["K6"]["status"] == "PASS"


def test_K7_T07_dT_masowa(run, wz, cfdd):
    out, r = run
    from arcflash import k06_7
    chw = cfdd["chw"]
    rows = r["wynik"]["zestawienie"]
    R_s = _R_s(cfdd["case"])
    ss, sm = cfdd["srednie"], cfdd["masa"]
    kk = _wiersz(ss["Time"], T_K)
    T_k = float(ss["volAverage(p)"][kk]) * cfdd["V_h"] / (R_s * float(sm["volIntegrate(rho)"][_wiersz(sm["Time"], T_K)]))
    dT = [cfdd["sr"][c]["T_m"] - T0 for c in chw] + [T_k - T0]
    for j, t in enumerate(_chwile(cfdd)):
        k = int(np.argmin(np.abs(wz["t"] - t)))
        dT_wz = wz["dp"][k] * T0 / P0
        assert abs(dT[j] - dT_wz) / dT_wz <= LIMIT, t
        assert abs(rows[j]["dT_m_K"] - dT[j]) <= 1e-9 and abs(rows[j]["dT_wz_K"] / dT_wz - 1) <= 1e-12, t
    sp = k06_7.srednie_pol(cfdd["case"], chw[-2:], cfdd["n"], cfdd["V"])
    for c, v in sp.items():
        assert abs(v["T_m_K"] / cfdd["sr"][c]["T_m"] - 1) <= 1e-13, c
    assert r["kontrole"]["K7"]["status"] == "PASS"


def test_K8_masa(run, cfdd):
    out, r = run
    m0 = P0 * cfdd["V_h"] / (_R_s(cfdd["case"]) * T0)
    m = cfdd["masa"]["volIntegrate(rho)"]
    assert m.size == N_KROKOW and np.max(np.abs(m / m0 - 1)) <= LIMIT_M
    assert all(abs(v["m"] / m0 - 1) <= LIMIT_M for v in cfdd["sr"].values())
    K8 = r["kontrole"]["K8"]
    assert abs(K8["m0_kg"] / m0 - 1) <= 1e-12 and abs(K8["max_e_seria"] - float(np.max(np.abs(m / m0 - 1)))) <= 1e-12
    assert K8["status"] == "PASS"


@pytest.fixture(scope="module")
def sondy_csv(run):
    out, _ = run
    import csv
    with open(out / "sondy.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def test_K9_T16_sondy(run, cfdd, sondy_csv):
    out, r = run
    from arcflash import encje, k06_7
    case = cfdd["case"]
    kc = json.loads((out / "wejscia/case_CFD.json").read_text(encoding="utf-8"))
    pm = encje.czytaj_polymesh(case)
    Ctxt = (case / "0/C").read_text(encoding="utf-8")
    i = Ctxt.index("internalField")
    m = re.match(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", Ctxt[i:])
    C = np.array(re.findall(r"\(([^()]+)\)", Ctxt[i + m.end():])[:cfdd["n"]], dtype=object)
    C = np.array([[float(x) for x in c.split()] for c in C])
    poz, t_pr, v_pr = probes_p(case / "postProcessing/sondy/0/p")
    ids = list(SONDY)
    sc_kod = k06_7.sondy_scienne(case, kc, cfdd["n"])
    for j, sid in enumerate(ids):
        xyz, patch = SONDY[sid]
        b = pm["boundary"][patch]
        idx = np.arange(b["startFace"], b["startFace"] + b["nFaces"])
        _, cen = encje.geometria_scian(pm["points"], [pm["faces"][q] for q in idx])
        jj = int(np.argmin(np.linalg.norm(cen - np.asarray(xyz), axis=1)))
        kom = int(pm["owner"][idx[jj]])
        assert np.linalg.norm(cen[jj] - np.asarray(xyz)) <= H, sid
        s_r = r["wynik"]["sondy"][j]
        assert s_r["sensor_id"] == sid and s_r["komorka"] == kom and s_r["sciana_nr"] == int(idx[jj]), sid
        assert np.linalg.norm(np.asarray(s_r["punkt_m"]) - C[kom]) <= TOL_POZ, sid
        assert sc_kod[j]["komorka"] == kom and np.linalg.norm(np.asarray(sc_kod[j]["punkt_m"]) - C[kom]) <= TOL_POZ, sid
        assert np.linalg.norm(poz[j] - C[kom]) <= TOL_POZ, f"{sid}: położenie w nagłówku probes ≠ środek komórki"
    # CSV: rekord dla każdego ID i kroku; CH-01 dla każdej chwili 0D; błąd pozycji M14
    for sid in ids:
        rec = [x for x in sondy_csv if x["sensor_id"] == sid]
        assert len(rec) == N_KROKOW and all(x["flaga"] == "OK" for x in rec), sid
        assert max(float(x["blad_pozycji_m"]) for x in rec) <= 0.1 * H, sid
        tt = np.array([float(x["t_s"]) for x in rec])
        assert np.allclose(tt, t_pr, rtol=0, atol=1e-15), sid
    ch = [x for x in sondy_csv if x["sensor_id"] == "CH-01"]
    assert len(ch) == N_REK and all(x["flaga"] == "OK" and x["typ_obserwacji"] == "srednia_komory" for x in ch)
    # zgodny punkt: wartość sondy = p komórki z pola w chwilach zapisu (≤1% rozpiętości, ±1 Pa)
    po_t = {}
    for x in sondy_csv:
        if x["sensor_id"] in SONDY:
            po_t.setdefault((x["sensor_id"], round(float(x["t_s"]), 8)), []).append(x)
    for c in cfdd["chw"]:
        p = cfdd["sr"][c]["p"]
        k = _wiersz(t_pr, float(c))
        rozp = float(p.max() - p.min())
        for j, sid in enumerate(ids):
            v = float(v_pr[k, j])
            rec = po_t.get((sid, round(float(c), 8)), [])
            assert len(rec) == 1 and abs(float(rec[0]["wartosc"]) - v) <= 1e-9, (c, sid)
            d = abs(v - p[r["wynik"]["sondy"][j]["komorka"]])
            assert d <= LIMIT_T16 * rozp and d <= LIMIT_T47, (c, sid, d, rozp)
    assert r["kontrole"]["K9"]["status"] == "PASS"


def test_K10_T47_rekordy_i_odniesienia(run, cfdd, sondy_csv):
    out, r = run
    wym = ("typ_obserwacji", "operator", "t_s", "nosnik", "zrodlo", "zrodlo_sha256")
    for x in sondy_csv:
        assert all(x[k] for k in wym), x["sensor_id"]
        if x["typ_obserwacji"] == "wartosc_lokalna":
            assert x["frame_id"] and x["operator"] == "wartosc_komorki" and x["typ_cisnienia"] == "absolutne"
    assert {x["typ_obserwacji"] for x in sondy_csv} == {"wartosc_lokalna", "srednia_komory"}
    p0 = pole(cfdd["case"] / "0/p", cfdd["n"])
    kom = {s["sensor_id"]: s["komorka"] for s in r["wynik"]["sondy"]}
    L = (out / "sondy_cisnienia.csv").read_text(encoding="utf-8").splitlines()
    head = L[0].split(";")
    rows = [dict(zip(head, ln.split(";"))) for ln in L[1:] if ln.strip()]
    assert len(rows) == len(SONDY) * N_KROKOW
    for x in rows:
        pa = float(x["p_abs_Pa"])
        assert abs(float(x["p_rise_Pa"]) - (pa - p0[kom[x["sensor_id"]]])) <= 1e-9
        assert abs(float(x["p_gauge_Pa"]) - (pa - P_OT)) <= 1e-9
        assert "0/p" in x["odniesienie_rise"] and "otoczenie" in x["odniesienie_gauge"]
    assert r["kontrole"]["K10"]["status"] == "PASS"


def test_K11_przypadki_bledne(run, tmp_path):
    out, r = run
    from arcflash import k06_7, siatka
    X = r["kontrole"]["K11"]["przypadki"]
    ocz = {"X1": "E_SONDA_POZA_DOMENA", "X2": "E_EKSTRAPOLACJA", "X3": "E_GEOMETRIA", "X4": "E_MOC", "X5": "E_TYP_OBSERWACJI",
           "X6": "E_BRAK_PROBKI"}
    for k, kod in ocz.items():
        assert X[k]["zgodny"] is True and X[k]["oczekiwany"] == kod, k
    for k in ("X1", "X2", "X3", "X4"):
        assert X[k]["odmowa"] is True and X[k]["kod"] == ocz[k], k
    assert X["X5"]["flagi"] == ["E_TYP_OBSERWACJI"] and X["X6"]["n_flag"] == 1 and X["X6"]["flagi"] == ["E_BRAK_PROBKI", "OK"]
    assert abs(X["X4"]["e_P"] - 0.01) <= 1e-6
    assert r["kontrole"]["K11"]["wywolania_solvera_X1_X3"] == 0
    # badany kod na danych przypadków (bez solvera)
    geo = {"ksztalt": "walec", "srodek_podstawy_m": [0.0, 0.0, 0.0], "os": [1.0, 0.0, 0.0], "promien_m": D_M / 2, "dlugosc_m": L_M}
    with pytest.raises(k06_7.K067Error) as e:
        k06_7.sonda_na_scianie([0.4, -0.40, 0.0], {"nazwa": "plaszcz", "reszta": True}, geo)
    assert e.value.kod == "E_SONDA_POZA_DOMENA"
    sc = [{"nazwa": "denko_A", "plaszczyzna": {"os": "x", "wartosc_m": 0.0}}, {"nazwa": "denko_B", "plaszczyzna": {"os": "x", "wartosc_m": 0.8}},
          {"nazwa": "plaszcz", "reszta": True}]
    st = {"nazwa": "strefa_luku", "origin_m": [0.75 - A_STREFY / 2, -A_STREFY / 2, -A_STREFY / 2], "dims_m": [A_STREFY] * 3}
    with pytest.raises(siatka.SiatkaError) as e:
        siatka.zbuduj_grupy(geo, {"id": "X3t", "h_m": 0.1}, tmp_path / "x3", sc, strefa=st)
    assert e.value.kod == "E_GEOMETRIA"
    assert r["kontrole"]["K11"]["status"] == "PASS"


def test_K12_czas_biegu(run, cfdd):
    out, r = run
    from arcflash import k06_7
    log = cfdd["case"] / "log.rhoPimpleFoam"
    m = re.findall(r"ExecutionTime\s*=\s*([0-9.eE+\-]+)\s*s\s+ClockTime\s*=\s*([0-9.eE+\-]+)\s*s", log.read_text(encoding="utf-8", errors="replace"))
    ex, cl = float(m[-1][0]), float(m[-1][1])
    K12 = r["kontrole"]["K12"]
    assert K12["ExecutionTime_s"] == ex and K12["ClockTime_s"] == cl and ex > 0 and cl > 0
    cz = k06_7.czas_biegu(log)
    assert cz["ExecutionTime_s"] == ex and cz["ClockTime_s"] == cl
    assert K12["n_komorek"] == cfdd["n"] and K12["n_krokow"] == N_KROKOW and K12["rdzenie"] == 1 and K12["zegar_solvera_s"] > 0
    assert abs(K12["us_na_komorke_krok"] - K12["zegar_solvera_s"] / (cfdd["n"] * N_KROKOW) * 1e6) <= 1e-9
    assert K12["zegar_importu_s"] > 0 and r["czas_przebiegu_s"] >= K12["zegar_solvera_s"]
    assert K12["status"] == "PASS"


# ---------- TECH: warstwa definicji (dane syntetyczne) ----------
def test_T1_odniesienia_rozne():
    from arcflash import k06_7
    rek = [{"sensor_id": "S1", "flaga": "OK", "wartosc": 101000.0, "t_s": 0.001}, {"sensor_id": "S1", "flaga": "E_BRAK_PROBKI", "wartosc": None, "t_s": 0.002},
           {"sensor_id": "CH-01", "flaga": "OK", "wartosc": 5.0, "t_s": 0.0}]
    w = k06_7.cisnienia_sond(rek, {"S1": 100000.0}, 101325.0, "pola 0/p", "karty 0D (otoczenie)")
    assert len(w) == 1 and w[0]["p_rise_Pa"] == 1000.0 and w[0]["p_gauge_Pa"] == 101000.0 - 101325.0
    assert "100000.0" in w[0]["odniesienie_rise"] and "101325.0" in w[0]["odniesienie_gauge"]


def test_T2_okno_zrodla(tmp_path):
    from arcflash import k06_7

    def fo(start, dur, tab):
        p = tmp_path / f"fo_{start}_{dur}_{len(tab)}"
        t = " ".join(f"({a!r} {b!r})" for a, b in tab)
        p.write_text("FoamFile { class dictionary; object fvOptions; }\nz { type scalarSemiImplicitSource; timeStart " + repr(start)
                     + "; duration " + repr(dur) + "; selectionMode cellZone; cellZone s; volumeMode specific;\n sources { e { explicit table ( "
                     + t + " ); implicit none; } } }\n", encoding="utf-8")
        return p
    tab = [(0.0, 1.0), (0.001, 2.0), (0.002, 3.0)]
    assert k06_7.okno_zrodla(fo(0.0, 0.002 + 0.5e-5, tab), 0.002, 1e-5)["ok"]
    assert not k06_7.okno_zrodla(fo(0.0, 0.002 + 5.5e-5, tab), 0.002, 1e-5)["ok"]
    assert not k06_7.okno_zrodla(fo(1e-5, 0.002 + 0.5e-5, tab), 0.002, 1e-5)["ok"]
    assert not k06_7.okno_zrodla(fo(0.0, 0.002 + 0.5e-5, tab + [(0.003, 4.0)]), 0.002, 1e-5)["ok"]


def test_T3_siatka_osie_i_strefa(tmp_path):
    from arcflash import siatka
    for os_, pl in (([1.0, 0.0, 0.0], "x"), ([0.0, 1.0, 0.0], "y")):
        geo = {"ksztalt": "walec", "srodek_podstawy_m": [0.0, 0.0, 0.0], "os": os_, "promien_m": 0.1, "dlugosc_m": 0.3}
        sc = [{"nazwa": "d0", "plaszczyzna": {"os": pl, "wartosc_m": 0.0}}, {"nazwa": "d1", "plaszczyzna": {"os": pl, "wartosc_m": 0.3}},
              {"nazwa": "pl", "reszta": True}]
        c = [0.15 * v for v in os_]
        g = siatka.zbuduj_grupy(geo, {"id": "t" + pl, "h_m": 0.05}, tmp_path / pl, sc,
                                strefa={"nazwa": "s", "origin_m": [v - 0.05 for v in c], "dims_m": [0.1] * 3})["mapa"]["grupy"]
        assert abs(g["s"]["V_geo_m3"] + g[siatka.RESZTA]["V_geo_m3"] - math.pi * 0.01 * 0.3) <= 1e-9 * math.pi * 0.003
        assert abs(g["d0"]["A_geo_m2"] - math.pi * 0.01) <= 1e-12 and abs(g["d1"]["A_geo_m2"] - math.pi * 0.01) <= 1e-12
        assert abs(g["pl"]["A_geo_m2"] - 2 * math.pi * 0.1 * 0.3) <= 1e-12
        with pytest.raises(siatka.SiatkaError) as e:
            siatka.zbuduj_grupy(geo, {"id": "u" + pl, "h_m": 0.05}, tmp_path / ("u" + pl), sc,
                                strefa={"nazwa": "s", "origin_m": [v - 0.05 + 0.12 * o for v, o in zip(c, os_)], "dims_m": [0.1] * 3})
        assert e.value.kod == "E_GEOMETRIA"
    with pytest.raises(siatka.SiatkaError) as e:
        siatka.zbuduj_grupy({"ksztalt": "walec", "srodek_podstawy_m": [0, 0, 0], "os": [1.0, 1.0, 0.0], "promien_m": 0.1, "dlugosc_m": 0.3},
                            {"id": "v", "h_m": 0.05}, tmp_path / "v", [{"nazwa": "pl", "reszta": True}], objetosc="g")
    assert e.value.kod == "E_GEOMETRIA"


def test_T4_sonda_na_scianie():
    from arcflash import k06_7
    geo = {"srodek_podstawy_m": [0.0, 0.0, 0.0], "os": [1.0, 0.0, 0.0], "promien_m": 0.35, "dlugosc_m": 0.8}
    pl, dB = {"nazwa": "plaszcz", "reszta": True}, {"nazwa": "denko_B", "plaszczyzna": {"os": "x", "wartosc_m": 0.8}}
    assert abs(k06_7.sonda_na_scianie([0.4, 0.0, 0.35], pl, geo)["r_m"] - 0.35) < 1e-15
    assert k06_7.sonda_na_scianie([0.8, 0.0, 0.1], dB, geo)["s_m"] == 0.8
    for x, s, kod in (([0.4, 0.0, 0.36], pl, "E_SONDA_POZA_DOMENA"), ([0.81, 0.0, 0.0], dB, "E_SONDA_POZA_DOMENA"),
                      ([0.4, 0.0, 0.2], pl, "E_SONDA_NIE_NA_SCIANIE"), ([0.4, 0.0, 0.35], dB, "E_SONDA_NIE_NA_SCIANIE")):
        with pytest.raises(k06_7.K067Error) as e:
            k06_7.sonda_na_scianie(x, s, geo)
        assert e.value.kod == kod, x


def test_T5_szacunek_T_strefy_analityczny():
    from arcflash import k06_7
    t = np.linspace(0.0, 0.05, 5001)
    Q, p, Vz = 2000.0, 1.2e5, 0.01
    T = k06_7.szacunek_T_strefy(t, np.full_like(t, Q), np.full_like(t, p), Vz, 300.0, 1e5, 1.4)
    ref = 300.0 * (1.2) ** (0.4 / 1.4) * np.exp(0.4 * Q * t / (1.4 * Vz * p))
    assert np.max(np.abs(T / ref - 1)) <= 1e-12


def test_T6_straznik_T39_brak_literalow():
    s = (ROOT / "arcflash/k06_7.py").read_text(encoding="utf-8")
    for lit in ("101325", "293.15", "287.0", "0.307876", "0.06628"):
        assert lit not in s, f"literał {lit} w kodzie przebiegu (dane tylko z kart)"

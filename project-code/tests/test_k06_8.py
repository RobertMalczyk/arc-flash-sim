"""K06.8 — T09 zbieżność h i Δt dla sondy Li E1 (S5) i składniki U95 modelu. Kryteria: raporty/K06_8_specyfikacja.md
(K1–K13, X1–X7, T1–T6). Odczyt niezależny: test sam parsuje pliki probes, 0/p, 0/V, 0/C, controlDict, fvOptions, log i serie
funkcji solvera, sam liczy p_rise, pik, impuls, przesunięcie krzywej ρ, składniki U95 i Monte Carlo (to samo ziarno), wzorzec T07
z ORYGINAŁU P(t) K03.4 i V z K01, ocenę osi T09 według reguły spec. §5 i tożsamość biegu B z K06.7 (bajty). Testy wywołują też
badany kod na danych z dysku (mutacje kodu na zapisanym przebiegu). Stałe — ze spec. §3–§6, nie z results ani karty.
Brak źródła → pytest.fail. Testy sprawdzają poprawność oceny; status T09 (PASS/FAIL/BLOCKED) jest wynikiem przebiegu."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from tests.test_k06_7 import (CIS0D, GAMMA, K01_RES, KP, P0, P_CSV, P_CSV_SHA, T0, _R_s, csv_kol, cum_trapz, pole, seria_dat,
                              shaf)

ROOT = Path(__file__).resolve().parents[1]
CARD_REL = "inputs/przypadki/LI-CYL-CFD-E1-U95/warianty.json"
BASE_REL, BASE_SHA = "inputs/przypadki/LI-CYL-CFD-E1/case.json", "6cb1db02a05386ac398027a1e6948f75732d3d04eaa7e87d90416f80355ad0c3"
K067_ID = "K06.7-20261211T153318-067f3fc0"
K067 = f"runs/{K067_ID}"
# spec. §3 (biegi), §5 (okno, T09), §6 (U95)
BIEGI = {"B": (0.04, 1e-5, 0.27), "h2": (0.04 / 1.4, 1e-5, 0.27), "h3": (0.04 / 1.96, 1e-5, 0.27), "dt2": (0.04, 5e-6, 0.27),
         "dt3": (0.04, 2.5e-6, 0.27), "a030": (0.04, 1e-5, 0.30)}
OS_H, OS_DT = ["B", "h2", "h3"], ["B", "dt2", "dt3"]
LIMIT_H, LIMIT_DT, SZUM, R_ZAKRES = 0.05, 0.03, 1e-4, (1.25, 1.60)
T_K, ZAPIS_S, S5 = 0.06628, 0.01, "S5"
X_R, TH_R, POKRYWA_M, R_M, L_M, N_R = (0.30, 0.35, 0.40, 0.45, 0.50), tuple(range(0, 360, 45)), 0.29, 0.35, 0.8, 35
MC_N, MC_SEED, MC_Q = 1_000_000, 20261211, 0.95
SKL = ("h", "dt", "polozenie", "strefa")
CHWILE_K6, POLA_K6 = ("0.01", "0.02", "0.03", "0.04", "0.05", "0.06"), ("p", "T", "U", "rho", "phi")
LIMIT_T07, LIMIT_M = 0.02, 0.005
SONDY_P = "postProcessing/sondy/0/p"


# ======================= własne odczyty =======================
def sondy_p(path):
    poz, t, v = [], [], []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"#\s*Probe\s+\d+\s*\(([^)]*)\)", ln)
        if m:
            poz.append([float(x) for x in m.group(1).split()])
        elif ln.strip() and not ln.startswith("#"):
            a = ln.split()
            t.append(float(a[0]))
            v.append([float(x) for x in a[1:]])
    return np.array(t), np.array(poz), np.array(v)


def p0_uniform(path):
    m = re.search(r"internalField\s+uniform\s+([^;\s]+)\s*;", Path(path).read_text(encoding="utf-8"))
    assert m, f"{path}: brak uniform"
    return float(m.group(1))


def srodki(path, n):
    s = Path(path).read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", s)
    assert m and int(m.group(1)) == n
    w = re.findall(r"\(([^()]+)\)", s[m.end():m.end() + n * 80 + 100])[:n]
    return np.array([[float(x) for x in a.split()] for a in w])


def pik_imp(t, f):
    w = (t > 0.0) & (t <= T_K + 1e-9)
    tt, ff = t[w], f[w]
    tc = np.concatenate([[0.0], tt])
    fc = np.concatenate([[0.0], np.maximum(ff, 0.0)])
    i = int(np.argmax(ff))
    return {"pik_Pa": float(ff[i]), "t_piku_s": float(tt[i]),
            "impuls_Pa_s": math.fsum(0.5 * (fc[k] + fc[k + 1]) * (tc[k + 1] - tc[k]) for k in range(tc.size - 1)), "n_probek": int(tt.size)}


def rho(ta, fa, tb, fb, t0=0.0, t1=T_K):
    """√(średnia (f_a − f_b)²)/(max f_b − min f_b) na chwilach b w (t0; t1]; dopasowanie chwil po kluczu 0,1 µs."""
    ka = {int(round(x * 1e7)): k for k, x in enumerate(ta)}
    w = (tb > t0) & (tb <= t1 + 1e-9)
    idx = [ka[int(round(x * 1e7))] for x in tb[w]]
    assert all(abs(ta[i] - x) <= 1e-9 for i, x in zip(idx, tb[w]))
    d = fa[idx] - fb[w]
    return math.sqrt(math.fsum(d * d) / d.size) / (fb[w].max() - fb[w].min())


def ocena(f, limit):
    f1, f2, f3 = f
    d12, d23 = f2 - f1, f3 - f2
    eps = abs(d23) / abs(f3)
    upo = (abs(d12) <= SZUM * abs(f3) and abs(d23) <= SZUM * abs(f3)) or abs(d23) < abs(d12)
    return {"eps": eps, "upo": upo, "werdykt": "BLOCKED" if not upo else ("FAIL" if eps > limit else "PASS")}


def laczny(w):
    return "FAIL" if "FAIL" in w else ("BLOCKED" if "BLOCKED" in w else "PASS")


def mc(c):
    rng = np.random.default_rng(MC_SEED)
    X = rng.uniform(-1.0, 1.0, size=(MC_N, len(c))) * np.asarray(c, float)
    return float(np.quantile(np.abs(X.sum(axis=1)), MC_Q))


def punkty_obszaru():
    pol = math.degrees(math.asin(0.5 * POKRYWA_M / R_M))
    wy = []
    for x in X_R:
        for th in TH_R:
            if abs(th - 90) <= pol:
                continue
            wy.append((f"R{int(round(x * 100)):02d}_{th:03d}", (x, R_M * math.cos(math.radians(th)), R_M * math.sin(math.radians(th)))))
    return wy


def index_status(run_id):
    st = None
    for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip() and json.loads(ln).get("run_id") == run_id:
            st = json.loads(ln)["status"]
    return st


# ======================= fixtures =======================
@pytest.fixture(scope="module")
def run(k068_run):
    out, r = k068_run
    assert r.get("blad") is None, r.get("blad")
    return out, r


@pytest.fixture(scope="module")
def dane(run):
    out, r = run
    ids = r["wynik"]["ids"]
    d = {}
    for b in BIEGI:
        case = out / "cfd" / b / "case"
        if not (case / SONDY_P).is_file():
            pytest.fail(f"brak pliku sond {case / SONDY_P}")
        t, poz, P = sondy_p(case / SONDY_P)
        p0 = p0_uniform(case / "0" / "p")
        f = P - p0
        d[b] = {"case": case, "t": t, "poz": poz, "f": f, "p0": p0, "met": {sid: pik_imp(t, f[:, j]) for j, sid in enumerate(ids)}}
    return {"ids": ids, "b": d, "ids_R": [i for i, _ in punkty_obszaru()]}


@pytest.fixture(scope="module")
def skl_wl(dane):
    """Składniki U95 liczone przez test (spec. §6)."""
    b, ids, idsR = dane["b"], dane["ids"], dane["ids_R"]
    wy = {}
    for met in ("pik_Pa", "impuls_Pa_s"):
        v = b["B"]["met"][S5][met]
        poz = [abs(b["B"]["met"][p][met] - v) / v for p in idsR]
        wy[met] = {"h": abs(b["h3"]["met"][S5][met] - v) / v, "dt": abs(b["dt3"]["met"][S5][met] - v) / v, "polozenie": max(poz),
                   "strefa": abs(b["a030"]["met"][S5][met] - v) / v}
    j5 = ids.index(S5)
    tB, fB = b["B"]["t"], b["B"]["f"][:, j5]
    wy["krzywa"] = {"h": rho(b["h3"]["t"], b["h3"]["f"][:, j5], tB, fB), "dt": rho(b["dt3"]["t"], b["dt3"]["f"][:, j5], tB, fB),
                    "polozenie": max(rho(tB, b["B"]["f"][:, ids.index(p)], tB, fB) for p in idsR),
                    "strefa": rho(b["a030"]["t"], b["a030"]["f"][:, j5], tB, fB)}
    return wy


# ======================= K1–K13 =======================
def test_K1_wejscia(run):
    out, r = run
    for rel in (BASE_REL, CARD_REL, f"{K067}/results.json"):
        if not (ROOT / rel).is_file():
            pytest.fail(f"brak pliku źródłowego {rel}")
    assert shaf(ROOT / BASE_REL) == BASE_SHA
    kat = out / "wejscia"
    assert shaf(kat / "case_CFD.json") == BASE_SHA
    assert shaf(kat / "warianty.json") == shaf(ROOT / CARD_REL) == r["karta_sha256"]
    r67 = json.loads((ROOT / K067 / "results.json").read_text(encoding="utf-8"))
    for n, s in r67["kontrole"]["K1"]["kopie_sha256"].items():
        assert shaf(kat / n) == s, n
    assert shaf(kat / "K06.7_results.json") == shaf(ROOT / K067 / "results.json")
    kb = json.loads((kat / "warianty.json").read_text(encoding="utf-8"))["karta_bazowa"]
    assert (kb["plik"], kb["sha256"], kb["run_id"]) == (BASE_REL, BASE_SHA, K067_ID)
    assert index_status(K067_ID) == "ODEBRANY"
    assert r["wejscia_sha256"] == r["wejscia_sha256_po"]
    assert r["kontrole"]["K1"]["status"] == "PASS"


def test_K2_karta(run):
    out, r = run
    from arcflash import k06_7, k06_8
    kat = out / "wejscia"
    kw = json.loads((kat / "warianty.json").read_text(encoding="utf-8"))
    kc = json.loads((kat / "case_CFD.json").read_text(encoding="utf-8"))
    k0 = json.loads((kat / "case_0D.json").read_text(encoding="utf-8"))
    b = {x["id"]: (x["h_m"], x["dt_s"], x["bok_m"]) for x in kw["biegi"]}
    assert set(b) == set(BIEGI)
    for i, v in BIEGI.items():
        assert all(abs(p / q - 1.0) <= 1e-12 for p, q in zip(b[i], v)), i
    assert b["B"] == (kc["siatka"]["h_m"], kc["cfd"]["dt_s"], kc["strefa"]["bok_m"])
    for i in BIEGI:
        if i != "B":
            assert sum(p != q for p, q in zip(b[i], b["B"])) == 1, i
        n = ZAPIS_S / b[i][1]
        assert abs(n - round(n)) <= 1e-9
    # obszar czujnika (własne punkty) i strefa A02
    wl = punkty_obszaru()
    assert len(wl) == N_R
    pk = r["kontrole"]["K2"]["obszar"]["punkty"]
    assert [p["sensor_id"] for p in pk] == [i for i, _ in wl]
    assert all(np.allclose(p["slad_m"], x, rtol=0, atol=1e-12) for p, (_, x) in zip(pk, wl))
    a = 0.30
    for k in range(8):
        c = np.array([0.4, 0.0, 0.0]) + a * (np.array([(k >> j) & 1 for j in range(3)]) - 0.5)
        assert -1e-12 <= c[0] <= L_M + 1e-12 and math.hypot(c[1], c[2]) <= R_M + 1e-12
    c0 = csv_kol(ROOT / CIS0D)
    s = csv_kol(ROOT / P_CSV)
    Q = KP * s["P_W"]
    p = c0["p_abs_Pa"]
    I = cum_trapz(s["t_lok_s"], Q / p)
    Tz = T0 * (p / P0) ** ((GAMMA - 1) / GAMMA) * np.exp((GAMMA - 1) / (GAMMA * a ** 3) * I)
    assert Tz.max() <= 2000.0
    assert abs(r["kontrole"]["K2"]["strefa_wariant"]["T_z_max_K"] / Tz.max() - 1.0) <= 1e-9
    # badany kod na zapisanej karcie
    geo = k06_7.geometria(kc, k0)
    R = k06_8.obszar_czujnika(kw["obszar_czujnika"], geo, {x["nazwa"]: x for x in kc["sciany"]})
    assert [x["sensor_id"] for x in R] == [i for i, _ in wl]
    assert k06_8.kontrola_wariantow(kw, kc)["zapis_co_krokow"] == {i: int(round(ZAPIS_S / v[1])) for i, v in BIEGI.items()}
    assert r["kontrole"]["K2"]["status"] == "PASS"


def test_K3_siatki(run, dane):
    out, r = run
    from arcflash import k06_8
    N, own = {}, {}
    for i in BIEGI:
        case = out / "cfd" / i / "case"
        Vt = (case / "0" / "V").read_text(encoding="utf-8")
        N[i] = int(re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)", Vt).group(1))
        V = pole(case / "0" / "V", N[i])
        assert abs(V.sum() / (math.pi * R_M ** 2 * L_M) - 1.0) <= 0.01, i
        own[i] = hashlib.sha256((case / "constant/polyMesh/owner").read_bytes()).hexdigest()
        assert r["kontrole"]["K3"]["biegi"][i]["status"] == "PASS", i
        assert r["siatki"][i]["n_komorek"] == N[i]
    Nh = [N[i] for i in OS_H]
    assert Nh[0] < Nh[1] < Nh[2]
    rr = [(Nh[1] / Nh[0]) ** (1 / 3), (Nh[2] / Nh[1]) ** (1 / 3)]
    assert all(R_ZAKRES[0] <= x <= R_ZAKRES[1] for x in rr)
    assert np.allclose(r["kontrole"]["K3"]["r_osi_h"], rr, rtol=1e-12, atol=0)
    assert np.allclose(k06_8.r_osi_h(Nh), rr, rtol=1e-12, atol=0)
    assert len({own[i] for i in OS_DT}) == 1 and len({N[i] for i in OS_DT}) == 1
    assert r["kontrole"]["K3"]["status"] == "PASS"


def test_K4_biegi(run, dane):
    out, r = run
    from arcflash import verify
    ids = dane["ids"]
    for i, (h, dts, a) in BIEGI.items():
        case = out / "cfd" / i / "case"
        n_ocz = int(round(T_K / dts))
        log = (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
        assert re.search(r"^End\s*$", log, re.M) and len(re.findall(r"^Time = ", log, re.M)) == n_ocz, i
        cd = (case / "system/controlDict").read_text(encoding="utf-8")
        assert float(re.search(r"^deltaT\s+([^;\s]+)\s*;", cd, re.M).group(1)) == dts, i
        fo = (case / "constant/fvOptions").read_text(encoding="utf-8")
        assert abs(float(re.search(r"duration\s+([^;\s]+)\s*;", fo).group(1)) - (T_K + 0.5 * dts)) <= 1e-12, i
        assert verify.suma_zrodla(case, out / "cfd" / "moc_LI-E1.csv", KP)["status"] == "PASS", i
        n = int(re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)", (case / "0/V").read_text(encoding="utf-8")).group(1))
        V = pole(case / "0" / "V", n)
        m0 = P0 * V.sum() / (_R_s(case) * T0)
        ms = seria_dat(case / "postProcessing/masa/0/volFieldValue.dat")
        assert np.max(np.abs(ms["volIntegrate(rho)"] / m0 - 1.0)) <= LIMIT_M, i
        mn = seria_dat(case / "postProcessing/minim/0/volFieldValue.dat")
        assert mn["min(p)"].min() > 0 and mn["min(T)"].min() > 0, i
        t, poz, f = dane["b"][i]["t"], dane["b"][i]["poz"], dane["b"][i]["f"]
        assert f.shape == (n_ocz, len(ids)) and np.all(np.isfinite(f)), i
        pkt = np.array([s["punkt_m"] for s in r["wynik"]["sondy_biegow"][i]])
        assert np.max(np.linalg.norm(poz - pkt, axis=1)) <= 1e-9, i
        C = srodki(case / "0" / "C", V.size)
        kom = [s["komorka"] for s in r["wynik"]["sondy_biegow"][i]]
        assert np.max(np.linalg.norm(C[kom] - pkt, axis=1)) <= 1e-9, i
        assert r["kontrole"]["K4"]["biegi"][i]["status"] == "PASS", i
    assert r["kontrole"]["K4"]["status"] == "PASS"


def test_K5_T07(run):
    out, r = run
    if not (ROOT / P_CSV).is_file() or not (ROOT / K01_RES).is_file():
        pytest.fail("brak P(t) K03.4 albo results K01")
    assert shaf(ROOT / P_CSV) == P_CSV_SHA
    s = csv_kol(ROOT / P_CSV)
    t, E = s["t_lok_s"], cum_trapz(s["t_lok_s"], s["P_W"])
    V = json.loads((ROOT / K01_RES).read_text(encoding="utf-8"))["readback_A_step"]["V_m3"]
    chw = [0.002 * k for k in range(1, 34)] + [T_K]
    for i in BIEGI:
        sr = seria_dat(out / "cfd" / i / "case/postProcessing/srednie/0/volFieldValue.dat")
        e = []
        for c in chw:
            k = int(np.argmin(np.abs(sr["Time"] - c)))
            j = int(np.argmin(np.abs(t - c)))
            assert abs(sr["Time"][k] - c) <= 1e-9 and abs(t[j] - c) <= 1e-9
            wz = (GAMMA - 1) * KP * E[j] / V
            e.append(abs(sr["volAverage(p)"][k] - P0 - wz) / wz)
        assert max(e) <= LIMIT_T07, (i, max(e))
        assert abs(r["kontrole"]["K5"]["biegi"][i]["max_e_wz"] - max(e)) <= 1e-9, i
    assert r["kontrole"]["K5"]["status"] == "PASS"


def test_K6_tozsamosc_z_K06_7(run):
    out, r = run
    ref = ROOT / K067 / "cfd" / "case"
    if not ref.is_dir():
        pytest.fail(f"brak przypadku K06.7 {ref}")
    b = out / "cfd" / "B" / "case"
    for c in CHWILE_K6:
        for f in POLA_K6:
            assert (b / c / f).read_bytes() == (ref / c / f).read_bytes(), f"{c}/{f}"
    for p in (ref / "constant/polyMesh").iterdir():
        if p.is_file():
            assert (b / "constant/polyMesh" / p.name).read_bytes() == p.read_bytes(), p.name
    wb = [ln.split()[:7] for ln in (b / SONDY_P).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    wr = [ln.split()[:7] for ln in (ref / SONDY_P).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(wb) == len(wr) == 6628 and wb == wr
    assert r["kontrole"]["K6"]["status"] == "PASS"


@pytest.mark.parametrize("klucz,os_,limit", [("K7", OS_H, LIMIT_H), ("K8", OS_DT, LIMIT_DT)])
def test_K7_K8_T09(run, dane, klucz, os_, limit):
    out, r = run
    K = r["kontrole"][klucz]
    w = []
    for met, nm in (("pik_Pa", "pik"), ("impuls_Pa_s", "impuls")):
        f = [dane["b"][i]["met"][S5][met] for i in os_]
        o = ocena(f, limit)
        assert np.allclose(K[nm]["f"], f, rtol=1e-9, atol=0), nm
        assert abs(K[nm]["eps23"] - o["eps"]) <= 1e-12 and K[nm]["uporzadkowana"] == o["upo"] and K[nm]["werdykt"] == o["werdykt"], nm
        assert K[nm]["limit"] == limit
        w.append(o["werdykt"])
    assert K["werdykt"] == laczny(w)


def test_T09_wynik(run, dane):
    out, r = run
    w = []
    for os_, limit in ((OS_H, LIMIT_H), (OS_DT, LIMIT_DT)):
        for met in ("pik_Pa", "impuls_Pa_s"):
            w.append(ocena([dane["b"][i]["met"][S5][met] for i in os_], limit)["werdykt"])
    assert r["wynik"]["T09"] == laczny(w)
    tech = [f"K{i}" for i in (1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13)]
    if all(r["kontrole"][k]["status"] == "PASS" for k in tech):
        assert r["status"] == r["wynik"]["T09"]
    else:
        assert r["status"] == "FAIL"


def test_K9_metryki(run, dane):
    out, r = run
    from arcflash import k06_8
    ids = dane["ids"]
    rows = [ln.split(",") for ln in (out / "metryki.csv").read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
    assert len(rows) == len(BIEGI) * len(ids) == len(BIEGI) * (6 + N_R)
    for b, sid, pik, tp, imp, n in rows:
        m = dane["b"][b]["met"][sid]
        assert abs(float(pik) / m["pik_Pa"] - 1.0) <= 1e-9 and abs(float(imp) / m["impuls_Pa_s"] - 1.0) <= 1e-9, (b, sid)
        assert abs(float(tp) - m["t_piku_s"]) <= 1e-12 and int(n) == m["n_probek"], (b, sid)
    for b in BIEGI:
        assert abs(r["wynik"]["metryki_S5"][b]["pik_Pa"] / dane["b"][b]["met"][S5]["pik_Pa"] - 1.0) <= 1e-9
    mk = k06_8.metryki_sond(dane["b"]["B"]["case"], ids, (0.0, T_K))
    for sid in ids:
        assert abs(mk["metryki"][sid]["impuls_Pa_s"] / dane["b"]["B"]["met"][sid]["impuls_Pa_s"] - 1.0) <= 1e-9, sid
        assert abs(mk["metryki"][sid]["pik_Pa"] - dane["b"]["B"]["met"][sid]["pik_Pa"]) <= 1e-9, sid
    assert r["kontrole"]["K9"]["status"] == "PASS"


def test_K10_U95(run, dane, skl_wl):
    out, r = run
    from arcflash import k06_8
    K = r["kontrole"]["K10"]
    assert K["n_punktow_obszaru"] == N_R
    for met in ("pik_Pa", "impuls_Pa_s", "krzywa"):
        c = [skl_wl[met][s] for s in SKL]
        assert all(math.isfinite(x) and x >= 0 for x in c)
        assert np.allclose([K["skladniki"][met][s] for s in SKL], c, rtol=1e-9, atol=1e-15), met
        u = mc(c)
        assert abs(K["U95"][met]["U95"] - u) <= 1e-12, met
        assert abs(r["wynik"]["U95_modelu"][met] - u) <= 1e-12, met
        assert abs(k06_8.u95_mc(c, MC_N, MC_SEED, MC_Q)["U95"] - u) <= 1e-12, met
    ids = dane["ids"]
    M = {b: dane["b"][b]["met"] for b in BIEGI}
    serie = {b: {"t": dane["b"][b]["t"], "f": dane["b"][b]["f"], "ids": ids} for b in BIEGI}
    sk = k06_8.skladniki(M, serie, dane["ids_R"], (0.0, T_K), S5)
    for met in ("pik_Pa", "impuls_Pa_s", "krzywa"):
        assert np.allclose([sk[met][s] for s in SKL], [skl_wl[met][s] for s in SKL], rtol=1e-9, atol=1e-15), met
    assert K["status"] == "PASS"


def test_K11_bledne(run):
    out, r = run
    from arcflash import k06_7, k06_8
    K = r["kontrole"]["K11"]
    ocz = {"X1": "E_OS", "X2": "E_SONDA_POZA_DOMENA", "X3": "E_OBSZAR", "X4": "E_OKNO", "X5": "E_NIEUPORZADKOWANA", "X7": "E_WEJSCIE"}
    for x, kod in ocz.items():
        assert K[x]["zgodny"] and K[x]["odmowa"] and K[x]["kod"] == kod and K[x]["oczekiwany"] == kod, x
    assert K["X5"]["werdykt"] == "BLOCKED"
    assert all(K["X6"][k]["zgodny"] and K["X6"][k]["odmowa"] and K["X6"][k]["kod"] == "E_SKLADNIK" for k in ("nan", "ujemny"))
    assert K["wywolania_solvera"] == 0 and K["n_zgodnych"] == 7 and K["status"] == "PASS"
    kat = out / "wejscia"
    kw = json.loads((kat / "warianty.json").read_text(encoding="utf-8"))
    kc = json.loads((kat / "case_CFD.json").read_text(encoding="utf-8"))
    k0 = json.loads((kat / "case_0D.json").read_text(encoding="utf-8"))
    with pytest.raises(k06_8.K068Error) as e:
        k06_8.kontrola_wariantow(json.loads((out / "bledne/X1_warianty.json").read_text(encoding="utf-8")), kc)
    assert e.value.kod == "E_OS"
    geo = k06_7.geometria(kc, k0)
    with pytest.raises(k06_8.K068Error) as e:
        k06_8.sprawdz_punkt_obszaru([0.4, 0.0, 0.35], kw["obszar_czujnika"], geo, {x["nazwa"]: x for x in kc["sciany"]})
    assert e.value.kod == "E_OBSZAR"
    with pytest.raises(k06_8.K068Error) as e:
        k06_8.karta_bazowa(kw, out / "bledne/X7_case_CFD.json")
    assert e.value.kod == "E_WEJSCIE"
    with pytest.raises(k06_8.K068Error) as e:
        k06_8.u95_mc([0.01, float("nan"), 0.0, 0.0], 100, 1, 0.95)
    assert e.value.kod == "E_SKLADNIK"


def test_K12_czas(run):
    out, r = run
    for i, (h, dts, a) in BIEGI.items():
        k = r["kontrole"]["K12"]["biegi"][i]
        for nm in ("zegar_solvera_s", "ClockTime_s", "ExecutionTime_s", "zegar_importu_s", "n_komorek", "n_krokow", "us_na_komorke_krok"):
            assert k.get(nm) is not None and k[nm] > 0, (i, nm)
        assert "WSL" in k["katalog_przypadku"] and k["n_krokow"] == int(round(T_K / dts)) and k["rdzenie"] == 1
        log = (out / "cfd" / i / "case/log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
        m = re.findall(r"ExecutionTime\s*=\s*([0-9.eE+\-]+)\s*s\s+ClockTime\s*=\s*([0-9.eE+\-]+)\s*s", log)
        assert float(m[-1][1]) == k["ClockTime_s"] and float(m[-1][0]) == k["ExecutionTime_s"], i
    assert r["kontrole"]["K12"]["biegi_rownolegle"] == len(BIEGI) and r["kontrole"]["K12"]["status"] == "PASS"


def test_K13_higiena(run):
    out, r = run
    assert not r["audyt_otwarc"]["pod_tests"] and not r["audyt_otwarc"]["oracle"]
    assert all(r["kontrole"]["K13"]["wersje"].get(k) for k in ("python", "numpy", "gmsh", "matplotlib", "openfoam"))
    assert r["kontrole"]["K13"]["status"] == "PASS"


def test_wykres(run):
    out, r = run
    p = out / "K06_8_zbieznosc.png"
    assert p.is_file() and p.stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()


# ======================= TECH warstwy definicji (dane syntetyczne) =======================
def test_T1_przesuniecie():
    from arcflash import k06_8
    t = np.arange(0, 1001) * 1e-4
    A, B = 1000.0, 7.0
    fb = A * t
    fa = fb + B * np.sin(2 * math.pi * 50 * t)
    ocz = (B / math.sqrt(2)) / (A * (0.1 - 1e-4))
    assert abs(k06_8.przesuniecie(t, fa, t, fb, (0.0, 0.1)) / ocz - 1.0) <= 1e-9


def test_T2_u95_mc():
    from arcflash import k06_8
    a, b = 0.03, 0.04
    ocz = a + b - math.sqrt(0.05 * 4 * a * b)        # P(|S| > s) = (a + b − s)²/(4ab) dla s ≥ b − a
    u = k06_8.u95_mc([a, b, 0.0, 0.0], MC_N, MC_SEED, MC_Q)["U95"]
    assert abs(u / ocz - 1.0) <= 0.005


def test_T3_obszar():
    from arcflash import k06_7, k06_8
    kw = json.loads((ROOT / CARD_REL).read_text(encoding="utf-8"))
    kc = json.loads((ROOT / BASE_REL).read_text(encoding="utf-8"))
    k0 = json.loads((ROOT / kc["karta_0D"]["plik"]).read_text(encoding="utf-8"))
    geo = k06_7.geometria(kc, k0)
    sc = {x["nazwa"]: x for x in kc["sciany"]}
    R = k06_8.obszar_czujnika(kw["obszar_czujnika"], geo, sc)
    assert len(R) == N_R
    assert all(abs(math.hypot(p["slad_m"][1], p["slad_m"][2]) - R_M) <= 1e-12 and p["theta_deg"] != 90 for p in R)
    ob = json.loads(json.dumps(kw["obszar_czujnika"]))
    ob["pokrywa"]["szerokosc_m"] = 0.70
    R2 = k06_8.obszar_czujnika(ob, geo, sc)
    assert {p["theta_deg"] for p in R2}.isdisjoint({45.0, 135.0}) and len(R2) == 15


def test_T4_kontrola_wariantow():
    from arcflash import k06_8
    kw = json.loads((ROOT / CARD_REL).read_text(encoding="utf-8"))
    kc = json.loads((ROOT / BASE_REL).read_text(encoding="utf-8"))
    k2 = json.loads(json.dumps(kw))
    for x in k2["biegi"]:
        if x["id"] == "a030":
            x["dt_s"] = 5e-06
    with pytest.raises(k06_8.K068Error) as e:
        k06_8.kontrola_wariantow(k2, kc)
    assert e.value.kod == "E_OS"
    k3 = json.loads(json.dumps(kw))
    k3["biegi"] = [x for x in k3["biegi"] if x["id"] != "B"]
    with pytest.raises(k06_8.K068Error) as e:
        k06_8.kontrola_wariantow(k3, kc)
    assert e.value.kod == "E_OS"


def test_T5_ocena_t09():
    from arcflash import k06_8
    assert k06_8.ocena_t09(["FAIL", "BLOCKED"]) == "FAIL"
    assert k06_8.ocena_t09(["BLOCKED", "FAIL"]) == "FAIL"
    assert k06_8.ocena_t09(["PASS", "PASS"]) == "PASS"
    assert k06_8.ocena_t09(["PASS", "BLOCKED"]) == "BLOCKED"


def test_T6_metryki_sond(tmp_path):
    from arcflash import k06_8
    (tmp_path / "0").mkdir()
    (tmp_path / "0/p").write_text("FoamFile\n{\n}\ninternalField   uniform 100000;\n", encoding="utf-8")
    d = tmp_path / "postProcessing/sondy/0"
    d.mkdir(parents=True)
    (d / "p").write_text("# Probe 0 (0 0 0)\n# Time 0\n1e-05 100500\n2e-05 101000\n", encoding="utf-8")
    m = k06_8.metryki_sond(tmp_path, ["S"], (0.0, 2e-5))
    assert m["p0_Pa"] == 100000.0 and m["metryki"]["S"]["pik_Pa"] == 1000.0

"""K15.6b (C5, część 2) — bieg CFD z klapą i polami co 1 ms: T08, T16. Kryteria: raporty/K15_6b_specyfikacja.md (L1–L11, X1–X6).
Odczyt niezależny: serie wprost z archiwum postProcessing, księga, pola i siatka własnymi parserami; bilans masy i energii, chwila zwolnienia,
komórki sond i średnie stref policzone tu od nowa. Brak przebiegu → pytest.fail."""
import csv
import hashlib
import json
import os
import re
import tarfile
import uuid

import numpy as np
import pytest
from test_k15_2b import ROOT, _pm, _pole_C, _pole_V, _sciany

P0, T0, GAM, PROG = 102100.0, 291.15, 1.4, 10000.0
KP, P_LUKU, T_LUKU = 0.5329397750805427, 21.0e6 / 2.05, 0.075
STREFY = ("przedzial_wylacznika", "przedzial_luku", "otoczenie")
SONDY = {"S1_wyl": ("sciany_wyl", (0.0, 0.65965, 1.143)), "S2_luk": ("sciany_luk", (0.0, 1.6693, 1.143)), "S3_panel": ("panel_y_max", (0.4572, 2.0193, 1.143)),
         "S4_otoczenie": (None, (0.4572, 1.6693, 5.286))}
X_KODY = {"X1": "E_WEJSCIE", "X2": "E_WEJSCIE", "X3": "E_ZAKRES", "X4": "E_SLAD", "X5": "E_KSIEGA_DUPLIKAT", "X6": "E_SONDY"}


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _pole(p) -> np.ndarray:
    s = p.read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\(", s)
    v = np.array(s[m.end():s.index("\n)", m.end())].replace("(", " ").replace(")", " ").split(), float)
    return v if m.group(1) == "scalar" else v.reshape(-1, 3)


@pytest.fixture(scope="module")
def R(k156b_run):
    return k156b_run


@pytest.fixture(scope="module")
def BS(R):
    d = ROOT / "runs" / R[1]["bieg_run"]
    return d, json.loads((d / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def S(BS):
    """{obiekt: (czas, wartości)}, kolejność plików według chwili startu; nagłówki sond osobno."""
    out, nag = {}, set()
    with tarfile.open(BS[0] / "cfd/P1/case/postProcessing.tar.gz") as tf:
        pl = [(float(m.name.split("/")[2]), m.name.split("/")[1], m) for m in tf.getmembers() if m.isfile() and m.name.count("/") == 3]
        for _, ob, m in sorted(pl, key=lambda x: (x[1], x[0])):
            for ln in tf.extractfile(m).read().decode("utf-8").splitlines():
                if ln.startswith("# Probe") and ob == "sondy":
                    nag.add(tuple(float(x) for x in re.search(r"\(([^)]*)\)", ln).group(1).split()) + (int(ln.split()[2]),))
                elif ln.strip() and not ln.startswith("#"):
                    out.setdefault(ob, []).append([float(x) for x in ln.split()])
    out = {k: np.array(v) for k, v in out.items()}
    out["_naglowek"] = nag
    return out


@pytest.fixture(scope="module")
def M(BS):
    c = BS[0] / "cfd/baza/case"
    return {**_pm(c), "V": _pole_V(c), "C": _pole_C(c)}


@pytest.fixture(scope="module")
def KS(BS):
    return _csv(BS[0] / "cfd/P1/ksiega.csv")


DT = 5e-6                              # krok solvera (D-C5-SIATKA v1)


def _okno(BS):
    return BS[1]["okno_s"][1]


def test_L1_wejscia_i_pliki(R, BS):
    d, b = BS
    r = R[1]
    assert r["bieg_results_sha256"] == _sha(d / "results.json") and r["spec"]["sha256"] == _sha(ROOT / "raporty/K15_6b_specyfikacja.md")
    for rel, s in b["wejscia_sha256"].items():
        assert _sha(ROOT / rel) == s, rel
    assert not [p for p, s in b["pliki_sha256"].items() if _sha(d / p) != s] and not [p for p, s in r["pliki_sha256"].items() if _sha(R[0] / p) != s]
    a = json.loads((ROOT / "runs" / b["siatka_run"] / "results.json").read_text(encoding="utf-8"))
    assert a["T02"] == a["T37"] == "PASS" and r["kontrole"]["L1"]["siatka"]["mesh_id"] == a["CFD"]["mesh_id"]
    if r["rodzaj"] != "DEV":
        idx = {}
        for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
            idx[json.loads(ln)["run_id"]] = json.loads(ln)["status"]
        assert idx.get(b["siatka_run"]) in ("ODEBRANY", "ODEBRANY_TECH") and _okno(BS) == 0.1


def test_L2_zszycie_i_strefa(R, BS, M):
    """Płaty otworu puste, ściany otworu wewnętrzne, strefa źródła = komórki o środku w sześcianie 0,5 m w środku przedziału łuku."""
    src = _pm(ROOT / "runs" / BS[1]["siatka_run"] / "CFD/case")
    n = src["B"]["otwor_przegrody_wyl"]["nFaces"]
    assert n == src["B"]["otwor_przegrody_luk"]["nFaces"] >= 25 and M["B"]["otwor_przegrody_wyl"]["nFaces"] == M["B"]["otwor_przegrody_luk"]["nFaces"] == 0
    assert len(M["F"]) == len(src["F"]) - n and R[1]["kontrole"]["L2"]["N_SZYCIE"] == n
    w = np.all(np.abs(M["C"] - np.array([0.4572, 1.6693, 1.143])) < 0.25, axis=1)
    assert set(np.nonzero(w)[0]) == set(M["Z"]["strefa_luku"]) and set(M["Z"]["strefa_luku"]) <= set(M["Z"]["przedzial_luku"])
    assert abs(M["V"][w].sum() / 0.125 - 1) <= 0.05
    s = R[1]["kontrole"]["L2"]["strefa"]
    assert s["status"] == "PASS" and s["V_strefy_m3"] == pytest.approx(M["V"][w].sum(), rel=1e-12)
    assert s["E_na_V_strefy_MJ_m3"] == pytest.approx(P_LUKU * T_LUKU / M["V"][w].sum() / 1e6, rel=1e-9) and s["E_na_V_strefy_MJ_m3"] <= 6.24


def test_L3_pliki_przypadku(BS):
    c = BS[0] / "cfd/baza/case"
    fs, sol = (c / "system/fvSchemes").read_text(), (c / "system/fvSolution").read_text()
    for w in ("div(phi,U)", "div(phi,K)", "div(phi,e)"):
        assert re.search(re.escape(w) + r"\s+Gauss upwind;", fs), w
    assert re.search(r"interpolate\(rho\)\s+upwind phi;", fs) and re.search(r"nOuterCorrectors\s+3;", sol)
    U, T = (c / "0/U").read_text(), (c / "0/T").read_text()
    for p in ("klapa_luk", "klapa_otoczenie"):
        assert re.search(p + r"\s*\{[^}]*flowRateInletVelocity", U) and re.search(p + r"\s*\{[^}]*uniformInletOutlet", T)
    assert re.search(r"sciany_luk\s*\{[^}]*noSlip", U)


def test_L4_bieg_i_klapa(R, BS, KS):
    H = _csv(BS[0] / "cfd/P1/historia.csv")
    kon = _okno(BS)
    assert float(KS[-1]["t_do"]) == pytest.approx(kon, abs=1e-12) and all(int(a["i_do"]) == int(b["i_od"]) for a, b in zip(KS, KS[1:]))
    assert max(float(k["r_A"]) for k in KS) <= 1e-3 and max(float(k["r_p"]) for k in KS) <= 1e-3
    Q = sum(float(k["Q_J"]) for k in KS)
    assert Q == pytest.approx(KP * P_LUKU * min(T_LUKU, kon), rel=1e-9)
    pierwsza = next(float(h["t_s"]) for h in H if float(h["plok_a_Pa"]) - float(h["plok_b_Pa"]) >= PROG)
    zw = [float(x.split("@")[1]) for k in KS for x in k["zdarzenia"].split(";") if x.startswith("zwolnienie@")]
    assert len(zw) == 1 and abs(zw[0] - pierwsza) <= 1e-12 and R[1]["kontrole"]["L4"]["zwolnienie"]["zwolnienie_s"] == zw
    assert max(float(k["theta"]) for k in KS) <= 1.2 and all(float(k["A"]) == 0 for k in KS if float(k["t_do"]) <= zw[0] - 1e-9)
    e = R[1]["kontrole"]["L4"]
    assert e["status"] == "PASS" and all(e["skladniki"].values()) and e["energia_zrodla"]["Q_oczekiwane_J"] == pytest.approx(KP * P_LUKU * min(T_LUKU, kon), rel=1e-12)
    log = (BS[0] / "cfd/P1/case/log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    n_aw = [x["status"] for x in _csv(BS[0] / "cfd/P1/iteracje.csv")].count("awaria_solvera")
    k11 = R[1]["kontrole"]["L11"]
    assert log.count("FOAM FATAL") <= n_aw and (k11["wpisy_FATAL"], k11["awarie_cofniete"]) == (log.count("FOAM FATAL"), n_aw)
    assert k11["kontakty_klapy"] == sum(x.startswith("kontakt@") for k in KS for x in k["zdarzenia"].split(";"))


def test_L5_T08_bilans_domeny(R, BS, S, KS, M):
    """Masa i energia całej domeny i obudowy z serii i księgi, policzone tu od nowa."""
    n, dt = len(S["otoczenie_int"]), DT
    m = {z: S[f"{z}_int"][:, 1] for z in STREFY}
    E = {z: S[f"{z}_int"][:, 2] / (GAM - 1) + S[f"{z}_K"][:, 1] for z in STREFY}
    V = {z: M["V"][M["Z"][z]].sum() for z in STREFY}
    gaz = (BS[0] / "cfd/baza/case/constant/thermophysicalProperties").read_text()
    mw, cp = float(re.search(r"molWeight\s+([\d.eE+-]+)", gaz).group(1)), float(re.search(r"Cp\s+([\d.eE+-]+)", gaz).group(1))
    rho0 = P0 * mw / (8314.47006650545 * T0)          # stała uniwersalna OpenFOAM v2312 (1e3·N_A·k)
    q, w1, w2 = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in KS:
        a, b = int(k["i_od"]), int(k["i_do"])
        for v, kol in ((q, "Q_J"), (w1, "W1_zast_J"), (w2, "W2_zast_J")):
            v[a:b] = float(k[kol]) / (b - a)
    Fm = {p: np.cumsum(S[f"{p}_phi"][:, 1]) * dt for p in ("klapa_luk", "klapa_otoczenie")}
    Fe = {p: np.cumsum(cp * S[f"{p}_h"][:, 1] + S[f"{p}_h"][:, 2]) * dt for p in Fm}
    Mtr = sum(abs(float(k["dM_kg"])) for k in KS)
    Esk = max(q.sum(), sum(abs(float(k["dH_J"])) + abs(float(k["W_J"])) for k in KS))
    ob = STREFY[:2]
    gr = {"domena": (STREFY, tuple(Fm), np.cumsum(q - w1 + w2)), "obudowa": (ob, ("klapa_luk",), np.cumsum(q - w1)), "otoczenie": (STREFY[2:], ("klapa_otoczenie",), np.cumsum(w2))}
    k5 = R[1]["kontrole"]["L5"]
    for g, (zs, pls, src) in gr.items():
        m0, E0 = sum(rho0 * V[z] for z in zs), sum(P0 * V[z] / (GAM - 1) for z in zs)
        rm = np.abs(sum(m[z] for z in zs) - m0 + sum(Fm[p] for p in pls)).max() / max(m0, Mtr)
        re_ = np.abs(sum(E[z] for z in zs) - E0 + sum(Fe[p] for p in pls) - src).max() / Esk
        assert rm <= 0.005 and re_ <= 0.02, (g, rm, re_)
        assert rm == pytest.approx(k5["grupy"][g]["max_rm"], abs=1e-6) and re_ == pytest.approx(k5["grupy"][g]["max_re"], abs=1e-4), g
    assert k5["status"] == "PASS" and k5["T08"]["max_rm"] <= 0.005 and k5["T08"]["max_re"] <= 0.02 and k5["przedzialy"]["zgodne"]


def test_L6_L7_para_klapy_i_serie(R, BS, S, KS):
    n = round(_okno(BS) / DT)
    for ob, v in S.items():
        if ob != "_naglowek":
            assert len(v) == n and np.max(np.abs(v[:, 0] - DT * np.arange(1, n + 1))) <= 6e-7 and np.all(np.isfinite(v)), ob
    i = np.array([int(k["i_do"]) - 1 for k in KS])
    Mc = np.cumsum([abs(float(k["dM_kg"])) for k in KS])
    a, b = (np.cumsum(S[f"{p}_phi"][:, 1])[i] * DT for p in ("klapa_luk", "klapa_otoczenie"))
    w = Mc > 0
    assert w.any() and np.max(np.abs(a + b)[w] / Mc[w]) <= 0.005 and np.max(np.abs(a - np.cumsum([float(k["dM_kg"]) for k in KS]))[w] / Mc[w]) <= 0.005
    assert R[1]["kontrole"]["L6"]["status"] == R[1]["kontrole"]["L7"]["status"] == "PASS"


def test_L8_pola_i_slad(R, BS, S, M):
    """100 chwil co 1 ms; SHA pól ze śladu; średnie stref z pól = serie solvera w 5 chwilach."""
    n = round(_okno(BS) / 1e-3)
    K = _csv(R[0] / "scena/klatki_pol.csv")
    assert [round(float(k["t_s"]) * 1e3, 9) for k in K] == list(range(n + 1)) and {k["run_id"] for k in K} == {R[1]["bieg_run"]}
    for k in K[::max(1, n // 5)]:
        for f in "pTU":
            assert _sha(BS[0] / k[f"plik_{f}"]) == k[f"sha256_{f}"], (k["chwila"], f)
    for k in K[1::max(1, n // 5)]:
        p, T = (_pole(BS[0] / k[f"plik_{f}"]) for f in "pT")
        for z in STREFY:
            c, V = M["Z"][z], M["V"]
            sr = S[f"{z}_sr"][int(k["i"]) - 1]
            assert (p[c] * V[c]).sum() / V[c].sum() == pytest.approx(sr[1], rel=1e-9) and (T[c] * V[c]).sum() / V[c].sum() == pytest.approx(sr[2], rel=1e-9), (k["chwila"], z)
    assert R[1]["kontrole"]["L8"]["status"] == "PASS" and R[1]["kontrole"]["L8"]["slad"]["n_klatek"] == n + 1


def test_L9_T16_sondy(R, BS, S, M):
    poz = {x[3]: np.array(x[:3]) for x in S["_naglowek"]}
    assert len(S["_naglowek"]) == 4
    K = _csv(R[0] / "scena/klatki_pol.csv")[1:]
    kom = {}
    for j, (sid, (plat, x)) in enumerate(SONDY.items()):
        x = np.array(x)
        if plat:
            b = M["B"][plat]
            i = np.arange(b["startFace"], b["startFace"] + b["nFaces"])
            _, c = _sciany(M["P"], [M["F"][f] for f in i])
            d = np.linalg.norm(c - x, axis=1)
            kom[j] = M["own"][i[d.argmin()]]
            assert d.min() <= 0.08 and np.max(np.abs(poz[j] - M["C"][kom[j]])) <= 1e-9, sid
        else:
            assert np.max(np.abs(poz[j] - x)) <= 1e-9 and np.linalg.norm(M["C"][R[1]["kontrole"]["L9"]["sondy"][sid]["komorka"]] - x) <= 0.5
            kom[j] = R[1]["kontrole"]["L9"]["sondy"][sid]["komorka"]
        assert R[1]["kontrole"]["L9"]["sondy"][sid]["komorka"] == kom[j], sid
    for k in K[::max(1, len(K) // 10)]:
        p = _pole(BS[0] / k["plik_p"])
        v = S["sondy"][int(k["i"]) - 1, 1:]
        for j in kom:
            assert abs(v[j] - p[kom[j]]) <= 0.01 * (p.max() - p.min()), (k["chwila"], j)
    assert R[1]["kontrole"]["L9"]["status"] == "PASS" and R[1]["kontrole"]["L9"]["n_rekordow"] == len(S["sondy"])


def test_L10_kryterium_C(R, BS, S, KS, M):
    """Seria przedziału łuku z poprawką pracy klapy policzona tu od nowa; werdykt osobny i zgodny z liczbami."""
    k = R[1]["kontrole"]["L10"]
    n = len(S["otoczenie_int"])
    w1 = np.zeros(n)
    for x in KS:
        w1[int(x["i_od"]):int(x["i_do"])] = float(x["W1_zast_J"]) / (int(x["i_do"]) - int(x["i_od"]))
    V = M["V"][M["Z"]["przedzial_luku"]].sum()
    kap = 0.4 / 1.4
    for z in STREFY[:2]:
        p, T = S[f"{z}_min"][:, 1], S[f"{z}_min"][:, 2]
        d = T - T0 * (p / P0) ** kap + (kap * np.cumsum(w1) / V * T / p if z == "przedzial_luku" else 0)
        assert d.min() == pytest.approx(k["seria"][z]["min_K"], abs=2e-3), z
    mn = min([v["min_K"] for v in k["seria"].values()] + [v[z]["min_K"] for v in k["komorki"].values() for z in v])
    assert k["status"] == R[1]["kryterium_C"] == ("PASS" if mn >= -1 else "FAIL")


def test_L11_porownanie(R, BS, S):
    k = R[1]["kontrole"]["L11"]
    luk, wyl = (S[f"{z}_sr"][:, 1].max() - P0 for z in ("przedzial_luku", "przedzial_wylacznika"))
    assert k["C5"]["luk"]["szczyt_Pa"] == pytest.approx(luk, rel=1e-9) and k["stosunek"]["C5"] == pytest.approx(wyl / luk, rel=1e-9)
    v3 = max(float(x["p_przedzial_luku_Pa"]) for x in _csv(ROOT / "runs/K14.3a-20261217T134353-8084ebee/scena/przebiegi.csv")) - P0
    assert k["V3"]["luk"]["szczyt_Pa"] == pytest.approx(v3, rel=1e-9) and k["B1_blizej_28kPa"] == (abs(luk - 28e3) < abs(v3 - 28e3))
    assert k["B2_blizej_0_165"] == (abs(wyl / luk - 0.165) < abs(k["stosunek"]["V3"] - 0.165)) and k["solver_h"] * 3600 == pytest.approx(BS[1]["bieg"]["zegar_biegu_s"])


def test_X_przypadki_bledne(R):
    x = R[1]["X"]["przypadki"]
    assert {k: v["kod"] for k, v in x.items()} == X_KODY and all(v["starty_solvera"] == 0 for v in x.values())


def test_werdykty(R):
    k = R[1]["kontrole"]
    assert all(k[f"L{i}"]["status"] == "PASS" for i in range(1, 10)) and R[1]["T08"] == R[1]["T16"] == "PASS"
    assert "nie walidacja" in R[1]["etykieta"] and (R[0] / "K15_6b.png").stat().st_size > 20000


def test_funkcje_na_danych_blednych():
    from arcflash import k15_6b as m
    sc = {"P_W": P_LUKU, "t_od_s": 0.0, "t_do_s": T_LUKU}
    assert m.energia_zrodla(KP * P_LUKU * 0.075, KP, sc, 0.1)["status"] == "PASS" and m.energia_zrodla(KP * P_LUKU * 0.01, KP, sc, 0.01)["status"] == "PASS"
    assert m.energia_zrodla(KP * P_LUKU * 0.08, KP, sc, 0.1)["status"] == "FAIL" and m.energia_zrodla(float("nan"), KP, sc, 0.1)["status"] == "FAIL"


def test_reguly_uzupelnienia_1(tmp_path):
    """U1 kontakt nie jest kryterium, U2 bieg przerwany → FAIL w wyniku, U4 odmowa → FAIL z kodem, U8 NaN w bilansie."""
    from arcflash import k15_6b as m
    z = {"zwolnienie_s": [0.007], "pierwsza_chwila_progu_s": 0.007, "max_theta_rad": 1.2, "theta_max_rad": 1.2, "max_e_A_geo": 0.0, "kontakt_krok": [5, 9, 12]}
    assert m.zwolnienie_L4(z) == "PASS" and m.zwolnienie_L4(z | {"zwolnienie_s": [0.007, 0.008]}) == "FAIL"
    assert m.zwolnienie_L4(z | {"zwolnienie_s": [0.0072]}) == "FAIL" and m.zwolnienie_L4(z | {"max_theta_rad": 1.21}) == "FAIL"
    b = {"grupy": {"obudowa": {"max_rm": 1e-4, "max_re": 1e-4}, "domena": {"max_rm": float("nan"), "max_re": 1e-4}}, "przedzialy": {"max_rm_wylacznika": 0.0, "max_rm_luku": 0.0}}
    assert not m.skonczone_bilanse(b)

    def odmowa():
        raise m.K156bError("E_SONDY", "próba")
    assert m.proba(odmowa)["status"] == "FAIL" and m.proba(odmowa)["kod"] == "E_SONDY"
    d = tmp_path / "runs/BIEG"
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({"rodzaj": "TECH", "okno_s": [0, 0.1], "status": "PRZERWANY",
                                                "bieg": {"wynik": {"status": "FAIL", "blad": {"kod": "E_ZBIEZNOSC"}}}}), encoding="utf-8")
    r = json.loads((m.run_ocena(tmp_path / "runs", "BIEG", "OCENA", tmp_path) / "results.json").read_text(encoding="utf-8"))
    assert r["T08"] == r["T16"] == "BLOCKED" and r["kontrole"]["L4"]["status"] == "FAIL" and r["kontrole"]["L4"]["blad"]["kod"] == "E_ZBIEZNOSC"


def test_R_odtworzenie_odcinkow(R, BS, KS, tmp_path):
    """5 odcinków od zapisanego stanu fazy otwartej liczonych od nowa w WSL: księga ≤ 1e-12 względnie."""
    from arcflash import k15_3b as B
    from arcflash import k15_6b as m
    from arcflash import klapa_cfd as KC
    d, b = BS
    w = m.wczytaj(ROOT, b["siatka_run"])
    we = m.kontrola_wejsc(w, ROOT, True)
    st = json.loads((d / "cfd/P1/bieg.json").read_text(encoding="utf-8"))["stany"]
    zw = R[1]["kontrole"]["L4"]["zwolnienie"]["zwolnienie_s"][0]
    c = next(x for x in sorted(st, key=float) if float(x) > zw + 1e-9 and float(x) < _okno(BS) - 5e-4)
    r = B.bieg("Rt", tmp_path / "Rt", f"test-R-{os.getpid()}-{uuid.uuid4().hex[:8]}", d / "cfd/baza/case", w["kb"], w["kl"], we["kz"], we["kk"]["kp"], round(2e-4 / DT),
               round(float(c) + 1e-3, 6), restart={"case": d / "cfd/P1/case", "stan": d / "cfd/P1/stany" / st[c]["plik"], "sha256": st[c]["sha256"]})
    assert r["status"] == "OBLICZONE", r
    A = {int(k["krok"]): k for k in KS}
    N = KC.wczytaj_csv(tmp_path / "Rt/ksiega.csv")
    assert len(N) == 5 and sum(x["iteracje"] for x in N) > 5
    for x in N:
        for kol in ("mdot_s", "mdot_e", "dM_kg", "dH_J", "Q_J", "W_J", "theta", "omega", "p_a", "p_b", "dp_panel_Pa"):
            a = float(A[int(x["krok"])][kol])
            assert abs(float(x[kol]) - a) <= 1e-12 * max(abs(a), 1e-300), (x["krok"], kol)

"""K04.4 — T07 Zamknięty gaz: 0D zbiornika Li E1 zasilany mocą z K03.4. Kryteria: raporty/K04_4_specyfikacja.md (K1–K13, X, T1–T3).
Odczyt niezależny: test czyta ORYGINAŁ P(t) z przebiegu K03.4 i V z results.json K01 (SHA wobec stałych spec.), sam liczy ∫P dt
(trapezy, math.fsum), Δp_wz(t) = (γ−1)·kₚ·∫P dt/V i ΔT = Q/(m₀cᵥ). Stałe γ, R, p₀, T₀, kₚ wpisane ze spec., nie z results ani karty.
Brak przebiegu źródłowego → pytest.fail. Spec. = SHA256 z rejestru pracy sprzed przebiegu."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K04_4_specyfikacja.md"
K034 = "runs/K03.4-20261211T131144-877b81b9"
K01 = "runs/K01-20261206T183942-d21c9731"
P_CSV, P_CSV_SHA = f"{K034}/wejscie_P5/P_LI-E1.csv", "568a91696a182ed3c836f5d0cbd86562203743068dfc1c778915b62f0c4feb74"
P_JSON_SHA = "34eccc592496f38a8d35dd4b7cab7d7fdee3d348448fd529132de8c5b7541fce"
MOC_JSON, MOC_JSON_SHA = f"{K034}/moc_LI-E1.json", "682aa1400deafa8c70a66585f16594af3ed19487f8de992449833b710c9c6358"
MOC_CSV = f"{K034}/moc_LI-E1.csv"
K01_RES, K01_SHA = f"{K01}/results.json", "988a9d6b68c0e5bccdd61115e0466bd2b02b58d236cb914a8ec7d37f4bdb1806"
LICYL, LICYL_SHA = "inputs/startowe/models/LI-CYL/case.json", "cbc313aa114e564cb8dcbbd6fb29e30fffb11719bdb9fce3f121c07e67ee78de"
CARD_REL = "inputs/przypadki/LI-CYL-0D-E1/case.json"
# spec. §3 (założenia z etykietą „publikacja nie podaje”) i start M01
GAMMA, R, P0, T0, KP = 1.4, 287.0, 101325.0, 293.15, 0.5
PORT, OKNO = "LI2017/E1/luk", (0.0, 0.06628)
N_PKT, N_UJEMNE = 6629, 70
CHWILE_S = (0.005, 0.010, 0.020, 0.030, 0.040, 0.050, 0.060, 0.06628)
LIMIT = 0.005
TOL_REK, TOL_V, TOL_M, TOL_M06, TOL_Q, TOL_ZERO = 1e-9, 1e-6, 1e-9, 1e-9, 1e-9, 1e-6
WAR_P0, WAR_T0 = {"p0x0.95": 0.95, "p0x1.05": 1.05}, {"T0-10K": -10.0, "T0+10K": 10.0}
ETYK = "publikacja nie podaje"


def shaf(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def csv_kol(p, skip_comment=True):
    L = [ln for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if skip_comment and L[0].startswith("#"):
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


def zamrozone() -> dict:
    sha = {}
    for ln in (ROOT / "rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e.get("zadanie") == "K04.4" and "sha256" in e:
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
def run(k044_run):
    out, r = k044_run
    assert r.get("blad") is None, r.get("blad")
    return out, r


@pytest.fixture(scope="module")
def wz():
    """Wzorzec z oryginałów: E(t), V K01, Δp_wz(t), ΔT_wz."""
    for rel in (P_CSV, K01_RES, MOC_JSON, LICYL):
        if not (ROOT / rel).is_file():
            pytest.fail(f"brak pliku źródłowego {rel}")
    assert shaf(ROOT / P_CSV) == P_CSV_SHA and shaf(ROOT / K01_RES) == K01_SHA and shaf(ROOT / LICYL) == LICYL_SHA
    s = csv_kol(ROOT / P_CSV)
    t, P = s["t_lok_s"], s["P_W"]
    E = cum_trapz(t, P)
    V = json.loads((ROOT / K01_RES).read_text(encoding="utf-8"))["readback_A_step"]["V_m3"]
    lc = json.loads((ROOT / LICYL).read_text(encoding="utf-8"))
    dp = (GAMMA - 1) * KP * E / V
    m0 = P0 * V / (R * T0)
    cv = R / (GAMMA - 1)
    return {"t": t, "P": P, "E": E, "V": V, "V_pub": lc["published_approx_volume_m3"], "dp": dp, "dpk": dp[-1],
            "dT": KP * E[-1] / (m0 * cv), "m0": m0, "cv": cv, "D": lc["diameter_m"], "L": lc["length_m"]}


@pytest.fixture(scope="module")
def serie(run):
    out, _ = run
    s = csv_kol(out / "0D/serie_gaz.csv")
    head = (out / "0D/serie_gaz.csv").read_text(encoding="utf-8").splitlines()[0]
    return s, head


# ---------- testy ----------
def test_W_spec_srodowisko_obraz(run):
    out, r = run
    zam = zamrozone()
    assert r["spec"]["sha256"] == shaf(ROOT / SPEC_REL) == zam[SPEC_REL], "spec. inna niż zarejestrowana przed przebiegiem"
    for k in ("python", "numpy", "scipy", "matplotlib"):
        assert r["env"].get(k), k
    K13 = r["kontrole"]["K13"]
    assert r["audyt_otwarc"]["pod_tests"] == [] and r["audyt_otwarc"]["oracle"] == [] and K13["status"] == "PASS"
    assert not any(p.startswith("tests/") or "technical-oracles" in p for p in r["audyt_otwarc"]["pliki"])
    assert r["status"] == "PASS" and all(r["kontrole"][f"K{i}"]["status"] == "PASS" for i in range(1, 14))
    assert not (out / "wykres_blad.txt").exists()
    from PIL import Image
    im = Image.open(out / "K04_4_0D.png")
    assert im.size[0] >= 1200 and im.size[1] >= 800


def test_K1_wejscia(run):
    out, r = run
    w = out / "wejscia"
    pary = {"P_LI-E1.csv": P_CSV, "P_LI-E1.json": f"{K034}/wejscie_P5/P_LI-E1.json", "moc_LI-E1.json": MOC_JSON,
            "moc_LI-E1.csv": MOC_CSV, "K01_results.json": K01_RES, "LI-CYL_case.json": LICYL, "case.json": CARD_REL,
            "LI2017.json": "zrodla/karty_prob/LI2017.json"}
    for kop, rel in pary.items():
        assert shaf(w / kop) == shaf(ROOT / rel), kop
        assert r["wejscia_sha256"][rel] == r["wejscia_sha256_po"][rel] == shaf(ROOT / rel), rel
    assert shaf(w / "P_LI-E1.json") == P_JSON_SHA and shaf(w / "moc_LI-E1.json") == MOC_JSON_SHA and shaf(w / "LI-CYL_case.json") == LICYL_SHA
    karta = json.loads((w / "case.json").read_text(encoding="utf-8"))
    rm = karta["source"]["rekord_M07"]
    assert (rm["sha256_csv"], rm["sha256_json"], rm["zgodny_z"]["sha256_json"]) == (P_CSV_SHA, P_JSON_SHA, MOC_JSON_SHA)
    assert karta["objetosc"]["zrodlo"]["sha256"] == K01_SHA and karta["geometria"]["zrodlo"]["sha256"] == LICYL_SHA
    assert index_status(K034.split("/")[1]) == "ODEBRANY" and index_status(K01.split("/")[1]) == "ODEBRANY_TECH"
    assert r["kontrole"]["K1"]["status"] == "PASS"


def test_K2_rekord_M07(run, wz):
    out, r = run
    s = csv_kol(out / "0D/moc_LI-E1.csv")
    z = csv_kol(ROOT / MOC_CSV)
    assert len(s["t_s"]) == len(z["t_s"]) == N_PKT
    E_run = cum_trapz(s["t_s"], s["P_W"])[-1]
    E_k034 = json.loads((ROOT / MOC_JSON).read_text(encoding="utf-8"))["E_J"]
    assert abs(E_run - E_k034) <= TOL_REK * E_k034, (E_run, E_k034)
    assert abs(wz["E"][-1] - E_k034) <= TOL_REK * E_k034
    meta = json.loads((out / "0D/moc_LI-E1.json").read_text(encoding="utf-8"))
    assert meta["port"] == PORT and meta["luki_s"] == [] and meta["okno_s"] == list(OKNO) and meta["schemat"] == "M07-moc-v1"
    assert abs(meta["E_J"] - E_k034) <= TOL_REK * E_k034
    K2 = r["kontrole"]["K2"]
    assert K2["n"] == K2["n_K034"] == N_PKT and abs(K2["E_J"] - E_k034) <= TOL_REK * E_k034 and K2["status"] == "PASS"


def test_K3_karta(run, wz):
    out, r = run
    k = json.loads((out / "wejscia/case.json").read_text(encoding="utf-8"))
    fl = k["fluid"]
    assert k["schemat"] == "karta-0D-v1" and k["geometria"]["typ"] == "walec"
    assert (k["geometria"]["diameter_m"], k["geometria"]["length_m"]) == (wz["D"], wz["L"])
    assert k["objetosc"]["V_m3"] == wz["V"] and k["objetosc"]["rodzaj"] == "eksport_geometrii"
    assert abs(wz["V"] / (math.pi * (wz["D"] / 2) ** 2 * wz["L"]) - 1) <= TOL_V
    assert (fl["gamma"], fl["R_J_kgK"], fl["initial_p_abs_Pa"], fl["initial_T_K"]) == (GAMMA, R, P0, T0)
    assert fl["nazwa"] == "powietrze" and "air with ambient pressure" in fl["pochodzenie"]["nazwa"]["cytat"]["tekst"]
    for p in ("gamma", "R_J_kgK", "initial_p_abs_Pa", "initial_T_K"):
        assert fl["pochodzenie"][p]["etykieta"] == ETYK and fl["pochodzenie"][p]["zalozenie"], p
    assert k["otoczenie"]["p_abs_Pa"] == P0 and k["otoczenie"]["pochodzenie"]["etykieta"] == ETYK
    assert k["source"]["kp"] == KP and k["source"]["kp_pochodzenie"].startswith("start M01")
    reg = r["wynik"]["region"]
    assert reg["V_m3"] == wz["V"] and (reg["gamma"], reg["R_J_kgK"], reg["p0_abs_Pa"], reg["T0_K"]) == (GAMMA, R, P0, T0)
    for rej in (r["wynik"]["rejestr_energii"], json.loads((out / "0D/rejestr_energii.json").read_text(encoding="utf-8"))):
        assert rej["kp"] == KP and rej["region"] == "gaz"
        assert abs(rej["Q_gaz_J"] - KP * wz["E"][-1]) <= TOL_REK * wz["E"][-1]
    assert r["kontrole"]["K3"]["status"] == "PASS"


def test_K4_dp_koncowe(run, wz, serie):
    out, r = run
    s, _ = serie
    dpk = s["p_abs_Pa"][-1] - s["p_abs_Pa"][0]
    assert s["p_abs_Pa"][0] == P0
    assert abs(dpk - wz["dpk"]) / wz["dpk"] <= LIMIT, (dpk, wz["dpk"])
    for v in (r["kontrole"]["K4"]["dp_k_Pa"], r["wynik"]["dp_k_Pa"]):
        assert abs(v - wz["dpk"]) / wz["dpk"] <= LIMIT and abs(v - dpk) <= 1e-9 * wz["dpk"], (v, dpk)
    assert r["kontrole"]["K4"]["status"] == "PASS"


def test_K5_dp_w_czasie(run, wz, serie):
    out, r = run
    s, _ = serie
    t, dp = s["t_s"], s["p_abs_Pa"] - s["p_abs_Pa"][0]
    assert len(t) == N_PKT
    dpw = np.interp(t, wz["t"], wz["dp"])
    assert float(np.max(np.abs(dp - dpw))) / wz["dpk"] <= LIMIT
    for c in CHWILE_S:
        k = int(np.argmin(np.abs(t - c)))
        assert abs(t[k] - c) < 1e-12, c
        assert abs(dp[k] - dpw[k]) / wz["dpk"] <= LIMIT, c
    assert r["kontrole"]["K5"]["status"] == "PASS"


def test_K6_dT_i_masa(run, wz, serie):
    out, r = run
    s, _ = serie
    dT = s["T_K"][-1] - s["T_K"][0]
    assert s["T_K"][0] == pytest.approx(T0, abs=1e-9)
    assert abs(dT - wz["dT"]) / wz["dT"] <= LIMIT, (dT, wz["dT"])
    assert float(np.max(np.abs(s["m_kg"] - wz["m0"]))) / wz["m0"] <= TOL_M
    assert abs(r["kontrole"]["K6"]["dT_k_K"] - wz["dT"]) / wz["dT"] <= LIMIT and r["kontrole"]["K6"]["status"] == "PASS"


def test_K7_M06_cisnienia(run, wz, serie):
    out, r = run
    s, head = serie
    c = csv_kol(out / "0D/cisnienia.csv")
    assert np.array_equal(c["t_s"], s["t_s"]) and np.array_equal(c["p_abs_Pa"], s["p_abs_Pa"])
    assert float(np.max(np.abs(c["p_rise_Pa"] - (s["p_abs_Pa"] - P0)))) <= TOL_M06 * wz["dpk"]
    assert float(np.max(np.abs(c["p_gauge_Pa"] - (s["p_abs_Pa"] - P0)))) <= TOL_M06 * wz["dpk"]     # otoczenie = p₀ (karta)
    assert head == "# typ=srednia_komory;nosnik=region:gaz"
    ty = r["kontrole"]["K7"]["typy"]
    assert ty["p_rise"][0] == "przyrost" and "GAZ_p0" in ty["p_rise"][1]
    assert ty["p_gauge"][0] == "wzgledem_otoczenia" and "otoczenie" in ty["p_gauge"][1]
    assert r["wynik"]["nosnik"] == "region:gaz" and r["wynik"]["typ"] == "srednia_komory" and r["kontrole"]["K7"]["status"] == "PASS"


def test_K8_P_ujemne_przez_M08(run, wz):
    out, r = run
    z = csv_kol(out / "0D/zrodlo_gaz.csv")
    assert np.array_equal(z["t_s"], wz["t"]) and np.array_equal(z["P_luk_W"], wz["P"])
    assert float(np.max(np.abs(z["Q_gaz_W"] - KP * wz["P"]))) <= TOL_Q * float(np.max(np.abs(z["Q_gaz_W"])))
    assert int(np.sum(wz["P"] < 0)) == int(np.sum(z["Q_gaz_W"] < 0)) == N_UJEMNE
    K8 = r["kontrole"]["K8"]
    assert K8["n_P_ujemne"] == K8["n_Q_ujemne"] == N_UJEMNE and K8["status"] == "PASS"
    assert K8["P_min_W"] == float(np.min(wz["P"]))


def test_K9_koniec_zapisu(run, wz, serie):
    out, r = run
    s, _ = serie
    assert s["t_s"][0] == OKNO[0] and s["t_s"][-1] == OKNO[1] == wz["t"][-1]
    K9 = r["kontrole"]["K9"]
    assert K9["okno_solvera_s"] == list(OKNO) == K9["dziedzina_rekordu_s"] and K9["P_koniec_W"] == float(wz["P"][-1])
    assert K9["status"] == "PASS"


def test_K10_wrazliwosc_p0_T0(run, wz, serie):
    out, r = run
    s, _ = serie
    dpk = s["p_abs_Pa"][-1] - s["p_abs_Pa"][0]
    W = r["kontrole"]["K10"]["warianty"]
    assert set(W) == set(WAR_P0) | set(WAR_T0)
    for n, v in W.items():
        p0, t0 = P0 * WAR_P0.get(n, 1.0), T0 + WAR_T0.get(n, 0.0)
        k = json.loads((out / "warianty" / f"{n}.json").read_text(encoding="utf-8"))
        assert k["fluid"]["initial_p_abs_Pa"] == pytest.approx(p0, rel=1e-12) and k["fluid"]["initial_T_K"] == pytest.approx(t0, rel=1e-12)
        assert k["otoczenie"]["p_abs_Pa"] == pytest.approx(p0, rel=1e-12)
        assert abs(v["dp_k_Pa"] / dpk - 1) <= TOL_ZERO, n
        dTw = KP * wz["E"][-1] / ((p0 * wz["V"] / (R * t0)) * wz["cv"])
        assert abs(v["dT_k_K"] - dTw) / dTw <= LIMIT, n
    assert r["kontrole"]["K10"]["status"] == "PASS"


def test_K11_wariant_V(run, wz, serie):
    out, r = run
    s, _ = serie
    dpk = s["p_abs_Pa"][-1] - s["p_abs_Pa"][0]
    K11 = r["kontrole"]["K11"]
    assert K11["V_wariant_m3"] == wz["V_pub"]
    assert abs(K11["dp_k_Pa"] / dpk - wz["V"] / wz["V_pub"]) <= TOL_ZERO
    k = json.loads((out / "warianty/V0.311.json").read_text(encoding="utf-8"))
    assert k["objetosc"]["V_m3"] == wz["V_pub"] and k["objetosc"]["rodzaj"] == "wariant" and K11["status"] == "PASS"


def test_K12_przypadki_bledne(run):
    from arcflash import luk, zerod
    from arcflash.czas import CzasError
    out, r = run
    X = r["kontrole"]["K12"]["przypadki"]
    ocz = {"X1": "E_PORT", "X2": "E_LUKA", "X3": "E_EKSTRAPOLACJA", "X3b": "E_EKSTRAPOLACJA", "X4": "E_OBJETOSC", "X5": "E_PARAMETR"}
    for k, kod in ocz.items():
        assert X[k]["odmowa"] and X[k]["kod"] == kod and X[k]["zgodny"], (k, X[k])
    assert X["X3b"]["wywolania_zrodla"] == 0 and X["X2"]["usuniete_probki"] > 0
    with pytest.raises(CzasError) as e:
        luk.replay(out / "wejscia/P_LI-E1.csv", "LI2017/E2/luk", OKNO)
    assert e.value.kod == "E_PORT"
    for plik, kod in (("X4_case.json", "E_OBJETOSC"), ("X5_case.json", "E_PARAMETR")):
        with pytest.raises(zerod.ZeroDError) as e:
            zerod.region_z_karty(out / "bledne" / plik)
        assert e.value.kod == kod, plik
    assert r["kontrole"]["K12"]["status"] == "PASS"


# ---------- TECH: warstwa definicji (dane syntetyczne) ----------
def _karta(tmp_path, nazwa, **zm):
    d = {"schemat": "karta-0D-v1", "case_id": "TECH-WALEC", "geometria": {"typ": "walec", "diameter_m": 1.0, "length_m": 2.0},
         "fluid": {"gamma": 1.3, "R_J_kgK": 300.0, "initial_p_abs_Pa": 90000.0, "initial_T_K": 280.0,
                   "pochodzenie": {k: {"etykieta": "TECH"} for k in ("gamma", "R_J_kgK", "initial_p_abs_Pa", "initial_T_K")}},
         "otoczenie": {"p_abs_Pa": 95000.0}}
    for k, v in zm.items():
        if v is None:
            d.pop(k)
        else:
            d[k] = v
    p = tmp_path / f"{nazwa}.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p, d


def test_T1_walec(tmp_path):
    from arcflash import zerod
    p, d = _karta(tmp_path, "a")
    assert zerod.region_z_karty(p).V_m3 == pytest.approx(math.pi / 2, rel=1e-15)
    Vg = math.pi / 2
    zr = {"run_id": "TECH"}
    p, _ = _karta(tmp_path, "b", objetosc={"V_m3": Vg * (1 + 1e-7), "rodzaj": "eksport_geometrii", "zrodlo": zr})
    assert zerod.region_z_karty(p).V_m3 == Vg * (1 + 1e-7)
    p, _ = _karta(tmp_path, "c", objetosc={"V_m3": 2.0, "rodzaj": "wariant", "zrodlo": zr})
    assert zerod.region_z_karty(p).V_m3 == 2.0
    zle = {"d": ({"objetosc": {"V_m3": Vg * (1 + 2e-6), "rodzaj": "eksport_geometrii", "zrodlo": zr}}, "E_OBJETOSC"),
           "e": ({"objetosc": {"V_m3": Vg, "rodzaj": "eksport_geometrii"}}, "E_PARAMETR"),
           "f": ({"objetosc": {"V_m3": Vg, "rodzaj": "inny", "zrodlo": zr}}, "E_PARAMETR"),
           "g": ({"geometria": {"typ": "prostopadloscian", "diameter_m": 1.0, "length_m": 2.0}}, "E_PARAMETR")}
    for n, (zm, kod) in zle.items():
        p, _ = _karta(tmp_path, n, **zm)
        with pytest.raises(zerod.ZeroDError) as e:
            zerod.region_z_karty(p)
        assert e.value.kod == kod, n
    p, d = _karta(tmp_path, "h")
    d["fluid"]["pochodzenie"].pop("gamma")
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(zerod.ZeroDError) as e:
        zerod.region_z_karty(p)
    assert e.value.kod == "E_PARAMETR" and "gamma" in str(e.value)


def test_T2_otoczenie_rozne_od_p0(tmp_path):
    from arcflash import bc
    p, _ = _karta(tmp_path, "bc")
    st = bc.stan_gazu(bc.z_karty_przypadku(p), 92000.0, 0.01, "TECH")
    assert st.p_rise("gaz") == pytest.approx(2000.0, abs=1e-9)
    assert st.p_gauge("gaz") == pytest.approx(-3000.0, abs=1e-9)
    assert st.sciany == {}
    z = {(x["wielkosc"], x["obiekt"]): x for x in st.zestawienie()}
    assert z[("p_gauge", "gaz")]["typ"] == "wzgledem_otoczenia" and "otoczenie" in z[("p_gauge", "gaz")]["odniesienie"]
    assert z[("p_rise", "gaz")]["typ"] == "przyrost" and z[("p_abs", "otoczenie")]["t_s"] == 0.01


def test_T3_straznik_T39_brak_literalow():
    for f in ("k04_4.py", "zerod.py", "bc.py", "energia.py"):
        s = (ROOT / "arcflash" / f).read_text(encoding="utf-8")
        assert not re.search(r"(?<![\d.])(1e5|1\.0e5|100000(\.0)?|101325(\.0)?|1\.01325e5|293\.15)(?![\d.])", s), f

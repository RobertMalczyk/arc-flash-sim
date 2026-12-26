"""K09.1 — karta REF-PAIR i wzorce analityczne portu w 0D: T10 (statycznie i wypływ krytyczny), T31 0D, T42 V2, T08 V2 0D.
Kryteria: raporty/K09_1_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K09_1_wzorzec.json (tools/wzorce_K09_1.py,
sformułowanie przez liczbę Macha, bez importu arcflash) i inputs/startowe/reference/technical-oracles.json (właściciel, REF-PAIR).
Wartości liczone z plików na dysku (serie, księgi, kopie X); results.json służy tylko do lokalizacji plików i porównań krzyżowych."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from arcflash import port, zerod
from arcflash.manifest import sha256_file
from arcflash.runmgr import RunManager
from arcflash.verify import bilans_komor

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K09_1_wzorzec.json").read_text(encoding="utf-8"))
OR = json.loads((ROOT / "inputs/startowe/reference/technical-oracles.json").read_text(encoding="utf-8"))["REF-PAIR"]
KARTY = {"A": "inputs/startowe/models/REF-PAIR/case.json", "B": "inputs/fixture_TECH/K09_1/case_nierowne.json",
         "C": "inputs/fixture_TECH/K09_1/case_nierowne_odwr.json", "D": "inputs/fixture_TECH/K09_1/case_zamkniety.json",
         "F": "inputs/fixture_TECH/K09_1/case_wyplyw_krytyczny.json"}
T31 = {"A": WZ["A_REF_PAIR"], "B": WZ["B_nierowne"], "C": WZ["C_nierowne_odwr"]}
LIM_MDOT, LIM_0D, LIM_P, LIM_M, LIM_E = 0.02, 0.005, 0.02, 0.005, 0.02     # T10, plan s. 9 (0D), T31/T42, T08
TOL = {"p_Pa": 1.0, "T_K": 0.003}                                            # spec: test stałości
KOMORY = ("komora_1", "komora_2")
POLA_3D = (".vtu", ".vtk", ".vtp", ".pvd", ".pvtu", ".foam", ".frd", ".xdmf", ".h5", ".hdf5")


def rel(a, b):
    return abs(a - b) / abs(b)


def _d(out, r, pid) -> Path:
    return out / "biegi" / r["przypadki"][pid]["run_id"] / "0D"


def _s(out, r, pid, k):
    return zerod.wczytaj_serie(_d(out, r, pid) / f"serie_{k}.csv")


def _k(out, r, pid):
    return zerod.wczytaj_ksiege(_d(out, r, pid) / "ksiega_port_12.csv")


def _bilans(out, r, pid, tol=TOL):
    d = _d(out, r, pid)
    return bilans_komor({k: d / f"serie_{k}.csv" for k in KOMORY}, sorted(d.glob("ksiega_*.csv")), ROOT / KARTY[pid], stalosc_tol=tol)


def _wyplyw(t):
    """Wzór zamknięty wypływu dławionego (spec) z parametrów fixture."""
    f = WZ["F_parametry"]
    g, R = 1.4, 287.0
    C = f["Cd"] * f["A_m2"] * math.sqrt(g / R) * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))
    k = g * C * R * math.sqrt(f["T10_K"]) / f["V1_m3"]
    x = (1 + (g - 1) / (2 * g) * k * t) ** (-2 * g / (g - 1))
    p, T = f["p10_Pa"] * x, f["T10_K"] * x ** ((g - 1) / g)
    return p, T, C * p / math.sqrt(T)


# ---------- W0: wzorce i wejścia ----------
def test_W0_wzorce_ze_specyfikacji():
    """Fixture zgodne z rachunkiem ręcznym ze specyfikacji i z kartami TECH."""
    assert rel(WZ["pi_kryt"], 0.528282) <= 1e-6 and rel(WZ["mdot_kryt_120kPa_300K"], 0.28003) <= 1e-4
    assert rel(WZ["stala_0_0404"], 0.0404184) <= 1e-6 and rel(WZ["F_k_1_s"], 2.81287) <= 1e-5
    assert rel(WZ["P1"]["dp_12Pa"]["mdot"], 0.0057836) <= 1e-3          # granica nieściśliwa
    assert rel(WZ["P1"]["pi_0.8333"]["mdot"], 0.171204 / 0.8) <= 1e-5     # K04.3 ṁ(0) / Cd
    for k in WZ["P2"]:
        assert WZ["P2"][k]["mdot"] == WZ["mdot_kryt_120kPa_300K"]
    assert rel(WZ["F"]["t_1.0"]["p1_Pa"], 28199.07) <= 1e-6 and rel(WZ["F"]["t_1.0"]["T1_K"], 152.660) <= 1e-5
    for v in WZ["F"].values():
        if isinstance(v, dict):
            p, T, m = _wyplyw(v["t_s"])
            assert rel(v["p1_Pa"], p) <= 1e-12 and rel(v["T1_K"], T) <= 1e-12 and rel(v["mdot"], m) <= 1e-12
    assert rel(WZ["B_nierowne"]["p_f_Pa"], 116666.667) <= 1e-8 and rel(WZ["B_nierowne"]["T_f_K"][0], 257.18186) <= 1e-7
    assert rel(WZ["C_nierowne_odwr"]["p_f_Pa"], 141666.667) <= 1e-8 and rel(WZ["C_nierowne_odwr"]["T_f_K"][1], 295.14050) <= 1e-7
    assert WZ["A_REF_PAIR"]["p_f_Pa"] == OR["p_final_each_abs_Pa"]
    f = json.loads((ROOT / KARTY["F"]).read_text(encoding="utf-8"))
    pf = WZ["F_parametry"]
    assert (f["volumes_m3"], f["p_abs_Pa"], f["initial_T_K"][0], f["Cd"], f["port_area_m2"]) == \
        ([pf["V1_m3"], pf["V2_m3"]], [pf["p10_Pa"], pf["p20_Pa"]], pf["T10_K"], pf["Cd"], pf["A_m2"])
    for pid, w in T31.items():
        c = json.loads((ROOT / KARTY[pid]).read_text(encoding="utf-8"))
        assert c["initial_T_K"][0] == c["initial_T_K"][1] and c["initial_action"] == "open port at t=0"
        assert rel((c["p_abs_Pa"][0] * c["volumes_m3"][0] + c["p_abs_Pa"][1] * c["volumes_m3"][1]) / sum(c["volumes_m3"]), w["p_f_Pa"]) <= 1e-12
    assert json.loads((ROOT / KARTY["D"]).read_text(encoding="utf-8"))["initial_action"] == "port closed"


def test_W1_wejscia_przebiegi_i_specyfikacja(k091_run):
    out, r = k091_run
    assert r["stage"] == "K09" and r["rodzaj"] == "TECH"
    for rel_, sha in r["wejscia_sha256"].items():
        assert sha256_file(ROOT / rel_) == sha, rel_
    assert set(KARTY.values()) <= set(r["wejscia_sha256"])
    assert r["spec"]["sha256"] == sha256_file(ROOT / r["spec"]["file"])
    mgr = RunManager(out / "biegi")
    for pid in KARTY:
        p = r["przypadki"][pid]
        assert p["kod_wyjscia"] == 0 and p["karta"] == KARTY[pid], pid
        assert mgr.verify(p["run_id"])["ok"], pid
        man = json.loads((out / "biegi" / p["run_id"] / "run.json").read_text(encoding="utf-8"))
        assert sha256_file(ROOT / KARTY[pid]) in json.dumps(man), pid


# ---------- T10 statycznie ----------
def test_T10_P1_P2_wydatek_podkrytyczny_i_plateau(k091_run):
    _, r = k091_run
    T = r["T10_statycznie"]
    assert (T["Cd"], T["A_m2"], T["p_t_Pa"], T["T_t_K"]) == (1.0, 0.001, 120e3, 300.0)
    for grp in ("P1", "P2"):
        assert set(T[grp]) == set(WZ[grp]), grp
        for k, w in WZ[grp].items():
            v = T[grp][k]
            assert v["p_odb_Pa"] == pytest.approx(w["p_odb_Pa"], rel=1e-12), k
            assert rel(v["mdot"], w["mdot"]) <= LIM_MDOT, (k, v["mdot"], w["mdot"])
            assert v["mdot"] == port.wydatek(120e3, 300.0, v["p_odb_Pa"], 300.0, 1.0, 0.001, 1.4, 287.0)["mdot"], k   # wynik = prawo
            assert v["rezim"] == ("krytyczny" if grp == "P2" else "podkrytyczny"), k
    m = [v["mdot"] for v in T["P2"].values()]
    assert max(m) / min(m) - 1.0 <= 1e-12                                   # plateau
    c = T["ciaglosc"]
    assert rel(c["pi_kryt"], WZ["pi_kryt"]) <= 1e-12
    assert abs(c["przed"] - c["po"]) / WZ["mdot_kryt_120kPa_300K"] <= 1e-9


def test_T10_P3_rewers_P4_zera(k091_run):
    _, r = k091_run
    T = r["T10_statycznie"]
    w = WZ["P1"]["pi_0.8333"]["mdot"]
    ab, ba = T["P3"]["a_100kPa_350K_b_120kPa_300K"], T["P3"]["a_120kPa_300K_b_100kPa_350K"]
    assert ab["mdot"] < 0 and rel(-ab["mdot"], w) <= LIM_MDOT and ab["dawca"] == "b"
    assert ba["mdot"] > 0 and rel(ba["mdot"], w) <= LIM_MDOT and ba["dawca"] == "a"
    cp = 1.4 * 287.0 / 0.4
    assert rel(ab["h_t"], cp * 300.0) <= 1e-12 and rel(ab["Hdot"], ab["mdot"] * cp * 300.0) <= 1e-12
    for k, z in T["P4"].items():
        assert z["mdot"] == 0.0 and z["Hdot"] == 0.0, k
    for args in ((110e3, 300.0, 110e3, 350.0), (110e3, 300.0, 110e3, 300.0)):
        z = port.wydatek(*args, 1.0, 0.001, 1.4, 287.0)
        assert z["mdot"] == 0.0 and z["Hdot"] == 0.0


def test_T10_P5_pas_regularyzacji_P6_Cd(k091_run):
    _, r = k091_run
    T = r["T10_statycznie"]
    assert T["P5_info"]["dp_lin_Pa"] == 10.0 and T["prawo"]["wersja"] == "1"
    ref = T["P5_info"]["mdot_dp_lin_kg_s"]
    prev = 0.0
    for k in sorted(T["P5"], key=lambda k: T["P5"][k]["dp_Pa"]):
        v = T["P5"][k]
        assert v["plus"]["rezim"] == "liniowy" and 0.0 < v["plus"]["mdot"] < ref and v["plus"]["mdot"] > prev, k
        assert v["minus"]["mdot"] == -v["plus"]["mdot"], k
        prev = v["plus"]["mdot"]
    assert rel(T["P6"]["stosunek"], 0.5) <= 1e-12


# ---------- T10 dynamicznie: wypływ dławiony F ----------
def test_T10_F_wyplyw_krytyczny_kazda_chwila(k091_run):
    out, r = k091_run
    s, k = _s(out, r, "F", "komora_1"), _k(out, r, "F")
    assert s["t_s"].size == 1001 and abs(s["t_s"][-1] - 1.0) < 1e-12 and np.array_equal(s["t_s"], k["t_s"])
    ep = eT = em = 0.0
    for t, p, T, m in zip(s["t_s"], s["p_abs_Pa"], s["T_K"], k["mdot_kg_s"]):
        pw, Tw, mw = _wyplyw(float(t))
        ep, eT, em = max(ep, rel(p, pw)), max(eT, rel(T, Tw)), max(em, rel(m, mw))
    assert ep <= LIM_0D and eT <= LIM_0D and em <= LIM_MDOT, (ep, eT, em)
    assert all(x == "krytyczny" for x in k["rezim"]) and all(x == "komora_1→komora_2" for x in k["kierunek"])
    for t, w in ((0.25, WZ["F"]["t_0.25"]), (1.0, WZ["F"]["t_1.0"])):
        i = int(np.argmin(np.abs(s["t_s"] - t)))
        assert rel(s["p_abs_Pa"][i], w["p1_Pa"]) <= LIM_0D and rel(s["T_K"][i], w["T1_K"]) <= LIM_0D
    s2 = _s(out, r, "F", "komora_2")
    assert rel(s2["p_abs_Pa"][-1], WZ["F"]["odbiornik_p2_1s_Pa"]) <= LIM_0D
    assert s2["p_abs_Pa"][-1] / s["p_abs_Pa"][-1] < WZ["pi_kryt"]


# ---------- T31 0D ----------
@pytest.mark.parametrize("pid", ["A", "B", "C"])
def test_T31_wyrownanie_i_stan_koncowy(k091_run, pid):
    out, r = k091_run
    w = T31[pid]
    S = {kk: _s(out, r, pid, kk) for kk in KOMORY}
    for n, kk in enumerate(KOMORY):
        assert rel(S[kk]["p_abs_Pa"][-1], w["p_f_Pa"]) <= LIM_P, (pid, kk)
        assert rel(S[kk]["T_K"][-1], w["T_f_K"][n]) <= LIM_0D, (pid, kk)
        assert rel(r["przypadki"][pid]["wyniki"]["regiony"][kk]["p_k_Pa"], S[kk]["p_abs_Pa"][-1]) <= 1e-12, (pid, kk)
    assert abs(S["komora_1"]["p_abs_Pa"][-1] - S["komora_2"]["p_abs_Pa"][-1]) / w["p_f_Pa"] <= LIM_P
    k = _k(out, r, pid)
    znak = -1.0 if w["dawca"] == "komora_2" else 1.0
    pl = k["mdot_kg_s"] != 0.0
    assert pl.sum() > 0 and np.all(znak * k["mdot_kg_s"][pl] > 0), pid
    for m, kier in zip(k["mdot_kg_s"], k["kierunek"]):
        assert kier == ("0" if m == 0.0 else "komora_1→komora_2" if m > 0 else "komora_2→komora_1")
    assert rel(znak * k["M_kum_kg"][-1], w["M_transport_kg"]) <= LIM_M


@pytest.mark.parametrize("pid", ["A", "B", "C"])
def test_T31_brak_podwojnego_strumienia(k091_run, pid):
    out, r = k091_run
    b = _bilans(out, r, pid)
    assert b["domena"]["suma_portow_wewnetrznych_kg"] == 0.0 and list(b["porty"]) == ["port_12"]
    assert rel(abs(b["porty"]["port_12"]["H_J"]), T31[pid]["H_transport_J"]) <= LIM_E


def test_T31_N3_srednia_arytmetyczna_odrzucona(k091_run):
    _, r = k091_run
    n3 = r["N"]["N3"]["p_final_Pa"]
    assert n3 == WZ["B_nierowne"]["srednia_arytm_Pa"] and rel(n3, WZ["B_nierowne"]["p_f_Pa"]) > LIM_P


# ---------- T42 V2 ----------
def test_T42_V2_p_koncowe_typ_F06_i_brak_pol_3D(k091_run):
    out, r = k091_run
    for kk in KOMORY:
        assert rel(_s(out, r, "A", kk)["p_abs_Pa"][-1], OR["p_final_each_abs_Pa"]) <= LIM_P
    c = json.loads((ROOT / KARTY["D"]).read_text(encoding="utf-8"))
    for n, kk in enumerate(KOMORY):
        s = _s(out, r, "D", kk)
        assert rel(s["p_abs_Pa"][-1], c["p_abs_Pa"][n]) <= LIM_P
    for pid in KARTY:
        for kk in KOMORY:
            m = _s(out, r, pid, kk)["meta"]
            assert m == {"typ": "srednia_komory", "nosnik": f"region:{kk}"}, (pid, kk)
    ob = json.loads((_d(out, r, "A") / "obserwacje.json").read_text(encoding="utf-8"))
    for k in ("U_punkt", "U_srednia", "p_punkt"):
        assert ob[k]["status"] == "nieobsługiwane" and ob[k]["kod"] == "E_NIEOBSLUGIWANE" and ob[k]["wartosci"] is None, k
    s = _s(out, r, "A", "komora_1")
    assert ob["p_srednia_komora_1"]["status"] == "ok" and np.allclose(ob["p_srednia_komora_1"]["wartosci"], s["p_abs_Pa"], rtol=0, atol=0)
    pola = [p for p in out.rglob("*") if p.is_file() and (p.suffix.lower() in POLA_3D or p.name == "U")]
    assert pola == [] and r["pola_3D"]["liczba"] == 0


# ---------- T08 V2 0D ----------
@pytest.mark.parametrize("pid", ["A", "B", "C", "F"])
def test_T08_bilans_kazda_chwila(k091_run, pid):
    out, r = k091_run
    b = _bilans(out, r, pid)
    assert b["status"] == "PASS" and b["kod"] is None and b["n_chwil"] == 1001 and b.get("tryb") is None, b.get("powod")
    for kk in list(KOMORY):
        assert b["regiony"][kk]["max_rm"] <= LIM_M and b["regiony"][kk]["max_re"] <= LIM_E, kk
    assert b["domena"]["max_rm"] <= LIM_M and b["domena"]["max_re"] <= LIM_E
    assert r["przypadki"][pid]["bilans"]["status"] == "PASS"


def test_T08_D_zamkniety_port_stalosc(k091_run):
    out, r = k091_run
    k = _k(out, r, "D")
    assert k["t_s"].size == 1001 and np.all(k["mdot_kg_s"] == 0.0) and np.all(k["Hdot_W"] == 0.0)
    assert set(k["rezim"]) == {"zamkniety"} and set(k["kierunek"]) == {"0"} and k["M_kum_kg"][-1] == 0.0
    c = json.loads((ROOT / KARTY["D"]).read_text(encoding="utf-8"))
    for n, kk in enumerate(KOMORY):
        s = _s(out, r, "D", kk)
        assert np.max(np.abs(s["p_abs_Pa"] - c["p_abs_Pa"][n])) <= TOL["p_Pa"]
        assert np.max(np.abs(s["T_K"] - c["initial_T_K"][n])) <= TOL["T_K"]
    b = _bilans(out, r, "D")
    assert b["status"] == "PASS" and b["tryb"] == "stalosc" and b["n_chwil"] == 1001
    assert b["domena"]["max_rm"] <= LIM_M
    assert r["przypadki"]["D"]["wyniki"]["karta"]["zamkniety"] is True
    assert r["przypadki"]["D"]["wyniki"]["porty"]["port_12"]["port"]["zamkniety"] is True


# ---------- przypadki błędne X i metody błędne N ----------
def test_X1_X2_X3_X6_bilanse_z_kopii(k091_run):
    out, r = k091_run
    X = r["X"]
    d = out / "X" / "X1"
    b = bilans_komor({kk: d / f"serie_{kk}.csv" for kk in KOMORY}, [d / "ksiega_port_12.csv"], ROOT / KARTY["D"], stalosc_tol=TOL)
    assert b["status"] == "FAIL" and b["kod"] == "E_STALOSC" and X["X1"]["T08"]["kod"] == "E_STALOSC"
    s = zerod.wczytaj_serie(d / "serie_komora_1.csv")
    assert np.max(np.abs(s["p_abs_Pa"] - 120000.0)) == pytest.approx(5.0, abs=1e-9)
    dD = _d(out, r, "D")
    b = bilans_komor({kk: dD / f"serie_{kk}.csv" for kk in KOMORY}, [dD / "ksiega_port_12.csv"], ROOT / KARTY["D"])
    assert b["status"] == "BLOCKED" and b["kod"] == "E_BRAK_DANYCH" and X["X2"]["T08"]["kod"] == "E_BRAK_DANYCH"
    d3, dF = out / "X" / "X3", _d(out, r, "F")
    b = bilans_komor({kk: dF / f"serie_{kk}.csv" for kk in KOMORY}, sorted(d3.glob("ksiega_*.csv")), ROOT / KARTY["F"])
    assert len(list(d3.glob("ksiega_*.csv"))) == 2 and b["status"] == "FAIL" and b["kod"] == "E_PORT_DUPLIKAT"
    d6 = out / "X" / "X6"
    b = bilans_komor({kk: d6 / f"serie_{kk}.csv" for kk in KOMORY}, [d6 / "ksiega_port_12.csv"], ROOT / KARTY["B"], stalosc_tol=TOL)
    assert b["status"] == "FAIL" and b["kod"] == "E_BILANS_MASY" and X["X6"]["T08"]["kod"] == "E_BILANS_MASY"
    k6, kB = zerod.wczytaj_ksiege(d6 / "ksiega_port_12.csv"), _k(out, r, "B")
    assert np.array_equal(k6["mdot_kg_s"], 2.0 * kB["mdot_kg_s"])


def test_X4_X5_odmowy_przed_startem(k091_run):
    _, r = k091_run
    X = r["X"]
    assert X["X4"]["odmowa"] and X["X4"]["kod"] == "E_PARAMETR"
    assert all(X["X5"][k]["odmowa"] and X["X5"][k]["kod"] == "E_PORT" for k in ("NaN", "minus_1s", "zamkniety_tak"))
    assert X["wywolania_prawa_portu_X4_X5"] == 0
    with pytest.raises(zerod.ZeroDError) as e:
        zerod.siec_z_karty_pary(ROOT / "inputs/fixture_TECH/K09_1/case_akcja_t02.json")
    assert e.value.kod == "E_PARAMETR"
    reg, _, _ = zerod.siec_z_karty_pary(ROOT / KARTY["A"])
    for t, z in ((float("nan"), False), (-1.0, False), (0.0, "tak")):
        with pytest.raises(port.PortError) as e:
            port.sprawdz_porty([port.Port("port_12", "komora_1", "komora_2", 0.8, 0.001, t, z)], {x.id: x for x in reg})
        assert e.value.kod == "E_PORT"


def test_N1_N2_metody_bledne_odrzucone(k091_run):
    _, r = k091_run
    for k, v in r["N"]["N1"]["punkty"].items():
        assert rel(v["mdot"], WZ["P2"][k]["mdot"]) > LIM_MDOT, k
    n2 = r["N"]["N2"]
    e = max(rel(p, _wyplyw(t)[0]) for t, p in zip(n2["t_s"], n2["p1_Pa"]))
    assert e > LIM_0D


def test_wykres(k091_run):
    out, _ = k091_run
    assert (out / "K09_1_przebieg.png").stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()

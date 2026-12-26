"""K04.2 — gałąź 0D na REF-BOX: T07, T54 (V1 0D), T08; powtórka T19 i T18. Kryteria: raporty/K04_2_specyfikacja.md.
Wzorce czytane wyłącznie tutaj: inputs/startowe/reference/technical-oracles.json (właściciel) i tests/fixtures/T07_T08_T54_wzorzec.json."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from arcflash.manifest import sha256_file
from arcflash.runmgr import RunManager
from arcflash.verify import bilans_przebiegu

ROOT = Path(__file__).resolve().parents[1]
OR = json.loads((ROOT / "inputs/startowe/reference/technical-oracles.json").read_text(encoding="utf-8"))["REF-BOX"]
WZ = json.loads((ROOT / "tests/fixtures/T07_T08_T54_wzorzec.json").read_text(encoding="utf-8"))
CASE = ROOT / "inputs/startowe/models/REF-BOX/case.json"
POWER = ROOT / "inputs/startowe/models/REF-BOX/power.csv"
ZERO = ROOT / "inputs/fixture_TECH/T07/P_zero_1s.csv"
LIM = 0.005            # Katalog: T54 energia ±0,5%, M09 wobec wzoru ≤0,5%; T07 0D ≤0,5%
TOL_STALY = {"p_Pa": 0.005 * WZ["dp_Pa"], "T_K": 0.005 * WZ["dT_K"]}   # spec P4


def rel(a, b):
    return abs(a - b) / abs(b)


def _serie(path: Path) -> dict:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    head = lines[0].split(",")
    d = np.array([[float(x) for x in l.split(",")] for l in lines[1:]])
    return {h: d[:, i] for i, h in enumerate(head)}


def _glowny(out, r) -> Path:
    return out / "biegi" / r["glowny"]["run_id"]


# ---------- T54: M07/M08 energia ----------
def test_E1_energia_luku_M07(k042_run):
    out, r = k042_run
    m = json.loads((_glowny(out, r) / "0D" / "moc_REF-BOX.json").read_text(encoding="utf-8"))
    assert m["schemat"] == "M07-moc-v1" and m["tryb"] == "Replay" and m["status_E"] == "pelna" and m["luki_s"] == []
    assert rel(m["E_J"], OR["E_arc_J"]) <= LIM and rel(r["glowny"]["wyniki"]["m07"]["E_J"], OR["E_arc_J"]) <= LIM
    t, P = np.loadtxt(_glowny(out, r) / "0D" / "moc_REF-BOX.csv", delimiter=",", skiprows=1, unpack=True)   # z tabeli M07
    assert rel(float(np.sum(0.5 * (P[1:] + P[:-1]) * np.diff(t))), OR["E_arc_J"]) <= LIM


def test_E2_rejestr_energii_M08(k042_run):
    out, r = k042_run
    rej = json.loads((_glowny(out, r) / "0D" / "rejestr_energii.json").read_text(encoding="utf-8"))
    assert rel(rej["Q_gaz_J"], OR["Q_gas_J"]) <= LIM and rel(rej["E_straty_J"], WZ["E_straty_J"]) <= LIM
    assert rel(rej["E_luk_J"], OR["E_arc_J"]) <= LIM and abs(rej["E_luk_J"] - rej["Q_gaz_J"] - rej["E_straty_J"]) <= 1e-9 * rej["E_luk_J"]
    assert rej["kp"] == 0.5 and "source.kp" in rej["zrodlo_kp"] and rej["region"] == "gaz"
    z = np.loadtxt(_glowny(out, r) / "0D" / "zrodlo_gaz.csv", delimiter=",", skiprows=1)
    calka = lambda c: float(np.sum(0.5 * (z[1:, c] + z[:-1, c]) * np.diff(z[:, 0])))
    assert rel(calka(2), OR["Q_gas_J"]) <= LIM and rel(calka(1), OR["E_arc_J"]) <= LIM   # opublikowana seria Q̇gaz
    w = np.loadtxt(_glowny(out, r) / "wymiany.csv", delimiter=",", skiprows=1)            # straty widoczne raz
    assert rel(float(np.sum(0.5 * (w[1:, 1] + w[:-1, 1]) * np.diff(w[:, 0]))), WZ["E_straty_J"]) <= LIM


# ---------- T07 / T54: M09 wobec wzoru ----------
def test_P1_dp_i_p_koncowe(k042_run):
    out, r = k042_run
    w = r["glowny"]["wyniki"]
    s = _serie(_glowny(out, r) / "0D" / "serie_gaz.csv")
    for dp, pk in ((w["p_k_Pa"] - w["p0_Pa"], w["p_k_Pa"]), (s["p_abs_Pa"][-1] - s["p_abs_Pa"][0], s["p_abs_Pa"][-1])):
        assert rel(dp, OR["dp_Pa"]) <= LIM and abs(pk - OR["p_final_abs_Pa"]) <= LIM * OR["dp_Pa"]
    assert abs(s["t_s"][-1] - 0.1) < 1e-12 and rel(w["V_m3"], OR["V_m3"]) <= 1e-12


def test_P2_dT_koncowe(k042_run):
    out, r = k042_run
    w = r["glowny"]["wyniki"]
    s = _serie(_glowny(out, r) / "0D" / "serie_gaz.csv")
    assert rel(w["T_k_K"] - w["T0_K"], WZ["dT_K"]) <= LIM and rel(s["T_K"][-1] - s["T_K"][0], WZ["dT_K"]) <= LIM
    assert rel(w["m0_kg"], WZ["m0_kg"]) <= 1e-9 and abs(s["T_K"][0] - 300.0) <= 1e-9


def test_P3_srednie_komory_w_czasie(k042_run):
    out, r = k042_run
    s = _serie(_glowny(out, r) / "0D" / "serie_gaz.csv")
    t = s["t_s"]
    assert t.size == 101 and abs(t[0]) < 1e-15
    e_p = np.max(np.abs(s["p_abs_Pa"] - s["p_abs_Pa"][0] - WZ["dp_nachylenie_Pa_s"] * t)) / WZ["dp_Pa"]
    e_T = np.max(np.abs(s["T_K"] - s["T_K"][0] - WZ["dT_nachylenie_K_s"] * t)) / WZ["dT_K"]
    assert e_p <= LIM and e_T <= LIM
    assert np.max(np.abs(s["m_kg"] - WZ["m0_kg"])) / WZ["m0_kg"] <= 1e-9            # zamknięty zbiornik


def test_P4_bez_zrodla_stan_staly(k042_run):
    out, r = k042_run
    b = r["bez_zrodla"]
    s = _serie(out / b["serie"])
    assert b["kod_wyjscia"] == 0 and abs(s["t_s"][-1] - 1.0) < 1e-12
    w = s["t_s"] <= 0.1 + 1e-12
    for m in (w, np.ones_like(w)):
        assert np.max(np.abs(s["p_abs_Pa"][m] - 1e5)) <= TOL_STALY["p_Pa"] and np.max(np.abs(s["T_K"][m] - 300.0)) <= TOL_STALY["T_K"]
    assert max(b["max_dp_Pa_0_01"], b["max_dp_Pa_0_1"]) <= TOL_STALY["p_Pa"] and max(b["max_dT_K_0_01"], b["max_dT_K_0_1"]) <= TOL_STALY["T_K"]


def test_N_metody_bledne_wykryte(k042_run):
    _, r = k042_run
    for k in ("N1", "N2"):
        assert abs(r["N"][k]["dp_Pa"] - WZ[f"{k}_dp_Pa"]) <= 1e-6 and rel(r["N"][k]["dp_Pa"], OR["dp_Pa"]) > LIM


# ---------- T54: M06 zestawienie ciśnień, M14/M17/M19 ----------
def test_P5_cisnienia_bc(k042_run):
    out, r = k042_run
    z = {(x["wielkosc"], x["obiekt"]): x for x in r["glowny"]["wyniki"]["zestawienie_bc_koniec"]}
    pr, pg, dw = z[("p_rise", "gaz")], z[("p_gauge", "gaz")], z[("dp_wall", "panel_x_max")]
    for x in (pr, pg, dw):
        assert rel(x["Pa"], OR["dp_Pa"]) <= LIM and abs(x["t_s"] - 0.1) < 1e-12
    assert pr["typ"] == "przyrost" and "GAZ_p0" in pr["odniesienie"]
    assert pg["typ"] == "wzgledem_otoczenia" and "otoczenie_panelu" in pg["odniesienie"]
    assert dw["typ"] == "obciazenie_sciany" and "otoczenie_panelu" in dw["odniesienie"] and "[1, 0, 0]" in dw["wzor"]
    assert abs(z[("p_abs", "gaz")]["Pa"] - OR["p_final_abs_Pa"]) <= LIM * OR["dp_Pa"]
    c = np.genfromtxt(_glowny(out, r) / "0D" / "cisnienia_panel.csv", delimiter=",", names=True)
    s = _serie(_glowny(out, r) / "0D" / "serie_gaz.csv")
    assert c["dp_wall_panel_x_max_Pa"][0] == 0.0 and c["p_rise_Pa"][0] == 0.0
    assert np.max(np.abs(c["dp_wall_panel_x_max_Pa"] - (s["p_abs_Pa"] - 1e5))) <= LIM * OR["dp_Pa"]
    assert np.max(np.abs(c["p_rise_Pa"] - (s["p_abs_Pa"] - s["p_abs_Pa"][0]))) <= LIM * OR["dp_Pa"]
    assert np.all(c["dp_wall_panel_x_max_Pa"][1:] > 0)       # strona + = gaz, normalna +x: panel pchany na zewnątrz


def test_P6_nosnik_porownania_pochodzenie(k042_run):
    out, r = k042_run
    por = r["glowny"]["porownania"]
    assert len(por) == 6
    for p in por:
        assert p["nosnik"] and p["typ"] == "srednia_komory" and p["run_id"] == r["glowny"]["run_id"] and p["limit"] == LIM
        assert p["ok"] and p["e"] <= LIM and rel(p["wartosc"], p["wzor"]) <= LIM
    assert sum(p["nosnik"] == "region:gaz" for p in por) >= 3
    w = r["glowny"]["wyniki"]
    assert w["typ"] == "srednia_komory" and w["nosnik"] == "region:gaz"
    assert _glowny(out, r).joinpath("0D", "serie_gaz.csv").read_text(encoding="utf-8").startswith("# typ=srednia_komory;nosnik=region:gaz")
    for rel_p, sha in r["wejscia_sha256"].items():          # pochodzenie: migawki wejść = oryginały
        assert sha == sha256_file(ROOT / rel_p), rel_p
    meta = json.loads((_glowny(out, r) / "run.json").read_text(encoding="utf-8"))
    assert meta["pliki"]["case.json"] == sha256_file(CASE) and meta["pliki"]["power.csv"] == sha256_file(POWER)
    assert (out / "K04_2_przebieg.png").stat().st_size > 10_000


# ---------- T08 ----------
def test_B1_bilans_przez_caly_bieg(k042_run):
    out, r = k042_run
    g = _glowny(out, r)
    b = bilans_przebiegu(g / "0D" / "serie_gaz.csv", POWER, CASE, g / "wymiany.csv")   # niezależnie, z dysku
    assert b["status"] == "PASS" and b["n_chwil"] == 101 and b["max_rm"] <= 0.005 and b["max_re"] <= 0.02
    v = r["werdykty"]["glowny"]["bilans_przebiegu"]
    assert v["status"] == "PASS" and v["n_chwil"] == 101 and v["max_rm"] <= 0.005 and v["max_re"] <= 0.02


def test_B2_bez_zrodla_stalosc(k042_run):
    out, r = k042_run
    v = r["werdykty"]["bez_zrodla"]
    assert v["status"] == "PASS" and v["bilans_przebiegu"]["tryb"] == "stalosc" and v["bilans"]["E_wej_J"] == 0.0
    sid = r["bez_zrodla"]["run_id"]
    b = bilans_przebiegu(out / "biegi" / sid / "0D" / "serie_gaz.csv", ZERO, CASE, out / "biegi" / sid / "wymiany.csv", stalosc_tol=TOL_STALY)
    assert b["status"] == "PASS" and b["tryb"] == "stalosc"


@pytest.mark.parametrize("x", ["X1", "X2", "X3"])
def test_B3_warianty_bledne_bilansu(k042_run, x):
    out, r = k042_run
    w = r["T08_warianty"][x]
    assert w["T08"]["status"] == "FAIL" and w["T08"]["kod"] == WZ["kody_X"][x] and w["techniczny"]
    pw = ZERO if x == "X3" else POWER
    b = bilans_przebiegu(out / w["plik"], pw, CASE, None, stalosc_tol=TOL_STALY)              # przeliczenie z dysku
    assert b["status"] == "FAIL" and b["kod"] == WZ["kody_X"][x]
    if x in ("X1", "X2"):        # stan końcowy poprawny: bilans tylko końcowy (T50) przepuszcza, T08 przez cały bieg nie
        assert w["T50_koncowy"]["status"] == "PASS"


def test_B4_werdykt_bramki(k042_run):
    out, r = k042_run
    v = r["werdykty"]["glowny"]
    assert v["status"] == "PASS" and v["kod"] is None and v["run_id"] == r["glowny"]["run_id"] and v["limit"] == 0.02
    assert rel(v["bilans"]["E_wej_J"], OR["E_arc_J"]) <= LIM and rel(v["bilans"]["dU_J"], OR["Q_gas_J"]) <= LIM
    assert RunManager(out / "biegi").verify(r["glowny"]["run_id"])["ok"]


# ---------- przypadki błędne M08/M09 ----------
@pytest.mark.parametrize("d", ["D1", "D2", "D3", "D4", "D5"])
def test_D_przypadki_bledne(k042_run, d):
    _, r = k042_run
    x = r["D"][d]
    assert x["odmowa"] is True and x["kod"] == WZ["kody_D"][d] and "wynik" not in x
    if d == "D5":
        assert x["wywolania_zrodla"] == 0          # odmowa przed startem całkowania


# ---------- T19 (V1): pik i impuls z dwóch czystych startów ----------
def test_R19_powtarzalnosc(k042_run):
    out, r = k042_run
    t = r["T19"]
    a, b = t["starty"]
    assert a == r["glowny"]["run_id"] and a != b and t["porownanie"]["status"] == "PASS" and t["obraz_zgodny"]
    ma, mb = (json.loads((out / "biegi" / i / "0D" / "metryki.json").read_text(encoding="utf-8")) for i in (a, b))   # z dysku
    ja, jb = (json.loads((out / "biegi" / i / "run.json").read_text(encoding="utf-8")) for i in (a, b))
    assert ja["hash_wejsc"] == jb["hash_wejsc"] and ja["obraz"] == jb["obraz"] and ja["mpi"] == jb["mpi"] == {"mpi": "brak", "procesy": 1}
    assert ja["obraz"]["env"]["scipy"] and set(ma) == set(mb) == {"pik_dp_Pa", "impuls_dp_Pas", "p_k_Pa", "T_k_K", "m_k_kg", "E_luk_J", "Q_gaz_J"}
    assert all(rel(mb[k], ma[k]) <= 0.01 for k in ma)
    assert rel(ma["pik_dp_Pa"], WZ["pik_dp_Pa"]) <= LIM and rel(ma["impuls_dp_Pas"], WZ["impuls_dp_Pas"]) <= LIM   # informacyjnie wobec wzoru
    neg = t["techniczne_negatywy"]
    assert neg["inny_hash_wejsc"]["status"] == "NIEPOROWNYWALNE" and neg["pik_2proc"]["status"] == "FAIL" and neg["impuls_0_5proc"]["status"] == "PASS"
    m = RunManager(out / "biegi")
    for i in (a, b):
        assert m.verify(i)["ok"]


# ---------- T18 (V1): 8 usterek, prawdziwy solver 0D po starcie ----------
def test_R18_odrzucenia(k042_run):
    out, r = k042_run
    t = r["T18"]
    for bid, (st, kod) in WZ["T18_oczekiwane"].items():
        x = t["biegi"][bid]
        assert x["status"] == st and x["kody"] == ([kod] if kod else []), bid
        pub = sorted(p.name for p in (out / "T18" / "biegi" / bid / "opublikowane").iterdir())   # z dysku
        assert pub == (["wyniki.json"] if st == "PASS" else []), bid
        assert x["start_solvera"] == (bid in ("K0_kontrola", "U5_energia", "U8_solver")), bid
    assert t["biegi"]["U8_solver"]["solver_0D"]["kod_wyjscia"] != 0 and t["biegi"]["K0_kontrola"]["solver_0D"]["kod_wyjscia"] == 0
    assert t["biegi"]["U5_energia"]["solver_0D"]["kod_wyjscia"] == 0      # proces zakończony poprawnie, błąd wykrywa bilans
    s = t["podsumowanie"]
    assert s["wlasciwe_odrzucenia"] == s["zbudowane"] == 7 and s["kontrola_dodatnia"] and s["ocena_T18"] == "BLOCKED"
    assert "U6_tagi_siatek" in t["niezbudowane"] and t["niezbudowane"]["U6_tagi_siatek"]["zbudowana"] is False


# ---------- granica oracle ----------
def test_kod_nie_czyta_wzorcow(tmp_path):
    """Łańcuch M07→M08→M09→M06 (bieg w tym procesie) i przypadki błędne nie otwierają plików wzorca (hak audytu)."""
    import sys
    from arcflash.k04_2 import CONFIG, bieg, przypadki_bledne
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        bieg(tmp_path, CASE, CONFIG)
        przypadki_bledne(CASE)
    finally:
        active[0] = False
    assert (tmp_path / "0D" / "serie_gaz.csv").exists() and any("power.csv" in o for o in opened)
    assert not [o for o in opened if "T07_T08_T54_wzorzec" in o or "technical-oracles" in o]

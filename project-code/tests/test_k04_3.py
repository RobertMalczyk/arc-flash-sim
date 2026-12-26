"""K04.3 — T42 Reduced Order Solver na REF-PAIR: dwie komory, port M12, księga portu, F06, T08 sieci, regresja REF-BOX.
Kryteria: raporty/K04_3_specyfikacja.md. Wzorce czytane wyłącznie tutaj: inputs/startowe/reference/technical-oracles.json (właściciel)
i tests/fixtures/T42_wzorzec.json (rachunek ręczny)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from arcflash import port
from arcflash.manifest import sha256_file
from arcflash.runmgr import RunManager
from arcflash.verify import bilans_komor

ROOT = Path(__file__).resolve().parents[1]
ORACLE = json.loads((ROOT / "inputs/startowe/reference/technical-oracles.json").read_text(encoding="utf-8"))
OR, OR_BOX = ORACLE["REF-PAIR"], ORACLE["REF-BOX"]
WZ = json.loads((ROOT / "tests/fixtures/T42_wzorzec.json").read_text(encoding="utf-8"))
CASE = ROOT / "inputs/startowe/models/REF-PAIR/case.json"
T42 = ROOT / "inputs/fixture_TECH/T42"
LIM_P, LIM_M, LIM_E, LIM_T = 0.02, 0.005, 0.02, 0.005      # Katalog T42; K7 — kryterium agenta ze specyfikacji
KOMORY = ("komora_1", "komora_2")
POLA_3D = (".vtu", ".vtk", ".vtp", ".pvd", ".pvtu", ".foam", ".frd", ".xdmf", ".h5", ".hdf5")


def rel(a, b):
    return abs(a - b) / abs(b)


def _csv(path: Path) -> tuple[str, dict]:
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    head = lines[1].split(",")
    rows = [l.split(",") for l in lines[2:]]
    col = {}
    for i, h in enumerate(head):
        v = [r[i] for r in rows]
        col[h] = v if h in ("kierunek", "rezim") else np.array([float(x) for x in v])
    return lines[0], col


def _bieg(out, rid) -> Path:
    return out / "biegi" / rid / "0D"


def _g(out, r) -> Path:
    return _bieg(out, r["glowny"]["run_id"])


def _bilans_z_dysku(d: Path, karta: Path) -> dict:
    return bilans_komor({k: d / f"serie_{k}.csv" for k in KOMORY}, sorted(d.glob("ksiega_*.csv")), karta)


# ---------- K1: p końcowe ----------
def test_K1_p_koncowe_110kPa(k043_run):
    out, r = k043_run
    assert r["glowny"]["kod_wyjscia"] == 0
    for k in KOMORY:
        _, s = _csv(_g(out, r) / f"serie_{k}.csv")
        assert abs(s["t_s"][-1] - 1.0) < 1e-12 and s["t_s"].size == 1001
        assert rel(s["p_abs_Pa"][-1], OR["p_final_each_abs_Pa"]) <= LIM_P, k
        assert rel(r["glowny"]["wyniki"]["regiony"][k]["p_k_Pa"], OR["p_final_each_abs_Pa"]) <= LIM_P, k
    por = {p["wielkosc"]: p for p in r["glowny"]["porownania"]}
    for k in KOMORY:
        p = por[f"p_k_Pa {k}"]
        assert p["ok"] and p["limit"] == LIM_P and p["wzor"] == OR["p_final_each_abs_Pa"] and rel(p["wartosc"], p["wzor"]) <= LIM_P


# ---------- K2/K3: T08 sieci ----------
def test_K2_K3_bilans_masy_i_energii(k043_run):
    out, r = k043_run
    b = _bilans_z_dysku(_g(out, r), CASE)                       # niezależnie, z dysku
    assert b["status"] == "PASS" and b["kod"] is None and b["n_chwil"] == 1001
    for k in list(KOMORY):
        assert b["regiony"][k]["max_rm"] <= LIM_M and b["regiony"][k]["max_re"] <= LIM_E, k
        assert b["regiony"][k]["typ"] == "srednia_komory" and b["regiony"][k]["nosnik"] == f"region:{k}"
    d = b["domena"]
    assert d["max_rm"] <= LIM_M and d["max_re"] <= LIM_E and d["suma_portow_wewnetrznych_kg"] == 0.0
    assert rel(d["m0_kg"], WZ["m_calk_kg"]) <= 1e-9
    pp = b["porty"]["port_12"]
    assert rel(pp["M_kg"], WZ["transport_kg"]) <= LIM_M and rel(pp["H_J"], WZ["H_transport_J"]) <= LIM_E
    assert r["bilans"]["status"] == "PASS" and r["bilans"]["domena"]["max_rm"] <= LIM_M and r["bilans"]["domena"]["max_re"] <= LIM_E
    por = {p["wielkosc"]: p for p in r["glowny"]["porownania"]}
    assert por["m_calk_kg (domena)"]["ok"] and rel(por["m_calk_kg (domena)"]["wartosc"], WZ["m_calk_kg"]) <= LIM_M


# ---------- K4: typ średniej komory, nośnik, pochodzenie ----------
def test_K4_typ_nosnik_pochodzenie(k043_run):
    out, r = k043_run
    for k in KOMORY:
        h, _ = _csv(_g(out, r) / f"serie_{k}.csv")
        assert h == f"# typ=srednia_komory;nosnik=region:{k}", k
        w = r["glowny"]["wyniki"]["regiony"][k]
        assert w["typ"] == "srednia_komory" and w["nosnik"] == f"region:{k}"
    por = r["glowny"]["porownania"]
    assert len(por) == 5
    for p in por:
        assert p["typ"] == "srednia_komory" and p["nosnik"] and p["run_id"] == r["glowny"]["run_id"] and p["limit"] in (LIM_P, LIM_M, LIM_T)
    for rel_p, sha in r["wejscia_sha256"].items():          # migawki wejść = oryginały
        assert sha == sha256_file(ROOT / rel_p), rel_p
    meta = json.loads((_g(out, r).parent / "run.json").read_text(encoding="utf-8"))
    assert meta["pliki"]["case.json"] == sha256_file(CASE)
    assert r["glowny"]["przebieg_ok"] and RunManager(out / "biegi").verify(r["glowny"]["run_id"])["ok"]
    assert (out / "K04_3_przebieg.png").stat().st_size > 10_000


# ---------- K5: księga portu ----------
def test_K5_ksiega_portu(k043_run):
    out, r = k043_run
    h, k = _csv(_g(out, r) / "ksiega_port_12.csv")
    meta = dict(kv.split("=", 1) for kv in h.lstrip("# ").split(";"))
    assert meta["port"] == "port_12" and meta["a"] == "komora_1" and meta["b"] == "komora_2"
    assert meta["prawo"] == "M12-port-izentropowy" and meta["wersja"] == "1"
    assert k["t_s"].size == 1001 and set(k) >= {"mdot_kg_s", "Hdot_W", "h_t_J_kg", "kierunek", "rezim", "M_kum_kg", "H_kum_J"}
    for x, kier in zip(k["mdot_kg_s"], k["kierunek"]):        # kierunek zgodny ze znakiem w każdej chwili
        assert kier == ("komora_1→komora_2" if x > 0 else "komora_2→komora_1" if x < 0 else "0")
    assert np.all(k["mdot_kg_s"] >= 0.0) and k["kierunek"][0] == "komora_1→komora_2"
    assert rel(k["mdot_kg_s"][0], WZ["mdot0_REF_PAIR_kg_s"]) <= 1e-4
    _, s1 = _csv(_g(out, r) / "serie_komora_1.csv")            # dawca = komora_1
    m = k["mdot_kg_s"] > 0
    assert np.max(np.abs(k["Hdot_W"][m] - k["mdot_kg_s"][m] * WZ["c_p_J_kgK"] * s1["T_K"][m]) / np.abs(k["Hdot_W"][m])) <= 1e-6
    trap = float(np.sum(0.5 * (k["mdot_kg_s"][1:] + k["mdot_kg_s"][:-1]) * np.diff(k["t_s"])))
    assert rel(k["M_kum_kg"][-1], trap) <= LIM_M and rel(k["M_kum_kg"][-1], WZ["transport_kg"]) <= LIM_M
    assert k["rezim"][0] == "podkrytyczny" and k["rezim"][-1] == "zero"
    p = r["glowny"]["wyniki"]["porty"]["port_12"]
    assert p["prawo"]["id"] == "M12-port-izentropowy" and p["prawo"]["wersja"] == "1" and p["port"]["prawo"] == "M12-port-izentropowy v1"
    assert p["port"]["Cd"] == 0.8 and p["port"]["A_m2"] == 0.001


# ---------- K6: F06 — U(x,t) nieobsługiwane, średnie dostępne, 0 pól 3D ----------
def test_K6_F06_nieobslugiwane_i_0_pol_3D(k043_run):
    out, r = k043_run
    ob = json.loads((_g(out, r) / "obserwacje.json").read_text(encoding="utf-8"))
    for z in ("U_punkt", "U_srednia", "p_punkt"):
        assert ob[z]["status"] == "nieobsługiwane" and ob[z]["kod"] == "E_NIEOBSLUGIWANE" and ob[z]["wartosci"] is None, z
        assert ob[z]["dostepne"]["operator"] == "srednia_komory"
    for z, k, wlk in (("p_srednia_komora_1", "komora_1", "p_abs_Pa"), ("T_srednia_komora_2", "komora_2", "T_K")):
        o = ob[z]
        assert o["status"] == "ok" and o["typ"] == "srednia_komory" and o["nosnik"] == f"region:{k}", z
        _, s = _csv(_g(out, r) / f"serie_{k}.csv")
        assert np.array_equal(np.array(o["wartosci"]), s[wlk]) and np.array_equal(np.array(o["t_s"]), s["t_s"])
    pola = [p for p in out.rglob("*") if p.is_file() and (p.suffix.lower() in POLA_3D or p.name == "U")]
    assert pola == [] and r["pola_3D"]["liczba"] == 0 and r["pola_3D"]["pliki"] == []
    w = r["glowny"]["wyniki"]["obserwacje"]
    assert w["U_punkt"]["status"] == "nieobsługiwane" and w["p_srednia_komora_1"]["status"] == "ok"


# ---------- K7: temperatury końcowe (konsekwencja modelu) ----------
def test_K7_T_koncowe(k043_run):
    out, r = k043_run
    for k, ref in (("komora_1", WZ["T1f_K"]), ("komora_2", WZ["T2f_K"])):
        _, s = _csv(_g(out, r) / f"serie_{k}.csv")
        assert rel(s["T_K"][-1], ref) <= LIM_T and rel(r["glowny"]["wyniki"]["regiony"][k]["T_k_K"], ref) <= LIM_T, k
    _, s1 = _csv(_g(out, r) / "serie_komora_1.csv")
    assert rel(s1["m_kg"][-1], WZ["m1f_kg"]) <= LIM_T


# ---------- K8: przepływ dwukierunkowy i dławienie w sieci ----------
def test_K8_odwrocona(k043_run):
    out, r = k043_run
    v = r["warianty"]["odwrocona"]
    assert v["kod_wyjscia"] == 0 and v["karta"] == "inputs/fixture_TECH/T42/case_odwrocona.json"
    d = _bieg(out, v["run_id"])
    _, k = _csv(d / "ksiega_port_12.csv")
    assert np.all(k["mdot_kg_s"] <= 0.0) and k["mdot_kg_s"][0] < 0 and k["kierunek"][0] == "komora_2→komora_1"
    for x, kier in zip(k["mdot_kg_s"], k["kierunek"]):
        assert kier == ("komora_2→komora_1" if x < 0 else "0")
    for kk, T in (("komora_1", WZ["odwrocona"]["T1f_K"]), ("komora_2", WZ["odwrocona"]["T2f_K"])):
        _, s = _csv(d / f"serie_{kk}.csv")
        assert rel(s["p_abs_Pa"][-1], WZ["odwrocona"]["p_f_Pa"]) <= LIM_P and rel(s["T_K"][-1], T) <= LIM_T
    assert _bilans_z_dysku(d, T42 / "case_odwrocona.json")["status"] == "PASS" and v["bilans"]["status"] == "PASS"


def test_K8_dlawienie(k043_run):
    out, r = k043_run
    v = r["warianty"]["dlawienie"]
    assert v["kod_wyjscia"] == 0
    d = _bieg(out, v["run_id"])
    _, k = _csv(d / "ksiega_port_12.csv")
    assert k["rezim"][0] == "krytyczny" and k["pi"][0] < WZ["pi_kryt"]
    i_kr = max(i for i, x in enumerate(k["rezim"]) if x == "krytyczny")
    i_pod = min(i for i, x in enumerate(k["rezim"]) if x == "podkrytyczny")
    assert i_kr < i_pod and np.all(k["mdot_kg_s"] >= 0.0)
    for kk, T in (("komora_1", WZ["dlawienie"]["T1f_K"]), ("komora_2", WZ["dlawienie"]["T2f_K"])):
        _, s = _csv(d / f"serie_{kk}.csv")
        assert rel(s["p_abs_Pa"][-1], WZ["dlawienie"]["p_f_Pa"]) <= LIM_P and rel(s["T_K"][-1], T) <= LIM_T
    assert _bilans_z_dysku(d, T42 / "case_dlawienie.json")["status"] == "PASS" and v["bilans"]["status"] == "PASS"


# ---------- L1–L7: prawo portu ----------
def test_L_prawo_portu(k043_run):
    _, r = k043_run
    L = r["prawo_portu"]
    g, R, A = 1.4, 287.0, 0.001
    w = lambda pa, Ta, pb, Tb, Cd=1.0: port.wydatek(pa, Ta, pb, Tb, Cd, A, g, R)
    kryt = WZ["stala_krytyczna_powietrze"] * A * 120e3 / math.sqrt(300.0)
    for m in (L["L1"]["mdot"], w(120e3, 300.0, 50e3, 300.0)["mdot"]):                      # L1 [S16]
        assert rel(m, kryt) <= 0.02 and rel(m, WZ["L1_mdot_kg_s"]) <= 1e-5
    assert L["L1"]["rezim"] == "krytyczny" and rel(L["pi_kryt"], WZ["pi_kryt"]) <= 1e-12
    a, b = w(120e3, 300.0, 50e3, 300.0)["mdot"], w(120e3, 300.0, 20e3, 300.0)["mdot"]       # L2 plateau
    assert abs(a - b) <= 1e-12 * a and abs(L["L2"]["p_odb_50kPa"] - L["L2"]["p_odb_20kPa"]) <= 1e-12 * a
    rho = 100.1e3 / (R * 300.0)                                                              # L3 granica nieściśliwa
    for m in (L["L3"]["mdot"], w(100.1e3, 300.0, 100e3, 300.0)["mdot"]):
        assert rel(m, A * math.sqrt(2 * rho * 100.0)) <= 0.02
    for z in (L["L4"], w(110e3, 300.0, 110e3, 300.0)):                                       # L4 zero przy Δp = 0
        assert z["mdot"] == 0.0 and z["Hdot"] == 0.0
    x, y = w(120e3, 300.0, 100e3, 350.0), w(100e3, 350.0, 120e3, 300.0)                     # L5 znak i dawca
    assert x["mdot"] > 0 and y["mdot"] == -x["mdot"] and y["Hdot"] == -x["Hdot"]
    assert rel(x["h_t"], WZ["c_p_J_kgK"] * 300.0) <= 1e-12 and rel(x["Hdot"], x["mdot"] * WZ["c_p_J_kgK"] * 300.0) <= 1e-12
    assert L["L5"]["a_do_b"]["mdot"] == -L["L5"]["b_do_a"]["mdot"] and rel(L["L5"]["a_do_b"]["h_t"], WZ["c_p_J_kgK"] * 300.0) <= 1e-12
    ps = WZ["pi_kryt"]                                                                       # L6 ciągłość w π*
    m1, m2 = w(120e3, 300.0, 120e3 * ps * (1 + 1e-12), 300.0)["mdot"], w(120e3, 300.0, 120e3 * ps * (1 - 1e-12), 300.0)["mdot"]
    assert rel(m1, m2) <= 1e-9 and rel(L["L6"]["przed"], L["L6"]["po"]) <= 1e-9
    st = w(120e3, 300.0, 100e3, 300.0, 0.5)["mdot"] / w(120e3, 300.0, 100e3, 300.0, 1.0)["mdot"]   # L7 Cd stosowany raz
    assert abs(st - 0.5) <= 0.01 and abs(L["L7"]["stosunek"] - 0.5) <= 0.01
    assert L["prawo"]["id"] == "M12-port-izentropowy" and L["prawo"]["wersja"] == "1" and L["prawo"]["dp_lin_Pa"] == 10.0


# ---------- B3: warianty błędne bilansu ----------
@pytest.mark.parametrize("x", ["X1", "X2", "X3", "X4", "X5"])
def test_B3_warianty_bledne_bilansu(k043_run, x):
    out, r = k043_run
    w = r["T08_warianty"][x]
    assert w["T08"]["status"] == "FAIL" and w["T08"]["kod"] == WZ["kody_X"][x] and w["techniczny"]
    pl = [out / p for p in w["pliki"]]
    s = {p.stem.removeprefix("serie_"): p for p in pl if p.name.startswith("serie_")}
    b = bilans_komor(s, [p for p in pl if p.name.startswith("ksiega_")], CASE)               # przeliczenie z dysku
    assert set(s) == set(KOMORY) and b["status"] == "FAIL" and b["kod"] == WZ["kody_X"][x]
    if x == "X1":        # stan końcowy poprawny: bilans tylko końcowy przepuszcza, T08 przez cały bieg nie
        assert w["T08_koncowy"]["status"] == "PASS"


# ---------- N, D ----------
def test_N_metody_bledne_wykryte(k043_run):
    _, r = k043_run
    assert r["N"]["N1"]["p_k_Pa"] == WZ["N1_p_k_Pa"] and rel(r["N"]["N1"]["p_k_Pa"], OR["p_final_each_abs_Pa"]) > LIM_P
    assert abs(r["N"]["N2"]["T_k_K"] - WZ["N2_T_k_K"]) <= 1e-9 and rel(r["N"]["N2"]["T_k_K"], WZ["T1f_K"]) > LIM_T


@pytest.mark.parametrize("d", ["D2", "D3", "D4", "D5", "D6"])
def test_D_odmowy_przed_startem(k043_run, d):
    _, r = k043_run
    x = r["D"][d]
    assert x["odmowa"] is True and x["kod"] == WZ["kody_D"][d] and "wynik" not in x
    assert r["D"]["wywolania_prawa_portu"] == 0


# ---------- R: regresja REF-BOX po rozbudowie zerod.py ----------
def test_R_regresja_REF_BOX(k043_run):
    out, r = k043_run
    g = r["regresja_REF_BOX"]
    assert g["dostepny"] and g["kod_wyjscia"] == 0 and g["max_dp_Pa"] <= 1e-4 and g["max_dT_K"] <= 1e-9
    a = np.genfromtxt(out / "biegi" / g["run_id"] / "0D" / "serie_gaz.csv", delimiter=",", names=True, skip_header=1)
    b = np.genfromtxt(ROOT / g["seria_zapisana"], delimiter=",", names=True, skip_header=1)
    assert a.size == b.size == 101
    assert np.max(np.abs(a["p_abs_Pa"] - b["p_abs_Pa"])) <= 1e-4 and np.max(np.abs(a["T_K"] - b["T_K"])) <= 1e-9
    assert abs(a["p_abs_Pa"][-1] - OR_BOX["p_final_abs_Pa"]) <= 0.005 * OR_BOX["dp_Pa"]


# ---------- granica oracle ----------
def test_kod_nie_czyta_wzorcow(tmp_path):
    """Bieg 0D REF-PAIR (w tym procesie), przypadki błędne, prawo portu i wzór z karty nie otwierają plików wzorca (hak audytu)."""
    import sys
    from arcflash.k04_3 import CONFIG, bieg, prawo_portu, przypadki_bledne, wzor_karty
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        bieg(tmp_path, CASE, CONFIG)
        przypadki_bledne(CASE)
        prawo_portu()
        wzor_karty(CASE)
    finally:
        active[0] = False
    assert (tmp_path / "0D" / "serie_komora_1.csv").exists() and any("REF-PAIR" in o for o in opened)
    assert not [o for o in opened if "T42_wzorzec" in o or "technical-oracles" in o]

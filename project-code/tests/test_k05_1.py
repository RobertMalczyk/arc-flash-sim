"""K05.1 — T41 Energy Transfer Model (M08, F05): 0D bez siatki, CFD na dwóch siatkach jednorodnej strefy, wariant walcowy.
Kryteria: raporty/K05_1_specyfikacja.md. Wzorzec czytany wyłącznie tutaj: tests/fixtures/T41_wzorzec.json (rachunek ręczny).
Testy przeliczają wielkości z plików na dysku (fvOptions, cellZones, V, C, pola, logi, CSV) parserami verify i własnymi."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from arcflash import verify
from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/T41_wzorzec.json").read_text(encoding="utf-8"))
LIM = WZ["limit_P_E"]
POWER = ROOT / "inputs/startowe/models/REF-BOX/power.csv"
PROSTE = ("A_hex", "B_tet")
WSZYSTKIE = ("A_hex", "B_tet", "C_tet_walec")
SIATKA_ZNAKI = (".msh", ".geo", ".geo_unrolled", ".step", ".stp", "polymesh", "/cfd/", "cellzones")


def rel(a, b):
    return abs(a - b) / abs(b)


def _c(k051_run, sid):
    out, res = k051_run
    c = res["cfd"][sid]
    assert c.get("status") == "OBLICZONE", f"{sid}: {c.get('status')} {c.get('przyczyna') or c.get('komunikat')}"
    return out, c, out / c["case"]


def _V(case: Path) -> np.ndarray:
    s = (case / "0" / "V").read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;", s, re.S)
    return np.array(m.group(2).split(), float)


def _w_geometrii(sid: str, C: np.ndarray) -> np.ndarray:
    t = 1e-6
    if sid == "C_tet_walec":
        w = WZ["walec"]
        return (np.hypot(C[:, 0] - w["srodek_xy_m"][0], C[:, 1] - w["srodek_xy_m"][1]) <= w["promien_m"] + t)
    s = WZ["strefa"]
    return np.all([(C[:, i] >= s[k][0] - t) & (C[:, i] <= s[k][1] + t) for i, k in enumerate(("x_m", "y_m", "z_m"))], axis=0)


# ---------- C1, C2: 0D ----------
def test_C1_rachunek_0D(k051_run):
    _, res = k051_run
    o = res["0D"]
    assert all(rel(q, WZ["Q_gaz_W"]) <= LIM for q in o["Q_gaz_W"])
    assert all(rel(p, WZ["P_luk_W"]) <= LIM for p in o["P_luk_W"])
    r = o["rejestr"]
    assert rel(r["E_luk_J"], WZ["E_luk_J"]) <= LIM and rel(r["Q_gaz_J"], WZ["Q_gaz_J"]) <= LIM and rel(r["E_straty_J"], WZ["E_straty_J"]) <= LIM
    assert r["kp"] == WZ["kp"]
    tab = {w["pozycja"]: w for w in o["tabela_mocy"]}
    assert rel(tab["straty_1-kp"]["P_W"], WZ["P_straty_W"]) <= LIM and rel(tab["gaz_kp"]["P_W"], WZ["Q_gaz_W"]) <= LIM
    assert rel(o["q_v_nominalne_W_m3"], WZ["q_v_W_m3"]) <= LIM


def _sprawdz_0d(out: Path, o: dict):
    assert not [p for p in o["wejscia_otwarte"] if any(z in p.lower() for z in SIATKA_ZNAKI)], o["wejscia_otwarte"]
    assert sorted(o["wejscia_otwarte"]) == ["inputs/fixture_TECH/T41/case_T41.json", "inputs/startowe/models/REF-BOX/power.csv"]
    lines = (out / o["seria"]).read_text(encoding="utf-8").splitlines()
    head = lines[1].split(",")
    d = np.array([[float(x) for x in l.split(",")] for l in lines[2:]])
    col = {h: d[:, i] for i, h in enumerate(head)}
    assert lines[0] == "# typ=srednia_komory;nosnik=region:gaz"
    assert rel(col["U_J"][-1] - col["U_J"][0], WZ["zerod"]["dU_J"]) <= LIM
    assert rel(col["p_abs_Pa"][-1] - col["p_abs_Pa"][0], WZ["zerod"]["dp_Pa"]) <= LIM
    assert rel(o["dU_J"], WZ["zerod"]["dU_J"]) <= LIM and rel(o["dp_Pa"], WZ["zerod"]["dp_Pa"]) <= LIM


def test_C2_0D_bez_siatki(k051_run):
    out, res = k051_run
    o = res["0D"]
    assert o["cfd_istnial_przed_0D"] is False
    _sprawdz_0d(out, o)
    assert rel(o["dT_K"], WZ["zerod"]["dT_K"]) <= LIM and rel(o["m0_kg"], WZ["zerod"]["m0_kg"]) <= 1e-9
    d1 = res["bledne"]["D1"]
    assert d1["odmowa"] and d1["kod"] == "E_PUSTA_STREFA"
    _sprawdz_0d(out, d1["0D_w_tym_scenariuszu"])


# ---------- C3, C4: strefa po imporcie i kontrakt ----------
@pytest.mark.parametrize("sid", WSZYSTKIE)
def test_C3_strefa_po_imporcie(k051_run, sid):
    out, c, case = _c(k051_run, sid)
    V = _V(case)
    z = verify._strefy_niezal(case / "constant/polyMesh/cellZones")
    kom = np.array(z["strefa_luku"])
    mapa = json.loads((out / c["mapa"]).read_text(encoding="utf-8"))
    assert kom.size > 0 and kom.size == mapa["grupy"]["strefa_luku"]["n_elementow_3D"] == c["strefa"]["n_komorek"]
    assert len(set(kom.tolist())) == kom.size and V.size == sum(g["n_elementow_3D"] for k, g in mapa["grupy"].items() if g["wymiar"] == 3)
    Vs = float(np.sum(V[kom]))
    assert rel(c["strefa"]["V_m3"], Vs) <= 1e-12
    assert rel(float(np.sum(V)), WZ["V_domeny_m3"]) <= 1e-6
    log = (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"- selected (\d+) cell\(s\) with volume ([0-9.eE+\-]+)", log)
    assert m and int(m.group(1)) == kom.size and rel(float(m.group(2)), Vs) <= 1e-5
    assert rel(c["solver"]["log_V_m3"], Vs) <= 1e-5
    if sid in PROSTE:
        assert rel(Vs, WZ["V_strefy_m3"]) <= 1e-6
    C = verify._pole(case / "0" / "C", V.size, wektor=True)
    w = np.zeros(V.size, bool)
    w[kom] = True
    g = _w_geometrii(sid, C)
    assert int(np.sum(w & ~g)) == 0 and int(np.sum(~w & g)) == 0


@pytest.mark.parametrize("sid", PROSTE)
def test_C4_jednostka_i_kontrakt(k051_run, sid):
    out, c, case = _c(k051_run, sid)
    z = c["zrodlo_M08"]
    assert z["jednostka"] == "W/m3" and z["zrodlo_objetosci"].startswith("siatka_po_imporcie") and z["strefa"] == "strefa_luku"
    assert all(rel(q, WZ["q_v_W_m3"]) <= LIM for q in z["q_v_W_m3"])
    fo = verify.czytaj_fvoptions(case / "constant/fvOptions")
    assert fo["volumeMode"] == "specific" and fo["cellZone"] == "strefa_luku" and fo["selectionMode"] == "cellZone" and fo["pole"] == "e"
    assert all(rel(q, WZ["q_v_W_m3"]) <= LIM for _, q in fo["tablica"])
    assert fo["timeStart"] == WZ["okno_s"][0] and WZ["okno_s"][1] <= fo["timeStart"] + fo["duration"] < WZ["okno_s"][1] + 1e-4


# ---------- C5, C6: suma źródła po imporcie i energia w solverze ----------
@pytest.mark.parametrize("sid", WSZYSTKIE)
def test_C5_suma_zrodla_po_imporcie(k051_run, sid):
    out, c, case = _c(k051_run, sid)
    s = verify.suma_zrodla(case, POWER, WZ["kp"])
    assert s["status"] == "PASS" and s["e_P"] <= LIM and s["e_E"] <= LIM, (s["e_P"], s["e_E"])
    assert all(rel(p, WZ["Q_gaz_W"]) <= LIM for p in s["P_cfd_W"]) and rel(s["E_cfd_J"], WZ["Q_gaz_J"]) <= LIM
    assert c["suma_zrodla"]["status"] == "PASS" and rel(c["suma_zrodla"]["E_cfd_J"], s["E_cfd_J"]) <= 1e-12


@pytest.mark.parametrize("sid", WSZYSTKIE)
def test_C6_energia_w_solverze(k051_run, sid):
    out, c, case = _c(k051_run, sid)
    log = (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    assert c["solver"]["kod"] == 0 and re.search(r"^End\s*$", log, re.M)
    chwile = sorted((d.name for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+\-]+", d.name) and float(d.name) > 0), key=float)
    assert chwile == list(WZ["dE_ref_J"]), chwile
    g = WZ["gaz"]
    e = verify.energia_pol(case, g["gamma"], g["R_J_kgK"], POWER, WZ["kp"], chwile)
    for w in e["chwile"]:
        assert rel(w["dE_J"], WZ["dE_ref_J"][f"{w['t_s']:g}"]) <= LIM, w
    assert e["status"] == "PASS" and e["r_m_max"] <= LIM
    assert c["energia_pol"]["status"] == "PASS" and abs(c["energia_pol"]["e_max"] - e["e_max"]) <= 1e-12


# ---------- C7: rejestr ----------
@pytest.mark.parametrize("gdzie", ("0D",) + WSZYSTKIE)
def test_C7_straty_raz_w_rejestrze(k051_run, gdzie):
    out, res = k051_run
    c = res["0D"] if gdzie == "0D" else res["cfd"][gdzie]
    tab = c["tabela_mocy"]
    straty = [w for w in tab if w["pozycja"].startswith("straty")]
    assert len(straty) == 1 and rel(straty[0]["P_W"], WZ["P_straty_W"]) <= LIM and rel(straty[0]["E_J"], WZ["E_straty_J"]) <= LIM
    t = {w["pozycja"]: w for w in tab}
    assert len(t) == len(tab)
    assert rel(t["gaz_kp"]["E_J"] + t["straty_1-kp"]["E_J"], t["luk"]["E_J"]) <= 1e-9
    assert [w["pozycja"] for w in tab if w["do_bilansu_gazu"]] == ["gaz_kp"]
    if gdzie != "0D":
        assert rel(t["zrodla_komorek_M08"]["P_W"], WZ["Q_gaz_W"]) <= LIM
        lines = (out / c["tabela_komorek"]["plik"]).read_text(encoding="utf-8").splitlines()
        rows = [l.split(",") for l in lines[2:]]
        P = np.array([float(r[4]) for r in rows])
        assert rel(float(np.sum(P)), WZ["Q_gaz_W"]) <= LIM and not np.any(P[[r[1] == "poza" for r in rows]])


# ---------- C8: walec i metoda N1 ----------
def test_C8_walec_objetosc_po_imporcie(k051_run):
    out, c, case = _c(k051_run, "C_tet_walec")
    Vs = c["strefa"]["V_m3"]
    assert rel(Vs, WZ["walec"]["V_nominalna_m3"]) > 1e-3            # siatka ≠ πr²L
    assert rel(c["zrodlo_M08"]["V_strefy_m3"], Vs) <= 1e-12          # M08 normalizuje na objętość z siatki
    n1 = k051_run[1]["N1"]
    s = verify.suma_zrodla(out / n1["case"], POWER, WZ["kp"])
    assert s["status"] == "FAIL" and s["kod"] == "E_MOC" and s["e_E"] > LIM
    assert rel(s["e_E"], abs(Vs / WZ["walec"]["V_nominalna_m3"] - 1.0)) <= 1e-6
    assert n1["suma"]["status"] == "FAIL" and rel(n1["blad_metody"], s["e_E"]) <= 1e-9


# ---------- D, X ----------
@pytest.mark.parametrize("d", list(WZ["kody_odmow"]))
def test_D_odmowy_blokuja_CFD(k051_run, d):
    out, res = k051_run
    r = res["bledne"][d]
    assert r["odmowa"] and r["kod"] == WZ["kody_odmow"][d], r
    assert r["starty_solvera"] == 0 and r["fvOptions_zapisany"] is False
    if r["case"]:
        case = out / r["case"]
        assert not (case / "constant/fvOptions").exists() and not (case / "log.rhoPimpleFoam").exists()
        assert not [x for x in case.iterdir() if x.is_dir() and re.fullmatch(r"[0-9.]+", x.name) and float(x.name) > 0]


def test_D_kazda_warstwa_odmawia_osobno(k051_run, tmp_path):
    """Pusta strefa jest blokowana w M08 (normalizuj: n i V) i niezależnie w M10 (przygotuj: strefa w przygotowywanym przypadku)."""
    import shutil
    from arcflash import cfd, energia
    from arcflash.czas import CzasError
    rozd = {"rejestr": {"region": "strefa_luku"}, "Q_gaz_W": np.array([500.0, 500.0]), "t_s": np.array([0.0, 0.1])}
    zr_v = "siatka_po_imporcie:test"
    for st in ({"nazwa": "strefa_luku", "n_komorek": 0, "V_m3": 0.25, "zrodlo_objetosci": zr_v},
               {"nazwa": "strefa_luku", "n_komorek": 250, "V_m3": 0.0, "zrodlo_objetosci": zr_v},
               {"nazwa": "", "n_komorek": 250, "V_m3": 0.25, "zrodlo_objetosci": zr_v}):
        with pytest.raises(CzasError) as e:
            energia.normalizuj(rozd, st)
        assert e.value.kod == "E_PUSTA_STREFA", st
    out, res = k051_run
    case = tmp_path / "case"
    shutil.copytree(out / res["bledne"]["D1"]["case"], case)
    karta = json.loads((ROOT / "inputs/fixture_TECH/T41/case_T41.json").read_text(encoding="utf-8"))
    zr = {"jednostka": "W/m3", "strefa": "strefa_luku", "n_komorek": 250, "t_s": [0.0, 0.1], "q_v": [2000.0, 2000.0], "V_strefy_m3": 0.25}
    with pytest.raises(cfd.CfdError) as e:
        cfd.przygotuj(case, karta, zr)
    assert e.value.kod == "E_PUSTA_STREFA" and not (case / "constant/fvOptions").exists()


def test_X_wykrycie_po_imporcie(k051_run):
    out, res = k051_run
    x1 = verify.suma_zrodla(out / res["bledne"]["X1"]["case"], POWER, WZ["kp"])
    assert x1["status"] == "FAIL" and x1["kod"] == "E_MOC" and x1["volumeMode"] == "absolute"
    assert all(rel(p, WZ["X1_P_W"]) <= LIM for p in x1["P_cfd_W"])
    x2 = verify.suma_zrodla(out / res["bledne"]["X2"]["case"], POWER, WZ["kp"])
    assert x2["status"] == "FAIL" and x2["kod"] == "E_MOC"
    assert all(rel(p, WZ["X2_udzial_komorek"] * WZ["Q_gaz_W"]) <= 0.02 for p in x2["P_cfd_W"])
    assert res["bledne"]["X1"]["suma"]["status"] == "FAIL" and res["bledne"]["X2"]["suma"]["status"] == "FAIL"


# ---------- integralność, dowód ----------
def test_integralnosc_wejsc_i_plikow(k051_run):
    out, res = k051_run
    for r, h in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / r) == h, r
    assert res["spec"]["sha256"] == sha256_file(ROOT / res["spec"]["file"])
    bad = [p for p, h in res["pliki_sha256"].items() if sha256_file(out / p) != h]
    assert not bad, bad
    assert (out / "K05_1_przebieg.png").stat().st_size > 10_000 and "wykres_blad" not in res


def test_kod_nie_czyta_wzorca(tmp_path):
    """Gałąź 0D i normalizacja M08 nie otwierają pliku wzorca (hak audytu)."""
    import sys
    from arcflash import energia, k05_1, luk
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        o = k05_1.galaz_0d(tmp_path, ROOT / k05_1.CARD_REL)
        rozd = energia.rozdziel(luk.replay_karta(ROOT / k05_1.CARD_REL), 0.5, "strefa_luku", "test")
        energia.normalizuj(rozd, {"nazwa": "strefa_luku", "n_komorek": 3, "V_m3": 0.25, "zrodlo_objetosci": "siatka_po_imporcie:test"})
    finally:
        active[0] = False
    assert rel(o["dU_J"], 50.0) <= LIM and any("power.csv" in x for x in opened)
    assert not [x for x in opened if "T41_wzorzec" in x or "technical-oracles" in x]

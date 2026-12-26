"""K05.2 — T06 Jednostka źródła CFD (M04, M08, M10; F05): stała moc, dwie objętości strefy × dwie siatki.
Kryteria: raporty/K05_2_specyfikacja.md. Wzorzec czytany wyłącznie tutaj: tests/fixtures/T06_wzorzec.json (rachunek ręczny).
Testy przeliczają wielkości z plików na dysku (fvOptions, cellZones, V, C, pola, logi) parserami verify i własnymi."""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from arcflash import verify
from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/T06_wzorzec.json").read_text(encoding="utf-8"))
LIM = WZ["limit_P_E"]
POWER = ROOT / "inputs/startowe/models/REF-BOX/power.csv"
IDS = tuple(WZ["przypadki"])
LOG_RE = r"- selected (\d+) cell\(s\) with volume ([0-9.eE+\-]+)"


def rel(a, b):
    return abs(a - b) / abs(b)


def _c(k052_run, sid):
    out, res = k052_run
    c = res["cfd"][sid]
    assert c.get("status") == "OBLICZONE", f"{sid}: {c.get('status')} {c.get('kod')} {c.get('przyczyna') or c.get('komunikat')}"
    return out, c, out / c["case"]


def _V(case: Path) -> np.ndarray:
    s = (case / "0" / "V").read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;", s, re.S)
    return np.array(m.group(2).split(), float)


def _strefa_z_dysku(case: Path):
    V = _V(case)
    kom = np.array(verify._strefy_niezal(case / "constant/polyMesh/cellZones").get("strefa_luku", []), dtype=int)
    return V, kom, float(np.sum(V[kom])) if kom.size else 0.0


def _w_geometrii(sid: str, C: np.ndarray) -> np.ndarray:
    t = 1e-6
    rng = (WZ["przypadki"][sid]["x_m"], WZ["y_m"], WZ["z_m"])
    return np.all([(C[:, i] >= r[0] - t) & (C[:, i] <= r[1] + t) for i, r in enumerate(rng)], axis=0)


# ---------- E1: q̇ᵥ zależy od objętości strefy ----------
@pytest.mark.parametrize("sid", IDS)
def test_E1_qv_zalezy_od_objetosci(k052_run, sid):
    out, c, case = _c(k052_run, sid)
    wz = WZ["przypadki"][sid]
    z = c["zrodlo_M08"]
    assert z["jednostka"] == "W/m3" and z["zrodlo_objetosci"].startswith("siatka_po_imporcie") and z["strefa"] == "strefa_luku"
    assert all(rel(q, wz["q_v_W_m3"]) <= LIM for q in z["q_v_W_m3"])
    fo = verify.czytaj_fvoptions(case / "constant/fvOptions")
    assert fo["volumeMode"] == "specific" and fo["cellZone"] == "strefa_luku" and fo["pole"] == "e"
    assert all(rel(q, wz["q_v_W_m3"]) <= LIM for _, q in fo["tablica"])
    assert all(rel(q, b) <= 1e-12 for q, (_, b) in zip(z["q_v_W_m3"], fo["tablica"]))        # rekord M08 = plik przypadku
    _, _, Vs = _strefa_z_dysku(case)
    assert all(rel(q * Vs, WZ["Q_gaz_W"]) <= LIM for _, q in fo["tablica"])
    k = c["przygotowanie"]["kontrola_mocy"]
    assert k["e"] <= WZ["tol_bramki"] and rel(k["V_strefy_przypadku_m3"], Vs) <= 1e-12
    assert all(rel(p, WZ["Q_gaz_W"]) <= LIM for p in k["P_przed_startem_W"])


def test_E1_stosunek_i_zgodnosc_siatek(k052_run):
    out, res = k052_run
    q = {}
    for sid in IDS:
        _, c, case = _c(k052_run, sid)
        q[sid] = float(np.mean([b for _, b in verify.czytaj_fvoptions(case / "constant/fvOptions")["tablica"]]))
    assert rel(q["V010_hex"], q["V010_tet"]) <= LIM and rel(q["V030_hex"], q["V030_tet"]) <= LIM
    for s in ("hex", "tet"):
        assert rel(q[f"V010_{s}"] / q[f"V030_{s}"], WZ["stosunek_q_v_010_030"]) <= LIM


# ---------- E2: strefa po imporcie ----------
@pytest.mark.parametrize("sid", IDS)
def test_E2_strefa_po_imporcie(k052_run, sid):
    out, c, case = _c(k052_run, sid)
    V, kom, Vs = _strefa_z_dysku(case)
    mapa = json.loads((out / c["mapa"]).read_text(encoding="utf-8"))
    assert kom.size > 0 and kom.size == mapa["grupy"]["strefa_luku"]["n_elementow_3D"] == c["strefa"]["n_komorek"]
    assert len(set(kom.tolist())) == kom.size
    assert rel(Vs, WZ["przypadki"][sid]["V_strefy_m3"]) <= 1e-6 and rel(c["strefa"]["V_m3"], Vs) <= 1e-12
    assert rel(float(np.sum(V)), WZ["V_domeny_m3"]) <= 1e-6
    C = verify._pole(case / "0" / "C", V.size, wektor=True)
    w = np.zeros(V.size, bool)
    w[kom] = True
    g = _w_geometrii(sid, C)
    assert int(np.sum(w & ~g)) == 0 and int(np.sum(~w & g)) == 0


# ---------- E3: Σq̇ᵥΔV po imporcie ----------
@pytest.mark.parametrize("sid", IDS)
def test_E3_suma_zrodla_po_imporcie(k052_run, sid):
    out, c, case = _c(k052_run, sid)
    s = verify.suma_zrodla(case, POWER, WZ["kp"])
    assert s["status"] == "PASS" and s["e_P"] <= LIM and s["e_E"] <= LIM, (s["e_P"], s["e_E"])
    assert all(rel(p, WZ["Q_gaz_W"]) <= LIM for p in s["P_cfd_W"]) and rel(s["E_cfd_J"], WZ["Q_gaz_J"]) <= LIM
    assert rel(s["V_strefy_m3"], WZ["przypadki"][sid]["V_strefy_m3"]) <= 1e-6
    assert c["suma_zrodla"]["status"] == "PASS" and rel(c["suma_zrodla"]["E_cfd_J"], s["E_cfd_J"]) <= 1e-12


# ---------- E4: moc raportowana przez solver ----------
@pytest.mark.parametrize("sid", IDS)
def test_E4_moc_z_logu_solvera(k052_run, sid):
    out, c, case = _c(k052_run, sid)
    _, kom, Vs = _strefa_z_dysku(case)
    m = re.search(LOG_RE, (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace"))
    assert m and int(m.group(1)) == kom.size and rel(float(m.group(2)), Vs) <= 1e-5
    fo = verify.czytaj_fvoptions(case / "constant/fvOptions")
    P = [q * float(m.group(2)) for _, q in fo["tablica"]]
    assert all(rel(p, WZ["Q_gaz_W"]) <= LIM for p in P), P
    assert all(rel(a, b) <= 1e-12 for a, b in zip(c["moc_solvera"]["P_log_W"], P))


# ---------- E5: energia w solverze ----------
@pytest.mark.parametrize("sid", IDS)
def test_E5_energia_w_solverze(k052_run, sid):
    out, c, case = _c(k052_run, sid)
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


# ---------- E6: niezależność od objętości i siatki ----------
def test_E6_moc_gazu_niezalezna_od_objetosci_i_siatki(k052_run):
    out, res = k052_run
    P, E, dE = {}, {}, {}
    g = WZ["gaz"]
    for sid in IDS:
        _, c, case = _c(k052_run, sid)
        s = verify.suma_zrodla(case, POWER, WZ["kp"])
        P[sid], E[sid] = float(np.mean(s["P_cfd_W"])), s["E_cfd_J"]
        dE[sid] = verify.energia_pol(case, g["gamma"], g["R_J_kgK"], POWER, WZ["kp"], ["0.1"])["chwile"][0]["dE_J"]
    for d, ref in ((P, WZ["Q_gaz_W"]), (E, WZ["Q_gaz_J"]), (dE, WZ["Q_gaz_J"])):
        assert (max(d.values()) - min(d.values())) / ref <= LIM, d
    assert len({round(WZ["przypadki"][s]["V_strefy_m3"], 6) for s in IDS}) == 2          # naprawdę dwie objętości
    assert len({res["cfd"][s]["siatka"]["typ"] for s in IDS}) == 2                        # i dwa typy siatek
    n = res["niezaleznosc"]
    assert abs(n["rozrzut_P_suma_W"] - (max(P.values()) - min(P.values()))) <= 1e-9
    assert abs(n["rozrzut_dE_pola_J"] - (max(dE.values()) - min(dE.values()))) <= 1e-9
    for w in n["wiersze"]:
        assert rel(w["P_suma_W"], P[w["id"]]) <= 1e-12 and rel(w["q_v_W_m3"] * w["V_strefy_m3"], WZ["Q_gaz_W"]) <= LIM


# ---------- D: odmowy przed startem ----------
@pytest.mark.parametrize("d", list(WZ["kody_odmow"]))
def test_D_bramka_mocy_blokuje_CFD(k052_run, d):
    out, res = k052_run
    r = res["bledne"][d]
    assert r["odmowa"] and r["kod"] == WZ["kody_odmow"][d], r
    assert r["starty_solvera"] == 0 and r["fvOptions_zapisany"] is False
    case = out / r["case"]
    assert not (case / "constant/fvOptions").exists() and not (case / "log.rhoPimpleFoam").exists()
    assert not [x for x in case.iterdir() if x.is_dir() and re.fullmatch(r"[0-9.]+", x.name) and float(x.name) > 0]


def test_D_kazda_warstwa_M10_osobno(k052_run, tmp_path):
    """Kontrola jednostki i bramka mocy odmawiają niezależnie; poprawny rekord przechodzi."""
    from arcflash import cfd
    out, res = k052_run
    _, c, src = _c(k052_run, "V010_hex")
    karta = json.loads((ROOT / "inputs/fixture_TECH/T06/case_T06_V010.json").read_text(encoding="utf-8"))
    n = c["strefa"]["n_komorek"]
    q = WZ["przypadki"]["V010_hex"]["q_v_W_m3"]
    baza = {"jednostka": "W/m3", "strefa": "strefa_luku", "n_komorek": n, "t_s": [0.0, 0.1], "V_strefy_m3": 0.1,
            "Q_gaz_W": [WZ["Q_gaz_W"]] * 2}

    def kopia(nazwa):
        d = tmp_path / nazwa
        (d / "constant").mkdir(parents=True)
        shutil.copytree(src / "constant/polyMesh", d / "constant/polyMesh")
        (d / "0").mkdir()
        shutil.copyfile(src / "0/V", d / "0/V")
        return d

    for nazwa, zr, kod in (("moc", dict(baza, q_v=[WZ["Q_gaz_W"]] * 2), "E_MOC"),        # etykieta W/m3, wartość w W
                           ("jedn", dict(baza, q_v=[q] * 2, jednostka="W"), "E_JEDNOSTKA")):  # wartość dobra, etykieta W
        d = kopia(nazwa)
        with pytest.raises(cfd.CfdError) as e:
            cfd.przygotuj(d, karta, zr)
        assert e.value.kod == kod and not (d / "constant/fvOptions").exists(), nazwa
    d = kopia("dobry")
    r = cfd.przygotuj(d, karta, dict(baza, q_v=[q] * 2))
    assert (d / "constant/fvOptions").exists() and r["kontrola_mocy"]["e"] <= WZ["tol_bramki"]


# ---------- N: wykrycie po imporcie ----------
@pytest.mark.parametrize("n", list(WZ["N_P_W"]))
def test_N_wykrycie_po_imporcie(k052_run, n):
    out, res = k052_run
    s = verify.suma_zrodla(out / res["bledne"][n]["case"], POWER, WZ["kp"])
    assert s["status"] == "FAIL" and s["kod"] == "E_MOC" and s["e_E"] > LIM
    assert all(rel(p, WZ["N_P_W"][n]) <= LIM for p in s["P_cfd_W"]), s["P_cfd_W"]
    assert res["bledne"][n]["suma"]["status"] == "FAIL" and res["bledne"][n]["suma"]["kod"] == "E_MOC"


# ---------- integralność, dowód ----------
def test_integralnosc_wejsc_i_plikow(k052_run):
    out, res = k052_run
    for r, h in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / r) == h, r
    assert res["spec"]["sha256"] == sha256_file(ROOT / res["spec"]["file"])
    bad = [p for p, h in res["pliki_sha256"].items() if sha256_file(out / p) != h]
    assert not bad, bad
    assert (out / "K05_2_przebieg.png").stat().st_size > 10_000 and "wykres_blad" not in res


def test_kod_nie_czyta_wzorca(tmp_path):
    """Rozdział i normalizacja M08 dla kart T06 nie otwierają pliku wzorca (hak audytu)."""
    import sys
    from arcflash import energia, luk
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        for tag, V in (("V010", 0.1), ("V030", 0.3)):
            card = ROOT / f"inputs/fixture_TECH/T06/case_T06_{tag}.json"
            rozd = energia.rozdziel(luk.replay_karta(card), 0.5, "strefa_luku", "test")
            zr = energia.normalizuj(rozd, {"nazwa": "strefa_luku", "n_komorek": 3, "V_m3": V, "zrodlo_objetosci": "siatka_po_imporcie:test"})
            assert rel(float(np.mean(zr["q_v"])) * V, 500.0) <= 1e-12
    finally:
        active[0] = False
    assert any("power.csv" in x for x in opened)
    assert not [x for x in opened if "T06_wzorzec" in x or "technical-oracles" in x]

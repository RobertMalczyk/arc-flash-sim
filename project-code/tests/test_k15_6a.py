"""K15.6a (C5, część 1) — karta, geometria i siatki przypadku „bliżej NIST”: T02, T37. Kryteria: raporty/K15_6a_specyfikacja.md.
Odczyt niezależny: własne parsery polyMesh i INP (test K15.2b), reguła doboru i wzorce policzone tu od nowa z liczb specyfikacji.
Brak przebiegu → pytest.fail."""
import hashlib
import json
import re

import numpy as np
import pytest
from test_k15_2b import NORMALNE, PARY, PATCHE, PLIKI_PM, ROOT, STREFY, _inp, _pm, _pole_C, _pole_V, _sciany

D = "inputs/przypadki/V3-C5/"
W, L, H = 0.9144, 2.0193, 2.286                       # wymiary zewnętrzne NIST 2-19
YP, BOK = L - 0.7, 0.1                                # K15.6 §3
YS = (YP + L) / 2
V = {"przedzial_wylacznika": W * YP * H, "przedzial_luku": W * 0.7 * H, "otoczenie": 6.0 ** 3}
POLA = {"klapa_luk": 0.3, "klapa_otoczenie": 0.3, "otwor_przegrody_wyl": 0.01, "otwor_przegrody_luk": 0.01, "panel_y_max": 0.7}
D_KODY = {"D1": {"E_BRAK_ENCJI", "E_POKRYCIE"}, "D2": {"E_MESH_ID"}, "D3": {"E_SIEROTA", "E_BRAK_ENCJI"}, "D4": {"E_ORIENTACJA"}}
X_KODY = {"X1": "E_REGULA", "X2": "E_REGULA", "X3": "E_REGULA", "X4": "E_REGULA", "X5": "E_INNE_NIZ_V3", "X6": "E_INNE_NIZ_V3"}
ROZNE = {"karta": 9, "cfd": 3, "klapa": 0}


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _j(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def R(k156a_run):
    return k156a_run


@pytest.fixture(scope="module")
def PM(R):
    case = R[0] / R[1]["CFD"]["case"]
    return {"case": case, **_pm(case), "V": _pole_V(case), "C": _pole_C(case)}


def test_wejscia(R):
    out, r = R
    for n in ("karta", "siatki", "cfd", "klapa"):
        assert r["wejscia_sha256"][f"{D}{n}.json"] == _sha(ROOT / f"{D}{n}.json"), n
    assert r["spec"]["sha256"] == _sha(ROOT / "raporty/K15_6a_specyfikacja.md")
    kb, kl = _j(D + "cfd.json"), _j(D + "klapa.json")
    for w in [*kb["wejscia"].values(), *kl["wejscia"].values()]:
        assert w["sha256"] == _sha(ROOT / w["plik"]), w["plik"]
    zle = [p for p, s in r["pliki_sha256"].items() if _sha(out / p) != s]
    assert not zle and len(r["pliki_sha256"]) > 20


def test_R1_regula_doboru(R):
    """Reguła policzona tu z liczb źródła; karty i wynik przebiegu muszą ją spełniać."""
    p, kb = {n: v["wartosc"] for n, v in _j(D + "karta.json")["pola"].items()}, _j(D + "cfd.json")
    P = 21.0e6 / 2.05
    t = max(n * 5e-3 for n in range(1, 100) if P * n * 5e-3 / 0.125 <= 6.24e6 and P * n * 5e-3 / V["przedzial_luku"] <= 813e3)
    assert kb["scenariusz_mocy"]["P_W"] == pytest.approx(P, rel=1e-12) and kb["scenariusz_mocy"]["t_do_s"] == pytest.approx(t, abs=1e-12)
    assert t == pytest.approx(0.075) and p["geometria.zewnetrzne_m"] == [W, L, H]
    ocz = {"przegroda": (p["przedzialy"]["przegroda_y_m"], YP), "otwor": (p["otwor_przegrody"]["bok_m"], BOK), "klapa": (p["klapa"]["srodek_xy_m"][1], YS),
           "os": (p["klapa"]["os_zawiasu"]["punkt_m"][1], YS - 0.25), "strefa": (kb["strefa_zrodla"]["srodek_m"][1], YS),
           "S1": (p["sondy"]["S1_wyl"]["punkt_m"][1], YP / 2), "S2": (p["sondy"]["S2_luk"]["punkt_m"][1], YS), "S4": (p["sondy"]["S4_otoczenie"]["punkt_m"][1], YS)}
    for n, (a, b) in ocz.items():
        assert abs(a - b) <= 1e-9, n
    w = R[1]["kontrole"]["R1"]
    assert w["status"] == "PASS" and w["wartosci"]["moc łuku [W]"]["regula"] == pytest.approx(P, rel=1e-12)
    assert w["E_na_V_strefy_MJ_m3"] == pytest.approx(P * t / 0.125 / 1e6, rel=1e-9) and w["E_na_V_przedzialu_kJ_m3"] == pytest.approx(P * t / V["przedzial_luku"] / 1e3, rel=1e-9)


def test_R2_reszta_jak_V3(R):
    """Bezpośrednie porównanie najważniejszych sekcji kart; liczby różnic z przebiegu = lista dozwolona."""
    a, b = _j(D + "cfd.json"), _j("inputs/przypadki/V3-DEMO/cfd_B3.json")
    bez = lambda d: {k: v for k, v in d.items() if k != "pochodzenie"}
    for s in ("fluid", "cfd", "zakres_sprawdzony_Bprim"):
        assert bez(a[s]) == bez(b[s]), s
    assert a["kp"]["wartosc"] == b["kp"]["wartosc"] and a["strefa_zrodla"]["bok_m"] == b["strefa_zrodla"]["bok_m"]
    a, b = _j(D + "klapa.json"), _j("inputs/przypadki/V3-DEMO/klapa_B3_pola1ms.json")
    assert bez(a["port"]) == bez(b["port"]) and bez(a["cfd"]) == bez(b["cfd"]) and a["biegi"]["P1"] == b["biegi"]["P1"]
    assert a["wejscia"]["karta_zawiasu"] == b["wejscia"]["karta_zawiasu"]
    a, b = (_j(x)["pola"] for x in (D + "karta.json", "zrodla/karty_V3/DEMO-V3.json"))
    for s in ("panel", "otoczenie", "geometria.zewnetrzne_m", "geometria.scianki"):
        assert a[s]["wartosc"] == b[s]["wartosc"], s
    k = R[1]["kontrole"]["R2"]
    assert k["status"] == "PASS" and {n: len(v["rozne"]) for n, v in k["karty"].items()} == ROZNE


def test_G1_model(R):
    g = R[1]["kontrole"]["G1"]
    assert g["status"] == "PASS"
    for n in STREFY:
        for zr in ("STEP_m3", "MSH_m3"):
            assert abs(g["objetosci"]["objetosci"][n][zr] / V[n] - 1) <= 1e-3, (n, zr)
    for n, A in POLA.items():
        assert abs(g["platy"]["platy"][n]["STEP_m2"] / A - 1) <= 1e-3 and np.allclose(g["platy"]["platy"][n]["n_MSH"], NORMALNE[n], atol=1e-9), n


def test_T02_objetosci_i_komorki(R, PM):
    r = R[1]
    assert sorted(PM["Z"]) == STREFY and sorted(PM["B"]) == PATCHE
    licz = np.zeros(PM["V"].size, int)
    for n in STREFY:
        licz[PM["Z"][n]] += 1
        s = float(PM["V"][PM["Z"][n]].sum())
        assert abs(s / V[n] - 1) <= 0.01, n
        k = r["kontrole"]["K2"]["strefy"][n]
        assert abs(k["suma_komorek_m3"] / s - 1) <= 1e-9 and k["n_komorek"] == PM["Z"][n].size and k["e_checkMesh"] <= 0.01, n
    assert np.all(licz == 1) and PM["V"].min() > 0
    log = (PM["case"] / "log.checkMesh").read_text(encoding="utf-8", errors="replace")
    assert "Mesh OK." in log and not re.search(r"^\s*\*\*\*", log, re.M) and "Failed" not in log
    # granica przedziałów leży na nowej przegrodzie: środki komórek po właściwej stronie
    assert PM["C"][PM["Z"]["przedzial_wylacznika"], 1].max() < YP < PM["C"][PM["Z"]["przedzial_luku"], 1].min()
    assert r["kontrole"]["K2"]["status"] == r["kontrole"]["K3"]["status"] == "PASS"


def test_T37_platy_i_pary(R, PM):
    r, suma = R[1], {}
    for n in PATCHE:
        b = PM["B"][n]
        i = np.arange(b["startFace"], b["startFace"] + b["nFaces"])
        S, c = _sciany(PM["P"], [PM["F"][j] for j in i])
        A = np.linalg.norm(S, axis=1)
        assert np.all(np.einsum("ij,ij->i", c - PM["C"][PM["own"][i]], S) > 0), n
        assert abs(r["kontrole"]["K4"]["pola"][n]["parser_m2"] / A.sum() - 1) <= 1e-9, n
        suma[n] = (A.sum(), S.sum(axis=0) / A.sum())
        if n in NORMALNE:
            assert abs(A.sum() / POLA[n] - 1) <= 0.01 and np.all((S / A[:, None]) @ np.array(NORMALNE[n], float) >= 1 - 1e-9), n
    for a, b in PARY:
        assert abs(suma[a][0] - suma[b][0]) / suma[a][0] <= 1e-12 and suma[a][1] @ suma[b][1] <= -1 + 1e-12
        assert r["kontrole"]["K5"]["pary"][f"{a}/{b}"]["przyjeta"]
    sk = "".join(f"{n}={_sha(PM['case'] / 'constant/polyMesh' / n) if (PM['case'] / 'constant/polyMesh' / n).exists() else 'brak'};" for n in PLIKI_PM)
    mid = f"V3-C5:CFD_h008_o002:{hashlib.sha256(sk.encode()).hexdigest()[:16]}"
    assert r["CFD"]["mesh_id"] == r["kontrole"]["K4"]["mesh_id"] == mid
    assert r["kontrole"]["K4"]["bledy_adaptera"] == [] and r["kontrole"]["K4"]["status"] == r["kontrole"]["K5"]["status"] == "PASS"


def test_S1_siatka_otworu(R, PM):
    """Oba płaty otworu mają te same ściany (punkty ≤ 1e-9 m), co najmniej 25, a oczko nie przekracza 0,03 m."""
    P = {}
    for n in ("otwor_przegrody_wyl", "otwor_przegrody_luk"):
        b = PM["B"][n]
        F = PM["F"][b["startFace"]:b["startFace"] + b["nFaces"]]
        P[n] = np.array(sorted(PM["P"][f].mean(axis=0).round(9).tolist() for f in F))
        for f in F:
            X = PM["P"][f]
            assert max(np.linalg.norm(X[i] - X[i - 1]) for i in range(len(X))) <= 0.03
    a, b = P.values()
    assert a.shape == b.shape and len(a) >= 25 and np.max(np.abs(a - b)) <= 2e-9
    s = R[1]["kontrole"]["S1"]
    assert s["status"] == "PASS" and set(s["n_scian"].values()) == {len(a)}


def test_T37_panel_FEA(R, PM):
    out, r = R
    d = {k: _inp(out / "FEA" / f"{k}.inp") for k in ("FEA_R", "FEA_B")}
    ob = np.array([0.1072, L, 0.643, 0.8072, L, 1.643])
    for k, x in d.items():
        assert x["naglowek"] == f"V3-C5:FEA_panel_h0025:{x['tresc_sha'][:16]}" == r["kontrole"]["K6"][k]["mesh_id"], k
        S = np.array([0.5 * np.cross(x["W"][e[2]] - x["W"][e[0]], x["W"][e[3]] - x["W"][e[1]]) for e in x["E"].values()])
        A = np.linalg.norm(S, axis=1)
        assert abs(A.sum() / 0.7 - 1) <= 0.01 and np.all(S[:, 1] / A >= 1 - 1e-9) and r["kontrole"]["K6"][k]["bledy"] == [], k
        X = np.array(list(x["W"].values()))
        assert np.max(np.abs(np.concatenate([X.min(0), X.max(0)]) - ob)) <= 1e-6, k
    assert not set(d["FEA_R"]["W"]) & set(d["FEA_B"]["W"]) and len(d["FEA_R"]["E"]) == len(d["FEA_B"]["E"])
    b = PM["B"]["panel_y_max"]
    X = PM["P"][np.unique(np.concatenate(PM["F"][b["startFace"]:b["startFace"] + b["nFaces"]]))]
    assert np.max(np.abs(np.concatenate([X.min(0), X.max(0)]) - ob)) <= 1e-6
    para = json.loads((out / "przekazanie/para.json").read_text(encoding="utf-8"))
    assert para["CFD"]["mesh_id"] == r["CFD"]["mesh_id"] and para["FEA"]["mesh_id"] == d["FEA_B"]["naglowek"]
    assert r["kontrole"]["K6"]["status"] == r["kontrole"]["K7"]["status"] == "PASS" and r["kontrole"]["K7"]["przyjeta"]


def test_przypadki_bledne(R):
    out, r = R
    x = r["X"]["przypadki"]
    assert {k: v["kod"] for k, v in x.items()} == X_KODY and r["X"]["n_zgodnych"] == 6
    d = r["D"]["przypadki"]
    assert sorted(d) == sorted(D_KODY) and all(D_KODY[k] <= set(v["kody"]) and v["odrzucony"] for k, v in d.items())
    assert "przedzial_luku" not in (out / "bledne/D1_bez_strefy/case/constant/polyMesh/cellZones").read_text(encoding="utf-8")
    assert "klapa_luk_x" in (out / "bledne/D3_przemianowany_patch/case/constant/polyMesh/boundary").read_text(encoding="utf-8")


def test_funkcje_reguly():
    """Reguła i porównanie z V3 wywołane wprost, także na granicy zakresu energii."""
    from arcflash import k15_6a as M
    zak = {"E_na_V_strefy_MJ_m3": [1.31, 6.24], "E_na_V_przedzialu_kJ_m3": [84.0, 813.0]}
    assert M.czas_luku(21.0e6 / 2.05, 0.125, 1.4632, zak) == pytest.approx(0.075)
    assert M.czas_luku(10e6, 0.125, 0.5, zak) == pytest.approx(0.04)          # ogranicza przedział: 813·0,5/10 000 = 40,65 ms
    nowe, v3 = M.karty(ROOT)
    nowe["karta"]["pola"]["panel"]["wartosc"]["grubosc_m"] = 0.003
    with pytest.raises(M.K156aError) as e:
        M.reszta_jak_v3(nowe, v3)
    assert e.value.kod == "E_INNE_NIZ_V3" and "grubosc_m" in str(e.value)
    nowe, _ = M.karty(ROOT)
    nowe["cfd"]["scenariusz_mocy"]["P_W"] = float("nan")
    with pytest.raises(M.K156aError):
        M.regula(nowe["karta"], nowe["cfd"])


def test_werdykty(R):
    out, r = R
    k = r["kontrole"]
    assert all(k[c]["status"] == "PASS" for c in ("R1", "R2", "G1", "K2", "K3", "S1", "K4", "K5", "K6", "K7")) and r["D"]["status"] == r["X"]["status"] == "PASS"
    assert r["T02"] == r["T37"] == "PASS" and "nie walidacja" in r["etykieta"] and (out / "K15_6a.png").stat().st_size > 20000

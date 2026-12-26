"""K08.3b (P10b) i K08.3c (P10c) — naprawiona ekstrakcja rys. 2 Tanaki i reguła strefy R-E3-4 v2 (T35).
Kryteria: raporty/K08_3b_specyfikacja.md (K1–K11 jak K08.3, K9v2, K12, TECH (a′), (d)–(h), Uzupełnienia 1–3).
K1–K11: funkcje testów K08.3 (odczyt niezależny z CSV, obrazu xref i manifestu) na przebiegu K08.3b. Własne: spec. i odbiór, K12
(skrót kanoniczny manifestu v2, wpis przed startem), K9v2 (wzór zamknięty T̄ = T₀·p/p₀), porównanie z K08.3, testy TECH.
Brak źródła → pytest.fail."""
import copy
import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import test_k08_3 as T3

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K08_3b_specyfikacja.md"
MAN2_REL = "runs/ZAMROZENIE-E3-v2-20261214T090642/zamrozenie_E3_v2.json"
MAN2_HASH = "2fbf1afc4491222885c023ae745aad02a7907e999b7178b9545996d8683a6f13"
REG2_REL = "raporty/K08_3c_zamrozenie_R-E3-4_v2.md"
DEC_REL = "decyzje/D-STREFA-E3.md"
K083_REL = "runs/K08.3-20261214T080434-01d3a48a"
T_KARTY = 2000.0
zrodlo, shaf, kanon, jl, wczytaj = T3.zrodlo, T3.shaf, T3.kanon, T3.jl, T3.wczytaj


@pytest.fixture(scope="module")
def R(k083b_run):
    return k083b_run


@pytest.fixture(scope="module")
def kan(R):
    out, r = R
    d = {}
    for k in T3.KANALY:
        for m in ("A", "B"):
            p = out / "kanaly" / f"{k}_{m}.csv"
            if not p.is_file():
                pytest.fail(f"brak {p}")
            d[k, m] = wczytaj(p)
    return d


# ======================= K1–K11: testy K08.3 na przebiegu K08.3b =======================
def test_K1_zamrozenie(R, request):
    T3.test_K1_zamrozenie(R, request)


def test_K2_wejscia(R):
    T3.test_K2_wejscia(R)


def test_K3_zakaz_PRE(R):
    T3.test_K3_zakaz_PRE(R)


def test_K4_kalibracje(R):
    T3.test_K4_kalibracje(R)


def test_K5_rozrzut_AB(R, kan):
    """K5 jak test K08.3 (własna odległość punkt–łamana z CSV, progi 2,5/1,0 px); pokrycie B (n_B > 1,5·n_A, spec. K08.3 §12) jest
    składnikiem statusu K5 (Uzupełnienie 3), a osobno twardo: B nie jest kopią A."""
    out, r = R
    K5 = r["kontrole"]["K5"]
    kalA = r["kontrole"]["K4"]["A"]
    stat, pokr = {}, {}
    for k, (q, fsi) in T3.KANALY.items():
        p = T3.panel(k)
        nagA, tA, yA = kan[k, "A"]
        nagB, tB, yB = kan[k, "B"]
        si = {"napiecie": "V", "prad": "A", "moc": "W", "energia": "J"}[q]
        assert nagA == nagB == f"t_s,{q}_{si}", (k, nagA)
        assert shaf(out / "kanaly" / f"{k}_A.csv") == K5["kanaly"][k]["A"]["sha256"]
        assert shaf(out / "kanaly" / f"{k}_B.csv") == K5["kanaly"][k]["B"]["sha256"]
        assert not (len(tA) == len(tB) and np.array_equal(tA, tB) and np.array_equal(yA, yB)), f"{k}: B = kopia A"
        pokr[k] = len(tB) > 1.5 * len(tA)
        assert K5["kanaly"][k]["A"]["n"] == len(tA) and K5["kanaly"][k]["B"]["n"] == len(tB), k
        kx, ky = kalA["x"], kalA[k]
        ax_, ay_ = (tA - kx["a"]) / kx["b"], (yA / fsi - ky["a"]) / ky["b"]
        bx, by = (tB - kx["a"]) / kx["b"], (yB / fsi - ky["a"]) / ky["b"]
        m = (bx >= ax_.min()) & (bx <= ax_.max())
        for z in p.get("strefy_px", []):
            c0, r0, c1, r1 = z["obszar"]
            m &= ~((bx >= c0) & (bx <= c1) & (by >= r0) & (by <= r1))
        for g in K5["kanaly"][k]["A"]["luki_s"] + K5["kanaly"][k]["B"]["luki_s"]:
            m &= ~((bx >= (g[0] - kx["a"]) / kx["b"] - T3.MARG) & (bx <= (g[1] - kx["a"]) / kx["b"] + T3.MARG))
        d = T3.odl_lamana(bx[m], by[m], ax_, ay_)
        mx, p95 = float(d.max()), float(np.percentile(d, 95))
        ab = K5["kanaly"][k]["rozrzut_AB"]
        assert abs(mx - ab["max_px"]) <= 1e-6 and abs(p95 - ab["p95_px"]) <= 1e-6, (k, mx, ab["max_px"], p95, ab["p95_px"])
        stat[k] = "PASS" if (mx <= T3.PROG_MAX and p95 <= T3.PROG_P95) else "FAIL"
        assert ab["status"] == stat[k], k
        emax = max(abs(e["wartosc"]) for e in p["etykiety_y"]) * fsi
        assert np.max(np.abs(yA)) <= 1.2 * emax and np.max(np.abs(yA)) >= 0.1 * emax, k
        v = K5["kanaly"][k]                                         # metoda K08.3b zapisana
        assert v["A"]["konwencja"].startswith("środek serii") and v["A"]["pasmo_zera_wiersz_px"] is not None, k
        assert v["B"]["pasmo_zera_B"] is not None, k
    assert K5["prog_max_px"] == T3.PROG_MAX and K5["prog_p95_px"] == T3.PROG_P95
    assert K5["status"] == ("PASS" if all(stat[k] == "PASS" and pokr[k] for k in T3.KANALY) else "FAIL"), (stat, pokr)


def test_K6_zegar(R, kan):
    T3.test_K6_zegar(R, kan)


def test_K7_energia(R, kan):
    T3.test_K7_energia(R, kan)


def test_K8_replay(R, kan):
    T3.test_K8_replay(R, kan)


def test_K9_regula_strefy_v1(R):
    T3.test_K9_regula_strefy(R)


def test_K10_bledne(R):
    T3.test_K10_bledne(R)


def test_K11_higiena(R):
    T3.test_K11_higiena(R)


# ======================= K12, K9v2, porównanie, spec. =======================
def test_K12_zamrozenie_v2(R):
    out, r = R
    m = json.loads(zrodlo(MAN2_REL).read_text(encoding="utf-8"))
    assert kanon({k: v for k, v in m.items() if k != "hash"}) == m["hash"] == MAN2_HASH
    for pole, rel in (("reguly", REG2_REL), ("decyzja", DEC_REL), ("estymator", "arcflash/k06_7.py")):
        assert m[pole]["plik"] == rel and m[pole]["sha256"] == shaf(zrodlo(rel)), pole
    assert m["zamrozenie_poprzednie"]["hash_odtworzony"] == T3.MAN_HASH and m["kp_CAL"] == T3.KP_CAL
    assert "przed odczytem ΔPRE" in m["etykieta"] and "po ujawnieniu danych wejściowych" in m["etykieta"]
    w = [x for x in jl(zrodlo("rejestr/praca_ai.jsonl")) if x.get("rodzaj") == "zamrozenie_R_E3_4_v2"]
    assert len(w) == 1 and w[0]["zadanie"] == "K08.3c" and w[0]["hash_manifestu"] == MAN2_HASH
    assert w[0]["sha256"] == shaf(zrodlo(MAN2_REL)) and datetime.fromisoformat(w[0]["czas"]) < datetime.fromisoformat(r["started"])
    K12 = r["kontrole"]["K12"]
    assert K12["status"] == "PASS" and K12["hash_odtworzony"] == MAN2_HASH and K12["wpis_przed_startem"] is True


def test_K9v2_regula_strefy(R):
    out, r = R
    s = r["strefa_R_E3_4_v2"]
    ke3 = json.loads(zrodlo(T3.KARTA_E3_REL).read_text(encoding="utf-8"))
    w = lambda x: x["wartosc"] if isinstance(x, dict) else x
    g, p0, T0 = float(w(ke3["gamma"])), float(w(ke3["p0_Pa"])), float(w(ke3["T0_K"]))
    rr = 0.25
    V = math.pi * rr ** 2 * (1.1 + 1.0) - 16 * rr ** 3 / 3
    assert abs(s["V_m3"] - V) <= 1e-12 and s["kp"] == T3.KP_CAL and (g, p0, T0) == (s["gamma"], s["p0_Pa"], s["T0_K"])
    _, t, P = wczytaj(out / "wejscie_P11" / "P_TANAKA-E3.csv")
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t))])
    Emax = float(np.max(E))
    Tk = T0 * (1.0 + (g - 1.0) * T3.KP_CAL * Emax / (V * p0))         # V_z = V: T̄ = T₀·p/p₀
    assert abs(s["T_komory_max_K"] - Tk) <= 1e-6 * Tk, (s["T_komory_max_K"], Tk)
    lok = [a for a in T3.BOKI if a <= rr * math.sqrt(2) + 1e-12 and T3.T_zamk(Emax, a ** 3, V, g, p0, T0, T3.KP_CAL) <= T_KARTY]
    dom = [a for a in T3.BOKI if a <= rr * math.sqrt(2) + 1e-12]
    bok = (min(lok) if lok else max(dom)) if Tk <= T_KARTY else None
    assert s["status"] == (f"bok {bok:g}" if bok is not None else "BLOCKED") == r["odbior"]["R_E3_4_v2"] == r["kontrole"]["K9v2"]["wynik"]
    assert s["bok_m"] == bok and s["warunek_komory"] == (Tk <= T_KARTY)
    if bok is not None:
        Tb = T3.T_zamk(Emax, bok ** 3, V, g, p0, T0, T3.KP_CAL)
        assert abs(s["T_max_boku_K"] - Tb) <= 1e-6 * Tb and s["lokalnie_poza_karta_gazu"] == (Tb > T_KARTY)
    assert "przed odczytem ΔPRE" in s["etykieta"] and "ekstrapolacja" in s["etykieta"]


def test_porownanie_K083(R):
    out, r = R
    pc = r["porownanie_K083"]
    r3 = json.loads(zrodlo(K083_REL + "/results.json").read_text(encoding="utf-8"))
    E3, Eb = r3["kontrole"]["K7"]["E_dol_J"], r["kontrole"]["K7"]["E_dol_J"]
    assert pc["E_dol_K083_J"] == E3 and pc["E_dol_J"] == Eb and abs(pc["dE_dol_wzgl"] - (Eb - E3) / E3) <= 1e-12
    _, t3, P3 = wczytaj(zrodlo(K083_REL + "/moc_TANAKA-E3.csv"))
    _, tb, Pb = wczytaj(out / "moc_TANAKA-E3.csv")
    n = min(t3.size, tb.size)
    assert np.max(np.abs(t3[:n] - tb[:n])) <= 1e-12 and pc["n_wspolnych"] == n
    assert abs(pc["max_abs_dP_W"] - float(np.max(np.abs(Pb[:n] - P3[:n])))) <= 1e-6
    for k in T3.KANALY:
        assert pc["K5"][k]["K08.3"]["max_px"] == r3["kontrole"]["K5"]["kanaly"][k]["rozrzut_AB"]["max_px"], k
        assert pc["K5"][k]["K08.3b"]["max_px"] == r["kontrole"]["K5"]["kanaly"][k]["rozrzut_AB"]["max_px"], k


def test_spec_i_odbior(R):
    out, r = R
    s = shaf(zrodlo(SPEC_REL))
    assert r["spec"]["sha256"] == s
    w = [x for x in jl(zrodlo("rejestr/praca_ai.jsonl")) if x.get("zadanie") == "K08.3b" and x.get("rodzaj") == "specyfikacja"
         and x.get("sha256") == s]
    assert w and datetime.fromisoformat(w[0]["czas"]) < datetime.fromisoformat(r["started"]), "spec. bez wpisu SHA przed przebiegiem"
    K = r["kontrole"]
    ok = r["blad"] is None and all(K[x]["status"] == "PASS" for x in ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K10", "K11"))
    assert r["odbior"]["T35"] == r["odbior"]["przebieg"] == ("PASS" if ok else "FAIL")
    ok_c = r["blad"] is None and K["K12"]["status"] == "PASS" and "strefa_R_E3_4_v2" in r
    assert r["odbior"]["T35_K08_3c"] == ("PASS" if ok_c else "FAIL")
    assert r["run_id"].startswith("K08.3b-")


# ======================= TECH =======================
@pytest.fixture(scope="module")
def syn8(tmp_path_factory):
    from arcflash import k08_3 as K
    doc, k = T3._syntetyczny(tmp_path_factory.mktemp("syn8"), okres=8, szer=4)
    img = K.obraz(doc, k)
    Rb = K.render_B(doc[0], k)
    return doc, k, img, Rb, K.kalibracja_A(img, k), K.kalibracja_B(Rb, k)


def test_TECH_a2_geometria_kresek_rys2(syn8):
    """TECH (a′): kreski linii zera jak na rys. 2 (odstęp 8 px, szerokość 4): A i B ≤ 1,0 px natywnego."""
    for tor in ("A", "B"):
        d = T3._blad_syn(syn8, tor)
        assert all(v <= 1.0 for v in d.values()), (tor, d)


@pytest.fixture(scope="module")
def syn6(tmp_path_factory):
    from arcflash import k08_3 as K
    doc, k = T3._syntetyczny(tmp_path_factory.mktemp("syn6"))
    img = K.obraz(doc, k)
    Rb = K.render_B(doc[0], k)
    return doc, k, img, Rb, K.kalibracja_A(img, k), K.kalibracja_B(Rb, k)


def test_TECH_a_geometria_K083(syn6):
    """TECH (a) K08.3 (kreski okres 6, szerokość 3), na którym A K08.3 miała 2,34 px: A i B ≤ 1,0 px (wykrywa powrót konwencji K01.6)."""
    for tor in ("A", "B"):
        d = T3._blad_syn(syn6, tor)
        assert all(v <= 1.0 for v in d.values()), (tor, d)


def test_TECH_d_srodek_serii():
    """TECH (d): korekta brzegu serii przy paśmie [z; z+2) (spec. §2 A2)."""
    from arcflash.k08_3 import srodek_serii
    z = 100
    assert srodek_serii(100, 102, z) is None and srodek_serii(101, 102, z) is None          # (i) seria w paśmie
    assert srodek_serii(100, 107, z) == (104.0, 1)                                         # (ii) a = z → z+1
    assert srodek_serii(95, 102, z) == (98.0, 1)                                           # (iii) b = z+2 → z+1
    assert srodek_serii(97, 105, z) == (101.0, 0)                                          # przejście przez pasmo
    assert srodek_serii(101, 108, z) == (104.5, 0) and srodek_serii(90, 101, z) == (95.5, 0)
    assert srodek_serii(100, 107, None) == (103.5, 0)


def test_TECH_e_pasma_syntetyku(syn8):
    """TECH (e), (e′): pasmo A = wiersz kresek generatora; pasmo B obejmuje obraz wierszy kresek w renderze (± 1 px B)."""
    from arcflash import k08_3 as K
    doc, k, img, Rb, kalA, kalB = syn8
    for p, rz in zip(k["panele"], (299, 1099)):
        a = K.ekstrakcja_A(img, k, p, kalA)
        assert a["pasmo_zera_wiersz_px"] == rz and a["n_kresek_zera"] >= 5, (p["kanal_id"], a["pasmo_zera_wiersz_px"])
        b = K.ekstrakcja_B(Rb, k, p, kalB)
        z0, z1 = b["pasmo_zera_B"]
        assert math.floor(Rb["wiersz"](rz)) - 1 <= z0 and z1 <= math.ceil(Rb["wiersz"](rz + 2)) + 1 and z1 - z0 >= 2, (p["kanal_id"], z0, z1)


def test_TECH_f_regula_v2():
    """TECH (f): P ≡ 1 MW przez 0,1 s → bok 0,35 i T̄ wzorem zamkniętym; moc dająca T̄ > 2000 K → BLOCKED."""
    from arcflash import k08_3b as KB
    ke3 = json.loads(zrodlo(T3.KARTA_E3_REL).read_text(encoding="utf-8"))
    t = np.arange(10001) * 1e-5
    s = KB.regula_strefy_v2(t, np.full(t.size, 1e6), ke3)
    Tk = 293.15 * (1.0 + 0.4 * T3.KP_CAL * 1e5 / (s["V_m3"] * 101325.0))
    assert abs(s["T_komory_max_K"] - Tk) <= 1e-6 * Tk and s["status"] == "bok 0.35" and s["bok_lokalny_istnieje"] is False
    s2 = KB.regula_strefy_v2(t, np.full(t.size, 2e7), ke3)                   # 2 MJ → T̄ ≫ 2000 K
    assert s2["T_komory_max_K"] > T_KARTY and s2["status"] == "BLOCKED" and s2["bok_m"] is None
    s3 = KB.regula_strefy_v2(t, np.full(t.size, 1e4), ke3)                   # 1 kJ → strefa lokalna istnieje
    assert s3["bok_lokalny_istnieje"] and s3["status"] == f"bok {s3['bok_m']:g}" and s3["T_max_boku_K"] <= T_KARTY


def test_TECH_g_manifest_v2_zmieniony(tmp_path):
    """TECH (g): sprawdzenie manifestu v2 na kopii ze zmienionym polem → odmowa E_ZAMROZENIE; oryginał przechodzi."""
    from arcflash import k08_3 as K
    from arcflash import k08_3b as KB
    od = KB.sprawdz_zamrozenie_v2(zrodlo(MAN2_REL), zrodlo("rejestr/praca_ai.jsonl"), ROOT)
    assert od["hash_odtworzony"] == MAN2_HASH and od["zmienione"] == []
    m = json.loads(zrodlo(MAN2_REL).read_text(encoding="utf-8"))
    m["kp_CAL"] = 0.55
    p = tmp_path / "zamrozenie_E3_v2.json"
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(K.K083Error) as e:
        KB.sprawdz_zamrozenie_v2(p, zrodlo("rejestr/praca_ai.jsonl"), ROOT)
    assert e.value.kod == "E_ZAMROZENIE"
    kat = tmp_path / "kopia"                                    # Uzupełnienie 4: zmieniony dokument reguły v2 w kopii katalogu
    for rel in (REG2_REL, DEC_REL, "arcflash/k06_7.py"):
        (kat / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(zrodlo(rel), kat / rel)
    (kat / REG2_REL).write_text((kat / REG2_REL).read_text(encoding="utf-8") + "\nzmiana\n", encoding="utf-8")
    with pytest.raises(K.K083Error) as e:
        KB.sprawdz_zamrozenie_v2(zrodlo(MAN2_REL), zrodlo("rejestr/praca_ai.jsonl"), kat)
    assert e.value.kod == "E_ZAMROZENIE" and e.value.odczyty["zmienione"] == ["reguly"]


def test_TECH_h_wybor_serii_B():
    """TECH (h): kreska linii zera (seria ≤ h_max przecinająca pasmo) nie jest kandydatem (Uzupełnienia 1–2)."""
    from arcflash.k08_3 import wybor_serii_B
    pas, h = (144, 147), 5
    s = [(101, 130), (143, 147)]                       # pionowa kreska krzywej i kreska linii zera [143; 148) przy krzywej
    assert wybor_serii_B(s, 140.0, pas, h) == (116.0, 30)
    assert wybor_serii_B(s, 140.0, None, h) == (145.5, 5)          # bez pasma: wybór jak K08.3
    assert wybor_serii_B([(144, 146)], 140.0, pas, h) is None
    assert wybor_serii_B([(140, 148)], 140.0, pas, h) == (144.5, 9)  # seria krzywej długości 9 przez pasmo — kandydat
    assert wybor_serii_B(s, None, pas, h) == (116.0, 30)

"""K10.1 — ruch klapy w jednym kroku czasu w 0D: T44, T11 (M11), T45 V2 (M12 przy stałych stanach), T12 V2 0D (sprzężenie).
Kryteria: raporty/K10_1_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K10_1_wzorzec.json (tools/wzorce_K10_1.py,
bez importu arcflash). Wartości liczone z plików na dysku (rejestry M11, historia/księga/dziennik biegów, kopie X);
results.json służy do lokalizacji plików i porównań krzyżowych."""
import json
import math
from pathlib import Path

import pytest

from arcflash import klapa_0d as K
from arcflash import zawias as Z
from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K10_1_wzorzec.json").read_text(encoding="utf-8"))
FIX = ROOT / "inputs/fixture_TECH/K10_1"
LIM_T44, LIM_T11, LIM_MDOT, LIM_RESZTA, LIM_PIK, LIM_M, LIM_E = 0.01, 0.01, 0.02, 1e-3, 0.03, 0.005, 0.02
LIM_KSIEGA = 1e-6                    # spec, uzupełnienie 2: jednokrotny zapis pracy (T08 2% nie rozróżnia podwójnej pracy)
BIEGI_SPRZ = ("P1", "P2", "P1r", "R")
KARTA_P = json.loads((FIX / "zawias_P.json").read_text(encoding="utf-8"))
CASE_P = json.loads((FIX / "case_P.json").read_text(encoding="utf-8"))
A_MAX, PROG_P, TH_MAX_P = KARTA_P["b_m"] * KARTA_P["L_m"], KARTA_P["prog"]["wartosc"], KARTA_P["theta_max_rad"]


def rel(a, b):
    return abs(a - b) / abs(b)


def ageo(th, b, L):
    """Niezależna implementacja wzoru ze specyfikacji."""
    return min(2 * b * L * math.sin(th / 2) + L * L * math.sin(th), b * L)


def rej(out, n):
    return Z.wczytaj_rejestr(out / "M11" / n / "rejestr.csv")


def B(out, n, f):
    return K.wczytaj_csv(out / "biegi" / n / f)


def _w(r, t):
    """Wiersz rejestru w chwili t (siatka kroków)."""
    w = [q for q in r if abs(q["t_s"] - t) < 1e-12]
    assert len(w) == 1, t
    return w[0]


def _zd(r):
    return [z for q in r for z in q["zdarzenia"].split(";") if z]


def Qin(t):
    zr = CASE_P["zrodlo"]
    return zr["Q_W"] * max(0.0, min(t, zr["okno_s"][1]) - zr["okno_s"][0])


# ---------- W: wzorce, wejścia, specyfikacja ----------
def test_W0_wzorce_ze_specyfikacji():
    """Fixture zgodne z rachunkiem ręcznym ze specyfikacji."""
    t = WZ["T44"]
    assert (t["theta_rad"][-1], t["omega_rad_s"][-1], t["praca_J"][-1]) == pytest.approx((0.01, 0.2, 0.02), rel=1e-12)
    assert rel(t["kontakt"]["t_kontaktu_s"], 0.0632456) <= 1e-6 and t["kontakt"]["praca_przed_kontaktem_J"] == pytest.approx(0.008)
    assert (t["ponowienie"]["theta_rad"], t["ponowienie"]["omega_rad_s"], t["ponowienie"]["praca_J"]) == pytest.approx((0.002304, 0.096, 0.004608))
    s = WZ["T11"]
    assert s["skok"]["rowny"]["theta_rad"]["0.1"] == pytest.approx(0.0405) and s["skok"]["minus"]["zwolnienie"] is False
    assert rel(s["rampa"]["theta_rad"][2], 0.015970) <= 1e-4 and rel(s["rampa"]["t_kontaktu_s"], 0.0847337) <= 1e-6
    a = WZ["A_geo"]
    assert rel(a["A_m2"][2], 0.0039834) <= 1e-4 and rel(a["theta_nasycenia_rad"], 0.513987) <= 1e-5
    assert rel(WZ["T45"]["mdot_Cd1_kg_s"], 2.14005) <= 1e-5 and WZ["T45"]["stosunek"] == pytest.approx(0.5, rel=1e-12)
    assert rel(WZ["P"]["t0_zwolnienia_s"], 0.0277778) <= 1e-6 and WZ["P"]["Q_in_J"] == pytest.approx(4500.0)
    for th, A in zip(a["theta_rad"], a["A_m2"]):
        assert ageo(th, a["b_m"], a["L_m"]) == pytest.approx(A, rel=1e-12, abs=1e-18)


def test_W1_wejscia_karty_i_specyfikacja(k101_run):
    out, r = k101_run
    assert r["stage"] == "K10" and r["rodzaj"] == "TECH"
    for p, sha in r["wejscia_sha256"].items():
        assert sha256_file(ROOT / p) == sha, p
    assert {f"inputs/fixture_TECH/K10_1/{n}" for n in ("zawias_T44.json", "zawias_T44_G.json", "zawias_T11.json", "zawias_T11_rampa.json",
                                                         "case_P.json", "zawias_P.json")} <= set(r["wejscia_sha256"])
    assert r["spec"]["sha256"] == sha256_file(ROOT / r["spec"]["file"])
    k44 = json.loads((FIX / "zawias_T44.json").read_text(encoding="utf-8"))
    assert (k44["J_kgm2"], k44["zwolniony_na_starcie"], r["konfiguracja"]["T44"]["M_Nm"]) == (WZ["T44"]["J"], True, WZ["T44"]["M"])
    assert json.loads((FIX / "zawias_T44_G.json").read_text(encoding="utf-8"))["theta_max_rad"] == WZ["T44"]["kontakt"]["theta_max_rad"]
    k11 = json.loads((FIX / "zawias_T11.json").read_text(encoding="utf-8"))
    assert k11["J_kgm2"] == WZ["T11"]["J"] and k11["prog"]["wartosc"] == WZ["T11"]["prog_Pa"]
    assert k11["A_panelu_m2"] * k11["r_c_m"] == pytest.approx(WZ["T11"]["c_m3"], rel=1e-12)
    assert json.loads((FIX / "zawias_T11_rampa.json").read_text(encoding="utf-8"))["theta_max_rad"] == WZ["T11"]["rampa"]["theta_max_rad"]
    assert CASE_P["volumes_m3"] == [0.1, 0.1] and CASE_P["p_abs_Pa"] == [1e5, 1e5] and "Cd" not in KARTA_P
    for n in ("tarcie_Nm", "sprezyna_Nm_rad", "ciezar_Nm"):
        for f in ("zawias_T44.json", "zawias_T11.json", "zawias_P.json"):
            assert json.loads((FIX / f).read_text(encoding="utf-8"))[n] == 0.0


# ---------- T44 ----------
def test_T44_ruch_predkosc_praca(k101_run):
    out, r = k101_run
    R = rej(out, "T44")
    assert len(R) == 51 and r["T44"]["T44"]["dt_s"] == 2e-3
    w = WZ["T44"]
    for t, th, om, W in zip(w["t_s"], w["theta_rad"], w["omega_rad_s"], w["praca_J"]):
        q = _w(R, t)
        assert rel(q["theta_rad"], th) <= LIM_T44 and rel(q["omega_rad_s"], om) <= LIM_T44 and rel(q["praca_J"], W) <= LIM_T44, (t, q)
    for q in R:                                                # trapez: dokładny przy stałym M
        assert q["theta_rad"] == pytest.approx(w["M"] * q["t_s"] ** 2 / (2 * w["J"]), rel=1e-9, abs=1e-15)
        assert q["A_geo_m2"] == pytest.approx(ageo(q["theta_rad"], 0.1, 0.1), rel=1e-12, abs=1e-18)
    assert _zd(R) == [] and all(q["ponowienia"] == 0 for q in R)


def test_T44_G_ogranicznik_i_praca_przed_kontaktem(k101_run):
    out, r = k101_run
    R = rej(out, "T44_G")
    g, dt = WZ["T44"]["kontakt"], 2e-3
    zd = _zd(R)
    assert len(zd) == 1 and zd[0].startswith("kontakt@"), zd                    # 0 podwójnych zdarzeń
    tk = float(zd[0].split("@")[1])
    assert g["t_kontaktu_s"] <= tk <= g["t_kontaktu_s"] + dt                    # ±1 krok
    for q in R:
        assert q["theta_rad"] <= g["theta_max_rad"]
        if q["t_s"] < tk - 1e-12:
            assert abs(q["theta_rad"] - 2.0 * q["t_s"] ** 2 / 2) <= LIM_T44 * g["theta_max_rad"]
        else:
            assert q["theta_rad"] == g["theta_max_rad"] and q["omega_rad_s"] == 0.0 and q["kontakt"], q
            assert rel(q["praca_J"], g["praca_przed_kontaktem_J"]) <= LIM_T44, q


def test_T44_R_ponowienie_wraca_do_stanu_przyjetego(k101_run):
    out, r = k101_run
    R0, R1 = rej(out, "T44"), rej(out, "T44_R")
    od = json.loads((out / "M11" / "T44_R" / "odrzucone.json").read_text(encoding="utf-8"))
    nr = r["konfiguracja"]["T44"]["wymus_ponowienie"]
    assert [o["krok"] for o in od] == [nr]
    assert [q["krok"] for q in R1 if q["ponowienia"]] == [nr] and len(R1) == len(R0)
    for a, b in zip(R0, R1):
        assert {k: v for k, v in a.items() if k != "ponowienia"} == {k: v for k, v in b.items() if k != "ponowienia"}
    st, prev, w = od[0]["stan_po_cofnieciu"], R0[nr - 1], WZ["T44"]["ponowienie"]
    assert (st["theta"], st["omega"], st["W"]) == (prev["theta_rad"], prev["omega_rad_s"], prev["praca_J"])
    assert st["t"] == pytest.approx(w["t_s"], abs=1e-15)
    assert rel(st["theta"], w["theta_rad"]) <= 1e-12 and rel(st["omega"], w["omega_rad_s"]) <= 1e-12 and rel(st["W"], w["praca_J"]) <= 1e-12
    assert od[0]["kandydat"]["theta"] == R1[nr]["theta_rad"]                    # kandydat odrzucony = ponownie policzony
    assert _zd(R1) == _zd(R0)


def test_A_geo_funkcja_geometrii_bez_Cd():
    a = WZ["A_geo"]
    k = Z.karta_z_pliku(FIX / "zawias_P.json")
    for th, A in zip(a["theta_rad"], a["A_m2"]):
        assert Z.A_geo(th, k) == pytest.approx(A, rel=1e-12, abs=1e-18), th
    assert "Cd" not in Z.A_geo.__code__.co_varnames


# ---------- T11 ----------
def test_T11_prog_plus_minus_eps_i_skok(k101_run):
    out, r = k101_run
    s, dt = WZ["T11"], r["konfiguracja"]["T11"]["dt_s"]
    for n in ("plus", "rowny", "minus"):
        R = rej(out, f"T11_S_{n}")
        w = s["skok"][n]
        zd = _zd(R)
        if not w["zwolnienie"]:
            assert zd == [] and all(q["theta_rad"] == 0.0 and not q["zwolniony"] for q in R), n
            continue
        assert len(zd) == 1 and zd[0].startswith("zwolnienie@"), (n, zd)
        t0 = float(zd[0].split("@")[1])
        assert abs(t0 - w["t0_s"]) <= dt, (n, t0)                               # t₀ ±1 krok
        M = s["c_m3"] * w["dp_Pa"]
        skok = w["theta_rad"]["0.1"]
        for q in R:
            wz = M * max(q["t_s"] - w["t0_s"], 0.0) ** 2 / (2 * s["J"])
            assert abs(q["theta_rad"] - wz) <= LIM_T11 * skok, (n, q["t_s"])
        assert rel(_w(R, 0.1)["theta_rad"], skok) <= LIM_T11 and rel(_w(R, 0.05)["theta_rad"], w["theta_rad"]["0.05"]) <= LIM_T11


def test_T11_rampa_t0_trajektoria_ogranicznik(k101_run):
    out, r = k101_run
    s, dt = WZ["T11"], r["konfiguracja"]["T11"]["dt_s"]
    w = s["rampa"]
    R = rej(out, "T11_rampa")
    zd = _zd(R)
    assert [z.split("@")[0] for z in zd] == ["zwolnienie", "kontakt"], zd
    t0, tk = (float(z.split("@")[1]) for z in zd)
    assert w["t0_s"] <= t0 <= w["t0_s"] + dt and abs(tk - w["t_kontaktu_s"]) <= dt
    c, J, k_, T0 = s["c_m3"], s["J"], w["k_Pa_s"], w["t0_s"]
    th = lambda t: c * k_ / (2 * J) * ((t ** 3 - T0 ** 3) / 3 - T0 * T0 * (t - T0)) if t > T0 else 0.0
    for q in R:
        assert q["theta_rad"] <= w["theta_max_rad"]
        if q["t_s"] < tk - 1e-12:
            assert abs(q["theta_rad"] - th(q["t_s"])) <= LIM_T11 * w["theta_max_rad"], q["t_s"]
        else:
            assert q["theta_rad"] == w["theta_max_rad"] and q["omega_rad_s"] == 0.0
    for t, thw in zip(w["t_s"], w["theta_rad"]):
        assert abs(_w(R, t)["theta_rad"] - thw) <= LIM_T11 * w["theta_max_rad"], t


# ---------- T45 V2 ----------
def test_T45_Cd_raz_stosunek_kierunek_krok_zapisany_raz(k101_run):
    out, r = k101_run
    w = WZ["T45"]
    m = {}
    for kier in ("a_b", "b_a"):
        for Cd in ("1", "0.5"):
            n = f"T45_{kier}_Cd{Cd}"
            ks, it = B(out, n, "ksiega.csv"), B(out, n, "iteracje.csv")
            assert len(ks) == 1 and ks[0]["ponowienia"] == 1, n                  # krok zapisany raz
            odrz = [q for q in it if q["status"] == "odrzucony_wymuszony"]
            assert len(odrz) == 1 and odrz[0]["nr"] == 1, n
            kand = [q for q in it if q["status"] == "iteracja"]
            assert len(kand) == 2 and kand[0]["dM"] == kand[1]["dM"] == ks[0]["dM_kg"], n   # kandydat odrzucony = przyjęty
            assert ks[0]["dt"] == w["dt_s"] and rel(ks[0]["A"], w["A_m2"]) <= 1e-12 and ks[0]["W_J"] == 0.0
            m[(kier, Cd)] = ks[0]["dM_kg"] / ks[0]["dt"]
    assert rel(m[("a_b", "1")], w["mdot_Cd1_kg_s"]) <= LIM_MDOT and rel(m[("a_b", "0.5")], w["mdot_Cd05_kg_s"]) <= LIM_MDOT
    for kier in ("a_b", "b_a"):
        assert abs(m[(kier, "0.5")] / m[(kier, "1")] - 0.50) <= 0.01, kier
    assert m[("b_a", "1")] < 0 < m[("a_b", "1")] and abs(m[("b_a", "1")] + m[("a_b", "1")]) <= 1e-12 * m[("a_b", "1")]
    ks = B(out, "T45_a_b_Cd1", "ksiega.csv")[0]
    assert rel(ks["dH_J"], w["dH_Cd1_J"]) <= LIM_MDOT


# ---------- T12 V2 0D ----------
def _reszty(out, n, hist):
    """Reszty przyjętych kroków liczone z dziennika iteracji (ostatnia grupa prób kroku), skala A_max i próg."""
    ks, it = B(out, n, "ksiega.csv"), B(out, n, "iteracje.csv")
    dp_t = {h["t_s"]: h["dp_Pa"] for h in hist}
    mx = 0.0
    for row in ks:
        g = [q for q in it if q["nr"] == row["krok"] and q["t_od"] == row["t_od"] and q["t_do"] == row["t_do"]]
        last = max(i for i, q in enumerate(g) if q["status"] != "iteracja") if any(q["status"] != "iteracja" for q in g) else -1
        g = [q for q in g[last + 1:] if q["status"] == "iteracja"]
        assert g and [q["k"] for q in g] == list(range(1, len(g) + 1)) and g[-1]["k"] == row["iteracje"], (n, row["krok"])
        dprev = g[-2]["dp_k"] if len(g) > 1 else dp_t[row["t_od"]]
        rA, rp = abs(g[-1]["A_k"] - g[-1]["A_uzyte"]) / A_MAX, abs(g[-1]["dp_k"] - dprev) / PROG_P
        assert rA == pytest.approx(row["r_A"], abs=1e-15) and rp == pytest.approx(row["r_p"], abs=1e-15), (n, row["krok"])
        assert g[-1]["dM"] == row["dM_kg"] and g[-1]["theta"] == row["theta"]
        mx = max(mx, rA, rp)
    return mx


def test_T12_a_reszty_iteracji(k101_run):
    out, r = k101_run
    for n in BIEGI_SPRZ:
        h = B(out, n, "historia.csv")
        mx = _reszty(out, n, h)
        assert mx <= LIM_RESZTA, (n, mx)
        assert r["T12"][n]["status"] == "ukonczony"


def test_T12_b_polowienie_kroku_zmiana_piku(k101_run):
    out, r = k101_run
    pk = {}
    for n in ("P1", "P2"):
        ks, h = B(out, n, "ksiega.csv"), B(out, n, "historia.csv")
        t0 = min(q["t_od"] for q in ks if "zwolnienie" in q["zdarzenia"])
        pk[n] = {"mdot": max(abs(q["dM_kg"] / q["dt"]) for q in ks), "p1": max(q["p1_Pa"] for q in h),
                 "dp_po": max(q["dp_Pa"] for q in h if q["t_s"] >= t0), "t0": t0}
        assert WZ["P"]["t0_zwolnienia_s"] <= t0 <= WZ["P"]["t0_zwolnienia_s"] + ks[0]["dt"] + 1e-15, (n, t0)   # t₀ ±1 krok
    for x in ("mdot", "p1", "dp_po"):
        assert rel(pk["P2"][x], pk["P1"][x]) <= LIM_PIK, (x, pk)


def test_T12_c_restart_z_pliku_stanu(k101_run):
    out, r = k101_run
    sr = r["T12"]["P1"]["stan_restartu"]
    p = out / sr["plik"]
    assert sha256_file(p) == sr["sha256"]
    with pytest.raises(K.KlapaError) as e:
        K.wczytaj_stan(p, "0" * 64)
    assert e.value.kod == "E_RESTART"
    h1, hs = B(out, "P1", "historia.csv"), B(out, "P1s", "historia.csv")
    k1, ksr = B(out, "P1", "ksiega.csv"), B(out, "P1s", "ksiega.csv")
    S, d = K.wczytaj_stan(p, sr["sha256"])
    n = d["n"]
    assert hs[0] == h1[n] and len(hs) == len(h1) - n and len(ksr) == len(k1) - n
    for a, b in zip(h1[n:], hs):
        assert a == b
    for a, b in zip(k1[n:], ksr):
        assert {k: v for k, v in a.items() if k != "krok"} == {k: v for k, v in b.items() if k != "krok"}


def test_T12_d_odzysk_przez_polowienie_i_jawny_FAIL(k101_run):
    out, r = k101_run
    ks = B(out, "R", "ksiega.csv")
    it = B(out, "R", "iteracje.csv")
    assert any(q["poziom"] >= 1 for q in ks) and r["T12"]["R"]["status"] == "ukonczony"
    assert any(q["status"] == "brak_zbieznosci_powrot" for q in it)
    assert ks[0]["t_od"] == 0.0 and ks[-1]["t_do"] == pytest.approx(0.1, abs=1e-15)
    F = r["T12"]["F"]
    assert F["status"] == "FAIL" and F["blad"]["kod"] == "E_ZBIEZNOSC" and "atrapa" in F["atrapa"]
    itF, ksF, hF = B(out, "F", "iteracje.csv"), B(out, "F", "ksiega.csv"), B(out, "F", "historia.csv")
    assert ksF == [] and len(hF) == 1
    for poz in range(4):
        assert len([q for q in itF if q["poziom"] == poz and q["status"] == "iteracja"]) == 10, poz
        assert len([q for q in itF if q["poziom"] == poz and q["status"] == "brak_zbieznosci_powrot"]) == 1, poz
    assert max(q["poziom"] for q in itF) == 3


def test_T12_e_wymuszone_ponowienie_jeden_wpis(k101_run):
    out, r = k101_run
    k1, kr = B(out, "P1", "ksiega.csv"), B(out, "P1r", "ksiega.csv")
    nr = max(k1, key=lambda q: abs(q["dM_kg"]))["krok"]
    assert r["T12"]["P1r"]["krok_ponowiony"] == nr
    assert B(out, "P1", "historia.csv") == B(out, "P1r", "historia.csv")
    assert len(kr) == len(k1) and [q["krok"] for q in kr if q["ponowienia"]] == [nr]
    for a, b in zip(k1, kr):
        assert {k: v for k, v in a.items() if k != "ponowienia"} == {k: v for k, v in b.items() if k != "ponowienia"}
    it = B(out, "P1r", "iteracje.csv")
    od = [q for q in it if q["status"] == "odrzucony_wymuszony"]
    assert len(od) == 1 and od[0]["nr"] == nr
    h = {q["t_s"]: q for q in B(out, "P1", "historia.csv")}[od[0]["t_od"]]
    assert (od[0]["theta"], od[0]["omega"], od[0]["W"], od[0]["m1"], od[0]["U1"], od[0]["m2"], od[0]["U2"]) == \
        (h["theta_rad"], h["omega_rad_s"], h["W_J"], h["m1_kg"], h["U1_J"], h["m2_kg"], h["U2_J"])
    grp = [q for q in it if q["nr"] == nr]
    i = next(j for j, q in enumerate(grp) if q["status"] == "odrzucony_wymuszony")
    przed, po = grp[:i], grp[i + 1:]
    assert przed and po and all(q["status"] == "iteracja" for q in przed + po)
    assert przed[-1]["dM"] == po[-1]["dM"] == k1[nr - 1]["dM_kg"]               # kandydat odrzucony = przyjęty po ponowieniu
    assert [z for q in kr for z in q["zdarzenia"].split(";") if z] == [z for q in k1 for z in q["zdarzenia"].split(";") if z]


@pytest.mark.parametrize("n", BIEGI_SPRZ)
def test_T12_bilans_jeden_wpis_na_przyjety_krok(k101_run, n):
    out, r = k101_run
    ks, h = B(out, n, "ksiega.csv"), B(out, n, "historia.csv")
    assert len(h) == len(ks) + 1 and [q["krok"] for q in ks] == list(range(1, len(ks) + 1))
    for a, b in zip(ks, ks[1:]):
        assert b["t_od"] == a["t_do"]
    m0, U10, U20 = WZ["P"]["m_calk_kg"], h[0]["U1_J"], h[0]["U2_J"]
    assert U10 == pytest.approx(WZ["P"]["U0_J"], rel=1e-12) and h[0]["m1_kg"] == pytest.approx(WZ["P"]["m0_kg"], rel=1e-12)
    sM = sH = sW1 = sW2 = sQ = 0.0
    for q, s in zip(h[1:], ks):
        assert q["t_s"] == s["t_do"]
        sM, sH, sW1, sW2, sQ = sM + s["dM_kg"], sH + s["dH_J"], sW1 + s["W1_J"], sW2 + s["W2_J"], sQ + s["Q_J"]
        assert abs(q["m1_kg"] + q["m2_kg"] - m0) / m0 <= LIM_M
        assert abs((q["m2_kg"] - h[0]["m2_kg"]) - sM) / max(m0, abs(sM)) <= LIM_M
        Q = Qin(q["t_s"])
        assert sQ == pytest.approx(Q, rel=1e-9, abs=1e-9)
        skala = max(Q, abs(sH) + abs(sW1) + abs(sW2))
        R1 = (q["U1_J"] - U10) - (Q - sH - sW1)
        R2 = (q["U2_J"] - U20) - (sH + sW2)
        assert abs(R1) / skala <= LIM_E and abs(R2) / skala <= LIM_E, (n, q["t_s"], R1, R2)
        assert abs(R1) <= LIM_KSIEGA * skala and abs(R2) <= LIM_KSIEGA * skala, (n, q["t_s"], R1, R2)   # spec, uzupełnienie 2
        assert abs((sW1 - sW2) - q["W_J"]) <= 1e-9 * max(1.0, abs(q["W_J"])), (n, q["t_s"])
        assert (q["U1_J"] + q["U2_J"]) - (2 * U10 + Q - q["W_J"]) == pytest.approx(0.0, abs=LIM_E * skala)
    assert K.sprawdz_ksiege(ks, h)["status"] == "PASS"


@pytest.mark.parametrize("n", BIEGI_SPRZ + ("P1s",))
def test_T12_klapa_A_geo_kat_zdarzenia(k101_run, n):
    out, r = k101_run
    h, ks = B(out, n, "historia.csv"), B(out, n, "ksiega.csv")
    for q in h:
        assert q["theta_rad"] <= TH_MAX_P and q["A_m2"] == pytest.approx(ageo(q["theta_rad"], KARTA_P["b_m"], KARTA_P["L_m"]), rel=1e-12, abs=1e-18)
        assert q["dp_Pa"] == q["p1_Pa"] - q["p2_Pa"]
    zd = [z.split("@")[0] for q in ks for z in q["zdarzenia"].split(";") if z]
    assert zd.count("zwolnienie") <= 1 and zd.count("kontakt") <= 1, (n, zd)
    if n != "P1s":
        assert zd.count("zwolnienie") == 1 and not h[0]["zwolniony"]


# ---------- X ----------
def test_X_przypadki_bledne(k101_run):
    out, r = k101_run
    X = r["X"]
    for x in ("X1", "X2a", "X2b", "X3", "X4", "X7"):
        assert X[x]["odmowa"] and X[x]["kod"] == X[x]["oczekiwany_kod"], (x, X[x])
    for x in ("X1", "X2a", "X2b", "X3", "X7"):                                   # karta z dysku → odmowa przed startem
        p = next((out / "X" / x).glob("zawias_P.json"))
        with pytest.raises(Z.ZawiasError) as e:
            Z.karta_z_pliku(p)
        assert e.value.kod == X[x]["oczekiwany_kod"], x
    k1 = B(out, "P1", "ksiega.csv")
    nr = max(k1, key=lambda q: abs(q["dM_kg"]))["krok"]
    for x, kod in (("X5", "E_KSIEGA_DUPLIKAT"), ("X6", "E_KSIEGA_LUKA")):
        ks = K.wczytaj_csv(out / "X" / x / "ksiega.csv")
        assert [q["krok"] for q in ks].count(nr) == (2 if x == "X5" else 0), x
        b = K.sprawdz_ksiege(ks, K.wczytaj_csv(out / "X" / x / "historia.csv"))
        assert b["status"] == "FAIL" and b["kod"] == kod == X[x]["oczekiwany_kod"] == X[x]["kontrola"]["kod"], (x, b)


def test_obraz_przebiegu(k101_run):
    out, _ = k101_run
    p = out / "K10_1_przebieg.png"
    assert p.is_file() and p.stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()

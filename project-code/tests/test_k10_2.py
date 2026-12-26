"""K10.2 — klapa M11 w sprzężeniu z OpenFOAM (T12 V2 CFD, wiersz zakresu K10).
Kryteria: raporty/K10_2_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K10_2_wzorzec.json (tools/wzorce_K10_2.py,
bez importu arcflash). Wartości liczone z plików na dysku (księga, historia, dziennik iteracji, wejścia odcinków, serie solvera,
katalogi czasu, kopie X) i niezależnymi wzorami w teście; results.json służy do lokalizacji plików i porównań krzyżowych.
Pętla M12 (ścieżka FAIL, ponowienie, księga) sprawdzana atrapami gazu bez CFD; odtworzenie R liczy odcinki P1 od nowa bieżącym kodem."""
import hashlib
import io
import json
import math
import re
import os
import tarfile
import uuid
from pathlib import Path

import numpy as np
import pytest

from arcflash import klapa_cfd as KC
from arcflash import port as M12
from arcflash import zawias as Z
from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K10_2_wzorzec.json").read_text(encoding="utf-8"))
KARTA = json.loads((ROOT / "inputs/fixture_TECH/K10_2/case_P.json").read_text(encoding="utf-8"))
ZAW = json.loads((ROOT / KARTA["klapa"]["karta_zawiasu"]).read_text(encoding="utf-8"))
LIM_RESZTA, LIM_PIK, LIM_M, LIM_E, LIM_T43, LIM_D = 1e-3, 0.03, 0.005, 0.02, 0.005, 0.01
A_MAX, PROG, TH_MAX = ZAW["b_m"] * ZAW["L_m"], ZAW["prog"]["wartosc"], ZAW["theta_max_rad"]
DT = KARTA["cfd"]["dt_s"]
G, R_GAZ = 1.4, 287.0
CP = G * R_GAZ / (G - 1)
SPRZ = ("P1", "P2", "P1s", "P1r", "R")


def ageo(th):
    b, L = ZAW["b_m"], ZAW["L_m"]
    return min(2 * b * L * math.sin(th / 2) + L * L * math.sin(th), b * L)


def C(out, n):
    return Path(out) / "cfd" / n


def K(out, n, f="ksiega.csv"):
    return KC.wczytaj_csv(C(out, n) / f)


def wej(out, n):
    return {w["krok"]: w["pliki"] for w in (json.loads(x) for x in (C(out, n) / "wejscia.jsonl").read_text(encoding="utf-8").splitlines() if x)}


def fv(txt):
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\w+)\n\{\s*type\s+scalarSemiImplicitSource;.*?explicit\s+([^\s;]+);",
                                                                txt, re.S | re.M)}


def serie(case):
    """Serie co krok z postProcessing.tar.gz (parser testu): obiekt → (t, kolumny, v)."""
    sur = {}
    with tarfile.open(Path(case) / "postProcessing.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            cz = m.name.split("/")
            if m.isfile() and len(cz) == 4 and cz[3].endswith(".dat"):
                sur.setdefault(cz[1], []).append((float(cz[2]), tf.extractfile(m).read().decode("utf-8")))
    out = {}
    for obj, lst in sur.items():
        lst.sort()
        kol, rows = None, []
        for _, txt in lst:
            for ln in txt.splitlines():
                if ln.startswith("# Time"):
                    kol = [x.strip() for x in ln[1:].split("\t") if x.strip()][1:]
                elif ln.strip() and not ln.startswith("#"):
                    rows.append([float(x) for x in ln.split()])
        v = np.array(rows)
        out[obj] = (v[:, 0], kol, v[:, 1:])
    return out


def kol(s, obj, nazwa):
    t, k, v = s[obj]
    return v[:, k.index(nazwa)]


def zwolnienie(Kr):
    z = [float(r["zdarzenia"].split("zwolnienie@")[1].split(";")[0]) for r in Kr if "zwolnienie" in r["zdarzenia"]]
    return z


# ---------- W: wzorce, wejścia, specyfikacja ----------
def test_W0_wzorce_ze_specyfikacji():
    assert abs(WZ["t0_s"] - 0.0277778) < 1e-7
    assert WZ["zwolnienie_P1_s"] == 0.028 and WZ["zwolnienie_P2_s"] == 0.027875
    assert abs(WZ["m0_kg"] - 0.232288) < 1e-6 and abs(WZ["Q_in_J"] - 4500) < 1e-9 and abs(WZ["E0_J"] - 5e4) < 1e-6
    assert abs(WZ["dp_odcinka_zamknietego_Pa"] - 90.0) < 1e-9
    assert abs(WZ["prawo"]["kolysanie_DEV"]["mdot_statyczne"] + 0.439) < 5e-3        # ręcznie: −0,008·√(2·1,169·1290)
    assert WZ["prawo"]["kolysanie_DEV"]["mdot_spietrzenia"] == 0.0                   # p_t równe: brak wydatku mimo Δp̄ 1,3 kPa


def test_W1_karta_CFD_rowna_karcie_0D():
    p = json.loads((ROOT / "inputs/fixture_TECH/K10_1/case_P.json").read_text(encoding="utf-8"))
    g = json.loads((ROOT / KARTA["karta_gazu"]).read_text(encoding="utf-8"))
    for c in ("volumes_m3", "p_abs_Pa", "initial_T_K", "gamma", "R_J_kgK", "Cd"):
        assert g[c] == p[c], c
    assert KARTA["zrodlo"] == p["zrodlo"] and KARTA["klapa"]["karta_zawiasu"].endswith(p["karta_zawiasu"])
    assert abs(g["port_area_m2"] - A_MAX) <= 1e-15


def test_W2_spec_i_wejscia_bez_zmian(k102_run):
    out, res = k102_run
    assert res["spec"]["sha256"] == sha256_file(ROOT / res["spec"]["file"])
    for rel, h in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / rel) == h, rel


# ---------- U: jednostki bez CFD ----------
def _uklad(stan="statyczne", Q=0.0, relaks=True):
    return KC.Uklad("komora_1", "komora_2", "port_1", "port_2", {"komora_1": 0.1, "komora_2": 0.1}, G, R_GAZ, 0.8, A_MAX, DT, Q, 0.0,
                    0.05 if Q else 0.0, stan, relaks)


@pytest.mark.parametrize("nazwa", sorted(WZ["prawo"]))
def test_U1_prawo_portu_wzorzec(nazwa):
    """Uzupełnienie 2: prawo z p̄ statycznych obu komór (zbiornik), T_t dawcy; wariant K09.2 (p_t) dla porównania."""
    x = WZ["prawo"][nazwa]
    st = {"komora_1": x["a"], "komora_2": x["b"]}
    ms = KC.wydatek_konca(st, A_MAX, _uklad("statyczne"))
    mp = KC.wydatek_konca(st, A_MAX, _uklad("spietrzenia"))
    assert abs(ms - x["mdot_statyczne"]) <= 1e-12 * max(1.0, abs(x["mdot_statyczne"])), (ms, x["mdot_statyczne"])
    assert abs(mp - x["mdot_spietrzenia"]) <= 1e-12 * max(1.0, abs(x["mdot_spietrzenia"]))


def test_U2_ciaglosc_przy_zmianie_dawcy():
    """Kołysanie gazu w obu komorach (p_t − p̄ ≠ 0): prawo statyczne → 0 z obu stron przy p̄₁ = p̄₂; prawo p_t (K09.2) ma skok."""
    for e in (1e-3, -1e-3):
        st = {"komora_1": {"p_t": 101500.0, "T_t": 300.0, "p": 100000.0 + e}, "komora_2": {"p_t": 100060.0, "T_t": 300.0, "p": 100000.0}}
        assert abs(KC.wydatek_konca(st, A_MAX, _uklad("statyczne"))) < 1e-5
        assert KC.wydatek_konca(st, A_MAX, _uklad("spietrzenia")) > 0.3


def test_U7_relaksacja_Aitkena_atrapa_liniowa():
    """Atrapa: stan końca zależy od ṁ końca x (p̄₁ = p₁₀ − c·x, p̄₂ = p₂₀ + c·x, c = 2000 Pa·s/kg) → |∂F/∂x| ≈ 1,5:
    podstawienie się rozbiega (E_ZBIEZNOSC także po połowieniach), relaksacja Aitkena zbiega."""
    kz = Z.karta_z_dict({**ZAW, "zwolniony_na_starcie": True})

    class Lin:
        def __init__(self):
            self.proby = 0

        def proba(self, S, i_do, pliki, opis, et):
            self.proby += 1
            x = opis["mdot_e"]
            st = _st(101000.0 - 2000.0 * x, 100000.0 + 2000.0 * x)
            return {"chwila": f"{i_do}", "st": st, "lok": _lok(st["komora_1"]["p"], st["komora_2"]["p"]), "sha_tn": "x"}

        def przyjmij(self, a, b):
            pass

    z0 = Z.Stan(0.0, TH_MAX, 0.0, 0.0, True, True)
    for relaks, oczek in ((True, "ukonczony"), (False, "FAIL")):
        p = KC.Petla(Lin(), _uklad(relaks=relaks), kz, PROG)
        S0 = KC.Stan(0, "0", _st(101000.0, 1e5), _lok(101000.0, 1e5), z0, (0.0, 0.0), 0)
        r = p.bieg(S0, 8, 8)
        assert r["status"] == oczek, (relaks, r)
        if relaks:
            # zbieżność bez połowienia w MAX_ITER (śledzenie 2026-12-09: 7 iteracji, F nieliniowe przez prawo zwężki)
            assert p.ksiega[0]["iteracje"] <= KC.MAX_ITER and p.ksiega[0]["poziom"] == 0
            x = p.ksiega[0]["mdot_e"]
            f = KC.wydatek_konca(_st(101000.0 - 2000.0 * x, 100000.0 + 2000.0 * x), A_MAX, _uklad())
            assert abs(f - x) <= 1e-3 * p.m_skala


def _st(pa, pb, pta=None, ptb=None):
    return {"komora_1": {"p_t": pta or pa, "T_t": 300.0, "p": pa}, "komora_2": {"p_t": ptb or pb, "T_t": 300.0, "p": pb}}


def _lok(pa, pb):
    return {"port_1": {"p_t": pa, "T_t": 300.0, "p": pa}, "port_2": {"p_t": pb, "T_t": 300.0, "p": pb}}


def test_U3_wejscia_odcinka_Cd_raz_tabele_zrodla():
    x = WZ["prawo"]["male_500"]
    st = {"komora_1": x["a"], "komora_2": x["b"]}
    S = KC.Stan(0, "0", st, _lok(1e5, 1e5), Z.stan_poczatkowy(Z.karta_z_dict(ZAW)), (0.3, 0.2), 0)
    u = _uklad(Q=9e4)
    pl, o = KC.wejscia(S, st, A_MAX, x["mdot_statyczne"], 0, 8, u, None, {"komora_1": 0.1, "komora_2": 0.1})
    assert abs(o["mdot_s"] - x["mdot_statyczne"]) <= 1e-12 and o["mdot_e"] == x["mdot_statyczne"]      # Cd raz, A_geo bez Cd
    x = x | {"mdot_v2": x["mdot_statyczne"]}
    t1 = pl["constant/port/mdot_port_1"].split()     # "(", "(t0", "v0)", "(t1", "v1)", ")"
    t2 = pl["constant/port/mdot_port_2"].split()
    assert float(t1[1].strip("(")) == 0.0 and abs(float(t1[3].strip("(")) - 8 * DT) <= 1e-15
    assert float(t1[2].strip(")")) == -o["mdot_s"] and t2[2].strip(")") == repr(o["mdot_s"])
    assert float(t1[4].strip(")")) == -o["mdot_e"] and t2[4].strip(")") == repr(o["mdot_e"])
    q = fv(pl["constant/fvOptions"])
    dtc = 8 * DT
    assert abs(q["zrodlo_ciepla"] * 0.1 - 9e4) <= 1e-9 and abs(-q["praca_klapy_a"] * 0.1 * dtc - 0.3) <= 1e-15 and abs(q["praca_klapy_b"] * 0.1 * dtc - 0.2) <= 1e-15
    assert abs(o["dM_kg"] - 8 * DT * x["mdot_v2"]) <= 1e-15
    with pytest.raises(KC.KlapaCfdError) as e:       # X3 (jednostkowo): q̇ᵥ na złą objętość
        KC.wejscia(S, st, A_MAX, A_MAX, 0, 8, u, None, {"komora_1": 0.101, "komora_2": 0.1})
    assert e.value.kod == "E_MOC"
    from arcflash.port_cfd import PortCfdError
    with pytest.raises(PortCfdError) as e:           # X2 (jednostkowo)
        KC.wejscia(S, st, A_MAX, A_MAX, 0, 8, u, None, None, "m3/s")
    assert e.value.kod == "E_JEDNOSTKA"


class Atrapa:
    """Gaz bez CFD. tryb 'staly': Δp panelu stałe (punkt stały istnieje); 'cykl': Δp = +20 kPa w próbach nieparzystych, −30 kPa
    w parzystych (brak punktu stałego niezależnie od Δt i od relaksacji ṁ; wersja zależna od ṁ_e = 0 zbiegała z Aitkenem)."""

    def __init__(self, tryb, dp=12000.0):
        self.tryb, self.dp, self.proby, self.cofniecia = tryb, dp, 0, 0

    def proba(self, S, i_do, pliki, opis, et):
        self.proby += 1
        if self.tryb == "cykl":
            d = 20000.0 if self.proby % 2 else -30000.0
        else:
            d = self.dp
        return {"chwila": f"{i_do}", "st": _st(1.1e5, 1e5), "lok": _lok(1e5 + d, 1e5), "sha_tn": "x"}

    def przyjmij(self, a, b):
        pass

    def cofnij(self, S):
        self.cofniecia += 1


def test_U4_sciezka_FAIL_E_ZBIEZNOSC_atrapa():
    kz = Z.karta_z_dict(ZAW)
    g = Atrapa("cykl")
    p = KC.Petla(g, _uklad(), kz, PROG)
    S0 = KC.Stan(0, "0", _st(1.1e5, 1e5), _lok(1e5 + PROG, 1e5), Z.stan_poczatkowy(kz), (0.0, 0.0), 0)
    r = p.bieg(S0, 8, 8)
    assert r["status"] == "FAIL" and r["blad"]["kod"] == "E_ZBIEZNOSC"
    assert p.ksiega == [] and len(p.historia) == 1
    pow_ = [x for x in p.iteracje if x["status"] == "brak_zbieznosci_powrot"]
    assert sorted({x["poziom"] for x in pow_}) == [0, 1, 2, 3]
    for lv in range(4):
        assert max(x["k"] for x in p.iteracje if x["poziom"] == lv) == KC.MAX_ITER


def test_U8_awaria_solvera_polowienie_atrapa():
    """Uzupełnienie 4: E_SOLVER w próbie kandydata = brak zbieżności (powrót do tₙ, połowienie); awaria na każdym poziomie → E_ZBIEZNOSC."""
    kz = Z.karta_z_dict(ZAW)

    class Awaria(Atrapa):
        def __init__(self, n_awarii):
            super().__init__("staly")
            self.n_awarii = n_awarii

        def proba(self, S, i_do, pliki, opis, et):
            if i_do - S.i > self.n_awarii:
                self.proby += 1
                raise KC.KlapaCfdError("E_SOLVER", f"{et}: odcinek do {i_do} nieprzyjęty, rc 134")
            return super().proba(S, i_do, pliki, opis, et)

    S0 = KC.Stan(0, "0", _st(1.1e5, 1e5), _lok(1e5 + 12000.0, 1e5), Z.stan_poczatkowy(kz), (0.0, 0.0), 0)
    p = KC.Petla(Awaria(4), _uklad(), kz, PROG)
    r = p.bieg(S0, 16, 8)
    assert r["status"] == "ukonczony" and [x["poziom"] for x in p.ksiega] == [1, 1, 1, 1]
    aw = [x for x in p.iteracje if x["status"] == "awaria_solvera"]
    assert [(x["nr"], x["i_od"], x["i_do"], x["k"]) for x in aw] == [(1, 0, 8, 1), (3, 8, 16, 1)]
    assert KC.sprawdz_ksiege(p.ksiega, p.historia)["status"] == "PASS"
    p = KC.Petla(Awaria(0), _uklad(), kz, PROG)
    r = p.bieg(S0, 16, 8)
    assert r["status"] == "FAIL" and r["blad"]["kod"] == "E_ZBIEZNOSC" and p.ksiega == []
    assert sorted({x["poziom"] for x in p.iteracje if x["status"] == "awaria_solvera"}) == [0, 1, 2, 3]

    class AwariaPo(Atrapa):                  # awaria tylko dla odcinków kończących się po kroku 12 solvera
        def proba(self, S, i_do, pliki, opis, et):
            if i_do > 12:
                raise KC.KlapaCfdError("E_SOLVER", f"{et}: rc 134")
            return super().proba(S, i_do, pliki, opis, et)

    p = KC.Petla(AwariaPo("staly"), _uklad(), kz, PROG)
    r = p.bieg(S0, 16, 8)
    # FAIL po częściowym połowieniu: stan końcowy i praca oczekująca = ostatni przyjęty podkrok (8…12), nie początek kroku nominalnego
    assert r["status"] == "FAIL" and [(x["i_od"], x["i_do"]) for x in p.ksiega] == [(0, 8), (8, 12)]
    assert r["stan_koncowy"]["i"] == 12 and r["stan_koncowy"]["nr"] == 2
    assert tuple(r["W_oczekujaca_J"]) == (p.ksiega[-1]["W1_J"], p.ksiega[-1]["W2_J"])


def test_U5_ponowienie_i_ksiega_atrapa():
    kz = Z.karta_z_dict(ZAW)
    g = Atrapa("staly")
    p = KC.Petla(g, _uklad(), kz, PROG, wymus=frozenset({2}))
    S0 = KC.Stan(0, "0", _st(1.1e5, 1e5), _lok(1e5 + 12000.0, 1e5), Z.stan_poczatkowy(kz), (0.0, 0.0), 0)
    r = p.bieg(S0, 32, 8)
    assert r["status"] == "ukonczony" and len(p.ksiega) == 4 and len(p.historia) == 5
    assert [x["ponowienia"] for x in p.ksiega] == [0, 1, 0, 0] and g.cofniecia == 1
    assert KC.sprawdz_ksiege(p.ksiega, p.historia)["status"] == "PASS"
    assert KC.sprawdz_ksiege(p.ksiega[:2] + p.ksiega[1:], p.historia)["kod"] == "E_KSIEGA_DUPLIKAT"
    assert KC.sprawdz_ksiege(p.ksiega[:1] + p.ksiega[2:], p.historia[:2] + p.historia[3:])["kod"] == "E_KSIEGA_LUKA"
    # praca stron z p̄ płatów: W₁ − W₂ = W M11 w każdym kroku
    for x in p.ksiega:
        assert abs((x["W1_J"] - x["W2_J"]) - x["W_J"]) <= 1e-12 * max(abs(x["W1_J"]), 1e-300)
    # źródło odcinka n+1 = praca kroku n
    for a, b in zip(p.ksiega, p.ksiega[1:]):
        assert (b["W1_zast_J"], b["W2_zast_J"]) == (a["W1_J"], a["W2_J"])
    # zatrzask w tₙ (Δpₙ = 12 kPa ≥ próg): zwolnienie w kroku 1 w t = 0
    assert zwolnienie(p.ksiega) == [0.0]


def test_U6_obciazenie_z_platow_i_zatrzask_w_tn():
    kz = Z.karta_z_dict(ZAW)
    g = Atrapa("staly", dp=20000.0)
    p = KC.Petla(g, _uklad(), kz, PROG)
    # średnie komór dałyby Δp = 0 (≥ próg nie), płaty Δpₙ = 9 999 Pa < próg: brak zwolnienia w kroku 1 mimo Δp końca 20 kPa
    S0 = KC.Stan(0, "0", _st(1e5, 1e5), _lok(1e5 + 9999.0, 1e5), Z.stan_poczatkowy(kz), (0.0, 0.0), 0)
    p.bieg(S0, 16, 8)
    assert p.ksiega[0]["theta"] == 0.0 and zwolnienie(p.ksiega) == [8 * DT]
    assert p.ksiega[0]["dp_panel_Pa"] == 20000.0 and p.ksiega[0]["dp_kom_Pa"] == 1e4


# ---------- P: przebieg (pliki na dysku) ----------
def _reszty(out, n):
    Kr, it = K(out, n), K(out, n, "iteracje.csv")
    mA = mp = 0.0
    for r in Kr:
        rows = [x for x in it if x["nr"] == r["krok"] and x["i_od"] == r["i_od"] and x["i_do"] == r["i_do"] and x["k"] >= 0]
        st = [j for j, x in enumerate(rows) if x["status"] == "start"]
        g = rows[st[-1]:]
        assert g[-1]["k"] == r["iteracje"] and len(g) >= 2, r["krok"]
        mA = max(mA, abs(g[-1]["A_k"] - g[-2]["A_k"]) / A_MAX)
        mp = max(mp, abs(g[-1]["dp_k"] - g[-2]["dp_k"]) / PROG)
    return mA, mp


@pytest.mark.parametrize("n", SPRZ)
def test_T12a_reszty_z_dziennika(k102_run, n):
    out, res = k102_run
    mA, mp = _reszty(out, n)
    assert mA <= LIM_RESZTA and mp <= LIM_RESZTA, (n, mA, mp)


def test_T12_zwolnienie_t0_i_przebieg_klapy(k102_run):
    out, res = k102_run
    for n, w, dtc in (("P1", WZ["zwolnienie_P1_s"], 8 * DT), ("P2", WZ["zwolnienie_P2_s"], 4 * DT)):
        Kr, H = K(out, n), K(out, n, "historia.csv")
        z = zwolnienie(Kr)
        assert len(z) == 1 and abs(z[0] - w) <= dtc + 1e-12 and abs(z[0] - WZ["t0_s"]) <= dtc, (n, z)
        assert sum("kontakt" in r["zdarzenia"] for r in Kr) <= 1
        assert max(h["theta_rad"] for h in H) <= TH_MAX
        assert max(abs(h["A_m2"] - ageo(h["theta_rad"])) for h in H) <= 1e-12 * A_MAX
        assert KC.sprawdz_ksiege(Kr, H)["status"] == "PASS"


def _piki(out, n):
    Kr = K(out, n)
    s = serie(C(out, n) / "case")
    pa = kol(s, "komora_1", "volIntegrate(p)") / 0.1
    pb = kol(s, "komora_2", "volIntegrate(p)") / 0.1
    t = s["komora_1"][0]
    z = zwolnienie(Kr)[0]
    return {"mdot": max(abs(0.5 * (r["mdot_s"] + r["mdot_e"])) for r in Kr), "p1": float(pa.max()), "dp": float((pa - pb)[t >= z - 1e-12].max())}


def test_T12b_polkrok_piki(k102_run):
    out, res = k102_run
    a, b = _piki(out, "P1"), _piki(out, "P2")
    for x in a:
        assert abs(b[x] / a[x] - 1) <= LIM_PIK, (x, a[x], b[x])
    assert a["mdot"] > 0.1 and a["dp"] >= PROG       # pik po zwolnieniu istnieje (kryterium widzi wielkość)


def _bilans(out, n):
    Kr = K(out, n)
    s = serie(C(out, n) / "case")
    t = s["komora_1"][0]
    i = np.array([r["i_do"] - 1 for r in Kr])
    assert np.allclose(t[i], [r["t_do"] for r in Kr], rtol=1e-10, atol=0) and len(t) == Kr[-1]["i_do"]
    assert np.allclose(np.diff(t), DT, rtol=1e-6)                 # ciągłość serii przez restarty i ponowienia
    m0, E0 = WZ["m0_komory_kg"], WZ["E0_komory_J"]
    M = np.cumsum([abs(r["dM_kg"]) for r in Kr])
    dM = np.cumsum([r["dM_kg"] for r in Kr])
    src = {"komora_1": np.cumsum([r["Q_J"] - r["W1_zast_J"] for r in Kr]), "komora_2": np.cumsum([r["W2_zast_J"] for r in Kr])}
    Esk = max(float(np.sum([r["Q_J"] for r in Kr])), float(np.sum([abs(r["dH_J"]) + abs(r["W_J"]) for r in Kr])))
    rm, re_, F = [], [], {}
    for z, p in (("komora_1", "port_1"), ("komora_2", "port_2")):
        m = kol(s, z, "volIntegrate(rho)")[i]
        E = kol(s, z, "volIntegrate(p)")[i] / (G - 1) + kol(s, f"{z}_K", "weightedVolIntegrate(K)")[i]
        Fm = np.cumsum(kol(s, p, "sum(phi)"))[i] * DT
        Fe = np.cumsum(CP * kol(s, f"{p}_h", "weightedSum(T)") + kol(s, f"{p}_h", "weightedSum(K)"))[i] * DT
        rm.append(np.abs(m - m0 + Fm) / max(m0, M[-1]))
        re_.append(np.abs(E - E0 + Fe - src[z]) / Esk)
        F[z] = Fm
    j = M > 0
    m1 = np.abs(F["komora_1"] + F["komora_2"])[j] / M[j]
    m2 = max((np.abs(F["komora_1"] - dM)[j] / M[j]).max(), (np.abs(F["komora_2"] + dM)[j] / M[j]).max())
    return max(float(x.max()) for x in rm), max(float(x.max()) for x in re_), float(m1.max()), float(m2), Esk


@pytest.mark.parametrize("n", ("P1", "P2"))
def test_T08_bilans_i_T43_transport_CFD(k102_run, n):
    out, res = k102_run
    rm, re_, m1, m2, Esk = _bilans(out, n)
    assert rm <= LIM_M and re_ <= LIM_E, (rm, re_)
    assert m1 <= LIM_T43 and m2 <= LIM_T43, (m1, m2)
    assert abs(Esk - WZ["Q_in_J"]) / WZ["Q_in_J"] < 1.0       # skala energii z księgi rzędu Q_in


@pytest.mark.parametrize("n", ("P1", "P2"))
def test_praca_raz(k102_run, n):
    out, res = k102_run
    Kr, w = K(out, n), wej(out, n)
    sk = max(abs(r["W1_J"]) for r in Kr)
    assert sk > 0 and sum(r["W_J"] for r in Kr) > 0                # klapa wykonała pracę (kryterium widzi wielkość)
    for r in Kr:
        assert abs((r["W1_J"] - r["W2_J"]) - r["W_J"]) <= 1e-12 * sk
        q = fv(w[r["krok"]]["constant/fvOptions"])
        assert abs(-q["praca_klapy_a"] * 0.1 * r["dt"] - r["W1_zast_J"]) <= 1e-12 * sk
        assert abs(q["praca_klapy_b"] * 0.1 * r["dt"] - r["W2_zast_J"]) <= 1e-12 * sk
    for a, b in zip(Kr, Kr[1:]):
        assert (b["W1_zast_J"], b["W2_zast_J"]) == (a["W1_J"], a["W2_J"])
    b = json.loads((C(out, n) / "bieg.json").read_text(encoding="utf-8"))
    assert tuple(b["wynik"]["W_oczekujaca_J"]) == (Kr[-1]["W1_J"], Kr[-1]["W2_J"]) and Kr[0]["W1_zast_J"] == 0.0


def test_D_proba_roznicowa_zrodla_pracy(k102_run):
    out, res = k102_run
    """ΔE komór (z pracą − bez pracy) z serii końca odcinka zapisanych w cfd/D; W₁, W₂ ze stanu P1 na dysku; fvOptions z wejść P1."""
    D = res["D"]
    p1 = C(out, "P1")
    st = json.loads((p1 / "bieg.json").read_text(encoding="utf-8"))["stany"][D["chwila"]]
    s = json.loads((p1 / "stany" / st["plik"]).read_text(encoding="utf-8"))["stan"]
    W1, W2 = s["W_oczek"]
    assert W1 > 0 and W2 > 0 and s["nr"] + 1 == D["krok"]
    dd = C(out, "D")
    assert (dd / "z_praca" / "fvOptions").read_text(encoding="utf-8") == wej(out, "P1")[D["krok"]]["constant/fvOptions"]
    q0, q1 = fv((dd / "bez_pracy" / "fvOptions").read_text(encoding="utf-8")), fv((dd / "z_praca" / "fvOptions").read_text(encoding="utf-8"))
    assert q0["praca_klapy_a"] == q0["praca_klapy_b"] == 0.0 and q0["zrodlo_ciepla"] == q1["zrodlo_ciepla"]

    def E(w, z, p):
        def dat(obj):
            lines = (dd / w / f"{obj}.dat").read_text(encoding="utf-8").splitlines()
            kk = [x.strip() for x in [x for x in lines if x.startswith("# Time")][0][1:].split("\t") if x.strip()]
            v = np.array([[float(y) for y in x.split()] for x in lines if x.strip() and not x.startswith("#")])
            assert len(v) == 8 and abs(v[-1, 0] - (s["i"] + 8) * DT) <= 1e-12
            return lambda c: v[:, kk.index(c)]
        a, b, h = dat(z), dat(f"{z}_K"), dat(f"{p}_h")
        return a("volIntegrate(p)")[-1] / (G - 1) + b("weightedVolIntegrate(K)")[-1] + float(np.sum(CP * h("weightedSum(T)") + h("weightedSum(K)"))) * DT

    dEa = E("z_praca", "komora_1", "port_1") - E("bez_pracy", "komora_1", "port_1")
    dEb = E("z_praca", "komora_2", "port_2") - E("bez_pracy", "komora_2", "port_2")
    assert abs(dEa + W1) / W1 <= LIM_D and abs(dEb - W2) / W2 <= LIM_D, (dEa, -W1, dEb, W2)
    assert D["status"] == "PASS" and D["W1_J"] == W1 and abs(D["dE_a_J"] - dEa) <= 1e-9 * W1
    assert set(D["fvOptions_q"]) == {"zrodlo_ciepla", "praca_klapy_a", "praca_klapy_b"}


def _pliki(d):
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(d).rglob("*")) if p.is_file()}


def _porownaj(A, B):
    ia = {r["krok"]: r for r in A}
    for r in B:
        a = ia[r["krok"]]
        for c, v in r.items():
            if c not in ("ponowienia",):
                assert a[c] == v, (r["krok"], c, a[c], v)


def test_T12c_restart_rowny_P1(k102_run):
    out, res = k102_run
    _porownaj(K(out, "P1"), K(out, "P1s"))
    ks = K(out, "P1s")
    c = ks[-1]["chwila"]
    assert ks[0]["t_od"] == 0.035 and ks[-1]["t_do"] == 0.04
    hp = {h["i"]: h for h in K(out, "P1", "historia.csv")}
    hs = K(out, "P1s", "historia.csv")
    assert len(hs) == len(ks) + 1 and all(h == hp[h["i"]] for h in hs)       # stan po każdym kroku (z wierszem restartu)
    assert _pliki(C(out, "P1s") / "case" / c) == _pliki(C(out, "P1") / "case" / c)
    b = json.loads((out / "X" / "X.json").read_text(encoding="utf-8"))["X4"]
    assert b["status"] == "ODMOWA" and b["kod"] == "E_RESTART" and b["biegi_solvera"] == 0


def test_T12d_odzysk_R(k102_run):
    out, res = k102_run
    Kr = K(out, "R")
    b = json.loads((C(out, "R") / "bieg.json").read_text(encoding="utf-8"))
    assert b["wynik"]["status"] == "ukonczony" and Kr[-1]["t_do"] == pytest.approx(0.04, abs=1e-12)
    assert sum(r["poziom"] >= 1 for r in Kr) >= 1
    assert KC.sprawdz_ksiege(Kr, K(out, "R", "historia.csv"))["status"] == "PASS"


def test_T12e_ponowienie_P1r(k102_run):
    out, res = k102_run
    Kp, Kr = K(out, "P1"), K(out, "P1r")
    j = max(Kp, key=lambda r: abs(r["dM_kg"]))["krok"]
    assert [r["krok"] for r in Kr if r["ponowienia"]] == [j] and sum(r["krok"] == j for r in Kr) == 1
    _porownaj(Kp, Kr)
    c = Kr[-1]["chwila"]
    assert _pliki(C(out, "P1r") / "case" / c) == _pliki(C(out, "P1") / "case" / c)
    it = K(out, "P1r", "iteracje.csv")
    od = [x for x in it if x["status"] == "odrzucony_wymuszony"]
    assert len(od) == 1 and od[0]["nr"] == j
    sha = {x["sha_tn"] for x in it if x["nr"] == j and x["status"] in ("iteracja",)}
    assert sha == {od[0]["sha_tn"]}                   # pliki tₙ przed próbą, po cofnięciu i w ponowieniu: te same


def test_Npt_metoda_K09_2_informacyjnie(k102_run):
    """Npt: p_t średniej komory, bez relaksacji (metoda K09.2) od 0,045 s — zapisany wynik; FAIL musi być jawny (bez kroku nieprzyjętego)."""
    out, res = k102_run
    b = json.loads((C(out, "Npt") / "bieg.json").read_text(encoding="utf-8"))
    assert b["status"] == "OBLICZONE" and b["metoda"] == {"stan_prawa": "spietrzenia", "relaksacja": False}
    assert b["wynik"]["status"] in ("ukonczony", "FAIL")
    Kr = K(out, "Npt")
    assert KC.sprawdz_ksiege(Kr, K(out, "Npt", "historia.csv"))["status"] == "PASS"
    assert tuple(b["wynik"]["W_oczekujaca_J"]) == (Kr[-1]["W1_J"], Kr[-1]["W2_J"])     # stan końcowy = ostatni przyjęty krok
    assert b["wynik"]["stan_koncowy"]["i"] == Kr[-1]["i_do"] and b["wynik"]["stan_koncowy"]["nr"] == Kr[-1]["krok"]
    if b["wynik"]["status"] == "FAIL":
        assert b["wynik"]["blad"]["kod"] == "E_ZBIEZNOSC"
        it = K(out, "Npt", "iteracje.csv")
        nr = Kr[-1]["krok"] + 1                       # numer kroku globalny (restart z P1)
        assert {x["poziom"] for x in it if x["status"] == "brak_zbieznosci_powrot" and x["nr"] == nr} >= {3}
        assert not [x for x in it if x["nr"] > nr]


# ---------- X: przypadki błędne ----------
def test_X_przypadki_bledne(k102_run):
    out, res = k102_run
    X = json.loads((out / "X" / "X.json").read_text(encoding="utf-8"))
    for x, kod in (("X1", "E_ZAWIAS"), ("X2", "E_JEDNOSTKA"), ("X3", "E_MOC"), ("X4", "E_RESTART")):
        assert X[x]["status"] == "ODMOWA" and X[x]["kod"] == kod and X[x]["biegi_solvera"] == 0, x
    j = max(K(out, "P1"), key=lambda r: abs(r["dM_kg"]))["krok"]
    assert X["X5"]["kod"] == "E_KSIEGA_DUPLIKAT" and X["X5"]["krok"] == j
    assert X["X6"]["kod"] == "E_KSIEGA_LUKA" and X["X6"]["krok"] == j
    assert X["X8"]["status"] == "FAIL" and X["X8"]["kod"] == "E_RESZTY"
    assert X["X9"]["odmowa"] and X["X9"]["kod"] == "E_ODNIESIENIE"


def test_X7_bilans_wykrywa_mase(k102_run):
    out, res = k102_run
    Kr = K(out, "P1")
    s = serie(out / "X" / "X7" / "case")
    i = np.array([r["i_do"] - 1 for r in Kr])
    M = np.cumsum([abs(r["dM_kg"]) for r in Kr])
    m = kol(s, "komora_1", "volIntegrate(rho)")[i]
    Fm = np.cumsum(kol(s, "port_1", "sum(phi)"))[i] * DT
    rm = np.abs(m - WZ["m0_komory_kg"] + Fm) / max(WZ["m0_komory_kg"], M[-1])
    assert rm.max() > LIM_M
    X = json.loads((out / "X" / "X.json").read_text(encoding="utf-8"))["X7"]
    assert X["wynik"]["status"] == "FAIL" and X["wynik"]["kod"] == "E_BILANS_MASY"


# ---------- Y: zgodność results.json z dyskiem ----------
def test_Y_results_zgodne_z_dyskiem(k102_run):
    out, res = k102_run
    for f, h in res["pliki_sha256"].items():
        assert sha256_file(out / f) == h, f
    o = res["ocena"]["P1"]["wynik"]
    mA, mp = _reszty(out, "P1")
    assert o["reszty"]["max_r_A"] == mA and o["reszty"]["max_r_p"] == mp
    a, b = _piki(out, "P1"), _piki(out, "P2")
    assert res["polkrok"]["pik_mdot_kg_s"]["P1"] == a["mdot"] and res["polkrok"]["pik_mdot_kg_s"]["P2"] == b["mdot"]


# ---------- R: odtworzenie bieżącym kodem (mutacje kodu) ----------
def test_R_odtworzenie_odcinkow_P1(k102_run, tmp_path):
    """Odcinki P1 od chwili zatrzymanej 0,025 s do 0,03 s (zwolnienie 0,028 s) liczone od nowa: księga ≤1e-12, wejścia bajtowo."""
    from arcflash import k10_2
    out, res = k102_run
    p1 = C(out, "P1")
    st = json.loads((p1 / "bieg.json").read_text(encoding="utf-8"))["stany"]
    c = KC.nazwa_czasu(800, DT, 12)
    r = k10_2.bieg("Rt", tmp_path / "Rt", f"test-R-{os.getpid()}-{uuid.uuid4().hex[:8]}", 8, 0.03,
                   {"case": p1 / "case", "stan": p1 / "stany" / st[c]["plik"], "sha256": st[c]["sha256"]})
    assert r["status"] == "OBLICZONE", r
    A, B = {x["krok"]: x for x in K(out, "P1")}, KC.wczytaj_csv(tmp_path / "Rt" / "ksiega.csv")
    assert len(B) == 20 and zwolnienie(B) == [0.028]
    for x in B:
        for k_, v in x.items():
            a = A[x["krok"]][k_]
            if isinstance(v, float):
                assert abs(v - a) <= 1e-12 * max(abs(a), 1e-300) or v == a, (x["krok"], k_, a, v)
            else:
                assert v == a, (x["krok"], k_)
    wp = wej(out, "P1")
    for w in (json.loads(x) for x in (tmp_path / "Rt" / "wejscia.jsonl").read_text(encoding="utf-8").splitlines() if x):
        assert w["pliki"] == wp[w["krok"]], w["krok"]
    # serie odtworzenia: jeden wiersz na krok solvera mimo iteracji od tₙ (postProcessing/*/<tₙ> usuwane przed każdą próbą)
    for obj, (t, _, _) in serie(tmp_path / "Rt" / "case").items():
        assert len(t) == 160 and np.allclose(np.diff(t), DT, rtol=1e-6) and abs(t[-1] - 0.03) <= 1e-12, obj

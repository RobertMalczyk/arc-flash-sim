"""WIZ-01.2c — wykresy max T i max Δp(t) z gęstego zapisu WIZ-01.2b (co 0,05 ms). Kryteria: raporty/WIZ01_2c_specyfikacja.md.

Kryteria W1, W2, W5 (osie), W5g, W5w, W6, W7 są tymi samymi testami co WIZ-01.2 (import z test_wiz01_2, wywołane z fixture R
tego przebiegu). Tutaj: W1 różnica max–średnia dla 201 chwil, W3c kursor jawny, W4c piksele punktów gęstych, W5c napisy,
W8 zgodność z serią co 1 ms przebiegu WIZ-01.2 i tabela maksimów między zapisami, W9/X7 poza skalą, X1–X5 i X7.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

import test_wiz01_2 as T2
from arcflash import sondy
from arcflash import wiz01_1 as W1
from arcflash import wiz01_2 as W
from arcflash import wyniki_cfd as wc
from test_wiz01_2 import (ADAPTER, _png, _px, _wyk, _x0, test_przebieg_kompletny, test_W1_czytnik_paraview,  # noqa: F401
                          test_W1_seria_rowna_adapterowi, test_W5_osie_stale, test_W5g_glify,
                          test_W5w_linie_tytulu_mieszcza_sie, test_W6_operator_na_kopii, test_W6_operator_syntetyczny,
                          test_W6_rekordy_M14, test_W6_rozlacznosc_typow, test_W7_pochodzenie)

ROOT = Path(__file__).resolve().parents[1]
WIZ012 = "WIZ-01.2-20261208T095307-0d94ee0b"           # odebrany wykres z zapisów co 1 ms (seria do W8)
N_ZAPISOW = 201
T_BEZ_ZAPISU = 0.001525
LEGENDA_PX = (160, 60)        # prostokąt legendy (BottomRight) przy prawym dolnym rogu osi — wyłączony z W4c (b)


@pytest.fixture(scope="module")
def R(wiz012c_run):
    out, res = wiz012c_run
    konf = json.loads((out / "konfiguracja.json").read_text(encoding="utf-8"))
    scena = json.loads((out / "scena" / "scena.json").read_text(encoding="utf-8")) if (out / "scena" / "scena.json").exists() else None
    return {"out": out, "res": res, "konf": konf, "scena": scena, "case": out / "wejscia" / "case",
            "rek": sondy.czytaj_csv(out / "wykres_max.csv")}


def test_zrodlo_gesty_zapis_odebrany(R, ADAPTER):
    z = R["konf"]["zrodlo"]
    assert z["run_id"].startswith("WIZ-01.2b-") and z["bieg"] == "h3_dt3"
    assert W1.status_przebiegu(W1.runs_root(), z["run_id"]).startswith("ODEBRANY")
    assert len(ADAPTER["chwile"]) == N_ZAPISOW
    assert "klatka_run_id" not in R["konf"]["kursor"]


def test_W1_maksimum_rozne_od_sredniej_gesty(R, ADAPTER):
    for c in ADAPTER["chwile"][1:]:
        d = ADAPTER["wart"][c]["MAX_T"][0] - ADAPTER["wart"][c]["sr_T"]
        assert d > 0, c
        if float(c) >= 0.001 - 1e-12:
            assert d > 1.0, c


# ---------- W2 dane wykresu (jak WIZ-01.2; marker ≥ 3 px zamiast ≥ 6 px — spec 2c p. 3 i uzupełnienie) ----------
def test_W2_dane_wykresu_gesty(R, ADAPTER):
    for wd in R["konf"]["wykresy"]:
        o = _wyk(R, wd["id"])
        rs = sorted((r for r in R["rek"] if r["sensor_id"] == wd["sensor_id"]), key=lambda r: float(r["t_s"]))
        kol = o["kolumna"]
        assert set(o["dane"]) == {"t_ms", kol} and all(t == "vtkDoubleArray" for t in o["typy_kolumn"].values())
        assert o["dane"]["t_ms"] == [float(c) * 1000.0 for c in ADAPTER["chwile"]], "punkty wykresu ≠ chwile zapisów"
        assert o["dane"][kol] == [float(r["wartosc"]) / wd["dzielnik"] for r in rs]
        s = o["seria"]
        assert s["widoczne"] == [kol] and s["XArrayName"] == "t_ms" and s["UseIndexForXAxis"] == 0
        assert s["styl_linii"] == [kol, "0"], "linia łącząca zapisy = interpolacja wizualna"
        assert s["marker"][0] == kol and s["marker"][1] != "0" and int(s["rozmiar_markera"][1]) >= 3


# ---------- W3c kursor jawny ----------
def test_W3c_kursor(R, ADAPTER):
    tk = float(R["konf"]["kursor"]["chwila_s"])
    assert any(abs(float(c) - tk) <= 1e-12 for c in ADAPTER["chwile"])
    assert R["scena"]["kursor_s"] == tk
    img = _png(R["out"] / "scena" / "wykres.png")
    H = img.shape[0]
    bk = np.array(R["konf"]["barwa_kursora"]) * 255
    for wd in R["konf"]["wykresy"]:
        o = _wyk(R, wd["id"])
        assert o["kursor"]["t_ms"] == [tk * 1000.0, tk * 1000.0]
        assert o["seria_kursora"]["etykieta"] == ["kursor", f"kursor t = {W1._l(tk * 1e3, 3)} ms"]
        x0 = _x0(R, wd["id"])
        xe, _ = _px(o, tk * 1000.0, wd["skala_y"][0], x0, H)
        L = o["osie_wykresu"]["lewa"]
        r0, r1 = int(H - L["p2_px"][1]) + 5, int(H - L["p1_px"][1]) - 5
        maska = np.linalg.norm(img[r0:r1, x0:x0 + o["rozmiar"][0]] - bk, axis=2) < 40
        kol = np.where(maska.sum(axis=0) > 0.5 * (r1 - r0))[0]
        assert kol.size > 0 and abs((x0 + kol.mean()) - xe) <= 1.0, wd["id"]


# ---------- W4c piksele punktów gęstych ----------
def test_W4c_punkty_gesty(R):
    img = _png(R["out"] / "scena" / "wykres.png")
    H = img.shape[0]
    rm = int(R["konf"]["marker"]["rozmiar"])
    for wd in R["konf"]["wykresy"]:
        o = _wyk(R, wd["id"])
        x0 = _x0(R, wd["id"])
        b = np.array(wd["barwa"]) * 255
        pts = np.array([_px(o, t, y, x0, H) for t, y in zip(o["dane"]["t_ms"], o["dane"][o["kolumna"]])])
        assert len(pts) == N_ZAPISOW
        for (xe, ye), t in zip(pts, o["dane"]["t_ms"]):           # (a) każdy punkt narysowany w swoim położeniu (±1 px)
            c, r = int(round(xe)), int(round(ye))
            okno = img[r - 1:r + 2, c - 1:c + 2]
            assert (np.linalg.norm(okno - b, axis=2) < 60).any(), (wd["id"], t)
        L, B = o["osie_wykresu"]["lewa"], o["osie_wykresu"]["dolna"]
        c0, c1 = x0 + int(B["p1_px"][0]) + 2, x0 + int(B["p2_px"][0]) - 2
        r0, r1 = int(H - L["p2_px"][1]) + 2, int(H - L["p1_px"][1]) - 2
        m = np.linalg.norm(img[r0:r1, c0:c1] - b, axis=2) < 60
        m[r1 - r0 - LEGENDA_PX[1]:, c1 - c0 - LEGENDA_PX[0]:] = False     # marker w legendzie nie jest punktem serii
        rr, cc = np.nonzero(m)
        assert rr.size > N_ZAPISOW
        P = np.stack([cc + c0, rr + r0], axis=1).astype(float)          # (b) nic poza zapisami
        d = np.min(np.linalg.norm(P[:, None, :] - pts[None, :, :], axis=2), axis=1)
        assert float(d.max()) <= rm / 2 + 2, (wd["id"], float(d.max()), P[int(d.argmax())])


# ---------- W5c napisy ----------
def test_W5c_napisy(R):
    k, rid = R["konf"], R["res"]["run_id"]
    Lc = W1._l(T2._przelot_test(R) * 1e3, 2)
    assert Lc == "1,44"
    for s in (f"zapisy pól co 0,05 ms ({N_ZAPISOW})", "bez interpolacji", f"L/c = {Lc} ms", k["zrodlo"]["run_id"], k["zrodlo"]["bieg"],
              rid, "TECH", "niewalidowany eksperymentalnie", "Maksimum po komórkach domeny"):
        for wd in k["wykresy"]:
            assert s in _wyk(R, wd["id"])["tytul"], (wd["id"], s)
    dp = _wyk(R, "dp")
    for s in ("Δp = p − p0 (kPa)", "przyrost od zapłonu", "p0 = 100,000 kPa"):
        assert s in dp["tytul"], s
    assert W.krok_ms(5e-5) == "0,05" and W.krok_ms(0.001) == "1"


# ---------- W8 zgodność z serią co 1 ms i maksima między zapisami ----------
def _seria_1ms() -> dict:
    rek = sondy.czytaj_csv(W1.runs_root() / WIZ012 / "wykres_max.csv")
    return {(r["sensor_id"], round(float(r["t_s"]), 12)): r for r in rek}


def test_W8a_zgodnosc_z_wykresem_co_1ms(R):
    s1 = _seria_1ms()
    assert len(s1) == 22
    gest = {(r["sensor_id"], round(float(r["t_s"]), 12)): r for r in R["rek"]}
    for k, r in s1.items():
        g = gest[k]
        v1, vg = float(r["wartosc"]), float(g["wartosc"])
        assert abs(vg - v1) <= 1e-12 * max(1.0, abs(v1)), k
        assert g["komorka"] == r["komorka"], k


def test_W8b_tabela_maksimow(R, ADAPTER):
    """Tabela runnera = rachunek testu z adaptera (wynik, nie warunek)."""
    tab = R["res"]["miedzy_zapisami"]
    for wd in R["konf"]["wykresy"]:
        sid = wd["sensor_id"]
        t = np.array([float(c) for c in ADAPTER["chwile"]])
        v = np.array([ADAPTER["wart"][c][sid][0] for c in ADAPTER["chwile"]])
        wiersze = tab[sid]
        assert len(wiersze) == 10
        for k, w in enumerate(wiersze):
            m = (t >= k * 1e-3 - 1e-12) & (t <= (k + 1) * 1e-3 + 1e-12)
            i = int(np.argmax(np.where(m, v, -np.inf)))
            konce = max(v[np.argmin(abs(t - k * 1e-3))], v[np.argmin(abs(t - (k + 1) * 1e-3))])
            assert w["max_gesty"] == pytest.approx(v[i], rel=1e-12) and w["t_max_s"] == pytest.approx(t[i], abs=1e-12)
            assert w["max_koncow"] == pytest.approx(konce, rel=1e-12)
            assert w["roznica"] == pytest.approx(v[i] - konce, rel=1e-9, abs=1e-12) and w["roznica"] >= 0


# ---------- W9 poza skalą ----------
def test_W9_seria_w_skali(R):
    for wd in R["konf"]["wykresy"]:
        for r in R["rek"]:
            if r["sensor_id"] == wd["sensor_id"]:
                assert wd["skala_y"][0] <= float(r["wartosc"]) / wd["dzielnik"] <= wd["skala_y"][1]


# ---------- X ----------
OCZ = {"X1": ("E_BRAK_CHWILI", "runner"), "X2": ("E_BRAK_CHWILI", "scena"), "X3": ("E_RUN_ID", "scena"),
       "X4": ("E_RUN_ID", "runner"), "X5": ("E_TYP_OBSERWACJI", "scena"), "X7": ("E_POZA_SKALA", "runner")}


def test_X_zapisane(R):
    X = R["res"]["bledne"]
    assert set(X) == set(OCZ)
    for k, (kod, warstwa) in OCZ.items():
        assert X[k]["kod"] == kod and X[k]["warstwa"] == warstwa and X[k]["png"] == [], (k, X[k])
    assert X["X2"]["kod_wyjscia"] == 42 and X["X3"]["kod_wyjscia"] == 45 and X["X5"]["kod_wyjscia"] == 46
    assert str(T_BEZ_ZAPISU) in X["X1"]["opis"]


@pytest.mark.parametrize("przypadek", ["X1", "X4", "X7"])
def test_X_runner_wywolany(R, przypadek, tmp_path):
    konf, root = copy.deepcopy(R["konf"]), W1.runs_root()
    if przypadek == "X1":
        konf["kursor"] = {"chwila_s": T_BEZ_ZAPISU}
    elif przypadek == "X4":
        konf["zrodlo"]["run_id"] = "K06.2-20261207T171348-67aaa76f"
    else:
        next(w for w in konf["wykresy"] if w["id"] == "dp")["skala_y"] = konf["x7_skala_dp"]
    w = W._x_runner(konf, root, tmp_path / "x", "WIZ-01.2c-test")
    assert w["kod"] == OCZ[przypadek][0] and w["png"] == [], w


def test_W6_bez_interpolacji_gesty(R):
    kat = {"pola": R["case"]}
    rek = sondy.rekordy(T2._karta(typ_obserwacji="maksimum_domeny", typ_cisnienia="przyrost", chwile_s=[0.0015, T_BEZ_ZAPISU]), kat)
    assert [r["flaga"] for r in rek] == ["OK", "E_BRAK_PROBKI"] and rek[1]["wartosc"] is None

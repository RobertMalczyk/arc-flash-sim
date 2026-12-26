"""WIZ-01.2 — wykresy max T i max Δp(t) z kursorem (M15 wczesny + operator M14 maksimum; T48/T17 „V1 wczesny”).
Kryteria: raporty/WIZ01_2_specyfikacja.md.

Testy liczą kryteria same: maksimum po komórkach z kopii wejść adapterem M10 (`wyniki_cfd.czytaj_pole` + numpy), czas
przelotu z karty i siatki, chwila kursora z `results.json` klatki, położenia pikseli z osi `vtkChartXY` zapisanych w scenie.
Warstwa operatora M14 jest testowana osobno (dane syntetyczne nierównomierne i kopia wejść). Przypadki błędne runnera (X1, X4,
X6) są wywoływane ponownie w teście; X2, X3, X5 (scena pvbatch) z zapisu przebiegu.
"""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from arcflash import sondy, zerod
from arcflash import wiz01_1 as W1
from arcflash import wiz01_2 as W
from arcflash import wyniki_cfd as wc
from arcflash.encje import czytaj_punkty
from arcflash.manifest import sha256_file

ULP32_HALF = lambda x: 0.5 * float(np.spacing(np.float32(x)))


@pytest.fixture(scope="module")
def R(wiz012_run):
    out, res = wiz012_run
    konf = json.loads((out / "konfiguracja.json").read_text(encoding="utf-8"))
    scena = json.loads((out / "scena" / "scena.json").read_text(encoding="utf-8")) if (out / "scena" / "scena.json").exists() else None
    return {"out": out, "res": res, "konf": konf, "scena": scena, "case": out / "wejscia" / "case",
            "rek": sondy.czytaj_csv(out / "wykres_max.csv")}


@pytest.fixture(scope="module")
def ADAPTER(R):
    """Wzorzec testu: maksimum po komórkach z kopii wejść (adapter M10 + numpy), przyrost komórka po komórce od 0/p."""
    case = R["case"]
    s = wc.Siatka(case)
    p0 = wc.czytaj_pole(case, "0", "p", s.n_kom)["wartosci"]
    out = {}
    for c in wc.chwile(case):
        T = wc.czytaj_pole(case, c, "T", s.n_kom)["wartosci"]
        p = wc.czytaj_pole(case, c, "p", s.n_kom)["wartosci"]
        out[c] = {"MAX_T": (float(T.max()), int(np.argmax(T))), "MAX_DP": (float((p - p0).max()), int(np.argmax(p - p0))),
                  "max_p": float(p.max()), "sr_T": float(np.sum(T * s.V) / np.sum(s.V))}
    return {"n": s.n_kom, "chwile": wc.chwile(case), "p0": p0, "wart": out}


def _wd(R, wid):
    return next(w for w in R["konf"]["wykresy"] if w["id"] == wid)


def _wyk(R, wid):
    return next(o for o in R["scena"]["wykresy"] if o["id"] == wid)


def _klatka_t(R) -> float:
    rid = R["konf"]["kursor"]["klatka_run_id"]
    res = json.loads((W1.runs_root() / rid / "results.json").read_text(encoding="utf-8"))
    assert res["run_id"] == rid
    return float(res["konfiguracja"]["chwila_s"])


def _png(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB")).astype(int)


def _px(o: dict, x: float, y: float, x0: int, H: int) -> tuple[float, float]:
    """Wartość → piksel PNG (kolumna, wiersz) z osi vtkChartXY (scena: początek w lewym dolnym rogu widoku)."""
    L, B = o["osie_wykresu"]["lewa"], o["osie_wykresu"]["dolna"]
    X = B["p1_px"][0] + (x - B["min"]) / (B["max"] - B["min"]) * (B["p2_px"][0] - B["p1_px"][0])
    Y = L["p1_px"][1] + (y - L["min"]) / (L["max"] - L["min"]) * (L["p2_px"][1] - L["p1_px"][1])
    return x0 + X, H - Y


def _x0(R, wid) -> int:
    x0 = 0
    for o in R["scena"]["wykresy"]:
        if o["id"] == wid:
            return x0
        x0 += o["rozmiar"][0] + int(R["scena"]["uklad"]["separator_px"] or 0)


def test_przebieg_kompletny(R):
    res = R["res"]
    assert res["scena"]["kod_wyjscia"] == 0, res["scena"]["wyjscie"]
    assert R["scena"] is not None
    assert res["konfiguracja"]["zrodlo"]["run_id"] == R["konf"]["zrodlo"]["run_id"]


# ---------- W1 wartości (T48): seria = maksimum z adaptera; czytnik ParaView = float32 ----------
def test_W1_seria_rowna_adapterowi(R, ADAPTER):
    for wd in R["konf"]["wykresy"]:
        rs = sorted((r for r in R["rek"] if r["sensor_id"] == wd["sensor_id"]), key=lambda r: float(r["t_s"]))
        assert [r["chwila"] for r in rs] == ADAPTER["chwile"], wd["id"]
        skala = (wd["skala_y"][1] - wd["skala_y"][0]) * wd["dzielnik"]
        for r in rs:
            v, i = ADAPTER["wart"][r["chwila"]][wd["sensor_id"]]
            e = abs(float(r["wartosc"]) - v)
            assert e <= 1e-9 * max(1.0, abs(v)), (wd["id"], r["chwila"], r["wartosc"], v)
            assert e <= 1e-3 * skala, (wd["id"], r["chwila"])
            assert int(r["komorka"]) == i, (wd["id"], r["chwila"])


def test_W1_maksimum_rozne_od_sredniej(R, ADAPTER):
    """Dane nie są równoważne dla mutacji „średnia zamiast maksimum”: w chwilach > 0 max T odróżnia się od średniej o ≥ 1 K."""
    for c in ADAPTER["chwile"][1:]:
        assert ADAPTER["wart"][c]["MAX_T"][0] - ADAPTER["wart"][c]["sr_T"] > 1.0


def test_W1_czytnik_paraview(R, ADAPTER):
    mc = {m["t_s"]: m for m in R["scena"]["max_czytnik"]}
    assert len(mc) == len(ADAPTER["chwile"])
    for c in ADAPTER["chwile"]:
        m = mc[float(c)]
        a = ADAPTER["wart"][c]
        assert m["n_komorek"] == ADAPTER["n"] and m["typ"] == "float32"
        assert m["czas_danych_s"] is None or abs(m["czas_danych_s"] - float(c)) <= 1e-12
        assert m["max_T_K"] == float(np.float32(a["MAX_T"][0])), (c, m["max_T_K"], a["MAX_T"][0])
        assert abs(m["max_dp_Pa"] - a["MAX_DP"][0]) <= ULP32_HALF(a["max_p"]) + 1e-9, c
        for wd in R["konf"]["wykresy"]:
            v = m["max_T_K"] if wd["pole"] == "T" else m["max_dp_Pa"]
            assert abs(v - a[wd["sensor_id"]][0]) / wd["dzielnik"] <= 1e-3 * (wd["skala_y"][1] - wd["skala_y"][0])


# ---------- W2 dane wykresu = seria, bez interpolacji ----------
def test_W2_dane_wykresu(R, ADAPTER):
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
        assert s["marker"][0] == kol and s["marker"][1] != "0" and int(s["rozmiar_markera"][1]) >= 6


# ---------- W3 kursor = t_sym klatki ----------
def test_W3_kursor(R, ADAPTER):
    tk = _klatka_t(R)
    assert any(abs(float(c) - tk) <= 1e-12 for c in ADAPTER["chwile"])
    assert R["scena"]["kursor_s"] == tk
    img = _png(R["out"] / "scena" / "wykres.png")
    H = img.shape[0]
    bk = np.array(R["konf"]["barwa_kursora"]) * 255
    for wd in R["konf"]["wykresy"]:
        o = _wyk(R, wd["id"])
        assert o["kursor"]["t_ms"] == [tk * 1000.0, tk * 1000.0]
        assert o["kursor"]["kursor"] == [float(a) for a in wd["skala_y"]]
        assert o["seria_kursora"]["widoczne"] == ["kursor"] and o["seria_kursora"]["styl_linii"] == ["kursor", "1"]
        x0 = _x0(R, wd["id"])
        xe, _ = _px(o, tk * 1000.0, wd["skala_y"][0], x0, H)
        L = o["osie_wykresu"]["lewa"]
        r0, r1 = int(H - L["p2_px"][1]) + 5, int(H - L["p1_px"][1]) - 5
        pas = img[r0:r1, x0:x0 + o["rozmiar"][0]]
        maska = np.linalg.norm(pas - bk, axis=2) < 40
        kol = np.where(maska.sum(axis=0) > 0.5 * (r1 - r0))[0]
        assert kol.size > 0, wd["id"]
        assert abs((x0 + kol.mean()) - xe) <= 1.0, (wd["id"], x0 + kol.mean(), xe)


# ---------- W4 piksel → wartość (rysunek markerów) ----------
def test_W4_markery_w_pikselach(R):
    img = _png(R["out"] / "scena" / "wykres.png")
    H = img.shape[0]
    for wd in R["konf"]["wykresy"]:
        o = _wyk(R, wd["id"])
        x0 = _x0(R, wd["id"])
        b = np.array(wd["barwa"]) * 255
        n = 0
        for t, y in zip(o["dane"]["t_ms"], o["dane"][o["kolumna"]]):
            xe, ye = _px(o, t, y, x0, H)
            c0, r0 = int(round(xe)) - 12, int(round(ye)) - 12
            okno = img[max(r0, 0):r0 + 25, max(c0, 0):c0 + 25]
            m = np.linalg.norm(okno - b, axis=2) < 60
            assert m.sum() >= 20, (wd["id"], t)
            rr, cc = np.nonzero(m)
            dx, dy = max(c0, 0) + cc.mean() - xe, max(r0, 0) + rr.mean() - ye
            assert abs(dx) <= 1.5 and abs(dy) <= 1.5, (wd["id"], t, dx, dy)
            n += 1
        assert n == len(o["dane"]["t_ms"]) == 11


# ---------- W5 osie, jednostki, napisy ----------
def _przelot_test(R) -> float:
    src = Path(R["res"]["zrodlo"]["run_dir"])
    karta = json.loads((src / R["konf"]["zrodlo"]["karta_rel"]).read_text(encoding="utf-8"))
    P = czytaj_punkty(R["case"] / "constant" / "polyMesh" / "points")
    L = float((P.max(axis=0) - P.min(axis=0)).max())
    T0 = wc.czytaj_pole(R["case"], "0", "T", wc.Siatka(R["case"]).n_kom)["wartosci"]
    return L / math.sqrt(karta["fluid"]["gamma"] * karta["fluid"]["R_J_kgK"] * float(T0[0]))


def test_W5_osie_stale(R):
    for wd in R["konf"]["wykresy"]:
        o = _wyk(R, wd["id"])
        ow, ok = o["osie_widoku"], o["osie_wykresu"]
        assert ow["lewa"]["stala"] == 1 and ow["dolna"]["stala"] == 1
        assert ow["lewa"]["zakres"] == wd["skala_y"] and ow["dolna"]["zakres"] == R["konf"]["os_t_ms"]
        assert [ok["lewa"]["min"], ok["lewa"]["max"]] == wd["skala_y"]
        assert [ok["dolna"]["min"], ok["dolna"]["max"]] == R["konf"]["os_t_ms"]
        assert o["znacznik_czasu_ukryty"] == 1


def test_W5_napisy(R):
    k = R["konf"]
    rid, z = R["res"]["run_id"], k["zrodlo"]
    tk = _klatka_t(R)
    Lc = W1._l(_przelot_test(R) * 1e3, 2)
    p0 = W1._l(float(wc.czytaj_pole(R["case"], "0", "p", wc.Siatka(R["case"]).n_kom)["wartosci"][0]) / 1e3, 3)
    wspolne = ["Maksimum po komórkach domeny", "zapisy pól co 1 ms", "bez interpolacji", f"L/c = {Lc} ms", "między zapisami maksimum nieznane",
               z["run_id"], z["bieg"], k["kursor"]["klatka_run_id"], rid, "TECH", "niewalidowany eksperymentalnie"]
    assert Lc == "1,44"
    for wd in k["wykresy"]:
        o = _wyk(R, wd["id"])
        for s in wspolne:
            assert s in o["tytul"], (wd["id"], s)
        assert o["osie_widoku"]["dolna"]["tytul"] == "t (ms)"
        assert o["osie_widoku"]["lewa"]["tytul"] == wd["tytul_osi"] and f"({wd['jednostka']})" in wd["tytul_osi"]
        assert o["seria_kursora"]["etykieta"] == ["kursor", f"chwila klatki t = {W1._l(tk * 1e3, 3)} ms"]
    dp = _wyk(R, "dp")
    for s in ("Δp = p − p0 (kPa)", "przyrost od zapłonu", f"p0 = {p0} kPa"):
        assert s in dp["tytul"], s
    assert _wyk(R, "T")["osie_widoku"]["lewa"]["tytul"] == "max T (K)"
    assert dp["osie_widoku"]["lewa"]["tytul"] == "max Δp = p − p0 (kPa)"


def test_W5g_glify(R):
    s = R["scena"]
    teksty = []
    for o in s["wykresy"]:
        teksty += [o["tytul"], o["osie_widoku"]["lewa"]["tytul"], o["osie_widoku"]["dolna"]["tytul"], o["seria"]["etykieta"][1], o["seria_kursora"]["etykieta"][1]]
    znaki = {c for t in teksty for c in t if not c.isspace()}
    assert znaki <= set(s["glify"]["znaki"])
    assert s["glify"]["bez_glifu"] == []
    assert all(g["szerokosc_px"] > 0 for g in s["glify"]["znaki"].values())


def test_W5w_linie_tytulu_mieszcza_sie(R):
    for o in R["scena"]["wykresy"]:
        tl = o["tytul_linie"]
        assert "\n".join(l["tekst"] for l in tl["linie"]) == o["tytul"]
        for l in tl["linie"]:
            assert 0 < l["szerokosc_px"] <= o["rozmiar"][0] - 20, (o["id"], l)


# ---------- W6 warstwa operatora M14 (osobno) ----------
def test_W6_operator_syntetyczny():
    """Dane nierównomierne: maksimum w środku tablicy, p0 niejednorodne (max(v − v0) ≠ max v − max v0), max ≠ średnia."""
    v = np.array([1.0, 5.0, 3.0, 2.5, 0.5])
    v0 = np.array([0.0, 4.5, 0.0, 0.25, 0.0])
    assert sondy.maksimum_komorek(v) == (5.0, 1)
    assert sondy.maksimum_komorek(v, v0) == (3.0, 2)
    assert sondy.maksimum_komorek(v, v0)[0] != float(v.max() - v0.max()) and sondy.maksimum_komorek(v)[0] != float(v.mean())


def test_W6_rekordy_M14(R, ADAPTER):
    C = sondy.srodki_komorek(R["case"], ADAPTER["n"])
    for r in R["rek"]:
        assert r["run_id"] == R["res"]["run_id"]
        assert r["typ_obserwacji"] == "maksimum_domeny" and r["operator"] == "maksimum_po_komorkach"
        assert r["zrodlo_run_id"] == R["konf"]["zrodlo"]["run_id"] and r["flaga"] == "OK"
        assert r["nosnik"].endswith(wc.NOSNIK)
        assert r["region"] == f"domena: wszystkie komórki internalMesh ({ADAPTER['n']})"
        rel = r["zrodlo"].split(R["konf"]["zrodlo"]["case_rel"] + "/", 1)[1]
        assert r["zrodlo_sha256"] == sha256_file(R["case"] / rel)
        assert [float(a) for a in r["xyz_siatki_m"].split()] == [float(a) for a in C[int(r["komorka"])]]
        if r["sensor_id"] == "MAX_T":
            assert r["jednostka"] == "K" and r["typ_cisnienia"] == "" and rel.endswith("/T")
        else:
            assert r["jednostka"] == "Pa" and r["typ_cisnienia"] == "przyrost" and rel.endswith("/p")
            assert "t₀ = 0.0 s" in r["odniesienie"] and "/0/p" in r["odniesienie"]


def _karta(**sonda) -> dict:
    return {"ramy": {"siatka": {"origin_m": [0, 0, 0], "osie": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}},
            "nosniki": {"pola": {"rodzaj": "openfoam_pola", "zrodlo": "kopia", "run_id": "X", "t_zaplonu_s": 0.0},
                        "zd": {"rodzaj": "zerod_serie", "plik": "s0d.csv", "zrodlo": "tmp", "wielkosc": "p_abs_Pa"}},
            "sondy": [{"sensor_id": "S", "nosnik": "pola", "pole": "p", **sonda}]}


def test_W6_rozlacznosc_typow(R, tmp_path):
    for (typ, rodz), op in sondy.OPERATORY.items():
        assert (typ == "maksimum_domeny") == (rodz == "openfoam_pola"), (typ, rodz)
    zerod.zapisz_serie({"typ": zerod.TYP, "nosnik": "region:gaz", **{k: [0.0, 0.001] for k in zerod.SERIE_KOL}}, tmp_path / "s0d.csv")
    kat = {"pola": R["case"], "zd": tmp_path}
    for sonda in ({"typ_obserwacji": "srednia_komory", "chwile_s": [0.001]},
                  {"typ_obserwacji": "srednia_powierzchniowa", "chwile_s": [0.001]},
                  {"typ_obserwacji": "wartosc_lokalna", "frame_id": "siatka", "xyz_m": [0.25, 0.25, 0.2], "chwile_s": [0.001]},
                  {"typ_obserwacji": "maksimum_domeny", "nosnik": "zd"}):
        k = _karta(**sonda)
        if sonda["typ_obserwacji"] == "srednia_powierzchniowa":
            k["nosniki"]["pola"]["platy"] = {"panel": {"os": "x", "wartosc_m": 0.5}}
            k["sondy"][0]["plat"] = "panel"
        rek = sondy.rekordy(k, kat)
        assert rek and all(r["flaga"] == "E_TYP_OBSERWACJI" and r["wartosc"] is None for r in rek), sonda


def test_W6_bez_interpolacji_i_odniesienie(R):
    kat = {"pola": R["case"]}
    rek = sondy.rekordy(_karta(typ_obserwacji="maksimum_domeny", typ_cisnienia="przyrost", chwile_s=[0.001, 0.0015]), kat)
    assert [r["flaga"] for r in rek] == ["OK", "E_BRAK_PROBKI"] and rek[1]["wartosc"] is None
    k = _karta(typ_obserwacji="maksimum_domeny", typ_cisnienia="przyrost", chwile_s=[0.001])
    del k["nosniki"]["pola"]["t_zaplonu_s"]
    with pytest.raises(sondy.SondyError) as e:
        sondy.rekordy(k, kat)
    assert e.value.kod == "E_ODNIESIENIE"
    k = _karta(typ_obserwacji="maksimum_domeny", typ_cisnienia="przyrost", chwile_s=[0.001], t_zaplonu_s=0.0005)
    assert [r["flaga"] for r in sondy.rekordy(k, kat)] == ["E_ODNIESIENIE"]


def test_W6_operator_na_kopii(R, ADAPTER):
    """Kod operatora wywołany ponownie na kopii wejść = wzorzec testu (mutacje sondy na zapisanym przebiegu)."""
    rek = sondy.rekordy(W.karta_sond(R["konf"]), {W.NOSNIK_ID: R["case"]})
    assert len(rek) == 2 * len(ADAPTER["chwile"])
    for r in rek:
        v, i = ADAPTER["wart"][r["chwila"]][r["sensor_id"]]
        assert r["flaga"] == "OK" and abs(r["wartosc"] - v) <= 1e-9 * max(1.0, abs(v)) and r["komorka"] == i, (r["sensor_id"], r["chwila"])


# ---------- W7 pochodzenie (T17) ----------
def test_W7_pochodzenie(R):
    out, res = R["out"], R["res"]
    img = _png(out / "scena" / "wykres.png")
    assert img.shape[1::-1] == tuple(R["konf"]["rozdzielczosc"])
    for o in R["scena"]["wykresy"]:
        w = _png(out / "scena" / f"wykres_{o['id']}.png")
        x0 = _x0(R, o["id"])
        assert np.array_equal(img[:w.shape[0], x0:x0 + w.shape[1]], w), o["id"]
    assert sha256_file(out / "scena" / "wykres.png") == sha256_file(out / "scena" / "wykres_drugi_zrzut.png")
    kop = res["przygotowanie"]["kopie"]
    assert len(kop) >= 3 * 10 + 4 and all(v["oryginal"] == v["kopia"] for v in kop.values())
    src = Path(res["zrodlo"]["case"])
    for rel, v in kop.items():
        assert sha256_file(R["case"] / rel) == v["kopia"] == sha256_file(src / rel), rel
    assert sha256_file(out / "wykres_max.csv") == res["przygotowanie"]["seria_sha256"] == res["pliki_sha256"]["wykres_max.csv"]
    assert R["scena"]["seria"]["zrodlo_run_id"] == [R["konf"]["zrodlo"]["run_id"]] and R["scena"]["seria"]["run_id"] == [res["run_id"]]


# ---------- X przypadki błędne ----------
OCZ = {"X1": ("E_BRAK_CHWILI", "runner"), "X2": ("E_BRAK_CHWILI", "scena"), "X3": ("E_RUN_ID", "scena"),
       "X4": ("E_RUN_ID", "runner"), "X5": ("E_TYP_OBSERWACJI", "scena"), "X6": ("E_RUN_ID", "runner")}


def test_X_zapisane(R):
    X = R["res"]["bledne"]
    assert set(X) == set(OCZ)
    for k, (kod, warstwa) in OCZ.items():
        assert X[k]["kod"] == kod and X[k]["warstwa"] == warstwa, (k, X[k])
        assert X[k]["png"] == [], k
    assert X["X2"]["kod_wyjscia"] == 42 and X["X3"]["kod_wyjscia"] == 45 and X["X5"]["kod_wyjscia"] == 46


@pytest.mark.parametrize("przypadek", ["X1", "X4", "X6"])
def test_X_runner_wywolany(R, przypadek, tmp_path):
    konf, root = copy.deepcopy(R["konf"]), W1.runs_root()
    rk = None
    if przypadek == "X1":
        konf["kursor"] = {"chwila_s": 0.0015}
    elif przypadek == "X4":
        konf["zrodlo"]["run_id"] = "K06.2-20261207T171348-67aaa76f"
    else:
        rk = W._klatka_inna(konf, root, tmp_path / "k")
    w = W._x_runner(konf, root, tmp_path / "x", "WIZ-01.2-test", root_klatek=rk)
    assert w["kod"] == OCZ[przypadek][0] and w["png"] == [], w

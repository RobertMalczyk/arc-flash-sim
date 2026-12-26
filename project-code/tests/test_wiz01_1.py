"""WIZ-01.1 — statyczna klatka z danych CFD (M15 wczesny; T48/T17 „V1 wczesny”). Kryteria: raporty/WIZ01_1_specyfikacja.md.

Testy liczą kryteria same z plików przebiegu (kopie wejść, pv_*.npy, scena.json, PNG), adapterem M10 (`wyniki_cfd`) i własnym
odczytem karty mocy / fvOptions / polyMesh — nie z podsumowania runnera. Przypadki błędne warstwy runnera (X1, X3, X4) są
wywoływane ponownie w teście; X2/X7 (warstwa sceny pvbatch) z zapisu przebiegu.
"""
import copy
import csv
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from arcflash import wyniki_cfd as wc
from arcflash import wiz01_1 as W
from arcflash.cfd import czytaj_strefy
from arcflash.encje import czytaj_etykiety, czytaj_punkty, czytaj_sciany
from arcflash.manifest import sha256_file

EPS32 = 2.0 ** -24


def _scena(out: Path) -> dict:
    return json.loads((out / "scena" / "scena.json").read_text(encoding="utf-8"))


def _case(out: Path) -> Path:
    return out / "wejscia" / "case"


def _konf(out: Path) -> dict:
    return json.loads((out / "konfiguracja.json").read_text(encoding="utf-8"))


def _nazwa(out: Path) -> str:
    t = _konf(out)["chwila_s"]
    n = [c for c in wc.chwile(_case(out)) if c != "0" and abs(float(c) - t) <= 1e-12]
    assert len(n) == 1, n
    return n[0]


def _adapter(out: Path) -> dict:
    case, nz = _case(out), _nazwa(out)
    s = wc.Siatka(case)
    a = {f: wc.czytaj_pole(case, nz, f, s.n_kom)["wartosci"] for f in ("p", "T")}
    a0 = {f: wc.czytaj_pole(case, "0", f, s.n_kom)["wartosci"] for f in ("p", "T")}
    return {"n": s.n_kom, "p": a["p"], "T": a["T"], "p0_pole": a0["p"], "T0_pole": a0["T"], "p0": float(a0["p"][0])}


def _png(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


@pytest.fixture(scope="module")
def R(wiz011_run):
    return wiz011_run


def test_przebieg_kompletny(R):
    out, res = R
    assert res["scena"]["kod_wyjscia"] == 0, res["scena"]["wyjscie"]
    assert res["scena_powtorna"]["kod_wyjscia"] == 0
    assert (out / "scena" / "scena.json").exists()
    assert res["konfiguracja"]["zrodlo"]["run_id"] == _konf(out)["zrodlo"]["run_id"]


# ---------- V1 odczyt czytnikiem ParaView = adapter M10 (float32, 0 ULP) ----------
def test_V1_wartosci_rowne_float32_adaptera(R):
    out, _ = R
    a = _adapter(out)
    for k, ref in (("T", a["T"]), ("p", a["p"]), ("T0", a["T0_pole"]), ("p0", a["p0_pole"])):
        pv = np.load(out / "scena" / f"pv_{k}.npy")
        assert pv.size == a["n"], k
        assert np.array_equal(pv, ref.astype(np.float32)), f"{k}: wartości ParaView ≠ float32(adapter)"
        assert float(np.max(np.abs(pv.astype(float) - ref) / np.abs(ref))) <= EPS32, k


def test_V1_kolejnosc_komorek(R):
    out, _ = R
    case = _case(out)
    s = wc._bez_komentarzy((case / "0" / "C").read_text(encoding="utf-8"))
    i = s.index("internalField")
    m = re.match(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)", s[i:])
    C = wc._lista(s, i + m.end(), int(m.group(1)), True)
    Cp = np.load(out / "scena" / "pv_C.npy")
    assert Cp.shape == C.shape
    assert float(np.abs(Cp - C).max()) <= 1e-6


# ---------- V2 przeliczenie: T bez zmian (K), Δp = (p − p₀)/1000 kPa, p₀ z t = 0 ----------
def test_V2_p0_i_dp(R):
    out, _ = R
    s, a = _scena(out), _adapter(out)
    assert float(a["p0_pole"].min()) == float(a["p0_pole"].max())
    assert s["p0_Pa"] == a["p0"]
    assert s["p0_czytnik_min_max"] == [a["p0"], a["p0"]]
    pv_p, dp = np.load(out / "scena" / "pv_p.npy"), np.load(out / "scena" / "pv_dp.npy")
    assert dp.dtype == np.float64
    assert float(np.abs(dp - (pv_p.astype(float) - a["p0"]) / 1e3).max()) <= 1e-12
    granica = 0.5 * float(np.spacing(np.float32(a["p"].max()))) / 1e3
    assert float(np.abs(dp - (a["p"] - a["p0"]) / 1e3).max()) <= granica


def test_V2_tablice_widokow(R):
    out, _ = R
    s = _scena(out)
    tab = {w["id"]: w["tablica"] for w in s["widoki"]}
    assert tab == {"T": "T", "dp": "dp_kPa"}
    assert {w["id"]: w["kolor_po"] for w in s["widoki"]} == {"T": ["CELLS", "T"], "dp": ["CELLS", "dp_kPa"]}   # odczyt wyświetlacza
    assert s["chwila_s"] == _konf(out)["chwila_s"] and s["czas_danych_s"] == _konf(out)["chwila_s"]


# ---------- V3 stałe skale ----------
def test_V3_skale_stale(R):
    out, _ = R
    s, k, a = _scena(out), _konf(out), _adapter(out)
    dane = {"T": (a["T"].min(), a["T"].max()), "dp": ((a["p"].min() - a["p0"]) / 1e3, (a["p"].max() - a["p0"]) / 1e3)}
    jedn = {"T": "(K)", "dp": "(kPa)"}
    for w, wk in zip(s["widoki"], k["widoki"]):
        lut = w["lut"]
        assert lut["zakres"] == wk["skala"] and lut["RGBPoints_zakres"] == wk["skala"], w["id"]
        assert lut["tryb"] == "Never", w["id"]
        assert lut["n_poziomow"] == k["poziomy"] == len(lut["tablica_rgb"]) and lut["dyskretna"] == 1
        lo, hi = dane[w["id"]]
        assert wk["skala"][0] < lo < hi < wk["skala"][1], (w["id"], lo, hi)
        assert w["skala"]["widoczna"] == 1 and jedn[w["id"]] in w["skala"]["tytul"]
        assert w["skala"]["format"].startswith("{") and w["skala"]["format"].endswith("}")


# ---------- V4 piksel → wartość ----------
def test_V4_piksel_wartosc(R):
    out, _ = R
    s, a = _scena(out), _adapter(out)
    K = _png(out / "scena" / "klatka.png")
    wart = {"T": a["T"], "dp_kPa": (a["p"] - a["p0"]) / 1e3}
    x0 = 0
    for w in s["widoki"]:
        img = _png(out / "scena" / f"widok_{w['id']}.png")
        h, wp = img.shape[:2]
        assert np.array_equal(K[:h, x0:x0 + wp], img), f"widok {w['id']} nie jest wycinkiem klatki w x0 = {x0}"
        reg = K[:h, x0:x0 + wp]
        tab = np.array(w["lut"]["tablica_rgb"], float)
        lo, hi = w["lut"]["zakres"]
        dl = (hi - lo) / len(tab)
        n, zle = 0, []
        for pk in w["punkty_kontrolne"]:
            r_, c_ = pk["wiersz"], pk["px"]
            if not (2 <= r_ < h - 2 and 2 <= c_ < wp - 2):
                continue
            lat = reg[r_ - 2:r_ + 3, c_ - 2:c_ + 3].reshape(-1, 3)
            if not (lat == lat[0]).all():
                continue
            d = np.linalg.norm(tab - lat[0], axis=1)
            j = int(np.argmin(d))
            v = float(wart[w["tablica"]][pk["komorka"]])
            lv = int(np.clip(np.floor((v - lo) / dl), 0, len(tab) - 1))
            n += 1
            if abs(lv - j) > 1 or d[j] > 2.0:
                zle.append((pk["komorka"], v, lv, j, float(d[j])))
        assert n >= 20, (w["id"], n)
        assert not zle, (w["id"], zle[:5])
        x0 += wp + int(s["uklad"]["separator_px"])


# ---------- V5 napisy (ze sceny, oczekiwane liczone w teście) ----------
def _l(x, n):
    return f"{x:,.{n}f}".replace(",", " ").replace(".", ",")


def test_V5_napisy(R):
    out, res = R
    s, k = _scena(out), _konf(out)
    t, nz = k["chwila_s"], _nazwa(out)
    src = Path(res["zrodlo"]["run_dir"])
    with open(src / k["zrodlo"]["karta_mocy_rel"], encoding="utf-8") as f:
        km = [(float(r["t_s"]), float(r["P_W"])) for r in csv.DictReader(f)]
    P = float(np.interp(t, *zip(*km)))
    fo = (_case(out) / "constant" / "fvOptions").read_text(encoding="utf-8")
    tab = [(float(x), float(y)) for x, y in re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s*\)", re.search(r"table\s*\((.*?)\)\s*;", fo, re.S).group(1))]
    q = float(np.interp(t, *zip(*tab)))
    kp = json.loads((src / k["zrodlo"]["karta_rel"]).read_text(encoding="utf-8"))["source"]["kp"]
    p0 = _adapter(out)["p0"]
    rid_src = json.loads((src / "results.json").read_text(encoding="utf-8"))["run_id"]
    wsp = [f"t = {_l(t * 1e3, 3)} ms", f"(zapis {nz})", "Źródło aktywne", f"P łuku = {_l(P / 1e3, 1)} kW",
           f"q_v = {_l(q / 1e6, 2)} MW/m³", f"karta mocy {_l(km[0][0] * 1e3, 0)}–{_l(km[-1][0] * 1e3, 0)} ms", f"kp {_l(kp, 1)}",
           rid_src, k["zrodlo"]["bieg"], res["run_id"], "Wynik symulacji TECH, niewalidowany eksperymentalnie", "skale barw stałe"]
    nap = s["napisy"]
    for wid in ("T", "dp"):
        caly = nap[f"naglowek_{[w['id'] for w in s['widoki']].index(wid)}"] + "\n" + nap[f"tech_{[w['id'] for w in s['widoki']].index(wid)}"]
        for x in wsp:
            assert x in caly, (wid, x)
    assert "Temperatura gazu T (K)" in nap["naglowek_0"]
    for x in ("Przyrost ciśnienia od zapłonu", "Δp = p − p0 (kPa)", f"p0 = {_l(p0 / 1e3, 3)} kPa", "pole 0/p"):
        assert x in nap["naglowek_1"], x
    assert P > 0 and q > 0


def test_V5g_glify(R):
    out, _ = R
    s = _scena(out)
    g = s["glify"]
    teksty = list(s["napisy"].values()) + [w["skala"]["tytul"] for w in s["widoki"]]
    znaki = {c for x in teksty for c in x if not c.isspace()}
    assert znaki <= set(g["znaki"]), sorted(znaki - set(g["znaki"]))
    for c in znaki:
        assert not unicodedata.category(c).startswith("M"), repr(c)
        assert g["znaki"][c]["szerokosc_px"] > 0, f"znak bez glifu {c!r}"
    assert g["bez_glifu"] == []


# ---------- V6 strefa źródła ----------
def test_V6_obrys_strefy(R):
    out, _ = R
    s, k = _scena(out), _konf(out)
    case = _case(out)
    pm = case / "constant" / "polyMesh"
    kom = czytaj_strefy(case)[k["strefa"]]
    P, F = czytaj_punkty(pm / "points"), czytaj_sciany(pm / "faces")
    own, nei = czytaj_etykiety(pm / "owner"), czytaj_etykiety(pm / "neighbour")
    wz = set(int(c) for c in kom)
    idx = sorted({int(v) for i in range(len(own)) if int(own[i]) in wz or (i < len(nei) and int(nei[i]) in wz) for v in F[i]})
    Q = P[idx]
    bb = np.array([[Q[:, i].min(), Q[:, i].max()] for i in range(3)])
    assert float(np.abs(np.array(s["obrys_strefy_narysowany"]) - bb).max()) <= 1e-12
    assert float(np.abs(np.array(s["obrys_strefy_czytnik"]) - bb).max()) <= 3e-8
    assert s["n_komorek_strefy_czytnik"] == len(kom)


# ---------- V7 czytnik i potok ----------
def test_V7_czytnik_i_potok(R):
    out, _ = R
    s = _scena(out)
    assert s["czytnik"]["SkipZeroTime"] == 0 and 0.0 in s["czytnik"]["czasy"]
    assert s["czytnik"]["Createcelltopointfiltereddata"] == 0
    zakazane = {"CellDatatoPointData", "PointDatatoCellData", "TemporalInterpolator", "TemporalShiftScale", "ResampleWithDataset"}
    assert not (set(s["potok"].values()) & zakazane), s["potok"]
    assert [w["asocjacja"] for w in s["widoki"]] == ["CELLS", "CELLS"]
    assert s["przekroj"]["tablice_punktow"] == []
    for w in s["widoki"]:
        o = w["oswietlenie"]
        assert (o["Ambient"], o["Diffuse"], o["Specular"]) == (1.0, 0.0, 0.0)


# ---------- V8 pochodzenie (T17) ----------
def test_V8_pochodzenie(R):
    out, res = R
    with Image.open(out / "scena" / "klatka.png") as im:
        assert im.size == tuple(_konf(out)["rozdzielczosc"])
    sha = sha256_file(out / "scena" / "klatka.png")
    assert sha == sha256_file(out / "scena" / "klatka_drugi_zrzut.png")
    assert sha == sha256_file(out / "scena_powtorna" / "klatka.png"), "render w drugim procesie różny"
    case_src = Path(res["zrodlo"]["case"])
    for r in res["przygotowanie"]["kopie"]:
        assert sha256_file(_case(out) / r) == sha256_file(case_src / r), r
    s = _scena(out)
    assert s["wejscie"]["run_id"] == res["run_id"] and s["wejscie"]["zrodlo_run_id"] == res["konfiguracja"]["zrodlo"]["run_id"]


# ---------- przypadki błędne ----------
def test_X_zapisane(R):
    _, res = R
    X = res["bledne"]
    ocz = {"X1": ("E_BRAK_CHWILI", "runner"), "X3": ("E_RUN_ID", "runner"), "X4": ("E_RUN_ID", "runner"), "X5": ("E_BRAK_POLA", "runner"),
           "X6": ("E_ODNIESIENIE", "runner"), "X2": ("E_BRAK_CHWILI", "scena"), "X7": ("E_ODNIESIENIE", "scena")}
    for x, (kod, warstwa) in ocz.items():
        assert (X[x]["kod"], X[x]["warstwa"]) == (kod, warstwa), (x, X[x])
        assert X[x]["png"] == [], x
    assert X["X2"]["kod_wyjscia"] == 42 and X["X7"]["kod_wyjscia"] == 43
    for x in ("X1", "X3", "X4", "X5", "X6"):
        assert X[x]["kopie_wejsc"] is False, x


@pytest.mark.parametrize("przypadek", ["X1", "X3", "X4"])
def test_X_runner_wywolany(R, przypadek, tmp_path):
    out, res = R
    k = copy.deepcopy(_konf(out))
    if przypadek == "X1":
        k["chwila_s"] = 0.0015
        kod = "E_BRAK_CHWILI"
    elif przypadek == "X3":
        k["zrodlo"]["katalog"] = res["bledne"]["X3"]["opis"].split("katalog ")[1].split(" ")[0]
        kod = "E_RUN_ID"
    else:
        k["zrodlo"]["run_id"] = res["bledne"]["X4"]["opis"].split("niezweryfikowany ")[1].split(" ")[0]
        kod = "E_RUN_ID"
    root = Path(res["runs_zrodlowe"])
    with pytest.raises(W.WizError) as e:
        W.przygotuj(k, root, tmp_path, "WIZ-test")
    assert e.value.kod == kod and e.value.warstwa == "runner"
    assert not (tmp_path / "wejscia").exists() and not list(tmp_path.rglob("*.png"))

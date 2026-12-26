"""K08.3 (P10): rekord mocy E3 z rys. 2 Tanaki (P = U·I), porównanie z PWR i ENG, reguła strefy R-E3-4 (T35).

Kryteria: raporty/K08_3_specyfikacja.md. Rys. 2 jest rastrem (xref 5, 350 dpi) bez warstwy tekstu: ekstrakcja A = raster natywny +
digit_raster.krzywa/kalibracja (K01.6 bez zmian), ekstrakcja B = render MuPDF 600 dpi + własny estymator (środek serii kolumny).
Zakaz ΔPRE: kod czyta wyłącznie wiersze obrazu < karta.zakaz.wiersz_od_px; render B ma clip do tej granicy.
Moc i energia: funkcje k03_4 (bez zmian). Reguła strefy: k06_7.szacunek_T_strefy z kₚ_CAL, p(t) z 0D zamkniętej komory.
Uruchomienie:  python -X utf8 -m arcflash.k08_3 [--runs runs]
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import re
import shutil
import sys
from pathlib import Path

import fitz
import numpy as np
from scipy import ndimage

from . import dataset
from . import digit_raster as DR
from . import k03_4 as K34
from . import k06_7 as K67
from . import k08_2 as K82
from . import luk
from .digit_karta import wzgl, zapisz_json
from .digit_wspolne import odl_norm, zapisz_csv
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K08_3_specyfikacja.md"
KARTA_REL = "inputs/przypadki/TANAKA-E3/rys2_karta.json"
WYC_REL = "zrodla/Tanaka2008_wyciag_P10.json"
KARTA_E3_REL = "inputs/przypadki/TANAKA-E3/karta.json"
PRACA_REL = "rejestr/praca_ai.jsonl"
PDF_REL, PDF_SHA = K82.PDF_REL, K82.PDF_SHA
MANIFEST_REL = K82.MANIFEST_REL
KP_CAL = K82.KP_CAL
H_S = K34.H_S
STRONA_OFFSET = 1560                       # indeks strony PDF = strona publikacji − 1560 (s. 1562 = PDF strona 3)
BOKI = (0.10, 0.20, 0.25, 0.27, 0.30, 0.35, 0.40, 0.45, 0.50)
T_MAX_K = K67.T_KARTY_GAZU_K               # 2000 K
PROG_K7 = 0.10
PROG_AB_MAX_PX, PROG_AB_P95_PX = 2.5, 1.0
PROG_ZEGAR_S = 1e-3
MARGINES_LUKI_PX = 5.0
MIN_SKLADOWA_A_PX = 20
OTWARCIE_A_PX, OTWARCIE_B_PX = 3, 5
WYS_KRESKI_PX, SZER_KRESKI_MAX_PX, MIN_KRESEK = 2, 5, 5   # K08.3b A2: kreski linii zera rys. 2 (2 px wysokości, 3–5 px szerokości)
PROG_MASKI_A = 127.5                                   # maska narzędzia K01.6 dla czerni: pokrycie ≥ 0,5 ⇔ szarość ≤ 127,5
OKNO_ZER_S = (2e-3, 95e-3)
DPI_PT = 72.0
KANALY = {"TANAKA-E3-u": "napiecie", "TANAKA-E3-i": "prad", "TANAKA-E3-P": "moc", "TANAKA-E3-ENG": "energia"}
SI_ENERGII = {"J": 1.0, "kJ": 1e3, "MJ": 1e6}
WIELKOSC_JEDNOSTKI = {**{u: q for q, d in dataset.UNITS.items() for u in d}, **{u: "energia" for u in SI_ENERGII}}
SI_NAZWA = {**dataset.SI, "energia": "J"}
PORT = "TANAKA2008/E3/luk"
ETYKIETA = "jawne, bez powiernika; agent widział dane wejściowe i referencję w tej samej publikacji"
CHARAKTER = "digitalizacja rysunku publikacji (Tanaka 2008, rys. 2, raster)"
ODCZYTY = {"wywolania_obraz": 0, "wiersze_max": 0}


class K083Error(ValueError):
    def __init__(self, kod: str, msg: str, odczyty: dict | None = None):
        super().__init__(f"{kod}: {msg}")
        self.kod, self.odczyty = kod, odczyty or {}


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _w(x):
    return x["wartosc"] if isinstance(x, dict) else x


def _pasma(v: np.ndarray) -> list[tuple[int, int]]:
    return DR._pasma(v)


# ======================= karta: walidacja przed odczytem pikseli =======================
def skala(karta: dict) -> dict:
    z = karta["zrodlo"]
    x0, y0, x1, y1 = z["bbox_pt"]
    W, H = z["obraz_px"]
    return {"s_x": W / (x1 - x0), "s_y": H / (y1 - y0), "x0": x0, "y0": y0, "W": W, "H": H}


def waliduj_karte(karta: dict) -> dict:
    """Zakaz ΔPRE, kanały, jednostki, etykiety. Odmowa przed jakimkolwiek odczytem pikseli."""
    zak = int(karta["zakaz"]["wiersz_od_px"])
    ids = [p["kanal_id"] for p in karta["panele"]]
    if sorted(ids) != sorted(KANALY) or any("PRE" in k.upper() for k in ids):
        raise K083Error("E_KANALY", f"kanały karty {ids} ≠ dozwolone {sorted(KANALY)}")
    for p in karta["panele"]:
        r0, r1 = p["wiersze_px"]
        if r1 > zak or r0 < 1 or r0 >= r1:
            raise K083Error("E_ZAKAZ_PRE", f"{p['kanal_id']}: wycinek wierszy [{r0}; {r1}) przecina zakaz (od {zak}) lub jest pusty",
                            {"wiersze_odczytane_poza_zakazem": 0})
        for z in p.get("strefy_px", []):
            if z["obszar"][3] > zak:
                raise K083Error("E_ZAKAZ_PRE", f"{p['kanal_id']}: strefa {z['opis']} przecina zakaz")
    for p in karta["panele"]:
        u = p.get("jednostka")
        if not u:
            raise K083Error("E_BRAK_JEDNOSTKI", f"{p['kanal_id']}: panel bez jednostki osi Y")
        q = WIELKOSC_JEDNOSTKI.get(u)
        rola = KANALY[p["kanal_id"]]
        if q != rola or p.get("wielkosc") != rola:
            inne = {v for k, v in KANALY.items() if k != p["kanal_id"]}
            kod = "E_ZAMIENIONE_OSIE" if q in inne else "E_JEDNOSTKA_OSI"
            raise K083Error(kod, f"{p['kanal_id']} (rola {rola}): panel z jednostką {u!r} ({q}), wielkość {p.get('wielkosc')!r}")
        if f"[{u}]" not in str(p.get("etykieta_osi", "")):
            raise K083Error("E_JEDNOSTKA_OSI", f"{p['kanal_id']}: jednostka {u!r} nie występuje w etykiecie osi {p.get('etykieta_osi')!r}")
        if len(p["etykiety_y"]) < 3:
            raise K083Error("E_KALIBRACJA", f"{p['kanal_id']}: {len(p['etykiety_y'])} etykiet Y (wymagane ≥ 3)")
    ox = karta["os_x"]
    if ox.get("jednostka") != "s" or len(ox["etykiety"]) < 3:
        raise K083Error("E_BRAK_JEDNOSTKI" if not ox.get("jednostka") else "E_KALIBRACJA", "oś x: jednostka s i ≥ 3 etykiety")
    return {"zakaz_od_px": zak, "kanaly": ids}


def wspolczynnik_si(p: dict) -> float:
    if p["wielkosc"] == "energia":
        return SI_ENERGII[p["jednostka"]]
    return dataset.to_si(1.0, p["jednostka"], p["wielkosc"])


# ======================= odczyt obrazu (jedyny dostęp do pikseli) =======================
def obraz(doc, karta: dict) -> np.ndarray:
    """Obraz xref jako szarość, WYŁĄCZNIE wiersze [0; zakaz). SHA surowego strumienia = karta."""
    z = karta["zrodlo"]
    xr = int(z["xref"])
    import hashlib
    sha = hashlib.sha256(doc.xref_stream_raw(xr)).hexdigest()
    if sha != z["sha256_strumienia_xref"]:
        raise K083Error("E_OBRAZ", f"SHA strumienia xref {xr} {sha[:12]}… ≠ karta")
    pm = fitz.Pixmap(doc, xr)
    if pm.n != 1 or pm.alpha:
        pm = fitz.Pixmap(fitz.csGRAY, pm)
    if [pm.width, pm.height] != list(z["obraz_px"]):
        raise K083Error("E_OBRAZ", f"rozmiar {pm.width}×{pm.height} ≠ karta {z['obraz_px']}")
    zak = int(karta["zakaz"]["wiersz_od_px"])
    a = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width)[:zak].astype(float).copy()
    del pm
    ODCZYTY["wywolania_obraz"] += 1
    ODCZYTY["wiersze_max"] = max(ODCZYTY["wiersze_max"], a.shape[0])
    return a


def render_B(page, karta: dict) -> dict:
    sk = skala(karta)
    x0, y0, x1, _ = karta["zrodlo"]["bbox_pt"]
    y_zak = y0 + int(karta["zakaz"]["wiersz_od_px"]) / sk["s_y"]
    clip = fitz.Rect(x0, y0, x1, y_zak)
    dpi = int(karta["dpi_B"])
    pm = page.get_pixmap(dpi=dpi, clip=clip, alpha=False, colorspace=fitz.csGRAY)
    img = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width).astype(float)
    k = dpi / DPI_PT
    return {"img": img, "k": k, "px0": pm.x, "py0": pm.y, "clip_pt": [x0, y0, x1, y_zak], "f": k / sk["s_x"],
            "kol": lambda c: (x0 + c / sk["s_x"]) * k - pm.x, "wiersz": lambda r: (y0 + r / sk["s_y"]) * k - pm.y}


# ======================= ekstrakcja A (raster natywny, K01.6) =======================
def znaczniki_x_A(img: np.ndarray, karta: dict) -> dict:
    g0, g1 = karta["os_x"]["szarosc_A"]
    udz = float(karta["os_x"]["udzial_min"])
    srodki = []
    for p in karta["panele"]:
        r0, r1 = p["wiersze_px"]
        c0, c1 = p["kolumny_px"]
        sub = img[r0:r1, c0:c1]
        n = ((sub >= g0) & (sub <= g1)).sum(axis=0)
        srodki.append([c0 + (a + b + 1) / 2.0 for a, b in _pasma(n >= udz * (r1 - r0))])
    return {"na_panel": srodki, "znaczniki": _skupienia(srodki, 3.0)}


def _skupienia(listy: list[list[float]], tol: float) -> list[float]:
    """Środki z ≥ 2 paneli w odległości ≤ tol → mediana skupienia."""
    pts = sorted((x, i) for i, l in enumerate(listy) for x in l)
    sk, out = [], []
    for x, i in pts:
        if sk and x - sk[-1][0] <= tol:
            sk.append((x, i))
        else:
            if sk:
                out.append(sk)
            sk = [(x, i)]
    if sk:
        out.append(sk)
    return [float(np.median([x for x, _ in s])) for s in out if len({i for _, i in s}) >= 2]


def podzialki_y_A(img: np.ndarray, kol: int, r0: int, r1: int) -> list[float]:
    return [r0 + (a + b + 1) / 2.0 for a, b in _pasma(img[r0:r1, kol] < DR.CIEMNY)]


def kalibracja_A(img: np.ndarray, karta: dict) -> dict:
    sk = skala(karta)
    s = sk["s_x"]
    zx = znaczniki_x_A(img, karta)
    c0 = min(p["kolumny_px"][0] for p in karta["panele"])
    c1 = max(p["kolumny_px"][1] for p in karta["panele"])
    out = {"s_px_na_pt": s, "x_znaczniki_na_panel": zx["na_panel"]}
    try:
        out["x"] = DR.kalibracja([{"srodek": e["kol_px"] / s, "wartosc": e["wartosc"]} for e in karta["os_x"]["etykiety"]],
                                 zx["znaczniki"], 0.0, s, c1 - c0)
    except DR.Odmowa as e:
        raise K083Error(e.kod, f"oś x (A): {e.opis}")
    for p in karta["panele"]:
        r0, r1 = p["wiersze_px"]
        pod = podzialki_y_A(img, int(karta["kolumna_sondy_y_px"]), r0, r1)
        try:
            out[p["kanal_id"]] = DR.kalibracja([{"srodek": e["wiersz_px"] / s, "wartosc": e["wartosc"]} for e in p["etykiety_y"]],
                                               pod, 0.0, s, r1 - r0) | {"podzialki_px": pod}
        except DR.Odmowa as e:
            raise K083Error(e.kod, f"{p['kanal_id']} (A): {e.opis}")
    return out


def pasmo_zera_A(bin_: np.ndarray) -> tuple[int | None, int]:
    """K08.3b A2: pierwszy wiersz pasma linii zera = dominanta pierwszych wierszy izolowanych kresek (składowe maski przed otwarciem,
    wysokość 2 px, szerokość ≤ 5 px); < 5 kresek → brak pasma. Zwraca (z, liczba kresek)."""
    lab, _ = ndimage.label(bin_, structure=np.ones((3, 3)))
    w = [sl[0].start for sl in ndimage.find_objects(lab)
         if sl[0].stop - sl[0].start == WYS_KRESKI_PX and sl[1].stop - sl[1].start <= SZER_KRESKI_MAX_PX]
    if len(w) < MIN_KRESEK:
        return None, len(w)
    v, c = np.unique(w, return_counts=True)
    return int(v[np.argmax(c)]), len(w)


def srodek_serii(a: int, b: int, z: int | None) -> tuple[float, int] | None:
    """K08.3b A1/A2: środek serii wierszy [a; b) z korektą pasma linii zera [z; z+2). Brzeg serii na zewnętrznym wierszu pasma →
    brzeg = środek przedziału niepewności (z+1). None: seria w całości w paśmie (sama kreska). Zwraca (środek, liczba korekt)."""
    kor = 0
    if z is not None:
        if a >= z and b <= z + WYS_KRESKI_PX:
            return None
        if a == z and b > z + WYS_KRESKI_PX:
            a, kor = z + 1, kor + 1
        if b == z + WYS_KRESKI_PX and a < z:
            b, kor = z + 1, kor + 1
    return (a + b) / 2.0, kor


def ekstrakcja_A(img: np.ndarray, karta: dict, p: dict, kal: dict) -> dict:
    sk = skala(karta)
    s = sk["s_x"]
    r0, r1 = p["wiersze_px"]
    c0, c1 = p["kolumny_px"]
    sub = img[r0 - 1:r1 + 1, c0 - 1:c1 + 1].copy()
    sub[sub > float(karta["prog_czerni_A"])] = 255.0
    bin_ = sub < 128.0                                                   # Uzupełnienie 1: kreski linii zera (2 px) — otwarcie 3×3
    z, n_kresek = pasmo_zera_A(bin_)                                     # K08.3b A2: pasmo z kresek przed otwarciem
    sub[bin_ & ~ndimage.binary_opening(bin_, structure=np.ones((OTWARCIE_A_PX, OTWARCIE_A_PX)))] = 255.0
    lab, n = ndimage.label(sub < 128.0, structure=np.ones((3, 3)))       # i składowe < 20 px
    rozm = ndimage.sum(sub < 128.0, lab, range(1, n + 1))
    male = np.isin(lab, 1 + np.flatnonzero(rozm < MIN_SKLADOWA_A_PX))
    sub[male] = 255.0
    rgb = np.repeat(sub[:, :, None], 3, axis=2)
    H, W = sub.shape
    rb = {"gora": (0, 0), "dol": (H - 1, H - 1), "lewa": (0, 0), "prawa": (W - 1, W - 1)}
    strefy = [[v / s for v in z["obszar"]] for z in p.get("strefy_px", [])]
    kk = {"kolor": "#000000", "szerokosc_pt": float(p["szerokosc_linii_px"]) / s}
    if p.get("uciecie"):
        kk["uciecie"] = p["uciecie"]
    try:
        g = DR.krzywa(rgb, rb, kk, strefy, s, float(c0 - 1), float(r0 - 1))
    except DR.Odmowa as e:
        raise K083Error(e.kod, f"{p['kanal_id']} (A): {e.opis}")
    # K08.3b A1: punkt kolumny = środek serii wybranej przez narzędzie (seria zawierająca jego punkt); A2: korekta pasma linii zera
    maska = sub <= PROG_MASKI_A
    xs, ys, jj, n_kor, n_pom, n_konw = [], [], [], 0, 0, 0
    for x, yk in zip(g["x_px"], g["y_px"]):
        j = int(x)
        ser = [(a, b + 1) for a, b in _pasma(maska[:, j]) if a <= yk < b + 1]
        if len(ser) != 1:
            raise K083Error("E_SERIA", f"{p['kanal_id']} (A): kolumna {j}: {len(ser)} serii z punktem narzędzia")
        sr = srodek_serii(ser[0][0], ser[0][1], z)
        if sr is None:
            n_pom += 1
            continue
        n_kor += sr[1]
        n_konw += abs(yk - sum(ser[0]) / 2.0) > 0.5
        xs.append(x)
        ys.append(sr[0])
        jj.append(j - 1)
    kx, ky = kal["x"], kal[p["kanal_id"]]
    fsi = wspolczynnik_si(p)
    cols = np.asarray(xs) + (c0 - 1)
    rows = np.asarray(ys) + (r0 - 1)
    t = kx["a"] + kx["b"] * cols
    y = (ky["a"] + ky["b"] * rows) * fsi
    luki_kol = [(jj[i - 1], jj[i]) for i in range(1, len(jj)) if jj[i] - jj[i - 1] > DR.LUKA_KOLUMN + 1]
    luki = [[kx["a"] + kx["b"] * (c0 + a + 0.5), kx["a"] + kx["b"] * (c0 + b + 0.5)] for a, b in luki_kol]
    prz = [[kx["a"] + kx["b"] * (c0 + a), kx["a"] + kx["b"] * (c0 + b + 1), e] for a, b, e in g["przedzialy_kol"]]
    return {"t": t, "y": y, "kol_px": cols, "wiersz_px": rows, "luki_s": luki, "przedzialy_s": prz,
            "kolumny_niejednoznaczne": g["kolumny_niejednoznaczne"], "kolumny_wierzcholkow": g["kolumny_wierzcholkow"],
            "kolumny_kresek_pionowych": g["kolumny_kresek_pionowych"], "wykluczone_skladowe": g["wykluczone_tekst"],
            "konwencja": "środek serii (K08.3b A1)", "pasmo_zera_wiersz_px": None if z is None else z + r0 - 1, "n_kresek_zera": n_kresek,
            "kolumny_korekty_pasma": n_kor, "kolumny_pominiete_pasmo": n_pom, "kolumny_konwencji_K016": int(n_konw)}


# ======================= ekstrakcja B (render 600 dpi, własny estymator) =======================
def _mnk(xs, ys) -> tuple[float, float]:
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    b = float(np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2))
    return float(y.mean() - b * x.mean()), b


def _kal_B(etyk_px: list[tuple[float, float]], znaczniki: list[float], tol_px: float, dl_px: float, nazwa: str) -> dict:
    pary = []
    for pos, v in etyk_px:
        if not znaczniki:
            break
        z = min(znaczniki, key=lambda q: abs(q - pos))
        if abs(z - pos) <= tol_px:
            pary.append((z, v))
    if len(pary) < 3 or len({z for z, _ in pary}) != len(pary):
        raise K083Error("E_KALIBRACJA", f"{nazwa} (B): {len(pary)} par etykieta–znacznik (wymagane ≥ 3, bez powtórzeń)")
    a, b = _mnk([z for z, _ in pary], [v for _, v in pary])
    res = max(abs(v - (a + b * z)) for z, v in pary) / (abs(b) * dl_px) * 100
    if res > DR.PROG_NIELINIOWOSCI:
        raise K083Error("E_KALIBRACJA", f"{nazwa} (B): oś nieliniowa (reszta {res:.2f}%)")
    return {"a": a, "b": b, "n_podzialek": len(pary), "reszta_max_pp": res, "pary_px": [[float(z), float(v)] for z, v in pary]}


def kalibracja_B(R: dict, karta: dict) -> dict:
    img, k = R["img"], R["k"]
    g0, g1 = karta["os_x"]["szarosc_B"]
    udz = float(karta["os_x"]["udzial_min"])
    listy = []
    for p in karta["panele"]:
        rb0, rb1 = int(math.ceil(R["wiersz"](p["wiersze_px"][0]))), int(math.floor(R["wiersz"](p["wiersze_px"][1])))
        cb0, cb1 = int(math.ceil(R["kol"](p["kolumny_px"][0]))), int(math.floor(R["kol"](p["kolumny_px"][1])))
        sub = img[rb0:rb1, cb0:cb1]
        n = ((sub >= g0) & (sub <= g1)).sum(axis=0)
        listy.append([cb0 + (a + b + 1) / 2.0 for a, b in _pasma(n >= udz * (rb1 - rb0))])
    zx = _skupienia(listy, 3.0 * R["f"])
    c0 = R["kol"](min(p["kolumny_px"][0] for p in karta["panele"]))
    c1 = R["kol"](max(p["kolumny_px"][1] for p in karta["panele"]))
    out = {"x": _kal_B([(R["kol"](e["kol_px"]), e["wartosc"]) for e in karta["os_x"]["etykiety"]], zx, 3.0 * k, c1 - c0, "oś x"),
           "x_znaczniki_na_panel": listy}
    kol = int(round(R["kol"](karta["kolumna_sondy_y_px"] + 0.5)))
    for p in karta["panele"]:
        rb0, rb1 = R["wiersz"](p["wiersze_px"][0]), R["wiersz"](p["wiersze_px"][1])
        a0, a1 = int(math.ceil(rb0)), int(math.floor(rb1))
        pod = [a0 + (a + b + 1) / 2.0 for a, b in _pasma(img[a0:a1, kol] < float(karta["prog_maski_B"]))]
        out[p["kanal_id"]] = _kal_B([(R["wiersz"](e["wiersz_px"]), e["wartosc"]) for e in p["etykiety_y"]], pod, 3.0 * k, rb1 - rb0,
                                    p["kanal_id"]) | {"podzialki_px": pod}
    return out


def pasmo_zera_B(m: np.ndarray, f: float) -> tuple[tuple[int, int] | None, int]:
    """K08.3b Uzupełnienie 1: pasmo linii zera w renderze B = [dominanta pierwszego wiersza; dominanta wiersza za ostatnim) składowych
    maski przed otwarciem o wysokości ≤ ⌈2f⌉+1 i szerokości ≤ ⌈5f⌉+1 px B; < 5 składowych → brak pasma. Zwraca (pasmo, liczba kresek)."""
    lab, _ = ndimage.label(m, structure=np.ones((3, 3)))
    hmax, wmax = math.ceil(WYS_KRESKI_PX * f) + 1, math.ceil(SZER_KRESKI_MAX_PX * f) + 1
    sl = [s for s in ndimage.find_objects(lab) if s[0].stop - s[0].start <= hmax and s[1].stop - s[1].start <= wmax]
    if len(sl) < MIN_KRESEK:
        return None, len(sl)

    def dom(v):
        u, c = np.unique(v, return_counts=True)
        return int(u[np.argmax(c)])
    return (dom([s[0].start for s in sl]), dom([s[0].stop for s in sl])), len(sl)


def slad_zera_B(m: np.ndarray, pasmo: tuple[int, int] | None, h_max: int, w_max: int) -> tuple[dict, list[int]]:
    """K08.3d §2: krótkie serie kolumn (≤ h_max) przecinające pasmo łączone w poziome ciągi (seria dołącza do serii kolumny poprzedniej,
    z którą ma wspólny wiersz; kolumna bez takiej serii kończy ciąg). Ciąg dłuższy niż w_max kolumn = ślad krzywej przy zerze, krótszy
    lub równy = kreska linii zera. Zwraca ({kolumna: zbiór serii (a, b) śladu}, długości wszystkich ciągów)."""
    if pasmo is None:
        return {}, []
    ciagi, akt = [], {}
    for j in range(m.shape[1]):
        nowe = {}
        for a, b in _pasma(m[:, j]):
            if b - a + 1 <= h_max and a < pasmo[1] and b + 1 > pasmo[0]:
                cid = next((c for c, (pa, pb) in akt.items() if a <= pb and b >= pa), None)
                if cid is None:
                    cid = len(ciagi)
                    ciagi.append([])
                ciagi[cid].append((j, a, b))
                nowe[cid] = (a, b)
        akt = nowe
    slad: dict[int, set] = {}
    for c in ciagi:
        if c[-1][0] - c[0][0] + 1 > w_max:
            for j, a, b in c:
                slad.setdefault(j, set()).add((a, b))
    return slad, [c[-1][0] - c[0][0] + 1 for c in ciagi]


def wybor_serii_B(serie: list[tuple[int, int]], prev: float | None, pasmo: tuple[int, int] | None, h_max: int,
                  slad=()) -> tuple[float, int] | None:
    """Serie kolumny [(a, b)] (wiersze włącznie) → (środek, długość) wybranej. Kreska linii zera (seria o długości ≤ h_max przecinająca
    pasmo) nie jest kandydatem (K08.3b Uzupełnienia 1–2, reguła A2(i)), chyba że należy do śladu krzywej przy zerze (`slad`, K08.3d §2);
    pierwsza kolumna: najdłuższa, dalej: najbliższa poprzedniemu punktowi. None: brak kandydatów."""
    nk = [(a, b) for a, b in serie
          if pasmo is None or not (b - a + 1 <= h_max and a < pasmo[1] and b + 1 > pasmo[0])]
    sr = [((a + b + 1) / 2.0, b - a + 1) for a, b in serie if (a, b) in nk or (a, b) in slad]
    if not sr:
        return None
    return max(sr, key=lambda q: q[1]) if prev is None else min(sr, key=lambda q: abs(q[0] - prev))


def ekstrakcja_B(R: dict, karta: dict, p: dict, kal: dict) -> dict:
    img, f = R["img"], R["f"]
    rb0, rb1 = int(math.ceil(R["wiersz"](p["wiersze_px"][0]))), int(math.floor(R["wiersz"](p["wiersze_px"][1])))
    cb0, cb1 = int(math.ceil(R["kol"](p["kolumny_px"][0]))), int(math.floor(R["kol"](p["kolumny_px"][1])))
    m = img[rb0:rb1, cb0:cb1] < float(karta["prog_maski_B"])
    pasmo, n_kresek = pasmo_zera_B(m, f)
    m = ndimage.binary_opening(m, structure=np.ones((OTWARCIE_B_PX, OTWARCIE_B_PX)))
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    rozm = ndimage.sum(m, lab, range(1, n + 1))
    strefy = [[R["kol"](z["obszar"][0]) - cb0, R["wiersz"](z["obszar"][1]) - rb0, R["kol"](z["obszar"][2]) - cb0,
               R["wiersz"](z["obszar"][3]) - rb0] for z in p.get("strefy_px", [])]
    usun = 0
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        r_, c_ = sl
        w_str = any(c_.start >= z[0] and c_.stop <= z[2] and r_.start >= z[1] and r_.stop <= z[3] for z in strefy)
        if rozm[i - 1] < 20.0 * f * f or w_str:
            m[lab == i] = False
            usun += 1
    h_max, w_max = math.ceil(WYS_KRESKI_PX * f) + 1, math.ceil(SZER_KRESKI_MAX_PX * f) + 1
    slad, ciagi = slad_zera_B(m, pasmo, h_max, w_max)                    # K08.3d §2: ślad przy zerze ≠ kreska
    kol, ys, prev, n_pom = [], [], None, 0
    for j in range(m.shape[1]):
        serie = _pasma(m[:, j])
        if not serie:
            continue
        wyb = wybor_serii_B(serie, prev, pasmo, math.ceil(WYS_KRESKI_PX * f) + 1, slad.get(j, ()))
        if wyb is None:
            n_pom += 1
            continue
        prev = wyb[0]
        kol.append(j)
        ys.append(wyb[0])
    if not kol:
        raise K083Error("E_BRAK_KRZYWEJ", f"{p['kanal_id']} (B): brak pikseli krzywej")
    kx, ky = kal["x"], kal[p["kanal_id"]]
    fsi = wspolczynnik_si(p)
    xs = np.asarray(kol, float) + cb0 + 0.5
    yb = np.asarray(ys, float) + rb0
    lim = 3.0 * f + 1
    luki = [[kx["a"] + kx["b"] * (cb0 + kol[i - 1] + 0.5), kx["a"] + kx["b"] * (cb0 + kol[i] + 0.5)]
            for i in range(1, len(kol)) if kol[i] - kol[i - 1] > lim]
    return {"t": kx["a"] + kx["b"] * xs, "y": (ky["a"] + ky["b"] * yb) * fsi, "luki_s": luki, "usuniete_skladowe": usun,
            "pasmo_zera_B": None if pasmo is None else [pasmo[0] + rb0, pasmo[1] + rb0], "n_kresek_zera": n_kresek,
            "kolumny_pominiete_pasmo": n_pom, "kolumny_sladu_zera": len(slad),
            "ciagi_pasma": {"n": len(ciagi), "dlugosci_kolumn": sorted(ciagi), "w_max_px_B": w_max, "h_max_px_B": h_max,
                            "n_sladu": sum(L > w_max for L in ciagi)}}


# ======================= rozrzut A–B (px natywne) =======================
def rozrzut_AB(A: dict, B: dict, p: dict, kalA: dict) -> dict:
    kx, ky = kalA["x"], kalA[p["kanal_id"]]
    fsi = wspolczynnik_si(p)
    bx = (np.asarray(B["t"]) - kx["a"]) / kx["b"]
    by = (np.asarray(B["y"]) / fsi - ky["a"]) / ky["b"]
    ax, ay = np.asarray(A["kol_px"]), np.asarray(A["wiersz_px"])
    m = (bx >= ax.min()) & (bx <= ax.max())
    for z in p.get("strefy_px", []):
        c0, r0, c1, r1 = z["obszar"]
        m &= ~((bx >= c0) & (bx <= c1) & (by >= r0) & (by <= r1))
    for g in list(A["luki_s"]) + list(B["luki_s"]):
        g0 = (g[0] - kx["a"]) / kx["b"] - MARGINES_LUKI_PX
        g1 = (g[1] - kx["a"]) / kx["b"] + MARGINES_LUKI_PX
        m &= ~((bx >= g0) & (bx <= g1))
    d = odl_norm(bx[m], by[m], ax, ay, 1.0, 1.0)
    mx, p95 = float(d.max()), float(np.percentile(d, 95))
    return {"max_px": mx, "p95_px": p95, "sr_px": float(d.mean()), "n_B": int(len(B["t"])), "n_A": int(len(A["t"])),
            "n_B_ocenianych": int(m.sum()), "status": "PASS" if (mx <= PROG_AB_MAX_PX and p95 <= PROG_AB_P95_PX) else "FAIL"}


# ======================= moc, energia, zegar =======================
def energia(sU: dict, sI: dict, T: float | None = None) -> dict:
    """E = ∫₀ᵀ u*·i* dt (k03_4, okno od zera)."""
    segs = [K34.odcinki(sU["t"], sU["y"]), K34.odcinki(sI["t"], sI["y"])]
    if T is None:
        T = K34.koniec_okna(sU["t"], sI["t"])
    if min(float(np.min(sU["t"])), float(np.min(sI["t"]))) > 0.0:
        raise K083Error("E_EKSTRAPOLACJA", "ścieżki nie pokrywają t = 0")
    return {"T": T, "E_J": K34.calka(segs, 0.0, T), "segs": segs}


def zera(t, y, a: float, b: float) -> list[float]:
    t, y = np.asarray(t, float), np.asarray(y, float)
    out = []
    for k in range(len(t) - 1):
        if a <= t[k] <= b and y[k] != 0 and y[k] * y[k + 1] < 0:
            out.append(float(t[k] + (t[k + 1] - t[k]) * y[k] / (y[k] - y[k + 1])))
        elif a <= t[k] <= b and y[k] == 0 and k > 0 and y[k - 1] * y[k + 1] < 0:
            out.append(float(t[k]))
    return out


def zegar(A_u: dict, A_i: dict, q_I: float) -> dict:
    zi = zera(A_i["t"], A_i["y"], *OKNO_ZER_S)
    zu = zera(A_u["t"], A_u["y"], OKNO_ZER_S[0] - 5e-3, OKNO_ZER_S[1] + 5e-3)
    if not zi or not zu:
        raise K083Error("E_ZEGAR", "brak zer prądu lub zmian znaku napięcia")
    dt_ = [min((u - z for u in zu), key=abs) for z in zi]
    ti, yi = np.asarray(A_i["t"]), np.asarray(A_i["y"])
    k = np.flatnonzero((ti > -5e-3) & (np.abs(yi) > 3.0 * q_I))
    t_start = float(ti[k[0]]) if k.size else None
    okresy = [zi[j + 2] - zi[j] for j in range(len(zi) - 2)]
    tz = zi[-1]
    segI = K34.odcinki(ti, yi)
    rms = math.sqrt(K34.calka([segI, segI], 0.0, tz) / tz)
    mx = float(max(abs(v) for v in dt_))
    return {"zera_I_s": zi, "dt_s": dt_, "max_abs_dt_s": mx, "prog_s": PROG_ZEGAR_S, "status": "PASS" if mx <= PROG_ZEGAR_S else "FAIL",
            "poczatek_pradu_s": t_start, "okres_sr_s": float(np.mean(okresy)) if okresy else None, "I_rms_A": rms,
            "I_rms_przedzial_s": [0.0, tz]}


def plateau(s: dict, a: float, b: float) -> dict:
    seg = K34.odcinki(s["t"], s["y"])
    t, y = np.asarray(s["t"]), np.asarray(s["y"])
    w = (t >= a) & (t <= b)
    return {"srednia_J": K34.calka([seg], a, b) / (b - a), "min_J": float(y[w].min()), "max_J": float(y[w].max()), "okno_s": [a, b]}


# ======================= reguła strefy R-E3-4 =======================
def regula_strefy(t, P, karta_e3: dict, kp: float = KP_CAL) -> dict:
    geo = K82.geometria(karta_e3)
    V = K82.wzorzec(geo["r"], geo["L1"], geo["L2"])["V_m3"]
    g, p0, T0 = float(_w(karta_e3["gamma"])), float(_w(karta_e3["p0_Pa"])), float(_w(karta_e3["T0_K"]))
    t, P = np.asarray(t, float), np.asarray(P, float)
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t))])
    p = p0 + (g - 1.0) * kp * E / V
    c = np.asarray(geo["luk"], float)
    boki = {}
    for a in BOKI:
        rogi = [c + a / 2 * np.array([sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        miesci = all(K82.w_domenie(r_, geo) for r_ in rogi)
        T = K67.szacunek_T_strefy(t, kp * P, p, a ** 3, T0, p0, g)
        boki[f"{a:g}"] = {"V_z_m3": a ** 3, "miesci_sie": miesci, "T_max_K": float(np.max(T)), "T_k_K": float(T[-1])}
    ok = [a for a in BOKI if boki[f"{a:g}"]["miesci_sie"] and boki[f"{a:g}"]["T_max_K"] <= T_MAX_K]
    pk = float(p[-1]) / p0

    def E_gw(Vz):
        pr = (T_MAX_K / T0) ** (g / (g - 1.0 + V / Vz))
        return (pr - 1.0) * p0 * V / ((g - 1.0) * kp)
    Vz_gw = V / (g * math.log(T_MAX_K / T0) / math.log(pk) - (g - 1.0)) if pk > 1 else None
    V_prz = 16.0 * geo["r"] ** 3 / 3.0
    return {"status": f"bok {min(ok):g}" if ok else "BLOCKED", "bok_m": min(ok) if ok else None, "boki": boki,
            "a_max_m": geo["r"] * math.sqrt(2.0), "T_max_reguly_K": T_MAX_K, "kp": kp, "V_m3": V, "gamma": g, "p0_Pa": p0, "T0_K": T0,
            "E_rek_T_J": float(E[-1]), "p_k_Pa": float(p[-1]),
            "diagnostyka": {"E_gw_J": {"0.27": E_gw(0.27 ** 3), "0.3": E_gw(0.30 ** 3), "0.35": E_gw(0.35 ** 3), "przeciecie": E_gw(V_prz)},
                            "V_z_gw_m3": Vz_gw, "udzial_V_z_gw": (Vz_gw / V) if Vz_gw else None, "V_przeciecia_m3": V_prz,
                            "T_k_przeciecie_K": T0 * pk ** ((g - 1.0 + V / V_prz) / g), "T_k_cala_V_K": T0 * pk ** (g / g),
                            "wzor": "T_k = T0·(p_k/p0)^((γ−1+V/V_z)/γ)"}}


# ======================= przebieg =======================
def cytaty(doc, wyc: dict) -> dict:
    out = {}
    for k, c in wyc["cytaty"].items():
        if c["warstwa"] != "tekst":
            out[k] = {"strona": c["strona"], "sprawdzony": None, "warstwa": c["warstwa"]}
            continue
        t = re.sub(r"\s+", "", doc[c["strona"] - STRONA_OFFSET].get_text())
        out[k] = {"strona": c["strona"], "sprawdzony": re.sub(r"\s+", "", c["tekst"]) in t}
    return out


def wpis_karty(praca: Path, pliki: dict) -> dict:
    wp = [json.loads(x) for x in Path(praca).read_text(encoding="utf-8").splitlines() if x.strip()]
    wp = [w for w in wp if w.get("zadanie") == "K08.3" and w.get("rodzaj") == "karta_rys2"]
    zg = [w for w in wp if all(w.get("pliki", {}).get(k) == v for k, v in pliki.items())]
    return {"n_wpisow": len(wp), "zgodny": bool(zg), "czas": zg[0]["czas"] if zg else None}


def przypadki_X(karta: dict, img: np.ndarray, out: Path) -> dict:
    kat = out / "przypadki_X"
    kat.mkdir(exist_ok=True)
    pan = {p["kanal_id"]: i for i, p in enumerate(karta["panele"])}
    X = {}

    def x1(k):
        k["panele"][pan["TANAKA-E3-ENG"]]["wiersze_px"] = [810, 1100]

    def x2(k):
        k["panele"][pan["TANAKA-E3-P"]]["jednostka"] = ""

    def x3(k):
        iu, ii = pan["TANAKA-E3-u"], pan["TANAKA-E3-i"]
        u, i = k["panele"][iu], k["panele"][ii]
        for f in ("wielkosc", "jednostka", "etykieta_osi", "wiersze_px", "etykiety_y", "strefy_px"):
            u[f], i[f] = i[f], u[f]

    def x4(k):
        for e in k["panele"][pan["TANAKA-E3-P"]]["etykiety_y"]:
            if e["wartosc"] == 4.0:
                e["wartosc"] = 5.0

    def x5(k):
        k["panele"][pan["TANAKA-E3-u"]]["wiersze_px"] = [445, 602]

    spec = {"X1": (x1, "E_ZAKAZ_PRE", None), "X2": (x2, "E_BRAK_JEDNOSTKI", None), "X3": (x3, "E_ZAMIENIONE_OSIE", None),
            "X4": (x4, "E_KALIBRACJA", "kal"), "X5": (x5, "E_POZA_RAMKA", "TANAKA-E3-u")}
    for nazwa, (fn, ocz, etap) in spec.items():
        k = copy.deepcopy(karta)
        fn(k)
        zapisz_json(kat / f"{nazwa}.json", k)
        n0 = ODCZYTY["wywolania_obraz"]
        try:
            waliduj_karte(k)
            if etap == "kal":
                kalibracja_A(img, k)
            elif etap:
                kal = kalibracja_A(img, k)
                ekstrakcja_A(img, k, next(p for p in k["panele"] if p["kanal_id"] == etap), kal)
            kod, opis = None, "brak odmowy"
        except K083Error as e:
            kod, opis = e.kod, str(e)
        X[nazwa] = {"oczekiwany": ocz, "kod": kod, "opis": opis, "status": "PASS" if kod == ocz else "FAIL",
                    "nowe_odczyty_obrazu": ODCZYTY["wywolania_obraz"] - n0, "karta": f"<przebieg>/przypadki_X/{nazwa}.json"}
    return X


def _przebieg(out: Path, res: dict, root: Path) -> None:
    K = res["kontrole"]
    karta = _json(root / KARTA_REL)
    wyc = _json(root / WYC_REL)
    ke3 = _json(root / KARTA_E3_REL)
    wej = out / "wejscia"
    wej.mkdir()
    kopie = {}
    for rel in (KARTA_REL, WYC_REL, KARTA_E3_REL):
        d = wej / rel.replace("/", "__")
        shutil.copyfile(root / rel, d)
        kopie[rel] = {"kopia": wzgl(d, out, root), "sha256": sha256_file(d), "sha256_zrodla": sha256_file(root / rel)}
    res["wejscia"] = kopie
    # K1
    try:
        K["K1"] = {"status": "PASS"} | K82.sprawdz_zamrozenie(root / MANIFEST_REL, root / PRACA_REL, root)
    except K82.K082Error as e:
        K["K1"] = {"status": "FAIL", "kod": e.kod, "opis": str(e), "odczyty": e.odczyty}
    # K2
    pdf_b = (root / PDF_REL).read_bytes()
    import hashlib
    sha_pdf = hashlib.sha256(pdf_b).hexdigest()
    doc = fitz.open(stream=pdf_b, filetype="pdf")
    page = doc[karta["zrodlo"]["strona_pdf"] - 1]
    cyt = cytaty(doc, wyc)
    wp = wpis_karty(root / PRACA_REL, {KARTA_REL: kopie[KARTA_REL]["sha256"], WYC_REL: kopie[WYC_REL]["sha256"]})
    ok2 = (sha_pdf == PDF_SHA == karta["zrodlo"]["sha256_pdf"] == wyc["sha256"] and wp["zgodny"]
           and dt.datetime.fromisoformat(wp["czas"]) < dt.datetime.fromisoformat(res["started"])
           and all(c["sprawdzony"] for c in cyt.values() if c["sprawdzony"] is not None)
           and all(v["sha256"] == v["sha256_zrodla"] for v in kopie.values()))
    K["K2"] = {"status": "PASS" if ok2 else "FAIL", "sha_pdf": sha_pdf, "wpis_karty": wp, "cytaty": cyt}
    # walidacja karty (zakaz, jednostki) przed pikselami
    wal = waliduj_karte(karta)
    img = obraz(doc, karta)
    R = render_B(page, karta)
    sk = skala(karta)
    # K4 kalibracje
    kalA = kalibracja_A(img, karta)
    kalB = kalibracja_B(R, karta)
    K["K4"] = {"status": "PASS", "A": {k: {kk: v[kk] for kk in ("a", "b", "n_podzialek", "reszta_max_pp", "pary_px")} for k, v in kalA.items()
                                       if isinstance(v, dict) and "a" in v},
               "B": {k: {kk: v[kk] for kk in ("a", "b", "n_podzialek", "reszta_max_pp", "pary_px")} for k, v in kalB.items()
                     if isinstance(v, dict) and "a" in v},
               "x_znaczniki_A_na_panel": kalA["x_znaczniki_na_panel"], "x_znaczniki_B_na_panel": kalB["x_znaczniki_na_panel"],
               "jednostki": {p["kanal_id"]: p["jednostka"] for p in karta["panele"]}}
    # K3 zakaz
    zak = wal["zakaz_od_px"]
    wyc_A = {p["kanal_id"]: {"wiersze_px": p["wiersze_px"], "kolumny_px": p["kolumny_px"]} for p in karta["panele"]}
    y_zak_pt = sk["y0"] + zak / sk["s_y"]
    ok3 = (all(v["wiersze_px"][1] <= zak for v in wyc_A.values()) and R["clip_pt"][3] <= y_zak_pt + 1e-9
           and ODCZYTY["wiersze_max"] <= zak and sorted(wyc_A) == sorted(KANALY))
    K["K3"] = {"status": "PASS" if ok3 else "FAIL", "zakaz_od_px": zak, "wycinki_A": wyc_A, "clip_B_pt": R["clip_pt"],
               "wiersze_obrazu_odczytane": ODCZYTY["wiersze_max"], "kanaly": sorted(KANALY),
               "obraz_B_px": [int(R["img"].shape[1]), int(R["img"].shape[0])]}
    # K5 ekstrakcje
    kat = out / "kanaly"
    kat.mkdir()
    A, B, kan = {}, {}, {}
    for p in karta["panele"]:
        k = p["kanal_id"]
        A[k] = ekstrakcja_A(img, karta, p, kalA)
        B[k] = ekstrakcja_B(R, karta, p, kalB)
        nag = f"t_s,{p['wielkosc']}_{SI_NAZWA[p['wielkosc']]}"
        shaA = zapisz_csv(kat / f"{k}_A.csv", nag, A[k]["t"], A[k]["y"])
        shaB = zapisz_csv(kat / f"{k}_B.csv", nag, B[k]["t"], B[k]["y"])
        ab = rozrzut_AB(A[k], B[k], p, kalA)
        kan[k] = {"A": {"csv": f"<przebieg>/kanaly/{k}_A.csv", "sha256": shaA, "n": len(A[k]["t"]), "luki_s": A[k]["luki_s"],
                        "przedzialy_uciete_s": A[k]["przedzialy_s"], "kolumny_niejednoznaczne": A[k]["kolumny_niejednoznaczne"],
                        "kolumny_wierzcholkow": A[k]["kolumny_wierzcholkow"], "kolumny_kresek_pionowych": A[k]["kolumny_kresek_pionowych"],
                        "wykluczone_skladowe": A[k]["wykluczone_skladowe"],
                        **{f: A[k][f] for f in ("konwencja", "pasmo_zera_wiersz_px", "n_kresek_zera", "kolumny_korekty_pasma",
                                                "kolumny_pominiete_pasmo", "kolumny_konwencji_K016")}},
                  "B": {"csv": f"<przebieg>/kanaly/{k}_B.csv", "sha256": shaB, "n": len(B[k]["t"]), "luki_s": B[k]["luki_s"],
                        "usuniete_skladowe": B[k]["usuniete_skladowe"],
                        **{f: B[k][f] for f in ("pasmo_zera_B", "n_kresek_zera", "kolumny_pominiete_pasmo")},
                        **{f: B[k][f] for f in ("kolumny_sladu_zera", "ciagi_pasma") if f in B[k]}},
                  "rozrzut_AB": ab, "naglowek": nag, "wsp_SI": wspolczynnik_si(p)}
    K["K5"] = {"status": "PASS" if all(v["rozrzut_AB"]["status"] == "PASS" and v["B"]["n"] > 1.5 * v["A"]["n"] for v in kan.values()) else "FAIL",
               "kanaly": kan, "prog_max_px": PROG_AB_MAX_PX, "prog_p95_px": PROG_AB_P95_PX,
               "metoda_A": "raster natywny 350 dpi, próg czerni, digit_raster.krzywa (K01.6: wybór serii, kontrole); punkt = środek serii "
                           "z korektą pasma linii zera (K08.3b A1, A2)",
               "metoda_B": f"render MuPDF {karta['dpi_B']} dpi, maska < {karta['prog_maski_B']}, środek serii kolumny; kreska linii zera (seria ≤ h_max przez pasmo w ciągu ≤ w_max kolumn) odrzucona, ślad krzywej przy zerze (ciąg > w_max) zachowany (K08.3d §2)"}
    # K6 zegar
    q_I = abs(kalA["TANAKA-E3-i"]["b"]) * wspolczynnik_si(next(p for p in karta["panele"] if p["kanal_id"] == "TANAKA-E3-i"))
    K["K6"] = zegar(A["TANAKA-E3-u"], A["TANAKA-E3-i"], q_I) | {"q_I_A": q_I}
    # K7 energia
    U, I, Pw, EN = (A[k] for k in KANALY)
    T = K34.koniec_okna(U["t"], I["t"], B["TANAKA-E3-u"]["t"], B["TANAKA-E3-i"]["t"])
    eA = energia(U, I, T)
    E_dol = eA["E_J"]
    E_B = energia(B["TANAKA-E3-u"], B["TANAKA-E3-i"], T)["E_J"]
    prz_u = [g[:2] for g in U["przedzialy_s"]]
    uc = K34._uciecie_w_oknie(prz_u, T)
    if uc:
        U0 = float(wyc["wnioski"]["U0_V"])
        war = K34.warunek_pradu(eA["segs"][1], np.asarray(I["t"]), np.asarray(I["y"]), uc, q_I)
        E_gor = E_dol + K34.calka(eA["segs"], 0.0, T, tylko=uc, fun=lambda u, i: U0 * np.maximum(i, 0.0) - u * i) if war["spelniony"] else None
        uci = {"przedzialy_s": uc, "U0_V": U0, "warunek_pradu": war}
    else:
        E_gor = E_dol
        uci = {"przedzialy_s": [], "uwaga": "napięcie nieucięte (szpilka zapłonu poniżej końca osi) → E_gor = E_dol"}
    mgl = MARGINES_LUKI_PX * abs(kalA["x"]["b"])
    wyk = [[g[0] - mgl, g[1] + mgl] for k in ("TANAKA-E3-u", "TANAKA-E3-i") for g in A[k]["luki_s"] + B[k]["luki_s"]] + [list(g) for g in uc]
    sB = [K34.odcinki(B[k]["t"], B[k]["y"]) for k in ("TANAKA-E3-u", "TANAKA-E3-i")]
    E_Aw, E_Bw = K34.calka(eA["segs"], 0.0, T, wyklucz=wyk), K34.calka(sB, 0.0, T, wyklucz=wyk)
    d_rel = abs(E_Aw - E_Bw) / E_Aw
    segPA, segPB = K34.odcinki(Pw["t"], Pw["y"]), K34.odcinki(B["TANAKA-E3-P"]["t"], B["TANAKA-E3-P"]["y"])
    E_PA, E_PB = K34.calka([segPA], 0.0, T), K34.calka([segPB], 0.0, T)
    pe = next(p for p in karta["panele"] if p["kanal_id"] == "TANAKA-E3-ENG")
    plA, plB = plateau(EN, *pe["plateau_s"]), plateau(B["TANAKA-E3-ENG"], *pe["plateau_s"])
    E_ENG = plA["srednia_J"]
    e7 = (E_dol - E_ENG) / E_ENG
    E_neg = K34.calka(eA["segs"], 0.0, T, fun=lambda u, i: np.minimum(u * i, 0.0))
    K["K7"] = {"status": "PASS" if abs(e7) <= PROG_K7 else "FAIL", "okno_s": [0.0, T], "h_s": H_S, "E_dol_J": E_dol, "E_gor_J": E_gor,
               "E_B_J": E_B, "uciecie": uci, "E_ENG_J": E_ENG, "E_ENG_B_J": plB["srednia_J"], "plateau_A": plA, "plateau_B": plB,
               "e": e7, "prog": PROG_K7, "E_PWR_A_J": E_PA, "E_PWR_B_J": E_PB, "e_PWR": (E_PA - E_ENG) / E_ENG,
               "e_UI_PWR": (E_dol - E_PA) / E_PA,
               "digitalizacja": {"wykluczenia_s": wyk, "E_A_wsp_J": E_Aw, "E_B_wsp_J": E_Bw, "delta_wzgl": d_rel, "u_dig_J": d_rel * E_dol,
                                 "udzial_E_dol_poza_D_wsp": (E_dol - E_Aw) / E_dol},
               "E_ENG_w_przedziale": bool(E_dol - d_rel * E_dol <= E_ENG <= (E_gor if E_gor is not None else E_dol) + d_rel * E_dol),
               "E_ujemna_J": E_neg}
    # K8 rekord Replay
    N = int(round(T / H_S))
    t = np.arange(N + 1) * H_S
    P = K34.wartosci(eA["segs"][0], t) * K34.wartosci(eA["segs"][1], t)
    kw = out / "wejscie_P11"
    kw.mkdir()
    pc = kw / "P_TANAKA-E3.csv"
    with open(pc, "w", encoding="utf-8", newline="\n") as f:
        f.write("t_lok_s,P_W\n" + "".join(f"{float(a)!r},{float(b)!r}\n" for a, b in zip(t, P)))
    poch = {"pdf": PDF_REL, "sha256_pdf": PDF_SHA, "rysunek": "Tanaka 2008, rys. 2 (s. 1562)", "karta_rysunku": KARTA_REL,
            "sha256_karty": kopie[KARTA_REL]["sha256"], "kanaly": {k: {"A": kan[k]["A"]["sha256"]} for k in ("TANAKA-E3-u", "TANAKA-E3-i")},
            "regula": "R-E3-7: P = U·I (k03_4, cięciwa w lukach), moc po końcu zapisu = 0", "E_dol_J": E_dol, "E_gor_J": E_gor,
            "E_ENG_J": E_ENG, "rola": "E3 jawne (D03 v4)", "etykieta": ETYKIETA, "charakter": CHARAKTER}
    zapisz_json(pc.with_suffix(".json"), {"kanal": "P_W", "jednostka": "W", "zegar": "rys. 2: zero osi = początek przepływu prądu (publikacja)",
                                          "port": PORT, "t_znacznik_lok_s": 0.0, "pochodzenie": poch})
    rek = luk.replay(pc, PORT, [0.0, T])
    luk.zapisz(rek, out, "TANAKA-E3")
    kb = luk.kontrola_bilansu(rek, E_dol)
    ok8 = (kb["status"] == "zgodny" and not rek["luki_s"] and rek["port"] == PORT and rek["okno_s"] == [0.0, T] and rek["E_J"] > 0)
    K["K8"] = {"status": "PASS" if ok8 else "FAIL", "csv": wzgl(pc, out, root), "moc": "<przebieg>/moc_TANAKA-E3.csv", "port": PORT,
               "E_J": rek["E_J"], "luki_s": rek["luki_s"], "jakosc": rek["jakosc"], "kontrola_bilansu": kb, "n": int(t.size),
               "P_max_W": float(np.max(P)), "okno_s": rek["okno_s"]}
    # R-E3-8 (zapis do P11)
    E_rek = float(np.sum(0.5 * (P[1:] + P[:-1]) * np.diff(t)))
    res["R_E3_8"] = {"E_pub_J": E_ENG, "E_rek_T_J": E_rek, "dE_J": E_ENG - E_rek, "c_lvl": abs(E_ENG - E_rek) / E_rek,
                     "zrodlo_E_pub": "końcowa wartość ENG rys. 2 (plateau A)"}
    # K9 reguła strefy
    rs = regula_strefy(t, P, ke3)
    res["strefa_R_E3_4"] = rs
    K["K9"] = {"status": "ZAPIS", "wynik": rs["status"]}
    # K10 przypadki błędne
    X = przypadki_X(karta, img, out)
    K["K10"] = {"status": "PASS" if all(v["status"] == "PASS" for v in X.values()) and X["X1"]["nowe_odczyty_obrazu"] == 0 else "FAIL",
                "przypadki": X}
    res["_wykres"] = {"img": img, "A": A, "B": B, "t": t, "P": P, "kal": kalA, "karta": karta}


def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    import matplotlib
    import scipy
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K08.3-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    res = {"run_id": run_id, "stage": "K08", "increment": "K08.3 rekord mocy E3 z rys. 2 Tanaki i reguła strefy R-E3-4 (P10)",
           "rodzaj": f"przetworzenie jawnej publikacji; {ETYKIETA}", "started": t0.isoformat(), "code_sha256": code_hash(),
           "env": env_versions() | {"matplotlib": matplotlib.__version__, "scipy": scipy.__version__, "pymupdf": fitz.VersionBind},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k08_3"] + sys.argv[1:]), "kontrole": {}, "blad": None}
    ODCZYTY.update(wywolania_obraz=0, wiersze_max=0)
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res, root)
        except Exception as e:  # zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_kod"] = getattr(e, "kod", None)
            res["blad_slad"] = traceback.format_exc()[-3000:]
    wyk = res.pop("_wykres", None)
    pl = list(audyt)
    res["audyt_otwarc"] = {"n": len(pl), "pod_tests": [p for p in pl if p.startswith("tests/")],
                           "oracle": [p for p in pl if "technical-oracles" in p], "pliki": pl}
    K = res["kontrole"]
    try:
        if wyk is not None:
            _plot(out, res, wyk)
    except Exception as e:  # brak obrazu wykrywa K11
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    K["K11"] = {"status": "PASS" if (not res["audyt_otwarc"]["pod_tests"] and not res["audyt_otwarc"]["oracle"] and (out / "K08_3.png").is_file()
                                     and res["blad"] is None) else "FAIL"}
    wymagane = ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K10", "K11")
    ok = res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wymagane)
    res["odbior"] = {"T35": "PASS" if ok else "FAIL", "przebieg": "PASS" if ok else "FAIL",
                     "R_E3_4": res.get("strefa_R_E3_4", {}).get("status")}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    return out


def _plot(out: Path, res: dict, w: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = res["kontrole"]
    A, B, karta = w["A"], w["B"], w["karta"]
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[:, 0])
    r_min = min(p["wiersze_px"][0] for p in karta["panele"])
    r_max = max(p["wiersze_px"][1] for p in karta["panele"])
    ax.imshow(w["img"][r_min:r_max], cmap="gray", vmin=0, vmax=255, extent=(0, w["img"].shape[1], r_max, r_min))
    for k in KANALY:
        ax.plot(A[k]["kol_px"], A[k]["wiersz_px"], ".", ms=1.2, color="tab:red")
    for p in karta["panele"]:
        c0, c1 = p["kolumny_px"]
        r0, r1 = p["wiersze_px"]
        ax.add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec="tab:blue", lw=0.6))
        for z in p.get("strefy_px", []):
            o = z["obszar"]
            ax.add_patch(plt.Rectangle((o[0], o[1]), o[2] - o[0], o[3] - o[1], fill=False, ec="tab:orange", lw=0.6))
    ax.set_title(f"rys. 2 Tanaki, wiersze {r_min}–{r_max} (zakaz od {karta['zakaz']['wiersz_od_px']})\nA czerwone, wycinki niebieskie, strefy pomarańczowe",
                 fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ms = 1e3
    a1 = fig.add_subplot(gs[0, 1])
    a1.plot(w["t"] * ms, w["P"] / 1e6, lw=0.8, label="P = u·i (A, rekord)")
    a1.plot(np.asarray(A["TANAKA-E3-P"]["t"]) * ms, np.asarray(A["TANAKA-E3-P"]["y"]) / 1e6, lw=0.6, alpha=0.8, label="PWR autorów (A)")
    a1.plot(np.asarray(B["TANAKA-E3-P"]["t"]) * ms, np.asarray(B["TANAKA-E3-P"]["y"]) / 1e6, lw=0.5, alpha=0.6, label="PWR autorów (B)")
    a1.set_xlabel("t [ms] (0 = początek prądu)")
    a1.set_ylabel("moc [MW]")
    a1.legend(fontsize=7)
    a1.set_title("moc łuku E3", fontsize=9)
    a2 = fig.add_subplot(gs[0, 2])
    tt, PP = w["t"], w["P"]
    E = np.concatenate([[0], np.cumsum(0.5 * (PP[1:] + PP[:-1]) * np.diff(tt))])
    a2.plot(tt * ms, E / 1e3, label="∫u·i dt (rekord)")
    a2.plot(np.asarray(A["TANAKA-E3-ENG"]["t"]) * ms, np.asarray(A["TANAKA-E3-ENG"]["y"]) / 1e3, lw=0.7, label="ENG autorów (A)")
    k7 = K.get("K7", {})
    if k7:
        a2.axhline(k7["E_ENG_J"] / 1e3, color="0.4", ls=":", lw=0.8)
        a2.axhspan(k7["E_ENG_J"] * 0.9 / 1e3, k7["E_ENG_J"] * 1.1 / 1e3, color="0.85", zorder=0, label="E_ENG ± 10% (K7)")
        a2.set_title(f"energia: E_dol {k7['E_dol_J'] / 1e3:.1f} kJ, E_ENG {k7['E_ENG_J'] / 1e3:.1f} kJ, e {100 * k7['e']:+.2f}%", fontsize=9)
    a2.set_xlabel("t [ms]")
    a2.set_ylabel("energia [kJ]")
    a2.legend(fontsize=7)
    a3 = fig.add_subplot(gs[1, 1])
    for k, c in (("TANAKA-E3-u", "tab:blue"), ("TANAKA-E3-i", "tab:green")):
        y = np.asarray(A[k]["y"])
        a3.plot(np.asarray(A[k]["t"]) * ms, y / np.max(np.abs(y)), lw=0.7, color=c, label=f"{k} (A, /max)")
    for z in K.get("K6", {}).get("zera_I_s", []):
        a3.axvline(z * ms, color="0.7", lw=0.4)
    a3.set_xlabel("t [ms]")
    a3.set_title(f"U i I (zegar U–I max |Δt| {1e3 * K.get('K6', {}).get('max_abs_dt_s', float('nan')):.3f} ms)", fontsize=9)
    a3.legend(fontsize=7)
    a4 = fig.add_subplot(gs[1, 2])
    rs = res.get("strefa_R_E3_4")
    if rs:
        bo = [float(b) for b in rs["boki"]]
        Tm = [rs["boki"][b]["T_max_K"] for b in rs["boki"]]
        a4.semilogy(bo, Tm, "o-", ms=4)
        a4.axhline(T_MAX_K, color="tab:red", lw=0.8, label="zakres karty gazu 2000 K")
        a4.axvline(rs["a_max_m"], color="0.4", ls="--", lw=0.8, label=f"największy sześcian w domenie {rs['a_max_m']:.3f} m")
        a4.set_xlabel("bok sześcianu strefy [m]")
        a4.set_ylabel("szacunek T strefy [K]")
        a4.set_title(f"R-E3-4 przy E_rek {rs['E_rek_T_J'] / 1e3:.1f} kJ, kₚ {rs['kp']:.4f}: {rs['status']}", fontsize=9)
        a4.legend(fontsize=7)
    fig.suptitle(f"K08.3 {res['run_id']} — rekord mocy E3 (P = U·I z rys. 2), jawne, bez powiernika", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K08_3.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs))
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), "odbior": r["odbior"], "blad": r["blad"],
                      "kontrole": {k: v.get("status") for k, v in r["kontrole"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()

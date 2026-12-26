"""Digitalizacja krzywych z PDF — ścieżka B: raster (K01.5, M02; rozszerzenia K01.6: R2 ramka z tuszu dowolnej barwy, R4 przedziały
ucięcia z karty, R6 strefy z karty, R9 sonda krótkich znaczników do wnętrza).

Render obszaru (page.get_pixmap, dpi z karty); ramka z długich serii ciemnych pikseli (pasma linii osi); znaczniki podziałek = serie
pikseli niebiałych 1 pt na zewnątrz pasma ramki; kalibracja osobna (piksel znacznika ↔ wartość etykiety z warstwy tekstu, równania
normalne); maska barwy krzywej (rzut piksela na odcinek biel–barwa: pokrycie ≥ 0,5 i odchylenie od odcinka ≤ 0,1 jego długości),
spójne składowe w strefie tekstu odrzucone; w każdej kolumnie środek
ważony serii pikseli; kolumna bez pikseli = luka jawna (przerwa > 3 kolumny zapisana w karcie).
Kod niezależny od ścieżki A (digit_wektor.py): wspólna jest tylko warstwa tekstu i kontrole kart (digit_wspolne.py).
"""
from __future__ import annotations

import fitz
import numpy as np
from scipy import ndimage

from . import digit_wspolne as W

CIEMNY = 100              # piksel ramki: wszystkie kanały < 100
TUSZ = 160                # piksel znacznika: którykolwiek kanał < 160
SONDA_PT = 1.0            # odległość sondy znaczników od pasma ramki
SONDA_KROTKA_PT = 0.4     # R9: druga sonda do wnętrza (krótkie znaczniki)
DOPASOWANIE_ETYKIETY_PT = 3.0
PROG_NIELINIOWOSCI = 1.0  # % rozpiętości osi
WAGA_MIN = 0.5
ODCHYLENIE_MAX = 0.1      # odległość piksela od odcinka biel–barwa, względem długości odcinka
LUKA_KOLUMN = 3


class Odmowa(Exception):
    def __init__(self, kod: str, opis: str):
        super().__init__(f"{kod}: {opis}")
        self.kod, self.opis = kod, opis


def render(page, obszar, dpi: int):
    pix = page.get_pixmap(dpi=dpi, clip=fitz.Rect(*obszar), alpha=False, colorspace=fitz.csRGB)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].astype(float)
    return img, dpi / 72.0, pix.x, pix.y


def _pasma(maska_1d: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(maska_1d)
    if idx.size == 0:
        return []
    podz = np.flatnonzero(np.diff(idx) > 1)
    poc = np.concatenate([[idx[0]], idx[podz + 1]])
    kon = np.concatenate([idx[podz], [idx[-1]]])
    return list(zip(poc.tolist(), kon.tolist()))


def ramka(img: np.ndarray) -> dict:
    """Pasma krawędzi ramki (indeksy pikseli, włącznie): góra, dół, lewa, prawa. Piksel ramki: tusz dowolnej barwy (R2, K01.6)."""
    ciemne = img.min(axis=2) < CIEMNY
    H, Wd = ciemne.shape
    wiersze = _pasma(ciemne.sum(axis=1) >= 0.5 * Wd)
    kolumny = _pasma(ciemne.sum(axis=0) >= 0.5 * H)
    if len(wiersze) < 2 or len(kolumny) < 2:
        raise Odmowa("E_KALIBRACJA", "brak ramki w rastrze")
    return {"gora": wiersze[0], "dol": wiersze[-1], "lewa": kolumny[0], "prawa": kolumny[-1]}


def _srodek_pasma(p) -> float:
    return (p[0] + p[1] + 1) / 2.0


def znaczniki(img: np.ndarray, rb: dict, s: float) -> dict:
    """Środki znaczników podziałek w pikselach (krawędziowo): x wzdłuż kolumn, y wzdłuż wierszy."""
    tusz = img.min(axis=2) < TUSZ
    d = max(1, int(round(SONDA_PT * s)))
    d4 = max(1, int(round(SONDA_KROTKA_PT * s)))       # R9 (K01.6): krótkie znaczniki do wnętrza (rys. 9 Li: 0,9 pt)

    def serie(v, a, b):
        return [(p0 + p1 + 1) / 2.0 for p0, p1 in _pasma(v) if a <= (p0 + p1 + 1) / 2.0 <= b]

    out = {}
    for nazwa, zew, wew4, wew, wzdluz in (
            ("x", ("w", rb["dol"][1] + d), ("w", rb["dol"][0] - d4), ("w", rb["dol"][0] - d), (rb["lewa"][0], rb["prawa"][1] + 1)),
            ("lewa", ("k", rb["lewa"][0] - d), ("k", rb["lewa"][1] + d4), ("k", rb["lewa"][1] + d), (rb["gora"][0], rb["dol"][1] + 1)),
            ("prawa", ("k", rb["prawa"][1] + d), ("k", rb["prawa"][0] - d4), ("k", rb["prawa"][0] - d), (rb["gora"][0], rb["dol"][1] + 1))):
        wynik = []
        for rodz, i in (zew, wew4, wew):
            if not (0 <= i < (tusz.shape[0] if rodz == "w" else tusz.shape[1])):
                continue
            v = tusz[i, :] if rodz == "w" else tusz[:, i]
            wynik = serie(v, *wzdluz)
            if len(wynik) >= 3:
                break
        out[nazwa] = wynik
    return out


def kalibracja(etykiety: list[dict], zn_px: list[float], przes: float, s: float, dlugosc_px: float) -> dict:
    """Wartość = a + b·piksel (krawędziowo). Etykieta (pt) ↔ najbliższy znacznik (≤ 3 pt); równania normalne."""
    pary = []
    for e in etykiety:
        if not zn_px:
            break
        cel = e["srodek"] * s - przes
        p = min(zn_px, key=lambda z: abs(z - cel))
        if abs(p - cel) <= DOPASOWANIE_ETYKIETY_PT * s:
            pary.append((p, e["wartosc"]))
    if len({p for p, _ in pary}) != len(pary):
        raise Odmowa("E_KALIBRACJA", "dwie etykiety przy jednym znaczniku")
    if len(pary) < 3:
        raise Odmowa("E_KALIBRACJA", f"{len(pary)} podziałek z etykietą (wymagane ≥ 3)")

    def prosta(xs, ys):
        n = len(xs)
        sx, sy = sum(xs), sum(ys)
        sxx = sum(x * x for x in xs)
        sxy = sum(x * y for x, y in zip(xs, ys))
        b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        return (sy - b * sx) / n, b

    xs = [p for p, _ in pary]
    ys = [v for _, v in pary]
    a, b = prosta(xs, ys)
    rozp = abs(b) * dlugosc_px
    res = max(abs(y - (a + b * x)) for x, y in zip(xs, ys)) / rozp * 100 if rozp > 0 else float("inf")
    if res > PROG_NIELINIOWOSCI:
        if all(v > 0 for v in ys):
            ly = [float(np.log10(v)) for v in ys]
            al, bl = prosta(xs, ly)
            rl = max(abs(y - (al + bl * x)) for x, y in zip(xs, ly)) / (abs(bl) * dlugosc_px) * 100
            if rl <= PROG_NIELINIOWOSCI:
                raise Odmowa("E_SKALA_LOG", f"oś logarytmiczna (reszta liniowa {res:.2f}%, log₁₀ {rl:.2e}%)")
        raise Odmowa("E_KALIBRACJA", f"oś nieliniowa (reszta {res:.2f}% rozpiętości)")
    return {"a": float(a), "b": float(b), "n_podzialek": len(pary), "reszta_max_pp": float(res),
            "pary_px": [[float(p), float(v)] for p, v in pary]}


def krzywa(img: np.ndarray, rb: dict, karta_krzywej: dict, strefy, s: float, ox: float, oy: float) -> dict:
    c = np.array(W.kolor_hex(karta_krzywej["kolor"])) * 255.0
    u = 255.0 - c                                      # odcinek biel → barwa krzywej
    t1, b0 = rb["gora"][1] + 1, rb["dol"][0]          # wnętrze: wiersze [t1, b0), kolumny [l1, r0)
    l1, r0 = rb["lewa"][1] + 1, rb["prawa"][0]
    q = 255.0 - img[t1:b0, l1:r0]
    alfa = (q @ u) / float(u @ u)                      # pokrycie piksela barwą krzywej (rzut na odcinek)
    odch = np.linalg.norm(q - alfa[:, :, None] * u, axis=2) / float(np.linalg.norm(u))
    waga = np.clip(alfa, 0.0, 1.0)
    maska = (waga >= WAGA_MIN) & (odch <= ODCHYLENIE_MAX)
    if not maska.any():
        raise Odmowa("E_BRAK_KRZYWEJ", f"brak pikseli o barwie {karta_krzywej['kolor']}")
    etyk, n = ndimage.label(maska, structure=np.ones((3, 3)))
    wykl = 0
    for i, sl in enumerate(ndimage.find_objects(etyk), start=1):
        r_, c_ = sl
        xs = [(ox + l1 + c_.start) / s, (ox + l1 + c_.stop) / s]
        ys = [(oy + t1 + r_.start) / s, (oy + t1 + r_.stop) / s]
        if W.w_strefie(xs, ys, strefy):
            maska[etyk == i] = False
            wykl += 1
    if not maska.any():
        raise Odmowa("E_BRAK_KRZYWEJ", "wszystkie piksele krzywej w strefach tekstu")
    H = maska.shape[0]
    wpx = float(karta_krzywej["szerokosc_pt"]) * s
    przedzialy = []
    if karta_krzywej.get("uciecie") == "przedzialy":
        przedzialy = _przedzialy_uciete(maska, wpx)
        for j0, j1, _ in przedzialy:
            maska[:, j0:j1 + 1] = False
    for nazwa, wiersze in (("górnej", (0, 1)), ("dolnej", (H - 1, H - 2))):
        for wiersz in wiersze:              # pierwszy wiersz wnętrza bywa brzegiem pasma ramki zmieszanym z barwą krzywej
            v = maska[wiersz]
            if np.any(v[:-1] & v[1:]):
                raise Odmowa("E_POZA_RAMKA", f"piksele krzywej przy {nazwa} krawędzi ramki (wartości ucięte)")
    kol, sr, gora, dol, niejedn = [], [], [], [], 0
    prev = None
    for j in range(maska.shape[1]):
        serie = _pasma(maska[:, j])
        if not serie:
            continue
        cand = []
        for p0, p1 in serie:
            w = waga[p0:p1 + 1, j]
            cand.append((float(np.sum(w * (np.arange(p0, p1 + 1) + 0.5)) / np.sum(w)), float(np.sum(w)), p0, p1 + 1))
        if len(cand) > 1:
            niejedn += 1
            cs = min(cand, key=lambda z: abs(z[0] - prev)) if prev is not None else max(cand, key=lambda z: z[1])
        else:
            cs = cand[0]
        prev = cs[0]
        kol.append(j)
        sr.append(cs[0])
        gora.append(float(cs[2]))
        dol.append(float(cs[3]))
    # Wierzchołek ostrej szpilki: seria kolumny jest klinem dwóch kresek, środek leży pod szczytem. W kolumnie lokalnego ekstremum brzegu
    # (seria dłuższa niż 1,5 szerokości linii) punkt = brzeg ± w/2 (środek zaokrąglonego złącza linii).
    ys_loc, wierzch = list(sr), 0
    for i in range(len(kol)):
        if dol[i] - gora[i] <= 1.5 * wpx:
            continue
        sas = [k for k in (i - 1, i + 1) if 0 <= k < len(kol) and abs(kol[k] - kol[i]) == 1]
        if sas and all(gora[i] <= gora[k] for k in sas):
            ys_loc[i], wierzch = gora[i] + wpx / 2, wierzch + 1
        elif sas and all(dol[i] >= dol[k] for k in sas):
            ys_loc[i], wierzch = dol[i] - wpx / 2, wierzch + 1
    ys_loc, n_pion = _kreski_pionowe(kol, gora, dol, ys_loc, wpx)
    xs = [l1 + j + 0.5 for j in kol]
    ys = [t1 + v for v in ys_loc]
    luki = [(kol[i - 1], kol[i]) for i in range(1, len(kol)) if kol[i] - kol[i - 1] > LUKA_KOLUMN + 1]
    return {"x_px": xs, "y_px": ys, "luki_kol": luki, "kolumny_niejednoznaczne": niejedn, "wykluczone_tekst": wykl,
            "kolumny_wierzcholkow": wierzch, "n_kolumn": int(maska.shape[1]), "przedzialy_kol": przedzialy,
            "kolumny_kresek_pionowych": n_pion}


def _kreski_pionowe(kol, gora, dol, ys, wpx: float) -> tuple[list, int]:
    """R10 (K01.6): serie ≥ 2 kolejnych kolumn z serią maski wyższą niż 3·w i brzegami stałymi (≤ 1,5 px wobec poprzedniej kolumny) =
    gruba kreska pionowego skoku. Pierwsza połowa serii: brzeg (± w/2) bliższy wartości kolumny przed serią, druga — kolumny po serii."""
    ys, n, i = list(ys), 0, 0
    while i < len(kol):
        if dol[i] - gora[i] <= 3 * wpx:
            i += 1
            continue
        k = i
        while (k + 1 < len(kol) and kol[k + 1] - kol[k] == 1 and dol[k + 1] - gora[k + 1] > 3 * wpx
               and abs(gora[k + 1] - gora[k]) <= 1.5 and abs(dol[k + 1] - dol[k]) <= 1.5):
            k += 1
        if k > i:
            przed = ys[i - 1] if i > 0 and kol[i] - kol[i - 1] == 1 else None
            po = ys[k + 1] if k + 1 < len(kol) and kol[k + 1] - kol[k] == 1 else None
            m = k - i + 1
            for j in range(i, k + 1):
                cel = przed if (j - i < m / 2 and przed is not None) or po is None else po
                if cel is None:
                    continue
                g, d = gora[j] + wpx / 2, dol[j] - wpx / 2
                ys[j] = g if abs(g - cel) <= abs(d - cel) else d
                n += 1
        i = k + 1
    return ys, n


def _przedzialy_uciete(maska: np.ndarray, wpx: float) -> list[tuple[int, int, str]]:
    """R4 (K01.6): serie kolumn z pikselami maski w dwóch wierszach wnętrza przy krawędzi (przerwa ≤ 1 kolumna; serie łączone także, gdy
    kolumny między nimi nie mają pikseli maski), poszerzone o szerokość linii w pikselach. Zwraca [(kolumna od, kolumna do, krawędź)]."""
    H, Wd = maska.shape
    pelne = maska.any(axis=0)
    out = []
    for kraw, wiersze in (("gora", (0, 1)), ("dol", (H - 1, H - 2))):
        dot = maska[wiersze[0]] | maska[wiersze[1]]
        serie = [list(p) for p in _pasma(dot)]
        scal = []
        for p in serie:
            if scal and (p[0] - scal[-1][1] <= 2 or not pelne[scal[-1][1] + 1:p[0]].any()):
                scal[-1][1] = p[1]
            else:
                scal.append(p)
        r = int(np.ceil(wpx))
        out += [(max(0, a - r), min(Wd - 1, b + r), kraw) for a, b in scal]
    return out


def digitalizuj(page, karta: dict, kl_fn, pomin=frozenset()) -> dict:
    """Ścieżka B dla jednej karty. kl_fn(rama_pt) → klasyfikacja tekstu względem ramki; pomin = kanały z kodem karty (bez ekstrakcji)."""
    dpi = int(karta["dpi_raster"])
    img, s, ox, oy = render(page, karta["obszar_pt"], dpi)
    rb = ramka(img)
    rama_px = [_srodek_pasma(rb["lewa"]), _srodek_pasma(rb["gora"]), _srodek_pasma(rb["prawa"]), _srodek_pasma(rb["dol"])]
    rama_pt = [(ox + rama_px[0]) / s, (oy + rama_px[1]) / s, (ox + rama_px[2]) / s, (oy + rama_px[3]) / s]
    kl = kl_fn(rama_pt)
    zn = znaczniki(img, rb, s)
    dl = {"x": rama_px[2] - rama_px[0], "lewa": rama_px[3] - rama_px[1], "prawa": rama_px[3] - rama_px[1]}
    przes = {"x": ox, "lewa": oy, "prawa": oy}
    kal, kal_kod = {}, {}
    for os_ in ["x"] + [o for o in ("lewa", "prawa") if o in karta["osie"]]:
        try:
            kal[os_] = kalibracja(kl[os_], zn[os_], przes[os_], s, dl[os_])
        except Odmowa as e:
            kal_kod[os_] = {"kod": e.kod, "opis": e.opis}
    strefy = W.strefy_wykluczenia(kl) + W.strefy_karty(karta)
    wyn = {}
    for c in karta["krzywe"]:
        k = c["kanal_id"]
        if k in pomin:
            wyn[k] = {"kody": [], "opis": "bez ekstrakcji (kod karty)"}
            continue
        kod = [kal_kod[o] for o in ("x", c["os"]) if o in kal_kod]
        if kod:
            wyn[k] = {"kody": sorted({z["kod"] for z in kod}), "opis": "; ".join(z["opis"] for z in kod)}
            continue
        try:
            g = krzywa(img, rb, c, strefy, s, ox, oy)
        except Odmowa as e:
            wyn[k] = {"kody": [e.kod], "opis": e.opis}
            continue
        kx, ky = kal["x"], kal[c["os"]]
        t = [kx["a"] + kx["b"] * x for x in g["x_px"]]
        y = [ky["a"] + ky["b"] * v for v in g["y_px"]]
        luki =[[kx["a"] + kx["b"] * (rb["lewa"][1] + 1 + a + 0.5), kx["a"] + kx["b"] * (rb["lewa"][1] + 1 + b + 0.5)] for a, b in g["luki_kol"]]
        l1 = rb["lewa"][1] + 1
        wyn[k] = {"kody": [], "t": t, "y": y, "luki": luki, "kolumny_niejednoznaczne": g["kolumny_niejednoznaczne"],
                  "kolumny_wierzcholkow": g["kolumny_wierzcholkow"], "wykluczone_tekst": g["wykluczone_tekst"],
                  "kolumny_kresek_pionowych": g["kolumny_kresek_pionowych"],
                  "przedzialy": [[kx["a"] + kx["b"] * (l1 + a), kx["a"] + kx["b"] * (l1 + b + 1), e] for a, b, e in g["przedzialy_kol"]]}
    sx = {o: abs(kal[o]["b"]) * dl[o] for o in kal}
    return {"metoda": f"B raster (page.get_pixmap {dpi} dpi, maska barwy, środek ważony kolumny)", "dpi": dpi, "piksel_pt": 72.0 / dpi,
            "poczatek_px": [float(ox), float(oy)], "skala_px_na_pt": s,
            "rama_pt": rama_pt, "kalibracja": kal, "kalibracja_kody": kal_kod, "rozpietosc": sx,
            "n_znacznikow": {o: len(v) for o, v in zn.items()}, "n_stref_tekstu": len(strefy), "krzywe": wyn}

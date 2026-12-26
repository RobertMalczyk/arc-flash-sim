"""Digitalizacja krzywych z PDF — ścieżka A: ścieżki wektorowe PDF (K01.5, M02; rozszerzenia K01.6 R1–R4, R6, R7).

Tylko ścieżki widoczne (stos masek obcinania, R1); ramka z długich odcinków osiowych dowolnej barwy niebiałej (R2); znaczniki podziałek =
krótkie odcinki prostopadłe do ramki, dotykające jej; kalibracja: wartość etykiety (warstwa tekstu) ↔ położenie najbliższego znacznika,
dopasowanie liniowe (numpy.polyfit); krzywa = ścieżki o barwie i szerokości z karty, fragmenty w strefie tekstu lub karty odrzucone, punkty
poza ramką w x odrzucone, na krawędzi lub poza ramką w y → E_POZA_RAMKA (R3) albo jawne przedziały ucięcia, gdy karta je dopuszcza (R4);
kwant położeń wierzchołków (R7). Kod niezależny od ścieżki B (digit_raster.py): wspólna jest tylko warstwa tekstu i kontrole kart.
"""
from __future__ import annotations

import numpy as np

from . import digit_wspolne as W

TOL_BARWA = 0.02          # na kanał RGB (0–1)
TOL_SZER = 0.10           # względnie, szerokość linii
TOL_RAMKA_PT = 0.1        # E_POZA_RAMKA: punkt dalej niż 0,1 pt za górną/dolną krawędzią
TOL_ZNACZNIK_PT = 1.0     # koniec znacznika przy linii ramki
MAX_ZNACZNIK = 0.05       # długość znacznika ≤ 5% wymiaru ramki
DOPASOWANIE_ETYKIETY_PT = 3.0
PROG_NIELINIOWOSCI = 1.0  # % rozpiętości osi


class Odmowa(Exception):
    def __init__(self, kod: str, opis: str):
        super().__init__(f"{kod}: {opis}")
        self.kod, self.opis = kod, opis


def sciezki_widoczne(page) -> tuple[list[dict], int]:
    """R1: ścieżki strony z pominięciem niewidocznych (stos masek obcinania po `level` z get_drawings(extended=True)).
    Niewidoczna: aktywna maska pusta albo prostokąt ścieżki poszerzony o pół szerokości linii jej nie przecina. Zwraca (widoczne, n_niewidocznych)."""
    stos, out, n_niew = [], [], 0
    for g in page.get_drawings(extended=True):
        lv = g.get("level", 0)
        while stos and stos[-1][0] >= lv:
            stos.pop()
        typ = g.get("type")
        if typ == "clip":
            stos.append((lv, tuple(g["scissor"])))
            continue
        if typ == "group":
            stos.append((lv, None))
            continue
        maski = [s for _, s in stos if s is not None]
        if maski:
            mx0, my0 = max(s[0] for s in maski), max(s[1] for s in maski)
            mx1, my1 = min(s[2] for s in maski), min(s[3] for s in maski)
            h = 0.5 * float(g.get("width") or 0.0) + 0.01
            r = g["rect"]
            if mx0 >= mx1 or my0 >= my1 or r.x0 - h > mx1 or r.x1 + h < mx0 or r.y0 - h > my1 or r.y1 + h < my0:
                n_niew += 1
                continue
        out.append(g)
    return out, n_niew


def odcinki(page, obszar, sciezki: list[dict] | None = None) -> list[dict]:
    """Odcinki (pt) z rysunków strony w obszarze: p0, p1, barwa, szerokość, id ścieżki. sciezki: lista widocznych (R1) albo wszystkie."""
    x0, y0, x1, y1 = obszar
    out = []
    for gi, g in enumerate(page.get_drawings() if sciezki is None else sciezki):
        r = g["rect"]
        if r.x1 < x0 or r.x0 > x1 or r.y1 < y0 or r.y0 > y1:
            continue
        kol, sz = g.get("color"), g.get("width") or 0.0
        for it in g["items"]:
            if it[0] == "l":
                pts = [(it[1].x, it[1].y, it[2].x, it[2].y)]
            elif it[0] == "re":
                q = it[1]
                pts = [(q.x0, q.y0, q.x1, q.y0), (q.x1, q.y0, q.x1, q.y1), (q.x1, q.y1, q.x0, q.y1), (q.x0, q.y1, q.x0, q.y0)]
            elif it[0] == "qu":
                q = it[1]
                pts = [(q.ul.x, q.ul.y, q.ur.x, q.ur.y), (q.ur.x, q.ur.y, q.lr.x, q.lr.y), (q.lr.x, q.lr.y, q.ll.x, q.ll.y),
                       (q.ll.x, q.ll.y, q.ul.x, q.ul.y)]
            elif it[0] == "c":
                pts = [(it[1].x, it[1].y, it[4].x, it[4].y)]
            else:
                continue
            for a in pts:
                out.append({"p": a, "kolor": tuple(kol) if kol else None, "szer": float(sz), "sciezka": gi, "typ": it[0]})
    return out


def ramka(seg: list[dict], obszar) -> list[float]:
    w, h = obszar[2] - obszar[0], obszar[3] - obszar[1]
    pion, poz = [], []
    for s in seg:
        x0, y0, x1, y1 = s["p"]
        if s["kolor"] is None or min(s["kolor"]) >= 0.75:          # R2: linia osi dowolnej barwy niebiałej
            continue
        if abs(x1 - x0) < 0.01 and abs(y1 - y0) >= 0.5 * h:
            pion.append(x0)
        elif abs(y1 - y0) < 0.01 and abs(x1 - x0) >= 0.5 * w:
            poz.append(y0)
    if len(pion) < 2 or len(poz) < 2:
        raise Odmowa("E_KALIBRACJA", "brak ramki z odcinków wektorowych")
    return [min(pion), min(poz), max(pion), max(poz)]


def znaczniki(seg: list[dict], rama) -> dict:
    """Położenia znaczników podziałek (pt) na osi x (dolna krawędź), lewej i prawej."""
    x0, y0, x1, y1 = rama
    L = {"x": MAX_ZNACZNIK * (y1 - y0), "y": MAX_ZNACZNIK * (x1 - x0)}
    out = {"x": [], "lewa": [], "prawa": []}
    for s in seg:
        a, b, c, d = s["p"]
        if abs(a - c) < 0.01 and 0.3 <= abs(b - d) <= L["x"] and x0 - 1 <= a <= x1 + 1:
            if min(abs(b - y1), abs(d - y1)) <= TOL_ZNACZNIK_PT:
                out["x"].append(a)
        elif abs(b - d) < 0.01 and 0.3 <= abs(a - c) <= L["y"] and y0 - 1 <= b <= y1 + 1:
            if min(abs(a - x0), abs(c - x0)) <= TOL_ZNACZNIK_PT:
                out["lewa"].append(b)
            elif min(abs(a - x1), abs(c - x1)) <= TOL_ZNACZNIK_PT:
                out["prawa"].append(b)
    for k in out:
        v = sorted(out[k])
        out[k] = [p for i, p in enumerate(v) if i == 0 or p - v[i - 1] > 0.05]
    return out


def kalibracja(etykiety: list[dict], zn: list[float], dlugosc_pt: float) -> dict:
    """Wartość = a + b·położenie (pt). Para: etykieta ↔ najbliższy znacznik (≤ 3 pt)."""
    pary = []
    for e in etykiety:
        if not zn:
            break
        p = min(zn, key=lambda z: abs(z - e["srodek"]))
        if abs(p - e["srodek"]) <= DOPASOWANIE_ETYKIETY_PT:
            pary.append((p, e["wartosc"]))
    if len({p for p, _ in pary}) != len(pary):
        raise Odmowa("E_KALIBRACJA", "dwie etykiety przy jednym znaczniku")
    if len(pary) < 3:
        raise Odmowa("E_KALIBRACJA", f"{len(pary)} podziałek z etykietą (wymagane ≥ 3)")
    pos = np.array([p for p, _ in pary])
    val = np.array([v for _, v in pary])
    b, a = np.polyfit(pos, val, 1)
    rozp = abs(b) * dlugosc_pt
    res = float(np.max(np.abs(val - (a + b * pos))) / rozp * 100) if rozp > 0 else float("inf")
    if res > PROG_NIELINIOWOSCI:
        if np.all(val > 0):
            bl, al = np.polyfit(pos, np.log10(val), 1)
            rl = float(np.max(np.abs(np.log10(val) - (al + bl * pos))) / (abs(bl) * dlugosc_pt) * 100)
            if rl <= PROG_NIELINIOWOSCI:
                raise Odmowa("E_SKALA_LOG", f"oś logarytmiczna (reszta liniowa {res:.2f}%, log₁₀ {rl:.2e}%)")
        raise Odmowa("E_KALIBRACJA", f"oś nieliniowa (reszta {res:.2f}% rozpiętości)")
    return {"a": float(a), "b": float(b), "n_podzialek": len(pary), "reszta_max_pp": res, "pary": [[float(p), float(v)] for p, v in pary]}


def _fragmenty(seg: list[dict]) -> list[list[tuple[float, float]]]:
    """Łamane z kolejnych odcinków jednej ścieżki (przerwa, gdy koniec ≠ początek)."""
    out = []
    for s in seg:
        a, b, c, d = s["p"]
        if out and out[-1][0] == s["sciezka"] and abs(out[-1][1][-1][0] - a) < 1e-6 and abs(out[-1][1][-1][1] - b) < 1e-6:
            out[-1][1].append((c, d))
        else:
            out.append((s["sciezka"], [(a, b), (c, d)]))
    return [f for _, f in out]


def uciety(y: float, y0: float, y1: float) -> bool:
    """R3: wierzchołek na krawędzi (≤ 0,1 pt) albo za górną/dolną krawędzią ramki = wartość ucięta."""
    return y <= y0 + TOL_RAMKA_PT or y >= y1 - TOL_RAMKA_PT


def wytnij_serie(pts: list, y0: float, y1: float) -> tuple[list, list]:
    """R4: usuwa maksymalne serie kolejnych wierzchołków uciętych; przedział = [x wierzchołka przed serią, x wierzchołka po serii] (pt)."""
    zost, prz, i, n = [], [], 0, len(pts)
    while i < n:
        if not uciety(pts[i][1], y0, y1):
            zost.append(pts[i])
            i += 1
            continue
        k = i
        while k + 1 < n and uciety(pts[k + 1][1], y0, y1):
            k += 1
        kraw = "gora" if np.mean([p[1] for p in pts[i:k + 1]]) < 0.5 * (y0 + y1) else "dol"
        prz.append([pts[i - 1][0] if i > 0 else pts[i][0], pts[k + 1][0] if k + 1 < n else pts[k][0], kraw])
        i = k + 1
    return zost, prz


def kwant(v) -> dict:
    """R7: kwant położeń (pt): mediana różnic unikalnych wartości, faza kołowa, udział na siatce (≥ 0,9) i nachylenie MNK."""
    u = np.unique(np.round(np.asarray(v, float), 4))
    d = np.diff(u)
    d = d[d > 1e-3]
    if len(d) < 5:
        return {"q_pt": None, "udzial": None, "q0_pt": None}
    q0 = float(np.median(d))
    faza = np.angle(np.mean(np.exp(2j * np.pi * (u % q0) / q0))) % (2 * np.pi)
    o = faza / (2 * np.pi) * q0
    k = np.round((u - o) / q0)
    f = float(np.mean(np.abs((u - o) / q0 - k) <= 0.05))
    if f < 0.9:
        return {"q_pt": None, "udzial": f, "q0_pt": q0}
    return {"q_pt": float(np.polyfit(k, u, 1)[0]), "udzial": f, "q0_pt": q0}


def krzywa(seg: list[dict], karta_krzywej: dict, rama, strefy, strefy_karty=()) -> dict:
    ck = W.kolor_hex(karta_krzywej["kolor"])
    sz = float(karta_krzywej["szerokosc_pt"])
    moje = [s for s in seg if s["kolor"] is not None and max(abs(u - v) for u, v in zip(s["kolor"], ck)) <= TOL_BARWA
            and abs(s["szer"] - sz) <= TOL_SZER * sz]
    fr = _fragmenty(moje)
    wykl_tekst = [f for f in fr if W.w_strefie([p[0] for p in f], [p[1] for p in f], strefy)]
    wykl_karta = [f for f in fr if W.w_strefie([p[0] for p in f], [p[1] for p in f], strefy_karty)]
    fr = [f for f in fr if not W.w_strefie([p[0] for p in f], [p[1] for p in f], strefy)]
    if not fr:
        raise Odmowa("E_BRAK_KRZYWEJ", f"brak ścieżek o barwie {karta_krzywej['kolor']} i szerokości {sz} pt")
    x0, y0, x1, y1 = rama
    pts = [p for f in sorted(fr, key=lambda f: min(q[0] for q in f)) for p in f]
    poza_y = [p for p in pts if uciety(p[1], y0, y1)]
    przedzialy = []
    if poza_y and karta_krzywej.get("uciecie") == "przedzialy":
        pts, przedzialy = wytnij_serie(pts, y0, y1)
        poza_y = []
    if poza_y:
        raise Odmowa("E_POZA_RAMKA", f"{len(poza_y)} wierzchołków na krawędzi lub poza ramką w y (wartości ucięte na rysunku)")
    poza_x = [p for p in pts if p[0] < x0 - TOL_RAMKA_PT or p[0] > x1 + TOL_RAMKA_PT]
    pts = [p for p in pts if x0 - TOL_RAMKA_PT <= p[0] <= x1 + TOL_RAMKA_PT]
    uniq = [pts[0]] + [p for i, p in enumerate(pts[1:], 1) if abs(p[0] - pts[i - 1][0]) > 1e-6 or abs(p[1] - pts[i - 1][1]) > 1e-6]
    return {"x_pt": [p[0] for p in uniq], "y_pt": [p[1] for p in uniq], "n_fragmentow": len(fr), "wykluczone_tekst": len(wykl_tekst),
            "wykluczone_karta": len(wykl_karta), "poza_ramka_x": len(poza_x), "bezier": sum(1 for s in moje if s["typ"] == "c"),
            "przedzialy_pt": przedzialy, "kwant": {"x": kwant([p[0] for p in uniq]), "y": kwant([p[1] for p in uniq])}}


def digitalizuj(page, karta: dict, kl_fn, pomin=frozenset()) -> dict:
    """Ścieżka A dla jednej karty. kl_fn(rama) → klasyfikacja tekstu względem ramki; pomin = kanały z kodem karty (bez ekstrakcji).
    Wynik: rama, kalibracje, krzywe lub kody."""
    obszar = karta["obszar_pt"]
    widoczne, n_niew = sciezki_widoczne(page)
    seg = odcinki(page, obszar, widoczne)
    rama = ramka(seg, obszar)
    kl = kl_fn(rama)
    zn = znaczniki(seg, rama)
    dl = {"x": rama[2] - rama[0], "lewa": rama[3] - rama[1], "prawa": rama[3] - rama[1]}
    kal, kal_kod = {}, {}
    for os_ in ["x"] + [o for o in ("lewa", "prawa") if o in karta["osie"]]:
        try:
            kal[os_] = kalibracja(kl[os_], zn[os_], dl[os_])
        except Odmowa as e:
            kal_kod[os_] = {"kod": e.kod, "opis": e.opis}
    strefy_k = W.strefy_karty(karta)
    strefy = W.strefy_wykluczenia(kl) + strefy_k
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
            g = krzywa(seg, c, rama, strefy, strefy_k)
        except Odmowa as e:
            wyn[k] = {"kody": [e.kod], "opis": e.opis}
            continue
        kx, ky = kal["x"], kal[c["os"]]
        t = [kx["a"] + kx["b"] * x for x in g["x_pt"]]
        y = [ky["a"] + ky["b"] * v for v in g["y_pt"]]
        wyn[k] = {"kody": [], "t": t, "y": y, **{z: g[z] for z in ("n_fragmentow", "wykluczone_tekst", "wykluczone_karta", "poza_ramka_x", "bezier")},
                  "przedzialy": [[kx["a"] + kx["b"] * a, kx["a"] + kx["b"] * b, e] for a, b, e in g["przedzialy_pt"]],
                  "granica": {e: ky["a"] + ky["b"] * (rama[1] if e == "gora" else rama[3]) for e in {z[2] for z in g["przedzialy_pt"]}},
                  "kwant": {o: {**g["kwant"][o], "q_jedn": (abs(kal["x" if o == "x" else c["os"]]["b"]) * g["kwant"][o]["q_pt"]
                                                             if g["kwant"][o]["q_pt"] is not None else None)} for o in ("x", "y")}}
    sx = {o: abs(kal[o]["b"]) * dl[o] for o in kal}
    return {"metoda": "A wektor PDF (page.get_drawings, współrzędne pt z pliku)", "rama_pt": rama, "kalibracja": kal, "kalibracja_kody": kal_kod,
            "rozpietosc": sx, "n_znacznikow": {o: len(v) for o, v in zn.items()}, "n_stref_tekstu": len(strefy), "n_stref_karty": len(strefy_k),
            "n_sciezek_niewidocznych": n_niew, "krzywe": wyn}

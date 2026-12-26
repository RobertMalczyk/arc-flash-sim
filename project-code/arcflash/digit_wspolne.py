"""Digitalizacja krzywych z PDF (K01.5, M02): część wspólna obu ścieżek (A wektor, B raster).

Wspólne są tylko: karta rysunku, warstwa tekstu (etykiety osi, jednostki, wartości etykiet podziałek z położeniem w pt), kontrole kart
(jednostki, zamiana osi, przypisanie osi Y z barw), strefy wykluczenia z tekstu w polu wykresu, zapis CSV w SI i rozrzut A–B.
Ramkę, znaczniki podziałek, kalibrację i ekstrakcję krzywej każda ścieżka liczy własnym kodem (digit_wektor.py, digit_raster.py).
Kryteria: raporty/K01_5_specyfikacja.md. Układ współrzędnych strony: pt, y w dół (PyMuPDF).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import dataset
from .manifest import sha256_file

LICZBA = re.compile(r"^[+\-−]?(\d+([.,]\d*)?|[.,]\d+)([eE][+\-−]?\d+)?$")
NAWIAS = re.compile(r"[\(\[]([^\(\)\[\]]+)[\)\]]\s*$")
TOL_KOLOR = 0.1          # odległość barw (0–1 na kanał, euklidesowa) przy porównaniu barwy krzywej i osi
POSZERZENIE_EM = 3.0     # strefa wykluczenia: prostokąt tekstu poszerzony w lewo o 3 wysokości czcionki (próbka linii legendy)
PASMO_X_PT, PASMO_Y_PT = 25.0, 25.0   # zasięg etykiet podziałek od ramki


class KartaError(ValueError):
    pass


# ---------- karta rysunku ----------
def wczytaj_karte(p: Path, root: Path) -> dict:
    k = json.loads(Path(p).read_text(encoding="utf-8"))
    for f in ("karta_id", "pdf", "sha256_pdf", "strona", "rysunek", "obszar_pt", "osie", "krzywe", "dpi_raster"):
        if f not in k:
            raise KartaError(f"karta {p}: brak pola {f}")
    pdf = root / k["pdf"]
    if not pdf.is_file() or sha256_file(pdf) != k["sha256_pdf"]:
        raise KartaError(f"karta {k['karta_id']}: PDF {k['pdf']} brak albo skrót niezgodny")
    return k


def kolor_hex(s: str) -> tuple[float, float, float]:
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) / 255 for i in (0, 2, 4))


def odl_kolor(a, b) -> float:
    return float(np.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))))


# ---------- warstwa tekstu ----------
def liczba(s: str) -> float | None:
    s = s.strip()
    if not LICZBA.match(s):
        return None
    return float(s.replace("−", "-").replace(",", "."))


def jednostka(etykieta: str | None) -> str | None:
    if not etykieta:
        return None
    m = NAWIAS.search(etykieta.strip())
    return m.group(1).strip() if m else None


def teksty(page, obszar) -> list[dict]:
    """Wiersze tekstu w obszarze: tekst, bbox (pt, y w dół), barwa (0–1), kierunek, rozmiar."""
    x0, y0, x1, y1 = obszar
    out = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            sp = [s for s in ln["spans"] if s["text"].strip()]
            if not sp:
                continue
            bb = ln["bbox"]
            cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
            c = sp[0]["color"]
            out.append({"tekst": "".join(s["text"] for s in ln["spans"]).strip(), "bbox": [float(v) for v in bb],
                        "kolor": ((c >> 16 & 255) / 255, (c >> 8 & 255) / 255, (c & 255) / 255),
                        "kierunek": [float(ln["dir"][0]), float(ln["dir"][1])], "rozmiar": max(float(s["size"]) for s in sp)})
    return out


def klasyfikuj(tx: list[dict], rama) -> dict:
    """Podział tekstów względem ramki [x0, y0, x1, y1]: etykiety podziałek (wartość, środek wzdłuż osi), etykiety osi, teksty w polu."""
    x0, y0, x1, y1 = rama
    w, h, tol = x1 - x0, y1 - y0, 2.0
    out = {"x": [], "lewa": [], "prawa": [], "etykieta_x": None, "etykieta_lewa": None, "etykieta_prawa": None, "wewnatrz": []}
    kand = {"x": [], "lewa": [], "prawa": []}
    for t in tx:
        b = t["bbox"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        poziomy = abs(t["kierunek"][1]) < 0.1
        v = liczba(t["tekst"])
        if b[0] >= x0 - tol and b[2] <= x1 + tol and b[1] >= y0 - tol and b[3] <= y1 + tol:
            out["wewnatrz"].append(t)
            continue
        if v is not None and poziomy:
            if y1 - tol <= b[1] <= y1 + PASMO_X_PT and x0 - 0.05 * w <= cx <= x1 + 0.05 * w:
                out["x"].append({"wartosc": v, "srodek": cx, "bbox": b, "kolor": t["kolor"]})
            elif x0 - PASMO_Y_PT <= b[2] <= x0 + tol and y0 - 0.05 * h <= cy <= y1 + 0.05 * h:
                out["lewa"].append({"wartosc": v, "srodek": cy, "bbox": b, "kolor": t["kolor"]})
            elif x1 - tol <= b[0] <= x1 + PASMO_Y_PT and y0 - 0.05 * h <= cy <= y1 + 0.05 * h:
                out["prawa"].append({"wartosc": v, "srodek": cy, "bbox": b, "kolor": t["kolor"]})
            continue
        if v is None:
            if poziomy and b[1] > y1 and x0 <= cx <= x1:
                kand["x"].append((b[1], t))
            elif not poziomy and b[2] <= x0:
                kand["lewa"].append((x0 - b[2], t))
            elif not poziomy and b[0] >= x1:
                kand["prawa"].append((b[0] - x1, t))
    for k in ("x", "lewa", "prawa"):
        if kand[k]:
            out[f"etykieta_{k}"] = min(kand[k], key=lambda z: z[0])[1]
    return out


def kolor_osi(kl: dict, os_: str):
    e = kl.get(f"etykieta_{os_}")
    if e is not None:
        return e["kolor"]
    if kl[os_]:
        return kl[os_][0]["kolor"]
    return None


def strefy_wykluczenia(kl: dict) -> list[list[float]]:
    return [[t["bbox"][0] - POSZERZENIE_EM * t["rozmiar"], t["bbox"][1], t["bbox"][2], t["bbox"][3]] for t in kl["wewnatrz"]]


def strefy_karty(karta: dict) -> list[list[float]]:
    """R6 (K01.6): strefy wykluczeń opisane w karcie przez agenta (np. legenda z próbkami linii), pt strony."""
    return [[float(v) for v in z["obszar"]] for z in karta.get("wykluczenia_pt", [])]


def w_strefie(xs, ys, strefy) -> bool:
    """Czy wszystkie punkty (pt) leżą w jednej strefie wykluczenia."""
    xs, ys = np.asarray(xs), np.asarray(ys)
    return any(bool(np.all((xs >= s[0]) & (xs <= s[2]) & (ys >= s[1]) & (ys <= s[3]))) for s in strefy)


# ---------- kontrole kart ----------
def kontrola_karty(karta: dict, kl: dict) -> dict:
    """Kody karty na kanał (wspólne, przed ekstrakcją) i przypisanie osi Y. Zwraca {kanal_id: {"kody": [...], "przypisanie_osi": ...}}."""
    jed_rys = {o: jednostka((kl.get(f"etykieta_{o}") or {}).get("tekst")) for o in ("x", "lewa", "prawa")}
    out = {}
    for c in karta["krzywe"]:
        kody = []
        for os_ in ("x", c["os"]):
            dek = (karta["osie"].get(os_) or {}).get("jednostka")
            fig = jed_rys.get(os_)
            if fig is None:
                kody.append("E_BRAK_JEDNOSTKI")
            elif dek != fig:
                inne = {jed_rys[o] for o in jed_rys if o != os_ and jed_rys[o]}
                kody.append("E_ZAMIENIONE_OSIE" if dek in inne else "E_JEDNOSTKA_OSI")
        przyp = "niesprawdzalne (jedna oś Y)"
        if "prawa" in karta["osie"] and "lewa" in karta["osie"]:
            kl_l, kl_p = kolor_osi(kl, "lewa"), kolor_osi(kl, "prawa")
            if kl_l is None or kl_p is None or odl_kolor(kl_l, kl_p) <= TOL_KOLOR:
                przyp = "niesprawdzalne (osie Y jednej barwy)"
            else:
                ck = kolor_hex(c["kolor"])
                wlasna, druga = (kl_l, kl_p) if c["os"] == "lewa" else (kl_p, kl_l)
                if odl_kolor(ck, druga) <= TOL_KOLOR and odl_kolor(ck, wlasna) > TOL_KOLOR:
                    kody.append("E_ZLA_OS_Y")
                    przyp = "niezgodne (barwa krzywej = barwa drugiej osi)"
                elif odl_kolor(ck, wlasna) <= TOL_KOLOR:
                    przyp = "sprawdzone (barwa krzywej = barwa osi)"
                else:
                    przyp = "niesprawdzalne (barwa krzywej różna od obu osi)"
        out[c["kanal_id"]] = {"kody": sorted(set(kody)), "przypisanie_osi": przyp}
    return out


# ---------- SI i zapis ----------
def do_si(t, y, karta: dict, krzywa: dict):
    ox = karta["osie"]["x"]
    oy = karta["osie"][krzywa["os"]]
    ft = dataset.to_si(1.0, ox["jednostka"], ox["wielkosc"])
    fy = dataset.to_si(1.0, oy["jednostka"], oy["wielkosc"])
    return np.asarray(t, float) * ft, np.asarray(y, float) * fy, ft, fy


def naglowek(krzywa: dict) -> str:
    return f"t_s,{krzywa['wielkosc']}_{dataset.SI[krzywa['wielkosc']]}"


def zapisz_csv(p: Path, nag: str, t, y) -> str:
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(nag + "\n")
        for a, b in zip(t, y):
            f.write(f"{float(a)!r},{float(b)!r}\n")
    return sha256_file(p)


# ---------- miara i rozrzut ----------
def odl_norm(px, py, lx, ly, sx: float, sy: float, blok: int = 2000) -> np.ndarray:
    """Odległość znormalizowana punktów (px, py) od łamanej (lx, ly): min po odcinkach √((Δx/sx)² + (Δy/sy)²)."""
    px, py = np.asarray(px, float) / sx, np.asarray(py, float) / sy
    lx, ly = np.asarray(lx, float) / sx, np.asarray(ly, float) / sy
    if len(lx) == 1:
        return np.hypot(px - lx[0], py - ly[0])
    ax, ay = lx[:-1], ly[:-1]
    dx, dy = lx[1:] - ax, ly[1:] - ay
    L = dx * dx + dy * dy
    out = np.empty(len(px))
    for i in range(0, len(px), blok):
        qx, qy = px[i:i + blok, None], py[i:i + blok, None]
        s = np.where(L > 0, ((qx - ax) * dx + (qy - ay) * dy) / np.where(L > 0, L, 1.0), 0.0)
        s = np.clip(s, 0.0, 1.0)
        out[i:i + blok] = np.min(np.hypot(qx - ax - s * dx, qy - ay - s * dy), axis=1)
    return out


def rozrzut(tA, yA, tB, yB, sx: float, sy: float) -> dict:
    """Rozrzut A–B: odległość punktów B od łamanej A [% rozpiętości] i max |Δy| w punktach B (A interpolowane, tylko w zakresie A)."""
    d = odl_norm(tB, yB, tA, yA, sx, sy) * 100
    tA, yA, tB, yB = map(np.asarray, (tA, yA, tB, yB))
    m = (tB >= tA.min()) & (tB <= tA.max())
    mono = bool(np.all(np.diff(tA) >= 0))
    dy = np.abs(yB[m] - np.interp(tB[m], tA, yA)) if mono and m.any() else np.array([np.nan])
    return {"max_pp": float(d.max()), "p95_pp": float(np.percentile(d, 95)), "sr_pp": float(d.mean()),
            "max_abs_dy_SI": float(np.nanmax(dy)), "A_monotoniczne_w_t": mono, "n_B": int(len(tB))}


def _calka_do(t: np.ndarray, y: np.ndarray, c: np.ndarray, x: float) -> float:
    """Całka łamanej (t niemalejące, odcinki pionowe bez wagi) od t[0] do x; c = skumulowane całki trapezów w wierzchołkach."""
    i = int(np.searchsorted(t, x, side="right")) - 1
    if i >= len(t) - 1:
        return float(c[-1])
    yx = y[i] + (y[i + 1] - y[i]) * (x - t[i]) / (t[i + 1] - t[i])
    return float(c[i] + 0.5 * (y[i] + yx) * (x - t[i]))


def rozrzut_okna(tA, yA, tB, yB, sx: float, sy: float, przedzialy, kol_s: float) -> dict:
    """R8 (K01.6): średnie całkowe A i B w oknach 1% rozpiętości x w części wspólnej; okno pomijane, gdy przecina przedział ucięcia
    albo gdy przerwa między punktami B w oknie (z brzegami okna) > 4,5 kolumny. Wynik w SI i w % rozpiętości y."""
    tA, yA, tB, yB = (np.asarray(v, float) for v in (tA, yA, tB, yB))
    if not (np.all(np.diff(tA) >= 0) and np.all(np.diff(tB) > 0)):
        return {"szer_okna_s": 0.01 * sx, "n_okien": 0, "max_abs_SI": None, "p95_abs_SI": None, "max_pp": None, "p95_pp": None,
                "uwaga": "A albo B niemonotoniczne w t"}
    w = 0.01 * sx
    cA = np.concatenate([[0.0], np.cumsum(0.5 * (yA[1:] + yA[:-1]) * np.diff(tA))])
    cB = np.concatenate([[0.0], np.cumsum(0.5 * (yB[1:] + yB[:-1]) * np.diff(tB))])
    a0, a1 = max(tA[0], tB[0]), min(tA[-1], tB[-1])
    roz = []
    for j in range(int(np.floor((a1 - a0) / w))):
        a, b = a0 + j * w, a0 + (j + 1) * w
        if any(p0 <= b and p1 >= a for p0, p1 in przedzialy):
            continue
        tb = tB[(tB >= a) & (tB <= b)]
        if np.max(np.diff(np.concatenate([[a], tb, [b]]))) > 4.5 * kol_s:
            continue
        mA = (_calka_do(tA, yA, cA, b) - _calka_do(tA, yA, cA, a)) / w
        mB = (_calka_do(tB, yB, cB, b) - _calka_do(tB, yB, cB, a)) / w
        roz.append(abs(mA - mB))
    if not roz:
        return {"szer_okna_s": w, "n_okien": 0, "max_abs_SI": None, "p95_abs_SI": None, "max_pp": None, "p95_pp": None}
    r = np.array(roz)
    return {"szer_okna_s": w, "n_okien": int(len(r)), "max_abs_SI": float(r.max()), "p95_abs_SI": float(np.percentile(r, 95)),
            "max_pp": float(r.max() / sy * 100), "p95_pp": float(np.percentile(r, 95) / sy * 100)}

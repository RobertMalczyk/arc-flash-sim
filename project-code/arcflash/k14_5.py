"""K14.5 — filmy 3D dla V3 i C5 (T17, T48). Kryteria: raporty/K14_5_specyfikacja.md, decyzja decyzje/D-FILM-3D.md.

Uruchomienie:  python -X utf8 -m arcflash.k14_5 --przypadek V3|C5 [--run-id ID] [--podglad 20,45] [--skrot]
`--skrot`: 8 chwil z karty, do testów i mutacji (rodzaj DEV).
`--podglad` renderuje po jednej klatce podanych chwil [ms], bez MP4 i przypadków błędnych (nie do odbioru).
Bez solvera: tylko odczyt zapisanych pól i wyników odebranych przebiegów.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import k14_3a as A3
from . import k14_3b as B
from . import k14_3c as F
from . import k15_4a as A4
from .k00 import ROOT, code_hash, env_versions
from .k15_6d import csv_kolumny
from .manifest import sha256_file

SPEC_REL, UZUP_REL, UZUP2_REL = "raporty/K14_5_specyfikacja.md", "raporty/K14_5_specyfikacja_uzupelnienie_1.md", "raporty/K14_5_specyfikacja_uzupelnienie_2.md"
KARTA_REL = "inputs/przypadki/film_3D.json"
TLO = (18, 20, 28)
WIDOK_XY = (0, 70)                       # lewy górny róg obrazu 3D na klatce
W_PX, H_PX, CZESCI = 1920, 1080, 4
PUSTA_MAX = 50                            # U6: tyle gorących komórek wolno zgubić przez uśrednienie do wierzchołków
STREFY = {"p_luk": "przedzial_luku", "p_wyl": "przedzial_wylacznika"}
KOLOR = {"p_luk": "#ff7a59", "p_wyl": "#5fb3ff", "theta": "#3ddc84", "u": "#d98cff"}
_json, _wjson, _k = A4._json, A4._wjson, F._k


class K145Error(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


# ======================= wejścia (D0) =======================
def kontrola_pol(case: Path, slad: list) -> int:
    for r in slad:
        for f in "pTU":
            p = case / r["chwila"] / f
            if not p.is_file():
                raise K145Error("E_BRAK_CHWILI", f"brak {r['chwila']}/{f}")
            if sha256_file(p) != r[f"sha256_{f}"]:
                raise K145Error("E_SLAD", f"{r['chwila']}/{f} ≠ SHA śladu")
    return 3 * len(slad)


def wejscia(root: Path, przyp: str) -> dict:
    cfg = _json(root / KARTA_REL)
    c, runs = cfg["przypadki"][przyp], root / "runs"
    st = {x: A4._index(x, root) for x in {c["film"], c["pola"], c["ocena"], c["panel"]}}
    if not all((s or "").startswith("ODEBRANY") for s in st.values()):
        raise K145Error("E_WEJSCIE", f"INDEX: {st}")
    for x, pliki in ((c["ocena"], ("scena/przebiegi.csv", "scena/klapa.csv", "scena/klatki_pol.csv")), (c["panel"], ("przebieg_u.csv",))):
        q = _json(runs / x / "results.json").get("pliki_sha256", {})
        for p in pliki:
            if p in q and sha256_file(runs / x / p) != q[p]:
                raise K145Error("E_WEJSCIE", f"{x}/{p} zmieniony po przebiegu")
    case, slad = runs / c["pola"] / "cfd/P1/case", B.czytaj_csv(runs / c["ocena"] / "scena/klatki_pol.csv")
    if {r["run_id"] for r in slad} != {c["pola"]}:
        raise K145Error("E_RUN_ID", "ślad pól z innego biegu")
    n = kontrola_pol(case, slad)
    sc = _json(runs / c["film"] / "render/wejscie.json")
    pr, kl, pu = csv_kolumny(runs / c["ocena"] / "scena/przebiegi.csv"), csv_kolumny(runs / c["ocena"] / "scena/klapa.csv"), csv_kolumny(runs / c["panel"] / "przebieg_u.csv")
    p0, pp = float(sc["p0_Pa"]), B.postprocessing(case, [f"{z}_sr" for z in STREFY.values()])
    z0 = lambda t, v, x: {"t": np.concatenate([[0.0], t]), "v": np.concatenate([[x], v])}
    ser = {"p": {s: z0(pr["t_s"], (pr[f"p_{z}_Pa"] - p0) / 1e3, 0.0) for s, z in STREFY.items()},
           "T": {s: z0(*B.kolumna(pp, f"{z}_sr", "volAverage(T)"), 291.15) for s, z in STREFY.items()},
           "theta": {"theta": z0(kl["t_s"], np.degrees(kl["theta_rad"]), 0.0)}, "u": {"u": {"t": pu["t_s"], "v": 1e3 * pu["u_c_m"]}}}
    return {"przyp": przyp, "cfg": cfg, "c": c, "case": case, "slad": slad, "scena": sc, "ser": ser, "p0": p0,
            "D0": {"n_plikow_pol": n, "INDEX": st, "bledy": [],
                   "sha256": {f"{x}/results.json": sha256_file(runs / x / "results.json") for x in sorted(st)} | {f"{c['film']}/render/wejscie.json": sha256_file(runs / c["film"] / "render/wejscie.json")}}}


# ======================= sekwencja i kamera (D1, D7) =======================
def pozycja(kam: dict, az: float) -> list:
    a = math.radians(az)
    return [kam["cel"][0] + kam["promien_m"] * math.cos(a), kam["cel"][1] + kam["promien_m"] * math.sin(a), kam["wysokosc_m"]]


def chwile_ms(cfg: dict) -> list:
    return cfg.get("chwile_ms") or list(range(cfg["okno_ms"][0], cfg["okno_ms"][1] + 1))


def sekwencja(cfg: dict) -> list:
    """Wiersz na klatkę filmu: nr, chwila [ms], azymut, postój. Pola stałe przez wszystkie klatki chwili."""
    k, post, (az0, az1) = cfg["klatek_na_chwile"], cfg["postoj"], cfg["kamera"]["azymut_deg"]
    n_ruch = len(chwile_ms(cfg)) * k
    az = lambda i: az0 + (az1 - az0) * i / (n_ruch - 1)
    out, i = [], 0
    for ms in chwile_ms(cfg):
        for _ in range(k):
            out.append({"nr": len(out), "ms": ms, "azymut": az(i), "postoj": 0})
            i += 1
        if ms == post["ms"]:
            for q in range(1, post["klatek"] + 1):
                s = q / post["klatek"]
                out.append({"nr": len(out), "ms": ms, "azymut": az(i - 1) + 360.0 * s * s * (3 - 2 * s), "postoj": 1})
    return out


def kontrola_sekwencji(wiersze: list, cfg: dict) -> list:
    ocz = [(ms, p) for ms in chwile_ms(cfg) for p, n in ((0, cfg["klatek_na_chwile"]), (1, cfg["postoj"]["klatek"] if ms == cfg["postoj"]["ms"] else 0)) for _ in range(n)]
    ok = [(w["ms"], w["postoj"]) for w in wiersze] == ocz and [w["nr"] for w in wiersze] == list(range(len(ocz)))
    return [] if ok else [_k("E_SEKWENCJA", "D1", f"{len(wiersze)} klatek, kolejność albo liczba inna niż w karcie ({len(ocz)})")]


def plan(w: dict, wiersze: list) -> list:
    """Chwile renderu: klapa i panel z odebranej sceny; brak zapisu pól = odmowa."""
    sl = {round(1e3 * float(r["t_s"]), 6): r["chwila"] for r in w["slad"]}
    sc = {k["chwila"]: k for k in w["scena"]["klatki"] if re.fullmatch(r"c\d{6}", k["katalog"])}
    luk, out = w["c"]["luk_ms"], []
    for ms in sorted({x["ms"] for x in wiersze}):
        if ms not in sl or sl[ms] not in sc:
            raise K145Error("E_BRAK_CHWILI", f"brak zapisu pól w {ms} ms")
        k = sc[sl[ms]]
        out.append({"ms": ms, "chwila": k["chwila"], "t": k["t"], "katalog": f"c{ms:03d}", "klapa": k["klapa"], "panel": k["panel"], "luk": luk[0] <= ms <= luk[1],
                    "klatki": [{"nr": x["nr"], "pozycja": pozycja(w["cfg"]["kamera"], x["azymut"])} for x in wiersze if x["ms"] == ms]})
    return out


# ======================= render =======================
def ziarna_otworu(yp: float) -> list:
    return [[0.4572 + dx, yp + dy, 1.143 + dz] for dx in (-0.03, 0, 0.03) for dy in (-0.06, 0.06) for dz in (-0.03, 0, 0.03)]


def ziarna(yp: float) -> list:
    """Stałe punkty startu linii przepływu (te same w każdej chwili)."""
    arc = [[x, yp + f * (2.0193 - yp), z] for x in (0.15, 0.36, 0.56, 0.77) for f in (0.2, 0.5, 0.8) for z in (0.35, 0.75, 1.0, 1.3, 1.7, 2.05)]
    wyl = [[x, f * yp, z] for x in (0.2, 0.4572, 0.71) for f in (0.35, 0.7) for z in (0.4, 0.9, 1.4, 1.9)]
    return arc + ziarna_otworu(yp) + wyl


def geometria(w: dict) -> dict:
    ob = [o["bbox"] for o in w["scena"]["obrysy"] if o["typ"] == "box"]
    yp = w["c"]["przegroda_y_m"]
    sz, strefa = ob[0], next(b for b in ob[1:] if b[3] > b[2])
    prz = next(b for b in ob if b[2] == b[3] == yp and b[1] - b[0] > 0.9)
    otw = next(b for b in ob if b[2] == b[3] == yp and b[1] - b[0] < 0.9)
    return {"szafa": sz, "strefa": strefa, "przegroda": prz, "otwor": otw}


def renderuj(w: dict, out: Path, chwile: list) -> None:
    r, cfg, g = out / "render", w["cfg"], geometria(w)
    r.mkdir()
    foam, _ = F.przygotuj_case(w["case"], out.name.replace(".", "_"), [k["chwila"] for k in chwile])
    sz = [0.75, 0.78, 0.85]
    wsp = {"case_foam": foam, "n_komorek": int(A3.internal(w["case"] / "0/V").size), "rozmiar": cfg["kamera"]["rozmiar"], "cel": cfg["kamera"]["cel"], "kat_deg": cfg["kamera"]["kat_deg"],
           "tlo": [x / 255 for x in TLO], "bryly": [[g["szafa"], sz, 0.06], [g["przegroda"], sz, 0.18], [g["otwor"], [1.0, 0.55, 0.0], 0]], "strefa_luku": g["strefa"],
           "izo": cfg["izo"], "linie": cfg["linie"], "paleta_linii": "Cool to Warm", "krycie_panelu": cfg["krycie_panelu"], "ziarna": ziarna(w["c"]["przegroda_y_m"])}
    from .wiz01_1 import DISTRO, SKRYPT_REL
    grupy, cel, i = [[] for _ in range(min(CZESCI, len(chwile)))], sum(len(k["klatki"]) + 6 for k in chwile) / CZESCI, 0
    for k in chwile:                     # ciągłe części o podobnej liczbie klatek
        if i < len(grupy) - 1 and sum(len(q["klatki"]) + 6 for q in grupy[i]) >= cel:
            i += 1
        grupy[i].append(k)
    proc = []
    for i, gr in enumerate(x for x in grupy if x):
        d = r / f"czesc_{i}"
        d.mkdir()
        _wjson(d / "wejscie.json", wsp | {"out": B.wsl_path(d), "chwile": gr})
        log = open(d / "pvbatch.log", "w", encoding="utf-8")
        proc.append((d, log, subprocess.Popen(["wsl", "-d", DISTRO, "--", "env", "LP_NUM_THREADS=2", "OMP_NUM_THREADS=2", "bash", B.wsl_path(ROOT / SKRYPT_REL), B.PVBATCH, B.wsl_path(Path(__file__).with_name("pv_k14_5.py")),
                                               B.wsl_path(d / "wejscie.json")], stdout=log, stderr=log)))
    kody = [(d, p.wait(), log.close())[:2] for d, log, p in proc]
    for d, kod in kody:
        if kod:
            b = d / "scena_blad.json"
            raise K145Error(_json(b)["kod"] if b.is_file() else "E_PVBATCH", f"{d.name}: kod {kod}")
    for d, _ in kody:
        for x in sorted(d.glob("c[0-9]*")):
            x.rename(r / x.name)


# ======================= kontrole chwil (D2–D7) =======================
def siatka(case: Path) -> dict:
    from scipy.spatial import cKDTree  # noqa: F401
    V, C = A3.internal(case / "0/V"), A3.internal(case / "0/C")
    s = (case / "constant/polyMesh/cellZones").read_text(encoding="utf-8")
    str_ = {m.group(1): np.array(m.group(2).split(), dtype=int) for m in re.finditer(r"(\w+)\s*\{\s*type\s+cellZone;\s*cellLabels\s+List<label>\s*\d+\s*\(([^)]*)\)", s)}
    return {"V": V, "C": C, "h": np.cbrt(6 * math.sqrt(2) * V), "strefy": str_}


def kontrola_izo(od: dict, punkty: dict, T: np.ndarray, S: dict, poziomy: list) -> dict:
    """D3: T na powierzchni = poziom; każdy punkt blisko komórki gorętszej i chłodniejszej (≤ 2 krawędzie tej komórki, uzupełnienie 1)."""
    from scipy.spatial import cKDTree
    bl, o = [], {}
    for z, e in zip(poziomy, od["izo"], strict=True):
        L = float(z["T_K"])
        gor, n = T > L, e["n_punktow"]
        o[z["T_K"]] = {"n_punktow": n, "n_komorek_goracych": int(gor.sum())}
        if e["wartosc"] != [L] or (n and not gor.any()):
            bl.append(_k("E_IZO", str(L), f"powierzchnia {e['wartosc']}, {n} punktów, {int(gor.sum())} komórek powyżej poziomu"))
        elif not n and int(gor.sum()) > PUSTA_MAX:
            bl.append(_k("E_IZO", str(L), f"brak powierzchni mimo {int(gor.sum())} komórek powyżej poziomu"))
        elif n:
            if not (abs(e["T_min"] - L) <= 1e-3 * L and abs(e["T_max"] - L) <= 1e-3 * L):
                bl.append(_k("E_IZO", str(L), f"T na powierzchni {e['T_min']}–{e['T_max']}"))
            X = punkty[f"izo_{z['T_K']}"].astype(float)
            for nazwa, m in (("goraca", gor), ("chlodna", ~gor)):
                d, i = cKDTree(S["C"][m]).query(X)
                q = float((d / S["h"][m][i]).max())
                o[z["T_K"]][nazwa] = q
                if not q <= 2.0:
                    bl.append(_k("E_IZO", str(L), f"punkt powierzchni {q:.2f} rozmiaru od najbliższej komórki ({nazwa})"))
    return {"poziomy": o, "bledy": bl}


def kontrola_klapy(klapa: dict, th: dict, t: float, chwila: str) -> dict:
    x, kąt = B.wartosc_w(th["t"], th["v"], t), B.kat_z_punktow(klapa)
    return {"roznica_deg": abs(kąt - x), "bledy": [] if abs(kąt - x) <= 0.5 else [_k("E_KLAPA", chwila, f"{kąt:.3f}° ≠ {x:.3f}°")]}


def kontrola_linii(q: dict, L: dict, U: np.ndarray, C: np.ndarray, otwor: np.ndarray, chwila: str) -> list:
    """D7 (U4, U7): pokazane są wszystkie odcinki ≥ 5 m/s; brak linii przy szybkim przepływie w otworze (pole z pliku) jest błędem."""
    from scipy.spatial import cKDTree
    n, pr, bl = q["n_punktow"], q["przed"], []
    if n and not (q["U_min"] >= L["U_min_m_s"] and np.abs(np.subtract(q["skala"], L["U_skala_m_s"])).max() <= 1e-6):
        bl.append(_k("E_LINIE", chwila, f"prędkość lub skala: {q}"))
    if pr["n_szybkich"] and not (n and q["n_szybkich"] >= pr["n_szybkich"] and abs(q["U_max"] - pr["U_max"]) <= 1e-3 * pr["U_max"]):
        bl.append(_k("E_LINIE", chwila, f"zgubione odcinki: {q}"))
    u = np.linalg.norm(U[cKDTree(C).query(otwor)[1]], axis=1)
    if not np.isfinite(u).all() or (u.min() >= 10.0 and not n):
        bl.append(_k("E_LINIE", chwila, f"brak linii, a w otworze co najmniej {u.min():.1f} m/s"))
    return bl


def kontrola_kamery(kam: list, klatki: list, cfg: dict) -> list:
    k, zg = cfg["kamera"], lambda a, b: bool(np.abs(np.subtract(a, b)).max() <= 1e-6)
    return [_k("E_KAMERA", str(a["nr"]), "kamera ≠ karta") for a, b in zip(kam, klatki, strict=True)
            if a["nr"] != b["nr"] or not (zg(a["pozycja"], b["pozycja"]) and zg(a["cel"], k["cel"]) and zg(a["kat"], k["kat_deg"]))]


def kontrola_chwili(w: dict, kat: Path, k: dict, S: dict) -> dict:
    od, cfg = _json(kat / "odczyt.json"), w["cfg"]
    z = np.load(kat / "pv_pola.npz")
    pole = {f: B._rozwin(A3.internal(w["case"] / k["chwila"] / f), f, S["V"].size) for f in "pTU"}
    r = {"D2": {"bledy": [_k("E_POLE", f, k["chwila"]) for f in "pTU" if not np.array_equal(z[f].astype(np.float32), pole[f].astype(np.float32))]}}
    r["D3"] = kontrola_izo(od, np.load(kat / "izo.npz"), pole["T"], S, cfg["izo"])
    th, u = w["ser"]["theta"]["theta"], w["ser"]["u"]["u"]
    r["D4"] = kontrola_klapy(od["klapa"], th, k["t"], k["chwila"])
    y = B.wartosc_w(u["t"], u["v"], k["t"])
    if y is None:
        r["D5"] = {"bledy": [] if not od.get("panel") else [_k("E_PANEL", k["chwila"], "panel bez zapisu ugięcia")]}
    else:
        pn = od.get("panel")
        e = abs(1e3 * (pn["xyz_po_warp"][1] - pn["xyz_wezla"][1]) / cfg["powiekszenie_panelu"] - y) if pn else math.inf
        r["D5"] = {"roznica_mm": e, "bledy": [] if e <= 1e-3 * float(np.abs(u["v"]).max()) and pn["skala"] == cfg["powiekszenie_panelu"] else [_k("E_PANEL", k["chwila"], f"różnica {e} mm")]}
    bl = []
    for s, zn in STREFY.items():
        i = S["strefy"][zn]
        for g, a in (("p", (float(pole["p"][i] @ S["V"][i] / S["V"][i].sum()) - w["p0"]) / 1e3), ("T", float(pole["T"][i] @ S["V"][i] / S["V"][i].sum()))):
            q = w["ser"][g][s]
            y = B.wartosc_w(q["t"], q["v"], k["t"])
            if y is None or not abs(y - a) <= 1e-3 * float(np.ptp(q["v"])):
                bl.append(_k("E_WARTOSC", f"{g} {s}", f"{k['chwila']}: seria {y}, pole {a}"))
    r["D6"] = {"bledy": bl}
    bl = kontrola_kamery(od["kamery"], k["klatki"], cfg) + kontrola_linii(od["linie"], cfg["linie"], pole["U"], S["C"], np.array(ziarna_otworu(w["c"]["przegroda_y_m"])), k["chwila"])
    r["D7"] = {"bledy": bl}
    return r


# ======================= klatka =======================
class Plansza:
    """Tło klatki (wykresy, napisy) dla jednej chwili; obraz 3D i podpisy obiektów są doklejane w `klatka`."""

    def __init__(self, w: dict, run_id: str):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import ImageFont
        self.w, tx, c, cfg = w, w["cfg"]["teksty"], w["c"], w["cfg"]
        self.fig = fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=[x / 255 for x in TLO])
        J, S = "#e8eaf0", "#aab0bf"
        fig.text(0.008, 0.985, c["tytul"], fontsize=21, va="top", color=J, weight="bold")
        fig.text(0.008, 0.955, c["etykieta"], fontsize=13, va="top", color="#ffc05c", weight="bold")
        self.czas = fig.text(0.665, 0.985, "", fontsize=26, va="top", ha="right", color=J, weight="bold")
        self.luk = fig.text(0.545, 0.978, "", fontsize=16, va="top", ha="right", weight="bold")
        self.post = fig.text(0.440, 0.958, "", fontsize=13, va="top", ha="right", color=S)
        z = tx["zastrzezenia"] + "\n" + tx["zastrzezenie_C"].format(dT=c["dT_C"])
        fig.text(0.008, 0.0735, z, fontsize=9.6, va="top", color=S, linespacing=1.3)
        fig.text(0.992, 0.006, tx["slad"].format(run=run_id, pola=c["pola"], panel=c["panel"]) + "\n" + tx["ruch"].format(k=cfg["klatek_na_chwile"]), fontsize=7.5, va="bottom", ha="right", color="#7f8696")
        fig.text(0.692, 0.157, tx["legenda"], fontsize=10, va="top", color=J, linespacing=1.4)
        self.kur = []
        for i, g in enumerate(("p", "T", "theta", "u")):
            a = fig.add_axes([0.722, 0.800 - 0.186 * i, 0.268, 0.135], facecolor="#1a1e29")
            a.axvspan(*c["luk_ms"], color="#ff8c1a", alpha=0.13, lw=0)
            for n, s in w["ser"][g].items():
                a.plot(1e3 * s["t"], s["v"], color=KOLOR[n], lw=1.8, label=tx["serie"].get(n))
                self.kur.append((g, n, s, a.plot([], [], "o", ms=6, color=KOLOR[n], mec="w", mew=0.8)[0], a.axvline(0, color="w", lw=1.0, alpha=0.7)))
            if g == "T":
                a.set_yscale("log")
                a.set_yticks([300, 1000, 3000], ["300", "1000", "3000"]), a.minorticks_off()
            a.set_xlim(*cfg["okno_ms"]), a.set_ylim(*cfg["osie"][g]), a.grid(alpha=0.18)
            a.set_title(tx["wykresy"][g], fontsize=11, color=J, pad=4), a.tick_params(labelsize=8.5, colors=S)
            for b in a.spines.values():
                b.set_color("#4a5162")
            if len(w["ser"][g]) > 1:
                a.legend(fontsize=8.5, loc="upper left" if g == "T" else "upper right", facecolor="#1a1e29", edgecolor="none", labelcolor=J, framealpha=0.6)
        from matplotlib import colormaps
        a = fig.add_axes([0.47, 0.905, 0.19, 0.011])
        a.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=colormaps["coolwarm"], extent=[*cfg["linie"]["U_skala_m_s"], 0, 1])
        a.set_yticks([]), a.tick_params(labelsize=8.5, colors=S), a.set_title(tx["pasek"], fontsize=9.5, color=J, pad=3)
        self.pasek = a
        import matplotlib
        p = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"
        self.font = ImageFont.truetype(str(p), 17)
        g = geometria(w)
        o = g["otwor"]
        self.otwor = [(o[0] + o[1]) / 2, o[2], o[5]]
        self.bl = []

    def tlo(self, k: dict, postoj: int, t_kursora: float | None = None) -> tuple[np.ndarray, dict]:
        tx, t = self.w["cfg"]["teksty"], k["t"] if t_kursora is None else t_kursora
        self.czas.set_text(tx["czas"].format(t=1e3 * k["t"]))
        self.luk.set_text(tx["luk_on"] if k["luk"] else tx["luk_off"])
        self.luk.set_color("#ff5a3c" if k["luk"] else "#8a91a3")
        self.post.set_text(tx["postoj"] if postoj else "")
        nar = {}
        for g, n, s, p, ln in self.kur:
            y = B.wartosc_w(s["t"], s["v"], t)
            p.set_data([] if y is None else [1e3 * t], [] if y is None else [y])
            ln.set_xdata([1e3 * t] * 2)
            nar[f"{g}/{n}"] = {"x_ms": float(ln.get_xdata()[0]), "y": float(p.get_ydata()[0]) if y is not None else None}
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy(), nar

    def teksty(self) -> list:
        return [x.get_text() for x in self.fig.texts] + [q for a in self.fig.axes for q in (a.get_title(),)]

    def poza_kadrem(self) -> list:
        out = []
        for x in [*self.fig.texts, *(a.title for a in self.fig.axes)]:
            if x.get_text().strip():
                b = x.get_window_extent()
                if b.x0 < 0 or b.x1 > W_PX or b.y0 < 0 or b.y1 > H_PX:
                    out.append(_k("E_KADR", x.get_text()[:40], f"{b.x0:.0f}–{b.x1:.0f}, {b.y0:.0f}–{b.y1:.0f}"))
                wp, hp = self.w["cfg"]["kamera"]["rozmiar"]      # U3: napis pod obrazem 3D byłby zasłonięty (pasek prędkości jest przywracany)
                if x is not self.pasek.title and b.x0 < WIDOK_XY[0] + wp and b.y1 > H_PX - WIDOK_XY[1] - hp and b.y0 < H_PX - WIDOK_XY[1]:
                    out.append(_k("E_ZASLONIETY", x.get_text()[:40], f"y {b.y0:.0f}–{b.y1:.0f} pod obrazem 3D"))
        return out

    def rzut(self, X, poz) -> tuple[float, float]:
        kam = self.w["cfg"]["kamera"]
        d = np.subtract(kam["cel"], poz)
        d = d / np.linalg.norm(d)
        pr = np.cross(d, [0, 0, 1])
        pr = pr / np.linalg.norm(pr)
        g, q, (wp, hp) = np.cross(pr, d), np.subtract(X, poz), kam["rozmiar"]
        f = hp / 2 / math.tan(math.radians(kam["kat_deg"]) / 2) / float(q @ d)
        return wp / 2 + f * float(q @ pr), hp / 2 - f * float(q @ g)

    def klatka(self, tlo: np.ndarray, png: Path, k: dict, poz: list) -> np.ndarray:
        from PIL import Image, ImageDraw
        im = Image.open(png).convert("RGB")
        dr = ImageDraw.Draw(im)
        kl, pn = k["klapa"], [0.4572, 2.0193, 0.643]
        kon = np.mean([kl["point2"], np.add(kl["point2"], np.subtract(kl["point1"], kl["origin"]))], axis=0)
        pola = []
        for s, X, dy in (("pressure flap", kon, -26), ("panel ×20", pn, 6), ("opening", self.otwor, -26)):
            x, y = self.rzut(X, poz)
            pola.append((s, dr.textbbox((x, y + dy), s, font=self.font, anchor="ma", stroke_width=3)))
            dr.text((x, y + dy), s, font=self.font, fill=(240, 242, 248), anchor="ma", stroke_width=3, stroke_fill=TLO)
        self.bl += kontrola_podpisow(pola, im.size)
        out, (x0, y0) = tlo.copy(), WIDOK_XY
        a = np.asarray(im)
        out[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
        # pasek prędkości leży na obrazie 3D: przywrócenie jego pola z tła
        b = self.pasek.get_tightbbox().expanded(1.06, 1.25)
        r0, r1, c0, c1 = int(H_PX - b.y1), int(H_PX - b.y0), int(b.x0), int(b.x1)
        out[r0:r1, c0:c1] = tlo[r0:r1, c0:c1]
        return out


def kontrola_podpisow(pola: list, rozmiar: tuple) -> list:
    """U8: podpisy obiektów w obrazie 3D i bez wzajemnego nachodzenia."""
    bl = [_k("E_PODPIS", s, f"poza obrazem: {b}") for s, b in pola if not (b[0] >= 0 and b[1] >= 0 and b[2] <= rozmiar[0] and b[3] <= rozmiar[1])]
    return bl + [_k("E_PODPIS", f"{s}/{z}", "podpisy nachodzą na siebie") for i, (s, a) in enumerate(pola) for z, b in pola[i + 1:]
                 if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]]


def kontrola_czasu(teksty: list, tx: dict, ms: int, postoj: int, luk_ms: list) -> list:
    """U5: napis czasu, stan łuku i postój zgodne z wierszem sekwencji."""
    luk = luk_ms[0] <= ms <= luk_ms[1]
    ok = tx["czas"].format(t=ms) in teksty and (tx["luk_on"] in teksty) == luk and (tx["luk_off"] in teksty) == (not luk) and (tx["postoj"] in teksty) == bool(postoj)
    return [] if ok else [_k("E_CZAS", f"{ms} ms", "napis czasu, stanu łuku albo postoju niezgodny z chwilą")]


def kontrola_tekstow(teksty: list, w: dict, run_id: str) -> list:
    c, tx, calosc = w["c"], w["cfg"]["teksty"], "\n".join(teksty)
    wym = [c["etykieta"], c["tytul"], run_id, c["pola"], c["panel"], tx["zastrzezenia"], tx["zastrzezenie_C"].format(dT=c["dT_C"]), tx["legenda"]]
    bl = [_k("E_ETYKIETA", "tekst", f"brak: „{x[:50]}”") for x in wym if x not in calosc]
    zle = sorted(set(re.findall(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]", calosc)))
    return bl + ([_k("E_JEZYK", "tekst", f"polskie litery {zle}")] if zle else [])


class Film:
    """Klatki filmu składane z zapisanych obrazów (kod i kontrola D10 używają tego samego składania)."""

    def __init__(self, w: dict, out: Path, chwile: list, wiersze: list, run_id: str):
        self.p, self.out, self.w, self.wiersze = Plansza(w, run_id), out, w, wiersze
        self.ch, self.pam, self.nar, self.tx, self.bl = {k["ms"]: k for k in chwile}, {}, {}, {}, []

    def __call__(self, wiersz: dict) -> np.ndarray:
        k, kl = self.ch[wiersz["ms"]], (wiersz["ms"], wiersz["postoj"])
        if kl not in self.pam:
            if len(self.pam) > 24:
                self.pam.pop(next(iter(self.pam)))
            self.pam[kl], self.nar[kl] = self.p.tlo(k, wiersz["postoj"])
            tx = self.tx[kl] = [x for x in self.p.teksty() if x]
            self.bl += kontrola_tekstow(tx, self.w, self.out.name) + self.p.poza_kadrem() + kontrola_czasu(tx, self.w["cfg"]["teksty"], *kl, self.w["c"]["luk_ms"])
            for n, a in self.nar[kl].items():
                g, s = n.split("/")
                y = B.wartosc_w(self.w["ser"][g][s]["t"], self.w["ser"][g][s]["v"], k["t"])
                if abs(a["x_ms"] - wiersz["ms"]) > 1e-6 or (y is None) != (a["y"] is None) or (y is not None and abs(y - a["y"]) > 1e-9 + 1e-3 * float(np.ptp(self.w["ser"][g][s]["v"]))):
                    self.bl.append(_k("E_WARTOSC", n, f"kursor {a} w {wiersz['ms']} ms"))
        return self.p.klatka(self.pam[kl], self.out / "render" / k["katalog"] / f"f{wiersz['nr']:04d}.png", k, pozycja(self.w["cfg"]["kamera"], wiersz["azymut"]))


def kontrola_tresci(klatki_mp4, film: Film, wiersze: list) -> dict:
    """D10: PSNR ≥ 30 dB i MSE wobec swojej klatki mniejsze niż wobec klatki sąsiedniej chwili (± liczba klatek na chwilę)."""
    kr, bl, pmin, n = film.w["cfg"]["klatek_na_chwile"], [], math.inf, 0
    buf = {}

    def zr(i):
        if i not in buf:
            if len(buf) > 40:
                for q in [q for q in buf if q < i - 2 * kr]:
                    del buf[q]
            buf[i] = film(wiersze[i])[::2, ::2]
        return buf[i]

    for i, fr in enumerate(klatki_mp4):
        if i >= len(wiersze):
            n = i + 1
            break
        n, a = i + 1, fr[::2, ::2]
        m = F._mse(a, zr(i))
        psnr = math.inf if m == 0 else 10 * math.log10(255 ** 2 / m)
        pmin = min(pmin, psnr)
        sas = [F._mse(a, zr(j)) for j in (i - kr, i + kr) if 0 <= j < len(wiersze)]
        if psnr < 30 or (sas and m >= min(sas)):
            bl.append(_k("E_MP4_TRESC", f"klatka {i}", f"PSNR {psnr:.1f} dB, MSE {m:.2f}, sąsiednie {[round(x, 2) for x in sas]}"))
    if n != len(wiersze):
        bl.append(_k("E_MP4_TRESC", "liczba", f"{n} ≠ {len(wiersze)}"))
    return {"psnr_min_dB": pmin, "n": n, "n_bledow": len(bl), "bledy": bl[:20]}


# ======================= przypadki błędne =======================
def przypadki(w: dict, out: Path, chwile: list, wiersze: list, S: dict, film: Film) -> dict:
    def kod(f):
        try:
            b = f()
        except K145Error as e:
            return e.kod
        return b[0]["kod"] if b else None

    def x1():
        import shutil
        d = out / "X/x1"
        r = w["slad"][20]
        (d / r["chwila"]).mkdir(parents=True)
        for f in "pTU":
            shutil.copy(w["case"] / r["chwila"] / f, d / r["chwila"] / f)
        p = d / r["chwila"] / "T"
        t = p.read_text(encoding="utf-8")
        i = t.index("(\n") + 2
        j = t.index("\n", i)
        p.write_text(t[:i] + repr(float(t[i:j]) + 1.0) + t[j:], encoding="utf-8", newline="\n")
        kontrola_pol(d, [r])

    def x2():
        plan(w | {"slad": [r for r in w["slad"] if abs(float(r["t_s"]) - 0.02) > 1e-9]}, wiersze)

    def x3():
        th = w["ser"]["theta"]["theta"]
        k = copy.deepcopy(next(q for q in chwile if q["ms"] == 45))
        deg = B.wartosc_w(th["t"], th["v"], k["t"])
        L = float(np.linalg.norm(np.subtract(k["klapa"]["point2"], k["klapa"]["origin"])))
        od = {"origin": k["klapa"]["origin"], "point1": k["klapa"]["point1"], "point2": [k["klapa"]["origin"][0], k["klapa"]["origin"][1] + L * math.cos(deg), k["klapa"]["origin"][2] + L * math.sin(deg)]}
        return kontrola_klapy(od, th, k["t"], "X3")["bledy"]

    def x4():
        a, b = out / "render/c020", next(q for q in chwile if q["ms"] == 60)
        return kontrola_izo(_json(a / "odczyt.json"), np.load(a / "izo.npz"), A3.internal(w["case"] / b["chwila"] / "T"), S, w["cfg"]["izo"])["bledy"]

    def x5():
        i = next(q["nr"] for q in wiersze if q["ms"] == 40)
        kr = w["cfg"]["klatek_na_chwile"]
        wy = wiersze[i:i + 2 * kr]
        return kontrola_tresci((film(q) for q in wy[kr:] + wy[:kr]), film, wy)["bledy"]

    def x6():
        w2 = w | {"c": w["c"] | {"etykieta": ""}}
        p = Plansza(w2, out.name)
        return kontrola_tekstow(p.teksty(), w, out.name)

    ocz = {"X1": "E_SLAD", "X2": "E_BRAK_CHWILI", "X3": "E_KLAPA", "X4": "E_IZO", "X5": "E_MP4_TRESC", "X6": "E_ETYKIETA"}
    wyn = {n: kod(f) for n, f in zip(ocz, (x1, x2, x3, x4, x5, x6), strict=True)}
    return {n: {"kod": wyn[n], "oczekiwany": o, "zgodny": wyn[n] == o} for n, o in ocz.items()}


def werdykty(K: dict, X: dict) -> dict:
    ok = lambda *n: all(K[x]["status"] == "PASS" for x in n)
    return {"T17": "PASS" if ok("D0", "D2", "D3", "D4", "D5", "D6", "D7", "D8") else "FAIL",
            "T48": "PASS" if ok("D0", "D1", "D4", "D5", "D6", "D7", "D9", "D10") and X and all(v["zgodny"] for v in X.values()) else "FAIL"}


# ======================= przebieg =======================
def run(przyp: str, runs: Path | None = None, run_id: str | None = None, podglad: list | None = None, root: Path = ROOT, skrot: bool = False) -> Path:
    t0, kod = dt.datetime.now().astimezone(), code_hash()
    run_id = run_id or f"K14.5-{przyp}-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs or root / "runs") / run_id
    out.mkdir(parents=True)
    w = wejscia(root, przyp)
    if skrot:
        w["cfg"] |= w["cfg"]["skrot"]
    wiersze = sekwencja(w["cfg"])
    if podglad:
        wiersze = [next(q for q in wiersze if q["ms"] == ms) for ms in podglad]
    chwile = plan(w, wiersze)
    czas = {"start": t0.isoformat()}
    renderuj(w, out, chwile)
    czas["render_s"] = (dt.datetime.now().astimezone() - t0).total_seconds()
    S = siatka(w["case"])
    per = {k["ms"]: kontrola_chwili(w, out / "render" / k["katalog"], k, S) for k in chwile}
    film = Film(w, out, chwile, wiersze, run_id)
    K = {"D0": w["D0"], "D1": {"n_klatek": len(wiersze), "bledy": [] if podglad else kontrola_sekwencji(wiersze, w["cfg"])}}
    for d in ("D2", "D3", "D4", "D5", "D6", "D7"):
        K[d] = {"n_chwil": len(per), "bledy": [b for p in per.values() for b in p[d]["bledy"]][:20]}
    K["D3"]["najwieksza_odleglosc"] = max((max(v.get("goraca", 0), v.get("chlodna", 0)) for p in per.values() for v in p["D3"]["poziomy"].values()), default=0)
    K["D3"]["puste"] = [{"ms": ms, "T_K": z, "n_komorek": v["n_komorek_goracych"]} for ms, p in per.items() for z, v in p["D3"]["poziomy"].items() if v["n_komorek_goracych"] and not v["n_punktow"]]
    K["D3"]["bez_powierzchni"] = len(K["D3"]["puste"])
    K["D4"]["max_deg"], K["D5"]["max_mm"] = max(p["D4"]["roznica_deg"] for p in per.values()), max(p["D5"].get("roznica_mm", 0) for p in per.values())
    X = {}
    if podglad:
        from PIL import Image
        for q in wiersze:
            Image.fromarray(film(q)).save(out / f"podglad_{q['ms']:03d}.png")
        K["D8"] = {"bledy": film.bl + film.p.bl}
    else:
        (out / "film").mkdir()
        mp4 = out / f"film/arc_flash_{przyp}_3D.mp4"
        F.koduj((film(q) for q in wiersze), mp4, w["cfg"])
        K["D8"] = {"n_plansz": len(film.nar), "bledy": (film.bl + film.p.bl)[:20]}
        _wjson(out / "teksty.json", {f"{a}_{b}": v for (a, b), v in film.tx.items()})
        _wjson(out / "kursory.json", {f"{a}_{b}": v for (a, b), v in film.nar.items()})
        F.koduj((film(q) for q in wiersze), out / "film/powtorzenie.mp4", w["cfg"])
        s1, s2 = sha256_file(mp4), sha256_file(out / "film/powtorzenie.mp4")
        (out / "film/powtorzenie.mp4").unlink()
        K["D9"] = F.kontrola_mp4(mp4, len(wiersze), w["cfg"]["fps"], out / "film/ffprobe.json") | {"sha256": s1, "sha256_powtorzenia": s2}
        if s1 != s2:
            K["D9"]["bledy"].append(_k("E_MP4", "sha", "powtórne kodowanie daje inny plik"))
        K["D10"] = kontrola_tresci(F.dekoduj(mp4), film, wiersze)
        X = przypadki(w, out, chwile, wiersze, S, film)
    for v in K.values():
        v["status"] = "FAIL" if v["bledy"] else "PASS"
    F_ = lambda q: str(q.relative_to(out)).replace("\\", "/")
    czas["razem_s"] = (dt.datetime.now().astimezone() - t0).total_seconds()
    res = {"run_id": run_id, "stage": "K14", "increment": f"K14.5 film 3D {przyp}", "przyp": przyp, "rodzaj": "DEV" if skrot or podglad else "TECH", "etykieta": w["c"]["etykieta"], "code_sha256": kod, "env": env_versions(), "czas": czas,
           "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL), "uzupelnienie_1_sha256": sha256_file(root / UZUP_REL), "uzupelnienie_2_sha256": sha256_file(root / UZUP2_REL)}, "karta": {"file": KARTA_REL, "sha256": sha256_file(root / KARTA_REL)}, "przypadek": w["c"], "podglad": bool(podglad),
           "kontrole": K, "X": X, "pliki_sha256": {F_(p): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and (p.suffix in (".mp4", ".json") or p.name == "izo.npz") and "X" not in p.relative_to(out).parts}}
    if not podglad:
        res |= werdykty(K, X)
    _wjson(out / "results.json", res)
    print(json.dumps({"run": run_id, "czas": czas, **{k: v["status"] for k, v in K.items()}, **{k: res.get(k) for k in ("T17", "T48")}, "X": {k: v["kod"] for k, v in X.items()},
                      "bledy": [b for v in K.values() for b in v["bledy"]][:6]}, ensure_ascii=False))
    return out


def main(argv=None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--przypadek", choices=("V3", "C5"), required=True)
    a.add_argument("--run-id")
    a.add_argument("--podglad")
    a.add_argument("--skrot", action="store_true")
    q = a.parse_args(argv)
    run(q.przypadek, run_id=q.run_id, podglad=[int(x) for x in q.podglad.split(",")] if q.podglad else None, skrot=q.skrot)
    return 0


if __name__ == "__main__":
    sys.exit(main())

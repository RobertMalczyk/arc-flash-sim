"""K15.6d (C5, część 4) — film drugiego przypadku „bliżej NIST” (T17, T48). Kryteria: raporty/K15_6d_specyfikacja.md.

Uruchomienie:  python -X utf8 -m arcflash.k15_6d --ocena RUN_K156b --panel RUN_K156c [--run-id ID] [--klatki 0.01,0.02]
`--klatki` daje podgląd: tylko podane chwile, bez MP4 i przypadków błędnych (katalog roboczy, nie do odbioru).
Render: pv_k14_3c.py (pvbatch w WSL) i odebrane funkcje k14_3b (B) i k14_3c (F) bez zmian. Nowe są: złożenie wejść C5, układ klatki, plansze,
kontrole F0–F9 i przypadki X. Bez solvera.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from . import k14_3a as A3
from . import k14_3b as B
from . import k14_3c as F
from . import k15_4a as A4
from . import k15_6a2 as G
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K15_6d_specyfikacja.md"
KARTA_REL, TEKSTY_REL = G.D + "film.json", G.D + "teksty_EN.json"
ZAWIAS_REL = "inputs/przypadki/V3-DEMO/zawias_B3.json"
V3_SCENA, V3_PANEL = "runs/K14.3a-20261217T134353-8084ebee/scena", "runs/K15.4a-20261216T114509-f732f38d"
V3_OCENA = "runs/K15.3b-20261215T141402-1e058d57"
UZUP_REL = "raporty/K15_6d_specyfikacja_uzupelnienie_1.md"
SYNTEZA_REL = "raporty/K14_3c_pochodzenie/wiarygodnosc_V3_synteza.md"
FILM = "film/arc_flash_C5.mp4"
WIDOKI = {"przekroj": ("T", "dp", "U"), "ukos": ("T_ukos", "dp_ukos"), "gora": ("T_gora", "dp_gora")}
STREFY = {"luk": "przedzial_luku", "wyl": "przedzial_wylacznika"}
KOLOR = {"luk": "#c0392b", "wyl": "#1f77b4", "panel": "#8e44ad"}
TOL_WYKRES, TOL_T = 1e-3, 1e-9
_status, _json, _wjson = A4._status, A4._json, A4._wjson
_k = F._k


class K156dError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


BLEDY = (K156dError, F.K143cError, B.K143bError, A3.K143aError)


# ======================= wejścia (F0) =======================
def csv_kolumny(p: Path) -> dict:
    with open(p, encoding="utf-8", newline="") as f:
        w = list(csv.reader(f))
    X = np.array([[float(x) for x in r] for r in w[1:]])
    return {n: X[:, i] for i, n in enumerate(w[0])}


def kontrola_pol(case: Path, slad: list) -> int:
    """SHA każdego pliku p, T, U = ślad oceny K15.6b."""
    for r in slad:
        for f in "pTU":
            p = case / r["chwila"] / f
            if not p.is_file() or sha256_file(p) != r[f"sha256_{f}"]:
                raise K156dError("E_SLAD", f"{r['chwila']}/{f} ≠ SHA śladu klatki_pol.csv")
    return 3 * len(slad)


def wejscia(root: Path, ocena: str, panel: str) -> dict:
    """F0: łańcuch przebiegów (panel z tej samej oceny, ocena z biegu), statusy w INDEX i SHA wszystkich plików, które czyta film."""
    runs = Path(root) / "runs"
    ro, rc = _json(runs / ocena / "results.json"), _json(runs / panel / "results.json")
    if rc["ocena_run"] != ocena:
        raise K156dError("E_RUN_ID", f"panel {panel} liczono z oceny {rc['ocena_run']}, a film bierze {ocena}")
    rb = _json(runs / ro["bieg_run"] / "results.json")
    if sha256_file(runs / ro["bieg_run"] / "results.json") != ro["bieg_results_sha256"]:
        raise K156dError("E_RUN_ID", f"results.json biegu {ro['bieg_run']} zmieniony po ocenie")
    dev = any("-DEV" in x for x in (ocena, panel, ro["bieg_run"]))
    st = {x: A4._index(x, Path(root)) for x in (ro["bieg_run"], ocena, panel)}
    if not dev and list(st.values()) != ["ODEBRANY_TECH", "ODEBRANY", "ODEBRANY"]:
        raise K156dError("E_WEJSCIE", f"INDEX: {st}")
    if not (ro["T08"] == ro["T16"] == rc["T13"] == rc["T45"] == rc["T46"] == "PASS"):
        raise K156dError("E_WEJSCIE", "próby T08, T16, T13, T45, T46 wejść nie są PASS")
    zle = [f"{x}/{n}" for x, r, pre in ((ocena, ro, "scena/"), (panel, rc, "scena/"), (panel, rc, "przebieg_u.csv"))
           for n, s in r["pliki_sha256"].items() if n.startswith(pre) and sha256_file(runs / x / n) != s]
    if zle:
        raise K156dError("E_WEJSCIE", f"pliki zmienione po przebiegu: {zle[:4]}")
    case = runs / ro["bieg_run"] / "cfd/P1/case"
    slad = B.czytaj_csv(runs / ocena / "scena/klatki_pol.csv")
    if {r["run_id"] for r in slad} != {ro["bieg_run"]}:
        raise K156dError("E_RUN_ID", "ślad pól z innego biegu")
    n = kontrola_pol(case, slad)
    return {"ocena": ocena, "panel": panel, "bieg": ro["bieg_run"], "dev": dev, "case": case, "slad": slad, "ro": ro, "rc": rc, "rb": rb, "do": runs / ocena, "dp": runs / panel,
            "karta": _json(Path(root) / G.KARTA_REL), "cfd": _json(Path(root) / G.CFD_REL), "fea": _json(Path(root) / G.FEA_REL),
            "zawias": _json(Path(root) / ZAWIAS_REL), "F0": {"status": "PASS", "INDEX": st, "n_plikow_pol": n, "okno_s": ro["okno_s"], "bledy": []}}


def serie(w: dict) -> dict:
    """Serie wykresów {grupa: {nazwa: {t, v}}} [s; kPa, K, °, mm]. Chwila 0 = stan początkowy z kart; ugięcie zaczyna się od pierwszego zapisu."""
    p0, T0 = float(w["cfd"]["fluid"]["initial_p_abs_Pa"]), float(w["cfd"]["fluid"]["initial_T_K"])
    pr, kl, pu = csv_kolumny(w["do"] / "scena/przebiegi.csv"), csv_kolumny(w["do"] / "scena/klapa.csv"), csv_kolumny(w["dp"] / "przebieg_u.csv")
    z0 = lambda t, v, x0: {"t": np.concatenate([[0.0], t]), "v": np.concatenate([[x0], v])}
    P = {n: z0(pr["t_s"], (pr[k] - p0) / 1e3, 0.0) for n, k in (("p_luk", "p_przedzial_luku_Pa"), ("p_wyl", "p_przedzial_wylacznika_Pa"), ("p_panel", "p_panel_Pa"),
                                                              ("S1_wyl", "S1_wyl_Pa"), ("S2_luk", "S2_luk_Pa"), ("S3_panel", "S3_panel_Pa"))}
    pp = B.postprocessing(w["case"], [f"{z}_{o}" for z in (*STREFY.values(), "otoczenie") for o in ("sr", "max")])
    T = {}
    for s, z in STREFY.items():
        T[f"T_{s}"] = z0(*B.kolumna(pp, f"{z}_sr", "volAverage(T)"), T0)
        T[f"Tmax_{s}"] = z0(*B.kolumna(pp, f"{z}_max", "max(T)"), T0)
    return {"p": P, "T": T, "theta": {"theta": z0(kl["t_s"], np.degrees(kl["theta_rad"]), math.degrees(float(w["zawias"]["theta0_rad"])))},
            "u": {"u": {"t": pu["t_s"], "v": 1e3 * pu["u_c_m"]}}, "_pp": pp}


def plan(cfg: dict, slad: list) -> dict:
    """Chwile filmu ze śladu pól; chwila bez zapisu = odmowa (bez interpolacji)."""
    pl = F.plan_klatek(cfg, slad)
    brak = [c["t"] for c in pl["chwile"] if c["luka"]]
    if brak:
        raise K156dError("E_BRAK_CHWILI", f"chwile bez zapisu pól: {brak[:5]}")
    return pl


def min_C(k: dict) -> float:
    """U9: najgorsza wartość kryterium C z komórek i z serii (seria łączy minima z różnych komórek, więc jest łagodniejsza)."""
    return min([v["min_K"] for v in k["seria"].values()] + [v["min_K"] for ch in k["komorki"].values() for v in ch.values()])


def zastrzezenia(w: dict, pp: dict, strefy: dict) -> dict:
    """Liczby zdań A1–A4 z pól (F.zastrzezenia), miejsce największej prędkości (U1) i zdanie C przy niespełnionym kryterium temperatury (U7)."""
    ro, g = w["ro"], w["karta"]["pola"]
    Z = F.zastrzezenia(w["case"], w["slad"], pp, strefy, w["karta"], {"e_H": ro["kontrole"]["L5"]["e_H_portu"], "nadwyzka_energii_otoczenia_J": float("nan")})
    Z["A2"].pop("dE_J"), Z["A2"]["teksty"].pop("dE_kJ")                      # nadwyżki energii otoczenia dla C5 nie policzono
    c = next(r["chwila"] for r in w["slad"] if abs(float(r["t_s"]) - Z["A1"]["t_U_max_s"]) <= TOL_T)
    i = int(np.argmax(np.linalg.norm(A3.internal(w["case"] / c / "U").reshape(-1, 3), axis=1)))
    x = np.array([float(A3.internal(w["case"] / f"0/C{a}")[i]) for a in "xyz"])
    ot, kl = g["otwor_przegrody"]["wartosc"], g["klapa"]["wartosc"]
    d = {"otwor": float(np.linalg.norm(x - [ot["srodek_xz_m"][0], g["przedzialy"]["wartosc"]["przegroda_y_m"], ot["srodek_xz_m"][1]])),
         "klapa": float(np.linalg.norm([max(abs(x[0] - kl["srodek_xy_m"][0]) - kl["b_m"] / 2, 0), max(abs(x[1] - kl["srodek_xy_m"][1]) - kl["L_m"] / 2, 0), x[2] - kl["z_m"]]))}
    m = min(d, key=d.get)
    Z["A1"] |= {"xyz_U_max_m": x.tolist(), "odleglosci_m": d, "gdzie": m if d[m] <= 0.5 else "inne"}
    if ro["kryterium_C"] != "PASS":
        dT = min_C(ro["kontrole"]["L10"])
        Z["C"] = {"min_K": dT, "teksty": {"dT": f"{abs(dT):.1f}"}}
    return Z


def zdania(tx: dict, Z: dict) -> list:
    dod = {"gdzie": tx["gdzie_U_max"][Z["A1"]["gdzie"]]}
    return [tx["zastrzezenia"][a].format(**Z[a]["teksty"], **dod) for a in ("A1", "A2", "A3", "A4", "C") if a in Z] + [tx["podstawa"]]


# ======================= geometria sceny =======================
def geometria(w: dict, X: float, tx: dict) -> dict:
    """Obrysy, napisy i sondy z karty C5 w układzie danych pv_k14_3c.py."""
    g, sz = w["karta"]["pola"], w["cfd"]["strefa_zrodla"]
    ob, py, ot, pn = g["geometria.zewnetrzne_m"]["wartosc"], g["przedzialy"]["wartosc"]["przegroda_y_m"], g["otwor_przegrody"]["wartosc"], g["panel"]["wartosc"]
    zb = [sz["srodek_m"][i] + d * sz["bok_m"] / 2 for i in range(3) for d in (-1, 1)]
    r = ot["bok_m"] / 2
    (ox, oz), xm, zc = ot["srodek_xz_m"], X + 0.02, sz["srodek_m"][2]
    P, UG, W3 = ["przekroj"], ["ukos", "gora"], ["przekroj", "ukos", "gora"]
    pomar, szary = [1.0, 0.55, 0.0], [0.35, 0.35, 0.35]
    obrysy = [{"typ": "box", "bbox": [0.0, ob[0], 0.0, ob[1], 0.0, ob[2]], "kolor": [0, 0, 0], "szer": 2.5, "kamery": W3},
              {"typ": "linia", "p1": [xm, py, 0.0], "p2": [xm, py, ob[2]], "kolor": szary, "szer": 2.5, "kamery": P},
              {"typ": "linia", "p1": [xm + 0.01, py, oz - r], "p2": [xm + 0.01, py, oz + r], "kolor": pomar, "szer": 7.0, "kamery": P},
              {"typ": "box", "bbox": zb, "kolor": pomar, "szer": 1.5, "kamery": W3},
              {"typ": "linia", "p1": [xm, pn["y_m"], pn["z_od_m"]], "p2": [xm, pn["y_m"], pn["z_do_m"]], "kolor": [0.1, 0.3, 1.0], "szer": 2.0, "kamery": P},
              {"typ": "box", "bbox": [0.0, ob[0], py, py, 0.0, ob[2]], "kolor": szary, "szer": 2.0, "kamery": UG},
              {"typ": "box", "bbox": [ox - r, ox + r, py, py, oz - r, oz + r], "kolor": pomar, "szer": 5.0, "kamery": UG}]
    n = tx["geometria"]
    ciemny, ziel, fiol = [0.8, 0.35, 0.0], [0.0, 0.45, 0.0], [0.65, 0.0, 0.65]
    napisy = {"przekroj": [(n["otoczenie"], [X, -0.9, 2.75], None), (n["wylacznik"], [X, 0.05, 0.12], None), (n["luk"], [X, py + 0.03, 0.12], None),
                           (n["strefa"], [X, zb[2], zb[4] - 0.16], ciemny), (n["otwor"], [X, py - 0.42, oz + 0.12], ciemny),
                           (n["klapa"], [X, g["klapa"]["wartosc"]["os_zawiasu"]["punkt_m"][1] - 0.3, 2.36], ziel), (n["panel"], [X, 2.06, 0.5], fiol)],
              "gora": [(n["wylacznik"], [ob[0] - 0.12, 0.04, zc], None), (n["luk"], [ob[0] - 0.12, py + 0.04, zc], None),
                       (n["strefa"], [zb[0] + 0.02, zb[2] + 0.02, zc], ciemny), (n["otwor"], [ox + r + 0.05, py - 0.24, zc], ciemny),
                       (n["klapa"], [ob[0] + 0.03, 1.45, zc], ziel), (n["panel"], [ob[0] + 0.03, 2.05, zc], fiol)], "ukos": []}
    S = {k: v["punkt_m"] for k, v in g["sondy"]["wartosc"].items() if k != "S4_otoczenie"}     # S4 nad kadrem
    return {"obrysy": obrysy, "napisy": napisy, "sondy": [{"nazwa": k, "punkt_m": [X + 0.05, p[1], p[2]]} for k, p in S.items()],
            "sondy_3d": [{"nazwa": k, "punkt_3d_m": [max(p[0], 0.02), min(p[1], ob[1] - 0.02), p[2]]} for k, p in S.items()], "z_przekroju": zc}


# ======================= render =======================
def klatki_renderu(w: dict, pl: dict, ser: dict) -> list:
    L, th = float(w["zawias"]["L_m"]), ser["theta"]["theta"]
    vtu = {round(float(r["t_s"]) * 1e9): r["plik_vtu"] for r in B.czytaj_csv(w["dp"] / "scena/indeks_czasu.csv")}
    out = []
    for c in pl["chwile"]:
        kat = B.wartosc_w(th["t"], th["v"], c["t"])
        if kat is None:
            raise K156dError("E_BRAK_CHWILI", f"brak θ w t = {c['t']} s")
        v = vtu.get(round(c["t"] * 1e9))
        out.append({"chwila": c["chwila"], "t": c["t"], "katalog": c["katalog"], "klapa": B.klapa_punkty(math.radians(kat), w["karta"], L),
                    "panel": {"vtu": B.wsl_path(w["dp"] / "scena" / v), "pole_u": "U", "skala": B.POWIEKSZENIE_U, "punkt_odczytu": w["fea"]["punkt_m"]} if v else None})
    return out


def chwile_t48(cfg: dict, pl: dict) -> list:
    """T48-P: (t, θ) z karty; w krótszym oknie roboczym pierwsza, środkowa i ostatnia chwila."""
    ts = [c["t"] for c in pl["chwile"]]
    zad = cfg["T48_P"]["t_s"]
    if any(min(abs(t - x) for x in ts) > TOL_T for t in zad):
        zad = [ts[0], ts[len(ts) // 2], ts[-1]]
    return list(zip(zad, cfg["T48_P"]["theta_deg"]))


def renderuj(w: dict, out: Path, cfg: dict, kl: list, dodatkowe: list, sk: dict, geo: dict) -> dict:
    r = out / "render"
    r.mkdir()
    case_foam, K19 = F.przygotuj_case(w["case"], out.name.replace(".", "_"), sorted({k["chwila"] for k in kl}, key=float))
    X, nazwy = float(cfg["przekroj_x_m"]), [n for u in cfg["ujecia"] for n in WIDOKI[u]]
    W = {"tryb": "render", "out": B.wsl_path(r), "case_foam": case_foam, "p0_Pa": float(w["cfd"]["fluid"]["initial_p_abs_Pa"]), "n_komorek": int(A3.internal(w["case"] / "0/V").size),
         "skale": {k: sk[k] for k in ("T", "dp_kPa", "U")}, "przekroj": {"origin": [X, 1.0, 1.0], "normal": [1, 0, 0]},
         "przekroj_z": {"origin": [X, 1.0, geo["z_przekroju"]], "normal": [0, 0, 1]}, "kamery": cfg["kamery"], "wektory": {"co_ktory": 3, "dlugosc_m": 0.07},
         "obrysy": geo["obrysy"], "sondy": geo["sondy"], "sondy_3d": geo["sondy_3d"], "widoki": [v for v in F.WIDOKI if v["nazwa"] in nazwy], "klatki": kl + dodatkowe}
    _wjson(r / "wejscie.json", W)
    kod = F.pvbatch(r / "wejscie.json", r / "pvbatch.log")
    if kod:
        b = r / "scena_blad.json"
        raise K156dError(_json(b)["kod"] if b.is_file() else "E_PVBATCH", f"pvbatch kod {kod}")
    return {"K19": K19, "widoki": nazwy}


# ======================= kontrole chwil (F2–F5) =======================
def z_pola(w: dict, chwila: str, strefy: dict, V: np.ndarray, p0: float) -> dict:
    """p̄, T̄ (objętościowo) i T_max stref z plików pól: drugie źródło dla kursorów."""
    p, T = (B._rozwin(A3.internal(w["case"] / chwila / f), f, V.size) for f in "pT")
    o = {}
    for s, z in STREFY.items():
        i = strefy[z]
        o |= {f"p_{s}": (float(p[i] @ V[i] / V[i].sum()) - p0) / 1e3, f"T_{s}": float(T[i] @ V[i] / V[i].sum()), f"Tmax_{s}": float(T[i].max())}
    return o


def kontrola_kursorow(narysowane: dict, t: float, ser: dict, pole: dict) -> list:
    """F5: kursor narysowany = seria w t; dla stref także wartość z pola (≤ 0,1% skali serii)."""
    bl = []
    for g, D in ser.items():
        for n, s in D.items() if g != "_pp" else ():
            x, a = B.wartosc_w(s["t"], s["v"], t), narysowane[n]
            tol = TOL_WYKRES * float(np.ptp(s["v"]))
            if (x is None) != (a["y"] is None) or abs(a["x_ms"] - 1e3 * t) > 1e-6 or (x is not None and not abs(a["y"] - x) <= tol):
                bl.append(_k("E_WARTOSC", n, f"kursor {a} ≠ seria {x} w t = {t} s"))
            elif n in pole and not abs(a["y"] - pole[n]) <= tol:
                bl.append(_k("E_WARTOSC", n, f"kursor {a['y']} ≠ wartość z pola {pole[n]} (tol {tol:.3g})"))
    return bl


def kontrola_chwili(w: dict, out: Path, k: dict, theta_deg: float, u_mm: float | None, skala_u: float, sk: dict, cfg: dict, widoki: list, pocz: dict) -> dict:
    """F2 (pole, barwy, skale, kamera), F3 (klapa), F4 (panel) z odczytu potoku po renderze."""
    kat = out / "render" / k["katalog"]
    od = _json(kat / "odczyt.json")
    r = {"F2_pole": B.kontrola_pola(w["case"], k["chwila"], kat / "pv_pola.npz", pocz), "F2_obraz": F.kontrola_renderu_chwili(od, widoki, k["t"], cfg["kamery"]),
         "F2_barwy": B.kontrola_barw(od, widoki), "F2_skale": F.kontrola_stalych_skal(od, widoki, sk), "F3": B.kontrola_klapy(od["klapa"], math.radians(theta_deg), w["karta"])}
    if u_mm is not None:
        r["F4"] = B.kontrola_panelu(od["panel"], u_mm / 1e3, skala_u) if od.get("panel") else {"bledy": [_k("E_PANEL", "u", "brak panelu w potoku")]}
    return r


# ======================= klatka =======================
class Sklad:
    """Figura jednego ujęcia: widoki, cztery wykresy z kursorem, napisy. Budowana raz, w każdej chwili wymieniane są dane."""

    def __init__(self, ujecie: str, w: dict, ser: dict, cfg: dict, tx: dict, geo: dict, zastrz: dict, run_id: str):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.patheffects as pe
        import matplotlib.pyplot as plt
        self.plt, self.u, self.w, self.tx, self.run_id, self.ser = plt, ujecie, w, tx, run_id, ser
        self.fig = fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
        self.h1, self.h2 = fig.text(0.008, 0.988, "", fontsize=15, va="top", weight="bold"), fig.text(0.008, 0.957, "", fontsize=8.5, va="top", color="#444444")
        obw, kam, nazwy, zm = [pe.withStroke(linewidth=2.5, foreground="w")], cfg["kamery"][ujecie], WIDOKI[ujecie], w["cfd"]["scenariusz_mocy"]
        p0k, sz = f"{float(w['cfd']['fluid']['initial_p_abs_Pa']) / 1e3:.1f}", 1 / len(nazwy)
        self.obrazy = {}
        for i, n in enumerate(nazwy):
            v = next(x for x in F.WIDOKI if x["nazwa"] == n)
            ax = fig.add_axes([i * sz + 0.004, 0.445, sz - 0.008, 0.465])
            ax.set_title(tx["tytuly"][v["pole"]].format(p0_kPa=p0k), fontsize=11.5, pad=4)
            wp, hp = v["rozmiar"]
            self.obrazy[n] = (ax.imshow(np.ones((hp, wp, 3)), interpolation="antialiased"), v["plik"])
            F._osie_widoku(ax, ujecie, kam, v["rozmiar"], 7.5)
            kr = {"cel": kam["cel"], "skala_rownolegla": kam["skala"]}
            for s, (x, y, z), kol in geo["napisy"][ujecie]:
                q = F.rzut(kr, v["rozmiar"], y, z) if ujecie == "przekroj" else F.rzut_gora(kam, v["rozmiar"], x, y)
                ax.text(*q, s, fontsize=9, color=kol or "k", path_effects=obw, va="bottom" if ujecie == "przekroj" else "top")
            for s in geo["sondy"] if ujecie == "przekroj" else ():
                q = F.rzut(kr, v["rozmiar"], *s["punkt_m"][1:])
                ax.text(q[0] + 9, q[1] - 7, s["nazwa"][:2], fontsize=9, path_effects=obw)
        self.info = fig.text(0.008, 0.412, "", fontsize=12, va="top")
        styl = {"p_luk": (KOLOR["luk"], "-", 1.7), "p_wyl": (KOLOR["wyl"], "-", 1.7), "p_panel": (KOLOR["panel"], "-", 1.1), "S1_wyl": (KOLOR["wyl"], ":", 1.0), "S2_luk": (KOLOR["luk"], ":", 1.0),
                "S3_panel": (KOLOR["panel"], ":", 1.0), "T_luk": (KOLOR["luk"], "-", 1.7), "T_wyl": (KOLOR["wyl"], "-", 1.7), "Tmax_luk": (KOLOR["luk"], "--", 1.1), "Tmax_wyl": (KOLOR["wyl"], "--", 1.1),
                "theta": ("#1e8449", "-", 1.7), "u": (KOLOR["panel"], "-", 1.7)}
        self.kur = {}
        for i, g in enumerate(("p", "T", "theta", "u")):
            a = fig.add_axes([0.035 + 0.247 * i, 0.195, 0.205, 0.155])
            a.axvspan(1e3 * zm["t_od_s"], 1e3 * zm["t_do_s"], color="orange", alpha=0.10, lw=0)
            pk = {}
            for n, s in ser[g].items():
                kol, ls, lw = styl[n]
                a.plot(1e3 * s["t"], s["v"], color=kol, ls=ls, lw=lw, label=tx["serie"][n])
                pk[n] = a.plot([], [], "ko", ms=4)[0]
            a.set_xlim(0, 1e3 * w["ro"]["okno_s"][1])
            if g == "T":
                a.set_yscale("log")
                lo, hi = a.get_ylim()
                zn = [x for x in (300, 500, 1000, 2000, 5000, 10000, 20000) if lo <= x <= hi]
                a.set_yticks(zn, [str(x) for x in zn]), a.minorticks_off()
            a.set_title(tx["wykresy"][g], fontsize=10), a.set_xlabel(tx["osie"]["t"], fontsize=9, labelpad=1), a.set_ylabel(tx["osie"][g], fontsize=9), a.tick_params(labelsize=8), a.grid(alpha=0.3)
            if len(pk) > 1:
                a.legend(fontsize=7, ncol=2, loc="best", framealpha=0.75)
            self.kur[g] = (a.axvline(0.0, color="k", lw=1.2), pk)
        fig.text(0.008, 0.148, "\n".join(zdania(tx, zastrz)), fontsize=9.3, va="top", color="#5b2c00", linespacing=1.35)
        fig.canvas.draw()
        for a in fig.axes:                 # położenie legendy wyznaczone raz, żeby nie skakała między klatkami
            if (leg := a.get_legend()) is not None:
                b = leg.get_window_extent().transformed(a.transAxes.inverted())
                leg.set_loc((b.x0, b.y0))

    def klatka(self, plik: Path, c: dict, render: Path, t_kursora: float | None = None, etykieta: str | None = None) -> dict:
        import matplotlib.image as mpimg
        tx, w, zm = self.tx, self.w, self.w["cfd"]["scenariusz_mocy"]
        t = c["t"]
        self.h1.set_text(tx["naglowek"].format(etykieta=tx["etykieta"] if etykieta is None else etykieta, t_ms=f"{1e3 * t:.1f}", P_MW=f"{zm['P_W'] / 1e6:.1f}", t_od_ms=f"{1e3 * zm['t_od_s']:.0f}",
                                               t_do_ms=f"{1e3 * zm['t_do_s']:.0f}", stan=tx["stan"]["on" if zm["t_od_s"] <= t <= zm["t_do_s"] else "off"]))
        self.h2.set_text(tx["slad"].format(run_id=self.run_id, run_pola=w["bieg"], chwila=c["chwila"], run_oceny=w["ocena"], run_panelu=w["panel"], ujecie=tx["ujecia"][self.u]))
        sha = {}
        for n, (im, pl) in self.obrazy.items():
            im.set_data(mpimg.imread(render / c["katalog"] / pl))
            sha[n] = sha256_file(render / c["katalog"] / pl)
        tk, nar = t if t_kursora is None else t_kursora, {}
        for g, (ln, pk) in self.kur.items():
            ln.set_xdata([1e3 * tk] * 2)
            for n, p in pk.items():
                y = B.wartosc_w(self.ser[g][n]["t"], self.ser[g][n]["v"], tk)
                p.set_data([] if y is None else [1e3 * tk], [] if y is None else [y])
                ys = p.get_ydata()
                nar[n] = {"x_ms": float(ln.get_xdata()[0]), "y": float(ys[0]) if len(ys) else None}
        u = nar["u"]["y"]
        self.info.set_text(tx["info"].format(theta=f"{nar['theta']['y']:.1f}", u=tx["u_brak"] if u is None else tx["u_mm"].format(u=f"{u:.2f}")))
        self.fig.savefig(plik, dpi=100)
        return {"kursory": nar, "teksty": F._teksty_figury(self.fig), "poza_kadrem": poza_kadrem(self.fig), "sha256_widokow": sha}


def poza_kadrem(fig) -> list:
    """F6 (U2): napisy figury i osi, które wychodzą poza kadr albo wchodzą na pas napisu filmu (dolne 30 px)."""
    W, H = fig.canvas.get_width_height()
    out = []
    for t in [*fig.texts, *(x for a in fig.axes for x in (*a.texts, a.title, a.xaxis.label, a.yaxis.label))]:
        if t.get_visible() and t.get_text().strip():
            b = t.get_window_extent()
            if b.x0 < 0 or b.x1 > W or b.y0 < F.PAS or b.y1 > H:
                out.append(_k("E_KADR", "tekst", f"„{t.get_text()[:50]}” w pikselach x {b.x0:.0f}–{b.x1:.0f}, y {b.y0:.0f}–{b.y1:.0f}"))
    return out


def kontrola_tekstow(teksty: list, wymagane: list) -> list:
    """F6: wymagane napisy na figurze (bez białych znaków) i brak polskich liter."""
    cal = "".join("".join(teksty).split())
    bl = [_k("E_ETYKIETA", "tekst", f"brak na figurze: „{s[:70]}”") for s in wymagane if "".join(s.split()) not in cal]
    pol = sorted({z for t in teksty for z in t if z in F.POLSKIE_LITERY})
    return bl + ([_k("E_ETYKIETA", "jezyk", f"polskie litery {pol}")] if pol else [])


# ======================= plansze (F9) =======================
def _pole(d, sciezka: str):
    for x in sciezka.split("/"):
        d = d[int(x)] if isinstance(d, list) else d[x]
    return d


def liczby(root: Path, w: dict) -> dict:
    """Każda liczba plansz: wartość z pliku, plik, pole, SHA-256 i zapis na planszy."""
    root = Path(root)
    o, p = f"runs/{w['ocena']}/", f"runs/{w['panel']}/"
    kV, kC, dV, dC = "inputs/przypadki/V3-DEMO/cfd_B3.json", G.CFD_REL, "zrodla/karty_V3/DEMO-V3.json", G.KARTA_REL
    m = "scenariusz_mocy/"
    pr = "pola/przedzialy/wartosc/przedzial_luku/"
    L11 = "kontrole/L11/"
    T = [("P_V3", kV, m + "P_W", 1e-6, ".0f"), ("P_C5", kC, m + "P_W", 1e-6, ".2f"), ("E_kema", kC, m + "zrodlo_mocy/E_J", 1e-6, ".1f"), ("t_kema", kC, m + "zrodlo_mocy/t_s", 1, ".2f"),
         ("t_V3", kV, m + "t_do_s", 1e3, ".0f"), ("t_C5", kC, m + "t_do_s", 1e3, ".0f"), ("d_V3", dV, (pr + "y_do_m", pr + "y_od_m"), 1, ".2f"), ("d_C5", dC, (pr + "y_do_m", pr + "y_od_m"), 1, ".2f"),
         ("o_V3", dV, "pola/otwor_przegrody/wartosc/bok_m", 1, ".1f"), ("o_C5", dC, "pola/otwor_przegrody/wartosc/bok_m", 1, ".1f"),
         *((f"{a}_{c}", o + "results.json", f"{L11}{c}/{z}/szczyt_Pa", 1e-3, ".1f") for a, z in (("pl", "luk"), ("pw", "wyl")) for c in ("V3", "C5")),
         *((f"r_{c}", o + "results.json", f"{L11}stosunek/{c}", 1, ".2f") for c in ("V3", "C5")),
         ("z_V3", f"{V3_OCENA}/results.json", "ocena/P1/zwolnienie/zwolnienie_s/0", 1e3, ".1f"), ("z_C5", o + "results.json", "kontrole/L4/zwolnienie/zwolnienie_s/0", 1e3, ".1f"),
         ("u_V3", f"{V3_PANEL}/results.json", "wyniki/u_max_m", 1e3, ".1f"), ("u_C5", p + "results.json", "wyniki/u_max_m", 1e3, ".1f")]
    out = {}
    for n, plik, pole, mn, fmt in T:
        d = _json(root / plik)
        x = _pole(d, pole) if isinstance(pole, str) else _pole(d, pole[0]) - _pole(d, pole[1])
        out[n] = {"wartosc": float(x), "plik": plik, "pole": pole if isinstance(pole, str) else " − ".join(pole), "tekst": format(float(x) * mn, fmt)}
    s = (root / SYNTEZA_REL).read_text(encoding="utf-8")
    for n, wzor, tekst in (("nist_szczyt", "28 kPa (pomiar)", "28"), ("nist_min", "0,14–0,19 (pomiar", "0.14"), ("nist_max", "0,14–0,19 (pomiar", "0.19")):
        if wzor not in s:
            raise K156dError("E_LICZBA", f"„{wzor}” nie występuje w {SYNTEZA_REL}")
        out[n] = {"wartosc": float(tekst), "plik": SYNTEZA_REL, "pole": wzor, "tekst": tekst}
    zle = [n for n, x in out.items() if not math.isfinite(x["wartosc"])]
    if zle:
        raise K156dError("E_LICZBA", f"liczby plansz nieskończone: {zle}")
    for x in out.values():
        x["sha256"] = sha256_file(root / x["plik"])
    return out


def krzywe_planszy(root: Path, w: dict) -> list:
    out = []
    for kat, kd in ((V3_SCENA, "inputs/przypadki/V3-DEMO/cfd_B3.json"), (f"runs/{w['ocena']}/scena", G.CFD_REL)):
        p0, k = float(_json(Path(root) / kd)["fluid"]["initial_p_abs_Pa"]), csv_kolumny(Path(root) / kat / "przebiegi.csv")
        out += [{"plik": f"{kat}/przebiegi.csv", "kolumna": c, "x": 1e3 * k["t_s"], "y": (k[c] - p0) / 1e3} for c in ("p_przedzial_luku_Pa", "p_przedzial_wylacznika_Pa")]
    return out


def plansza(nr: int, plik: Path, tx: dict, lic: dict, krzywe: list) -> dict:
    """Plansza 1 (co zmieniono i skąd liczby) albo 2 (V3 i C5 obok siebie). Zwraca teksty figury i dane narysowanych krzywych."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, f = tx[f"plansza_{nr}"], {n: x["tekst"] for n, x in lic.items()}
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.text(0.04, 0.945, t["tytul"], fontsize=27, weight="bold", va="top")
    fig.text(0.04, 0.878, tx["etykieta"][0].upper() + tx["etykieta"][1:], fontsize=20, va="top", color="#c0392b", weight="bold")
    wier = [[c.format(**f) for c in r] for r in t["wiersze"]]
    dane = []
    if nr == 1:
        kol, fs, y0, dy, yt = [0.04, 0.315, 0.44, 0.565], 17, 0.79, 0.058, 0.355
    else:
        kol, fs, y0, dy, yt = [0.585, 0.82, 0.90], 17, 0.79, 0.058, 0.33
        a = fig.add_axes([0.055, 0.42, 0.50, 0.37])
        for k, lab, (c, ls) in zip(krzywe, t["legenda"], ((KOLOR["luk"], "--"), (KOLOR["wyl"], "--"), (KOLOR["luk"], "-"), (KOLOR["wyl"], "-"))):
            dane.append(a.plot(k["x"], k["y"], color=c, ls=ls, lw=2.6 if ls == "-" else 1.8, label=lab)[0].get_xydata().copy())
        a.set_title(t["wykres"], fontsize=16), a.set_xlabel(tx["osie"]["t"], fontsize=15), a.tick_params(labelsize=13), a.grid(alpha=0.3), a.legend(fontsize=13), a.set_xlim(left=0)
    for x, h in zip(kol, t["kolumny"]):
        fig.text(x, y0, h, fontsize=fs, weight="bold", va="top")
    for i, r in enumerate(wier):
        for j, (x, c) in enumerate(zip(kol, r)):
            fig.text(x, y0 - dy * (i + 1), c, fontsize=fs, va="top", weight="bold" if j == 2 else "normal")
    ln = fig.add_artist(plt.Line2D([kol[0], 0.965], [y0 - 0.043] * 2, color="k", lw=1.2))
    ln.set_transform(fig.transFigure)
    y = yt
    for s in (x.format(**f) for x in t["tekst"]):
        z = B._zawin("•  " + s, 128)
        fig.text(0.04, y, z, fontsize=17, va="top", linespacing=1.3)
        y -= 0.036 * (z.count("\n") + 1) + 0.018
    fig.savefig(plik, dpi=100)
    r = {"teksty": F._teksty_figury(fig), "poza_kadrem": poza_kadrem(fig), "krzywe": dane}
    plt.close(fig)
    return r


def kontrola_planszy(nr: int, r: dict, tx: dict, plik_liczb: Path, root: Path, krzywe: list) -> list:
    """F9 i F6 planszy: teksty = szablony wypełnione liczbami z pliku liczby.json; pliki źródłowe o zapisanym SHA; krzywe = CSV."""
    lic, t = _json(plik_liczb), tx[f"plansza_{nr}"]
    f = {n: x["tekst"] for n, x in lic.items()}
    bl = [_k("E_SHA", n, f"{x['plik']} zmieniony") for n, x in lic.items() if sha256_file(Path(root) / x["plik"]) != x["sha256"]]
    wym = [t["tytul"], tx["etykieta"][1:], *(c.format(**f) for w in t["wiersze"] for c in w), *(x.format(**f) for x in t["tekst"])]
    bl += kontrola_tekstow(r["teksty"], wym) + r["poza_kadrem"]
    for d, k in zip(r["krzywe"], krzywe, strict=nr == 2):
        if not (np.array_equal(d[:, 0], k["x"]) and np.array_equal(d[:, 1], k["y"])):
            bl.append(_k("E_WARTOSC", k["kolumna"], f"krzywa planszy ≠ {k['plik']}"))
    return bl


# ======================= sekwencja (F1) =======================
def sekwencja(cfg: dict, pl: dict, tx: dict, run_id: str) -> list:
    """Indeks klatek filmu: plansza 1, ujęcia z karty (każda chwila w k_f klatkach), plansza 2."""
    kf, fps = int(cfg["klatek_na_chwile"]), int(cfg["fps"])
    np_, tempo, out = int(round(cfg["plansza_s"] * fps)), F.napis_tempa(kf, fps, pl["dt_z"]), []

    def pla(k):
        nap = tx["plansza_napis"].format(k=k, tytul=tx[f"plansza_{k}"]["tytul"], run_id=run_id)
        out.extend({"rodzaj": "plansza", "ujecie": "", "chwila": "", "t_s": "", "i_w_chwili": i, "klatka_bazowa": f"klatki/plansza_{k}.png", "napis": nap} for i in range(1, np_ + 1))
    pla(1)
    for u in cfg["ujecia"]:
        for c in pl["chwile"]:
            out.extend({"rodzaj": "pola", "ujecie": u, "chwila": c["chwila"], "t_s": repr(c["t"]), "i_w_chwili": i, "klatka_bazowa": f"klatki/{u}/k_{c['katalog']}.png",
                        "napis": F.napis_klatki("pola", c["t"], i, kf, tempo)} for i in range(1, kf + 1))
    pla(2)
    return [{"nr": i, **r} for i, r in enumerate(out)]


def kontrola_sekwencji(wiersze: list, cfg: dict, slad: list, okno: float) -> dict:
    """F1: kolejność i liczba klatek policzone ze śladu pól (nie z planu)."""
    kf, n_p = int(cfg["klatek_na_chwile"]), int(round(cfg["plansza_s"] * cfg["fps"]))
    chw = [r["chwila"] for r in sorted(slad, key=lambda r: float(r["t_s"])) if float(cfg["t_od_s"]) - TOL_T <= float(r["t_s"]) <= okno + TOL_T]
    ocz = [("klatki/plansza_1.png", "", "")] * n_p + [(None, u, c) for u in cfg["ujecia"] for c in chw for _ in range(kf)] + [("klatki/plansza_2.png", "", "")] * n_p
    jest = [(w["klatka_bazowa"] if w["rodzaj"] == "plansza" else None, w["ujecie"], w["chwila"]) for w in wiersze]
    bl = [] if jest == ocz else [_k("E_SEKWENCJA", "film", f"{len(jest)} klatek wobec {len(ocz)} oczekiwanych albo inna kolejność")]
    return {"n_klatek": len(jest), "n_oczekiwane": len(ocz), "n_chwil": len(chw), "bledy": bl}


# ======================= przypadki błędne =======================
def _kod(f) -> str | None:
    try:
        bl = f()
    except BLEDY as e:
        return e.kod
    return bl[0]["kod"] if bl else None


def przypadki_wejsc(root: Path, w: dict, out: Path, cfg: dict) -> dict:
    """X1–X3 przed renderem."""
    def x1():
        obca = out / "X/X1/runs" / w["panel"]
        obca.mkdir(parents=True)
        _wjson(obca / "results.json", {**w["rc"], "ocena_run": w["ocena"] + "-obca"})
        (out / "X/X1/runs" / w["ocena"]).mkdir()
        shutil.copyfile(w["do"] / "results.json", out / "X/X1/runs" / w["ocena"] / "results.json")
        wejscia(out / "X/X1", w["ocena"], w["panel"])

    def x2():
        r = w["slad"][len(w["slad"]) // 2]
        d = out / "X/X2" / r["chwila"]
        d.mkdir(parents=True)
        for f in "pTU":
            shutil.copyfile(w["case"] / r["chwila"] / f, d / f)
        L = (d / "T").read_text(encoding="utf-8").split("\n")
        i = next(j for j, s in enumerate(L) if s.strip() == "(") + 1
        L[i] = repr(float(L[i]) + 1.0)
        (d / "T").write_text("\n".join(L), encoding="utf-8", newline="\n")
        kontrola_pol(out / "X/X2", [r])

    def x3():
        t48 = {round(1e9 * t) for t in cfg["T48_P"]["t_s"]}
        ma = [r for r in w["slad"] if round(1e9 * float(r["t_s"])) in t48]
        plan({**cfg, "chwile_s": [cfg["T48_P"]["brak_s"]]}, ma)
    ocz = {"X1": "E_RUN_ID", "X2": "E_SLAD", "X3": "E_BRAK_CHWILI"}
    return {n: {"oczekiwany": ocz[n], "kod": _kod(f)} for n, f in (("X1", x1), ("X2", x2), ("X3", x3))}


def przypadki_filmu(out: Path, w: dict, cfg: dict, tx: dict, pl: dict, ser: dict, geo: dict, zastrz: dict, run_id: str, sk: dict, xk: dict, wiersze: list, widoki: list) -> dict:
    """X4–X8 po renderze (chwile X4 i X8 wyrenderowane w tym samym procesie pvbatch)."""
    d = out / "X/klatki"
    d.mkdir(parents=True)
    c, poprz = pl["chwile"][-1], pl["chwile"][-2]
    S = Sklad("przekroj", w, ser, cfg, tx, geo, zastrz, run_id)

    def x4():
        th = B.wartosc_w(ser["theta"]["theta"]["t"], ser["theta"]["theta"]["v"], xk["X4"]["t"])
        return B.kontrola_klapy(_json(out / "render" / xk["X4"]["katalog"] / "odczyt.json")["klapa"], math.radians(th), w["karta"])["bledy"]

    def x5():
        return kontrola_tekstow(S.klatka(d / "X5.png", c, out / "render", etykieta="demo")["teksty"], [tx["etykieta"]])

    def x6():
        g = [x for x in wiersze if x["rodzaj"] == "pola" and x["ujecie"] == cfg["ujecia"][0]]
        kf, n = int(cfg["klatek_na_chwile"]), len(pl["chwile"])
        s = (n // 2 - 2) * kf
        g = g[s:s + 4 * kf]
        zam = g[:kf] + g[2 * kf:3 * kf] + g[kf:2 * kf] + g[3 * kf:]
        F.koduj(F.zrodla_klatek(out, zam), out / "X/X6.mp4", cfg)
        return F.kontrola_tresci_mp4(out / "X/X6.mp4", out, g)["bledy"]

    def x7():
        return kontrola_kursorow(S.klatka(d / "X7.png", c, out / "render", t_kursora=poprz["t"])["kursory"], c["t"], ser, {})

    def x8():
        return F.kontrola_stalych_skal(_json(out / "render" / xk["X8"]["katalog"] / "odczyt.json"), widoki, sk)["bledy"]
    ocz = {"X4": "E_KLAPA", "X5": "E_ETYKIETA", "X6": "E_MP4_TRESC", "X7": "E_WARTOSC", "X8": "E_SKALA"}
    r = {n: {"oczekiwany": ocz[n], "kod": _kod(f)} for n, f in (("X4", x4), ("X5", x5), ("X6", x6), ("X7", x7), ("X8", x8))}
    S.plt.close(S.fig)
    return r


def werdykty(K: dict, X: dict) -> dict:
    """Spec. §3: T17 i T48 z kontroli; T48 wymaga też właściwych odmów X1–X8."""
    dobre = lambda *n_: all(K[x]["status"] == "PASS" for x in n_)
    return {"T17": _status(dobre("F0", "F2", "F3", "F4", "F5", "F6", "F9")),
            "T48": _status(dobre("F0", "F1", "F3", "F5", "F7", "F8", "T48_P") and X["status"] == "PASS")}


# ======================= przebieg =======================
def run(runs: Path, ocena: str, panel: str, run_id: str | None = None, root: Path = ROOT, klatki: list | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod, root = code_hash(), Path(root)
    out = Path(runs).resolve() / (run_id or f"K15.6d-{t0:%Y%m%dT%H%M%S}-{kod[:8]}")
    out.mkdir(parents=True, exist_ok=False)
    cfg, tx = _json(root / KARTA_REL), _json(root / TEKSTY_REL)
    w = wejscia(root, ocena, panel)
    okno = float(w["ro"]["okno_s"][1])
    cfg["t_do_s"] = min(float(cfg["t_do_s"]), okno)
    res = {"run_id": out.name, "stage": "K15", "increment": "K15.6d (C5) film drugiego przypadku (T17, T48)", "rodzaj": "DEV" if w["dev"] else "TECH", "etykieta": G.ETYKIETA, "started": t0.isoformat(),
           "code_sha256": kod, "env": env_versions(), "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL), "uzupelnienie_1_sha256": sha256_file(root / UZUP_REL)}, "wejscia": {"bieg": w["bieg"], "ocena": ocena, "panel": panel,
           "results_sha256": {x: sha256_file(root / "runs" / x / "results.json") for x in (w["bieg"], ocena, panel)}, "karty_sha256": {p: sha256_file(root / p) for p in
           (KARTA_REL, TEKSTY_REL, G.KARTA_REL, G.CFD_REL, G.FEA_REL, ZAWIAS_REL)}}, "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_6d"] + sys.argv[1:])}
    K = res["kontrole"] = {"F0": w["F0"]}
    p0, T0 = float(w["cfd"]["fluid"]["initial_p_abs_Pa"]), float(w["cfd"]["fluid"]["initial_T_K"])
    if not klatki:
        res["X"] = {"przypadki": przypadki_wejsc(root, w, out, cfg)}
    pl = plan({**cfg, "chwile_s": klatki} if klatki else cfg, w["slad"])
    if klatki:
        pl["dt_z"] = float(cfg["krok_s"])
    ser = serie(w)
    sk = B.skale(w["case"], [r["chwila"] for r in w["slad"]], p0)
    strefy, V = F.strefy_komorek(w["case"]), A3.internal(w["case"] / "0/V")
    zastrz = zastrzezenia(w, ser["_pp"], strefy)
    _wjson(out / "zastrzezenia.json", zastrz)
    geo = geometria(w, float(cfg["przekroj_x_m"]), tx)
    # ---- render: chwile filmu, T48-P oraz X4 i X8 w jednym procesie ----
    kl = klatki_renderu(w, pl, ser)
    po_t = {round(1e9 * k["t"]): k for k in kl}
    dod, t48, xk = [], [], {}
    L = float(w["zawias"]["L_m"])
    if not klatki:
        for i, (t, th) in enumerate(chwile_t48(cfg, pl)):
            dod.append({**copy.deepcopy(po_t[round(1e9 * t)]), "katalog": f"T48_{i}", "klapa": B.klapa_punkty(math.radians(th), w["karta"], L)})
            t48.append((dod[-1], th))
        ost = kl[-1]
        th = B.wartosc_w(ser["theta"]["theta"]["t"], ser["theta"]["theta"]["v"], ost["t"])
        xk = {"X4": {**copy.deepcopy(ost), "katalog": "X4", "klapa": B.klapa_punkty(th, w["karta"], L)},
              "X8": {**copy.deepcopy(ost), "katalog": "X8", "skale": {"T": B._skale(w["case"], [ost["chwila"]], p0)["surowe"]["T"], "dp_kPa": sk["dp_kPa"], "U": sk["U"]}}}
        dod += list(xk.values())
    rr = renderuj(w, out, cfg, kl, dod, sk, geo)
    # ---- kontrole chwil ----
    skala_u, chw = float(np.ptp(ser["u"]["u"]["v"])) / 1e3, {}
    war = lambda g, t: B.wartosc_w(ser[g][g]["t"], ser[g][g]["v"], t)
    with F.pamiec_pp():
        for k in kl:
            chw[k["katalog"]] = kontrola_chwili(w, out, k, war("theta", k["t"]), war("u", k["t"]), skala_u, sk, cfg, rr["widoki"], {"p": p0, "T": T0})
    for f, czesci in (("F2", ("F2_pole", "F2_obraz", "F2_barwy", "F2_skale")), ("F3", ("F3",)), ("F4", ("F4",))):
        K[f] = {"n_chwil": sum(any(c in r for c in czesci) for r in chw.values()), "bledy": [{**b, "chwila": kat} for kat, r in chw.items() for c in czesci if c in r for b in r[c]["bledy"]]}
    K["F2"]["skale"] = {k: sk[k] for k in ("T", "dp_kPa", "U")}
    K["F2"]["max_e_srednich"] = max(x["e_wzgl"] for r in chw.values() for x in r["F2_pole"]["srednie_stref"].values())
    K["F3"]["max_roznica_deg"] = max(abs(r["F3"]["kat_potok_deg"] - r["F3"]["theta_indeksu_deg"]) for r in chw.values())
    K["F4"]["max_roznica_m"] = max((abs(r["F4"]["u_z_linii_m"] - r["F4"]["u_c_indeksu_m"]) for r in chw.values() if "u_z_linii_m" in r.get("F4", {})), default=None)
    # ---- plansze ----
    (out / "klatki").mkdir()
    (out / "plansze").mkdir()
    lic, krz = liczby(root, w), krzywe_planszy(root, w)
    _wjson(out / "plansze/liczby.json", lic)
    K["F9"] = {"n_liczb": len(lic), "bledy": []}
    tp = {}
    for nr in (1, 2):
        r = plansza(nr, out / f"klatki/plansza_{nr}.png", tx, lic, krz)
        K["F9"]["bledy"] += kontrola_planszy(nr, r, tx, out / "plansze/liczby.json", root, krz)
        tp[f"plansza_{nr}"] = r["teksty"]
    # ---- klatki ujęć ----
    K["F5"], K["F6"], wid_sha = {"n_kursorow": 0, "bledy": []}, {"n_klatek": 0, "bledy": []}, {}
    kur = [["ujecie", "chwila", "t_s", "seria", "x_ms", "y"]]
    zast_txt = zdania(tx, zastrz)
    pole = {c["chwila"]: z_pola(w, c["chwila"], strefy, V, p0) for c in pl["chwile"]}
    for u in cfg["ujecia"]:
        (out / "klatki" / u).mkdir()
        S = Sklad(u, w, ser, cfg, tx, geo, zastrz, out.name)
        for c in pl["chwile"]:
            r = S.klatka(out / f"klatki/{u}/k_{c['katalog']}.png", c, out / "render")
            K["F5"]["bledy"] += [{**b, "chwila": c["chwila"], "ujecie": u} for b in kontrola_kursorow(r["kursory"], c["t"], ser, pole[c["chwila"]])]
            K["F6"]["bledy"] += [{**b, "chwila": c["chwila"], "ujecie": u} for b in
                                 kontrola_tekstow(r["teksty"], [tx["etykieta"], f"t = {1e3 * c['t']:.1f} ms", out.name, w["bieg"], ocena, panel, *zast_txt]) + r["poza_kadrem"]]
            K["F5"]["n_kursorow"] += sum(a["y"] is not None for a in r["kursory"].values())
            K["F6"]["n_klatek"] += 1
            kur += [[u, c["chwila"], repr(c["t"]), n, repr(a["x_ms"]), repr(a["y"])] for n, a in r["kursory"].items()]
            wid_sha[(u, c["chwila"])] = r["sha256_widokow"]
        tp[u] = r["teksty"]
        S.plt.close(S.fig)
    _wjson(out / "teksty_figur.json", tp)
    with open(out / "kursory.csv", "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(kur)
    if klatki:
        res["podglad"] = True
        _wjson(out / "results.json", res)
        return out
    # ---- film ----
    wiersze = sekwencja(cfg, pl, tx, out.name)
    K["F1"] = kontrola_sekwencji(wiersze, cfg, w["slad"], cfg["t_do_s"])
    sl = {r["chwila"]: r for r in w["slad"]}
    shb = {p: sha256_file(out / p) for p in {x["klatka_bazowa"] for x in wiersze}}
    for x in wiersze:
        x["sha256_klatki"] = shb[x["klatka_bazowa"]]
        x |= {f"sha256_{f}": sl[x["chwila"]][f"sha256_{f}"] if x["chwila"] else "" for f in "pTU"}
        x["sha256_widokow"] = ";".join(f"{n}:{s}" for n, s in wid_sha.get((x["ujecie"], x["chwila"]), {}).items())
    with open(out / "indeks_klatek.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, list(wiersze[0]), lineterminator="\n")
        wr.writeheader(), wr.writerows(wiersze)
    (out / "film").mkdir()
    n = F.koduj(F.zrodla_klatek(out, wiersze), out / FILM, cfg)
    F.koduj(F.zrodla_klatek(out, wiersze), out / "film/powtorka.mp4", cfg)
    s1, s2 = sha256_file(out / FILM), sha256_file(out / "film/powtorka.mp4")
    (out / "film/powtorka.mp4").unlink()
    K["F7"] = {**F.kontrola_mp4(out / FILM, len(wiersze), int(cfg["fps"]), out / "film/ffprobe.json"), "n_podanych": n, "sha256": s1, "sha256_powtorki": s2}
    if s1 != s2:
        K["F7"]["bledy"].append(_k("E_MP4", "powtarzalnosc", "drugie kodowanie daje inny plik"))
    K["F8"] = F.kontrola_tresci_mp4(out / FILM, out, wiersze)
    K["T48_P"] = {"klatki": [], "bledy": []}
    for k, th in t48:
        o = B.kontrola_klapy(_json(out / "render" / k["katalog"] / "odczyt.json")["klapa"], math.radians(th), w["karta"])
        K["T48_P"]["klatki"].append({"t_s": k["t"], "theta_deg": th, "kat_potok_deg": o["kat_potok_deg"]})
        K["T48_P"]["bledy"] += o["bledy"]
    X = res["X"]
    X["przypadki"] |= przypadki_filmu(out, w, cfg, tx, pl, ser, geo, zastrz, out.name, sk, xk, wiersze, rr["widoki"])
    X["status"] = _status(len(X["przypadki"]) == 8 and all(x["kod"] == x["oczekiwany"] for x in X["przypadki"].values()))
    for v in K.values():
        v["n_bledow"], v["bledy"] = len(v["bledy"]), v["bledy"][:30]
        v["status"] = _status(v["n_bledow"] == 0)
    res |= werdykty(K, X)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--ocena", required=True), ap.add_argument("--panel", required=True), ap.add_argument("--run-id"), ap.add_argument("--klatki")
    a = ap.parse_args(argv)
    if a.klatki and "-DEV" not in (a.run_id or ""):
        ap.error("--klatki wymaga --run-id z „-DEV”")
    out = run(Path(a.runs), a.ocena, a.panel, a.run_id, klatki=[float(x) for x in a.klatki.split(",")] if a.klatki else None)
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), "T17": r.get("T17"), "T48": r.get("T48"), "X": r.get("X"), "kontrole": {n: (v.get("status"), v["bledy"][:3]) for n, v in r["kontrole"].items()}},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

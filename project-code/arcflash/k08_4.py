"""K08.4 etap O (krok P11 planu v20): digitalizacja ΔPRE Tanaki (rys. 2, panel szósty) i ocena zamrożonej predykcji E3 —
T22 (pik, impuls, NRMSE osobno, z U95, D02) i T51 (M18). Spec. raporty/K08_4_specyfikacja.md §5–§9 (v1.1).

Piksele panelu ΔPRE (wiersze obrazu ≥ 990) moduł czyta WYŁĄCZNIE po sprawdzeniu kolejności (`sprawdz_kolejnosc`): dokładnie jeden
wpis `predykcja_zamrozona` (K08.4) z hashem manifestu predykcji odtworzonym z pliku, wpis `karta_rys2_PRE` po nim, przebieg P
odebrany technicznie (tryb cfd). Bez tego E_KOLEJNOSC / E_PREDYKCJA przed jakimkolwiek odczytem pikseli. Metoda ekstrakcji bez zmian
wobec K08.3d (k08_3.ekstrakcja_A/B, rozrzut_AB); oś x z karty K08.3 bez zmian (wspólna oś czasu PWR i ΔPRE).

Uruchomienie:  python -X utf8 -m arcflash.k08_4 --p-run runs/K08.4p-… [--runs runs]
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

import fitz
import numpy as np

from . import cfd, dataset
from . import digit_raster as DR
from . import k06_8, k06_9, k07_2, k08_1, k08_4p, luk, ocena
from . import k08_2 as K82
from . import k08_3 as K83
from . import kalibracja as M16
from . import kalibracja_cfd as KC
from .digit_wspolne import zapisz_csv
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K08_4_specyfikacja.md"
UZUP_REL = "raporty/K08_4_uzupelnienie_O.md"          # spec. przypięta testem etapu P → zmiany etapu O w uzupełnieniu (SHA we wpisie praca_ai)
PRACA_REL = "rejestr/praca_ai.jsonl"
KARTA_PRE_REL = "inputs/przypadki/TANAKA-E3/rys2_karta_PRE.json"
KARTA_X_REL = K83.KARTA_REL
PDF_REL = K82.PDF_REL
PDF_SHA = "ac94110904d05551e179b81b46aea214afcea7ce0228d649b53c813029252f74"
KARTA_X_SHA = "868dbb93c437117b1993b28541760161644502d43a2f99e6067902fc0a3f6dd3"   # spec. §3: = K08.3d wejscia[karta osi x].sha256
K083D = k08_4p.K083D
ETAP0_K072 = f"runs/{k08_1.K072}/etap0.json"
ETAP0_SHA = "f8db1c4303793d125e19d8d1bf206d81e3c34726ca91de8a7d8ef4a3cbf0033b"     # spec. §3
ZADANIE = "K08.4"
KANAL = "TANAKA-E3-dPRE"
D_S = 1e-5
M_WYG = 100                                    # wygładzenie 2 ms (K06.9 §5)
T_REK = k08_4p.T_REK
LIMIT = k08_1.LIMIT
MC = k08_1.MC                                  # N 10⁶, ziarno 20261215, kwantyl 0,95 (spec. §6)
METRYKI = k08_1.METRYKI
SKL_MODELU = ("h", "dt", "polozenie", "strefa", "schemat")      # R-E3-11 + v1.1 „schemat”
E_PUB_SPEC = 270754.03                         # spec. §2 (ENG rys. 2, K08.3d); E_pub z wyników K08.3d, zgodność do 0,005 J
V_PLAN = 0.32                                  # O2 (R12.2)
LI_E_PUB_DO_E_DOL = 27488.0 / 25873.7          # O5 (R-E3-8: E_pub/E_dol Li)
T_KARTY_GAZU_K = 2000.0                        # O9
ODCZYTY_O = {"obraz_pelny": 0, "render_pelny": 0}
ETYKIETA_REF = "EXP — Tanaka 2008, rys. 2 ΔPRE (strzał Cu 12,5 kA); jawne, bez powiernika (D03 v4)"


class K084Error(ValueError):
    def __init__(self, kod: str, msg: str, szczegoly: dict | None = None):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod
        self.szczegoly = szczegoly or {}


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _wjson(p: Path, o) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(o, indent=2, ensure_ascii=False, default=KC._json) + "\n")


def _wpisy(praca: Path, rodzaj: str) -> list[dict]:
    w = [json.loads(x) for x in Path(praca).read_text(encoding="utf-8").splitlines() if x.strip()]
    return [x for x in w if x.get("zadanie") == ZADANIE and x.get("rodzaj") == rodzaj]


# ======================= kolejność i predykcja (spec. §4 „Zamrożenie predykcji”, §8 K2) =======================
def sprawdz_predykcje(p_run: Path, manifest: Path | None = None, root: Path = ROOT) -> dict:
    """Manifest predykcji: hash kanoniczny = pole; SHA plików wyniku = manifest; kod k08_4p.py i siatka.py = manifest; przebieg P
    odebrany (P1–P10 PASS, tryb cfd). Niezgodność → E_PREDYKCJA."""
    mp = Path(manifest) if manifest else Path(p_run) / "manifest_predykcji.json"
    m = _json(mp)
    h = M16.sha256_obj({k: v for k, v in m.items() if k != "hash"})
    if h != m.get("hash"):
        raise K084Error("E_PREDYKCJA", f"hash manifestu odtworzony {h[:16]}… ≠ pole {str(m.get('hash'))[:16]}…")
    zle = sorted(f for f, s in m["pliki"].items() if not (Path(p_run) / f).is_file() or sha256_file(Path(p_run) / f) != s)
    kod = sorted(f for f, s in m["kod"].items() if sha256_file(root / f) != s)
    r = _json(Path(p_run) / "results.json")
    odb = r.get("odbior", {}).get("przebieg_P") == "PASS" and r.get("tryb") == "cfd" and r.get("blad") is None
    if zle or kod or not odb:
        raise K084Error("E_PREDYKCJA", f"pliki ≠ manifest {zle}, kod ≠ manifest {kod}, przebieg P odebrany (cfd) {odb}")
    return {"manifest": mp, "hash": h, "sha256_pliku": sha256_file(mp), "run_id": m["run_id"], "kp": m["kp"], "kod": m["kod"],
            "pliki": m["pliki"]}


def sprawdz_kolejnosc(praca: Path, p_run: Path, karta_pre: Path | None, start: str | None, manifest: Path | None = None,
                      root: Path = ROOT) -> dict:
    """Przed pikselami ΔPRE: dokładnie jeden wpis `predykcja_zamrozona` (K08.4) z hash_manifestu = hash odtworzony i sha256 = SHA
    pliku manifestu (E_KOLEJNOSC); manifest i pliki zgodne (E_PREDYKCJA); wpis `karta_rys2_PRE` po wpisie predykcji z SHA karty; oba
    przed startem przebiegu O (E_KOLEJNOSC)."""
    wp = _wpisy(praca, "predykcja_zamrozona")
    if len(wp) != 1:
        raise K084Error("E_KOLEJNOSC", f"{len(wp)} wpisów predykcja_zamrozona (K08.4) w rejestrze pracy (wymagany 1) — ΔPRE niedostępne")
    pr = sprawdz_predykcje(p_run, manifest, root)
    if wp[0].get("hash_manifestu") != pr["hash"] or wp[0].get("sha256") != pr["sha256_pliku"]:
        raise K084Error("E_PREDYKCJA", "wpis predykcja_zamrozona: hash lub SHA manifestu ≠ plik")
    tz = dt.datetime.fromisoformat
    out = {"wpis_predykcji": {k: wp[0].get(k) for k in ("czas", "hash_manifestu", "sha256", "run_id")}, "predykcja": pr, "ok": True}
    if karta_pre is not None:
        # wersje karty (np. poprawka po przebiegu roboczym): każda zarejestrowana po wpisie predykcji, rozstrzyga ostatnia (SHA = plik)
        wk = _wpisy(praca, "karta_rys2_PRE")
        if not wk or wk[-1].get("sha256") != sha256_file(karta_pre) or not all(tz(wp[0]["czas"]) < tz(w["czas"]) for w in wk):
            raise K084Error("E_KOLEJNOSC", f"wpis karta_rys2_PRE: {len(wk)} wpisów; ostatni z SHA karty, wszystkie po wpisie predykcji — niezgodne")
        out["wpis_karty"] = {k: wk[-1].get(k) for k in ("czas", "sha256")} | {"n_wersji": len(wk)}
        if start is not None and not tz(wk[-1]["czas"]) < tz(start):
            raise K084Error("E_KOLEJNOSC", "wpis karta_rys2_PRE nie poprzedza startu przebiegu O")
    return out


# ======================= karta panelu ΔPRE (spec. §5) =======================
def waliduj_karte_PRE(karta: dict, karta_x_p: Path) -> dict:
    """Jednostka (E_BRAK_JEDNOSTKI), ciśnienie (E_JEDNOSTKA_OSI, także jednostka w etykiecie osi), ≥ 3 etykiety Y (E_KALIBRACJA),
    oś x = karta K08.3 (SHA). Przed pikselami."""
    p = karta["panel"]
    u = p.get("jednostka")
    if not u:
        raise K084Error("E_BRAK_JEDNOSTKI", f"{p.get('kanal_id')}: panel bez jednostki osi Y")
    if u not in dataset.UNITS["cisnienie"] or p.get("wielkosc") != "cisnienie":
        raise K084Error("E_JEDNOSTKA_OSI", f"{p.get('kanal_id')}: jednostka {u!r}, wielkość {p.get('wielkosc')!r} — wymagane ciśnienie")
    if f"[{u}]" not in str(p.get("etykieta_osi", "")):
        raise K084Error("E_JEDNOSTKA_OSI", f"jednostka {u!r} nie występuje w etykiecie osi {p.get('etykieta_osi')!r}")
    if len(p.get("etykiety_y", [])) < 3:
        raise K084Error("E_KALIBRACJA", f"{len(p.get('etykiety_y', []))} etykiet Y (wymagane ≥ 3)")
    if karta["karta_osi_x"]["sha256"] != sha256_file(karta_x_p) or karta["karta_osi_x"]["plik"] != KARTA_X_REL:
        raise K084Error("E_KARTA", "karta osi x ≠ karta K08.3 (plik lub SHA)")
    if p["kanal_id"] != KANAL:
        raise K084Error("E_KARTA", f"kanał {p['kanal_id']!r} ≠ {KANAL}")
    return {"jednostka": u, "n_etykiet_y": len(p["etykiety_y"]), "wiersze_px": p["wiersze_px"], "kolumny_px": p["kolumny_px"]}


# ======================= piksele (jedyny dostęp, po kolejności) =======================
def obraz_pelny(doc, karta_x: dict, zgoda: dict) -> np.ndarray:
    if not (isinstance(zgoda, dict) and zgoda.get("ok") is True and "wpis_predykcji" in zgoda and "wpis_karty" in zgoda):
        raise K084Error("E_KOLEJNOSC", "odczyt pikseli ΔPRE bez sprawdzonej kolejności")
    z = karta_x["zrodlo"]
    import hashlib
    if hashlib.sha256(doc.xref_stream_raw(int(z["xref"]))).hexdigest() != z["sha256_strumienia_xref"]:
        raise K084Error("E_OBRAZ", "SHA strumienia xref ≠ karta")
    pm = fitz.Pixmap(doc, int(z["xref"]))
    if pm.n != 1 or pm.alpha:
        pm = fitz.Pixmap(fitz.csGRAY, pm)
    if [pm.width, pm.height] != list(z["obraz_px"]):
        raise K084Error("E_OBRAZ", f"rozmiar {pm.width}×{pm.height} ≠ karta {z['obraz_px']}")
    a = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width).astype(float).copy()
    ODCZYTY_O["obraz_pelny"] += 1
    return a


def render_B_pelny(page, karta_x: dict, zgoda: dict) -> dict:
    """Jak k08_3.render_B, z wycinkiem do dołu obrazu (po sprawdzeniu kolejności)."""
    if not (isinstance(zgoda, dict) and zgoda.get("ok") is True and "wpis_karty" in zgoda):
        raise K084Error("E_KOLEJNOSC", "render ΔPRE bez sprawdzonej kolejności")
    sk = K83.skala(karta_x)
    x0, y0, x1, y1 = karta_x["zrodlo"]["bbox_pt"]
    dpi = int(karta_x["dpi_B"])
    pm = page.get_pixmap(dpi=dpi, clip=fitz.Rect(x0, y0, x1, y1), alpha=False, colorspace=fitz.csGRAY)
    img = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width).astype(float)
    k = dpi / K83.DPI_PT
    ODCZYTY_O["render_pelny"] += 1
    return {"img": img, "k": k, "px0": pm.x, "py0": pm.y, "clip_pt": [x0, y0, x1, y1], "f": k / sk["s_x"],
            "kol": lambda c: (x0 + c / sk["s_x"]) * k - pm.x, "wiersz": lambda r: (y0 + r / sk["s_y"]) * k - pm.y}


def kalibracja_y_A(img: np.ndarray, karta_x: dict, p: dict) -> dict:
    """Jak część panelowa k08_3.kalibracja_A (podziałki w kolumnie sondy, etykiety ↔ podziałki, DR.kalibracja)."""
    s = K83.skala(karta_x)["s_x"]
    r0, r1 = p["wiersze_px"]
    pod = K83.podzialki_y_A(img, int(karta_x["kolumna_sondy_y_px"]), r0, r1)
    try:
        return DR.kalibracja([{"srodek": e["wiersz_px"] / s, "wartosc": e["wartosc"]} for e in p["etykiety_y"]], pod, 0.0, s,
                             r1 - r0) | {"podzialki_px": pod}
    except DR.Odmowa as e:
        raise K084Error(e.kod, f"{p['kanal_id']} (A): {e.opis}")


def kalibracja_y_B(R: dict, karta_x: dict, p: dict) -> dict:
    """Jak część panelowa k08_3.kalibracja_B."""
    img, k = R["img"], R["k"]
    kol = int(round(R["kol"](karta_x["kolumna_sondy_y_px"] + 0.5)))
    rb0, rb1 = R["wiersz"](p["wiersze_px"][0]), R["wiersz"](p["wiersze_px"][1])
    a0, a1 = int(math.ceil(rb0)), int(math.floor(rb1))
    pod = [a0 + (a + b + 1) / 2.0 for a, b in K83._pasma(img[a0:a1, kol] < float(karta_x["prog_maski_B"]))]
    try:
        return K83._kal_B([(R["wiersz"](e["wiersz_px"]), e["wartosc"]) for e in p["etykiety_y"]], pod, 3.0 * k, rb1 - rb0,
                          p["kanal_id"]) | {"podzialki_px": pod}
    except K83.K083Error as e:
        raise K084Error(e.kod, str(e))


def ekstrakcje(img: np.ndarray, R: dict, karta_x: dict, p: dict) -> dict:
    """Kalibracja x z karty K08.3 bez zmian (k08_3.kalibracja_A/B na jej panelach), y panelu ΔPRE; ekstrakcje A i B bez zmian (K08.3d);
    rozrzut A–B (K4 = kryterium K5 K08.3: progi rozrzut_AB i n_B > 1,5·n_A)."""
    kx = {**karta_x, "panele": list(karta_x["panele"])}
    kalA_x, kalB_x = K83.kalibracja_A(img, kx), K83.kalibracja_B(R, kx)
    kalA = {"x": kalA_x["x"], p["kanal_id"]: kalibracja_y_A(img, karta_x, p)}
    kalB = {"x": kalB_x["x"], p["kanal_id"]: kalibracja_y_B(R, karta_x, p)}
    kp = {**karta_x, "panele": [p]}
    try:
        A = K83.ekstrakcja_A(img, kp, p, kalA)
        B = K83.ekstrakcja_B(R, kp, p, kalB)
    except K83.K083Error as e:
        raise K084Error(e.kod, str(e))
    ab = K83.rozrzut_AB(A, B, p, kalA)
    k4 = ab["status"] == "PASS" and len(B["t"]) > 1.5 * len(A["t"])
    return {"A": A, "B": B, "kalA": kalA, "kalB": kalB, "kalA_x_panele": kalA_x["x_znaczniki_na_panel"],
            "rozrzut_AB": ab, "K4": _status(k4)}


# ======================= zegar, okno, krzywe (spec. §6) =======================
def zegar(kalA: dict, kalB: dict, karta_x: dict, tA) -> dict:
    """a = δx_ref + δx_moc + max(1/f_s; Δx_kol) + m_znacznik; δx_ref = δx_moc = max(reszta_x A; B)/100 × rozpiętość_x (rozpiętość osi x
    kalibracji A: |b_x|·szerokość paneli); f_s nieznane → człon pominięty; Δx_kol = mediana odstępów różnych czasów ścieżki A w (0; 2] ms;
    m_znacznik = 0."""
    c0 = min(q["kolumny_px"][0] for q in karta_x["panele"])
    c1 = max(q["kolumny_px"][1] for q in karta_x["panele"])
    rozp = abs(kalA["x"]["b"]) * (c1 - c0)
    r = max(kalA["x"]["reszta_max_pp"], kalB["x"]["reszta_max_pp"])
    dx = r / 100.0 * rozp
    tA = np.asarray(tA, float)
    tp = tA[tA > 0.0]
    okno_dxk, uw = [0.0, 2e-3], "spec. §6: (0; 2] ms"
    if np.unique(tp[tp <= 2e-3]).size < 2:     # luka ucięcia ścieżki A na starcie (karta PRE v2) — odstępstwo opisane w raporcie K08.4
        t1 = float(np.min(tp))
        okno_dxk, uw = [t1, t1 + 2e-3], "(0; 2] ms bez punktów A (luka ucięcia po zapłonie) → pierwsze 2 ms ścieżki A po zerze"
    dxk = k06_9.dx_kol(tp, okno_dxk[0], okno_dxk[1])
    a = k06_9.polszerokosc_zegara(dx, dx, 0.0, dxk, 0.0)
    return {"a_s": a, "dx_ref_s": dx, "dx_moc_s": dx, "reszta_x_pp": {"A": kalA["x"]["reszta_max_pp"], "B": kalB["x"]["reszta_max_pp"]},
            "rozpietosc_x_s": rozp, "dx_kol_s": dxk, "okno_dx_kol_s": okno_dxk, "uwaga_dx_kol": uw, "krok_kolumny_s": abs(kalA["x"]["b"]),
            "f_s": "nieznane (człon 1/f_s pominięty, karta E3)", "m_znacznik_s": 0.0}


def krzywa(t, y, nazwa: str) -> k06_9.Krzywa:
    """Bez konwencji, gdy ścieżka obejmuje t ≤ 0; inaczej konwencja E1 (f = 0 dla t ≤ 0, liniowo do pierwszego wierzchołka)."""
    t = np.asarray(t, float)
    return k06_9.Krzywa(t, y, konwencja=not bool(np.min(t) <= 0.0), nazwa=nazwa)


def okno(A: dict, B: dict, a: float) -> dict:
    t_kon = min(float(np.max(A["t"])), float(np.max(B["t"])))
    T = min(T_REK, t_kon - a)
    if not T > 0.0:
        raise K084Error("E_DZIEDZINA", f"okno T = {T} s ≤ 0")
    U = k06_9.siatka_U(T, D_S)
    return {"T_s": float(T), "t_k_s": T_REK, "t_kon_ref_s": t_kon, "a_s": a, "U": U, "n_U": int(U.size), "U_ostatni_s": float(U[-1])}


def seria_modelu(p_seria: Path, U) -> np.ndarray:
    """Prefiks zamrożonej serii (seria_S_E3.csv) na U(W), bez interpolacji: brak węzłów → E_POKRYCIE, chwile ≠ U ponad 10⁻⁹ s → E_SIATKA."""
    t, m = KC.czytaj_serie(p_seria)
    U = np.asarray(U, float)
    if t.size < U.size:
        raise K084Error("E_POKRYCIE", f"seria modelu ma {t.size} węzłów, U(W) {U.size}")
    if float(np.max(np.abs(t[:U.size] - U))) > KC.TOL_SIATKI_S:
        raise K084Error("E_SIATKA", "chwile serii modelu ≠ U(W) ponad 10⁻⁹ s")
    return m[:U.size].copy()


# ======================= składniki U95 (spec. §6) =======================
def skladniki_modelu(e072: dict, poz_E3: dict, schemat: dict) -> dict:
    """R-E3-11: h, Δt, strefa = E1 (okno P7, względne, etap0 K07.2); położenie = max(E1; 35 R biegu E3 w W); v1.1: schemat (manifest v3)."""
    out = {}
    for q in METRYKI:
        s1 = e072["skladniki_modelu"][q]
        out[q] = {"h": s1["h"], "dt": s1["dt"], "strefa": s1["strefa"], "polozenie": max(float(s1["polozenie"]), float(poz_E3[q]["wartosc"])),
                  "polozenie_E1": s1["polozenie"], "polozenie_E3": poz_E3[q]["wartosc"], "polozenie_punkt_E3": poz_E3[q]["punkt"],
                  "schemat": float(schemat[q])}
    return out


def x_e(U, t_p, P, E_pub: float, m) -> dict:
    """R-E3-8: kształt m = E_rek, r = E_rek + ΔE·g, g = E_rek/E_rek(T) (brak przedziałów ucięcia) → k07_2.proxy_xe; poziom
    c_lvl = |ΔE|/E_rek(T) (pik, impuls), krzywa c_lvl·RMS(m)/zakres_r (uzupełnia u95_por)."""
    t_p, P, U = (np.asarray(x, float) for x in (t_p, P, U))
    Ec = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t_p))])
    Er = np.interp(U, t_p, Ec)
    E_T = float(Er[-1])
    dE = float(E_pub) - E_T
    g = Er / E_T
    ksz = k07_2.proxy_xe(U, Er, Er + dE * g)
    return {"E_rek_T_J": E_T, "E_pub_J": float(E_pub), "dE_J": dE, "ksztalt": ksz, "c_lvl": abs(dE) / E_T,
            "X_E": {q: ksz[q] for q in METRYKI}, "RMS_m_Pa": float(np.sqrt(np.mean(np.asarray(m, float) ** 2)))}


def poziom(xe: dict, Mr: dict) -> dict:
    c = xe["c_lvl"]
    return {"pik_Pa": c, "impuls_Pa_s": c, "krzywa": c * xe["RMS_m_Pa"] / Mr["zakres_Pa"]}


def u95_por(sk: dict, skl_ref: dict, xe: dict, lvl: dict, Mm: dict, Mr: dict, mnoznik_mod: float = 1.0) -> dict:
    """Kwantyl 0,95 z |Σ X_mod·skala + Σ X_ref + X_E + X_lvl|, X ~ U(−c; c) niezależne, MC (k06_8.u95_mc, ziarno spec.)."""
    out = {}
    for q in METRYKI:
        skala = Mm["zakres_Pa"] / Mr["zakres_Pa"] if q == "krzywa" else Mm[q] / Mr[q]
        c_mod = [sk[q][s] * skala * mnoznik_mod for s in SKL_MODELU]
        c_ref = [skl_ref[s][q] for s in k06_9.SKLADNIKI]
        c = c_mod + c_ref + [xe[q], lvl[q]]
        u = k06_8.u95_mc(c, MC["N"], MC["ziarno"], MC["kwantyl"])
        out[q] = {"skala_modelu": skala, "c_model": dict(zip(SKL_MODELU, c_mod)), "c_ref": dict(zip(k06_9.SKLADNIKI, c_ref)),
                  "c_X_E": xe[q], "c_poziom": lvl[q], "kolejnosc": list(SKL_MODELU) + list(k06_9.SKLADNIKI) + ["X_E", "poziom"], **u}
    return out


def kal_rozdzielczosci(kalA: dict, kalB: dict, p: dict, fsi: float) -> dict:
    """Struktura dla k06_9.rozdzielczosc: δy = max(reszta_y A; B)/100 × rozpiętość_y + ½·w·|b_y,A| + ½·q_y, q_y = 1 px·|b_y,A| (SI)."""
    ky = kalA[p["kanal_id"]]
    r0, r1 = p["wiersze_px"]
    return {"os": p["kanal_id"], "kalibracja": {"A": {p["kanal_id"]: kalA[p["kanal_id"]]}, "B": {p["kanal_id"]: kalB[p["kanal_id"]]}},
            "rozpietosc_SI": {"y": abs(ky["b"]) * (r1 - r0) * fsi}, "szerokosc_pt": float(p["szerokosc_linii_px"]),
            "jednostki_SI": {"mnoznik_y": fsi}, "kwant": {"y": {"q_SI": abs(ky["b"]) * fsi}}}


# ======================= M18 (spec. §7) =======================
def klucz_E3(U_ost: float) -> dict:
    return {**k08_4p.KLUCZ_E3, "okno_s": [0.0, float(U_ost)]}


def pakiet_prognozy_W(d: Path, U, m) -> dict:
    """Pakiet prognozy na W z zamrożonej serii (prefiks bitowo), freeze przed magazynem."""
    h = k08_1._csv_rel(d / "E3.csv", np.r_[0.0, U], np.r_[0.0, m])
    obs = [{"obs_id": "E3", "klucz": klucz_E3(U[-1]), "plik": "E3.csv", "sha256": h}]
    prog = {"schemat": "M18-prognoza-v1", "rodzina": "Tanaka2008", "przypadek": "E3",
            "opis": "K08.4 etap O: prefiks zamrożonej serii S_E3 (K08.4p, CFD B′, kₚ_CAL) na oknie W", "obserwacje": obs}
    hp = k08_1._json_txt(d / "prognoza.json", prog)
    body = {"schemat": "M18-freeze-prognozy-v1", "prognoza": "prognoza.json", "sha256_prognozy": hp, "pliki": {"E3.csv": h},
            "czas_zamrozenia": _now(), "zamrozil": "arcflash/k08_4.py"}
    body["hash_freeze"] = ocena.sha_bytes(ocena.kanon(body))
    k08_1._json_txt(d / "freeze.json", body)
    return body


# ======================= przypadki błędne X11–X20 (spec. §9) =======================
def _proba(fn) -> dict:
    n0 = dict(ODCZYTY_O)
    with luk.zapis_dostepu() as odczyty:
        try:
            w = fn()
            r = {"status": "BRAK_ODMOWY", "kod": None, "wynik": w if isinstance(w, (dict, str, int, float, type(None))) else repr(w)}
        except (K084Error, k06_9.K069Error, ocena.OcenaError, K83.K083Error) as e:
            r = {"status": "ODMOWA", "kod": getattr(e, "kod", None), "opis": str(e)}
    r["odczyty"] = list(odczyty)
    r["odczyty_pikseli"] = {k: ODCZYTY_O[k] - n0[k] for k in ODCZYTY_O}
    return r


def przypadki_bledne(out: Path, s: dict) -> dict:
    d = out / "bledne"
    d.mkdir()
    X = {}
    # X11: kopia praca_ai bez wpisu predykcja_zamrozona
    L = [x for x in (ROOT / PRACA_REL).read_text(encoding="utf-8").splitlines()
         if x.strip() and not (json.loads(x).get("zadanie") == ZADANIE and json.loads(x).get("rodzaj") == "predykcja_zamrozona")]
    (d / "X11_praca_ai.jsonl").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    X["X11"] = _proba(lambda: obraz_pelny(s["doc"], s["karta_x"], sprawdz_kolejnosc(d / "X11_praca_ai.jsonl", s["p_run"], s["karta_pre_p"],
                                                                                      s["start"])))
    # X12: kopia manifestu z innym SHA serii
    m = _json(s["p_run"] / "manifest_predykcji.json")
    m["pliki"]["seria_S_E3.csv"] = "0" * 64
    _wjson(d / "X12_manifest_predykcji.json", m)
    X["X12"] = _proba(lambda: sprawdz_predykcje(s["p_run"], d / "X12_manifest_predykcji.json"))
    # X13, X14: karta PRE bez jednostki / z jednostką MW
    k13 = copy.deepcopy(s["karta_pre"])
    del k13["panel"]["jednostka"]
    X["X13"] = _proba(lambda: waliduj_karte_PRE(k13, ROOT / KARTA_X_REL))
    k14 = copy.deepcopy(s["karta_pre"])
    k14["panel"]["jednostka"] = "MW"
    X["X14"] = _proba(lambda: waliduj_karte_PRE(k14, ROOT / KARTA_X_REL))
    # X15: okno T = t_kon,ref + 1 ms
    X["X15"] = _proba(lambda: k06_9.metryki(s["krA"], s["ok"]["t_kon_ref_s"] + 1e-3, D_S))
    # X16: seria modelu krótsza o 10 węzłów (względem U(W))
    t, mm = KC.czytaj_serie(s["p_run"] / "seria_S_E3.csv")
    n = s["ok"]["n_U"] - 10
    KC_p = d / "X16_seria_S_E3.csv"
    with open(KC_p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(KC.NAGLOWEK_SERII + "\n" + "".join(f"{float(a)!r},{float(b)!r}\n" for a, b in zip(t[:n], mm[:n])))
    X["X16"] = _proba(lambda: (seria_modelu(KC_p, s["ok"]["U"]), None)[1])
    # X17: klucz referencji ze zmienionym sensor_id
    m17 = d / "X17" / "magazyn"
    shutil.copytree(s["mag"], m17)
    kk = _json(m17 / "R_E3_EXP.json")
    kk["klucz"]["sensor_id"] = "PRE_x"
    k08_1._json_txt(m17 / "R_E3_EXP.json", kk)
    w = ocena.ocen(s["prog"], m17, d / "X17" / "wynik", ocena.METRYKI_T22)
    X["X17"] = sorted({r["kod"] for r in w["rekordy"] if r["obs_id"] == "E3" and r["etykieta"] == "EXP"}, key=str)
    # X18: seria prognozy zmieniona po zamrożeniu
    p18 = d / "X18" / "prognoza"
    shutil.copytree(s["prog"], p18)
    L = (p18 / "E3.csv").read_text(encoding="utf-8").split("\n")
    a, v = L[100].split(",")
    L[100] = f"{a},{float(v) + 1.0!r}"
    with open(p18 / "E3.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    w = ocena.ocen(p18, s["mag"], d / "X18" / "wynik", ocena.METRYKI_T22)
    X["X18"] = sorted({r["kod"] for r in w["rekordy"]}, key=str)
    # X19: katalog wyjścia w raporty/
    w19 = ROOT / "raporty" / "K08_4_X19_wynik"
    X["X19"] = {**_proba(lambda: ocena.ocen(s["prog"], s["mag"], w19, ocena.METRYKI_T22)), "katalog_powstal": w19.exists()}
    # X20: magazyn tylko z kartą NUM
    m20 = d / "X20" / "magazyn"
    m20.mkdir(parents=True)
    k20 = _json(s["mag"] / "R_E3_EXP.json")
    shutil.copyfile(s["mag"] / "R_E3_EXP.csv", m20 / "R_E3_NUM.csv")
    k20.update(ref_id="R_E3_NUM", etykieta="NUM", plik="R_E3_NUM.csv", metryki={"pik_dp": k20["metryki"]["pik_dp"]})
    k08_1._json_txt(m20 / "R_E3_NUM.json", k20)
    w = ocena.ocen(s["prog"], m20, d / "X20" / "wynik", ocena.METRYKI_T22)
    X["X20"] = sorted({r["kod"] for r in w["rekordy"] if r["obs_id"] == "E3" and r["etykieta"] == "EXP"}, key=str)
    ocz = {"X11": "E_KOLEJNOSC", "X12": "E_PREDYKCJA", "X13": "E_BRAK_JEDNOSTKI", "X14": "E_JEDNOSTKA_OSI", "X15": "E_DZIEDZINA",
           "X16": "E_POKRYCIE", "X19": "E_ZAPIS"}
    ok = {k: X[k].get("kod") == v for k, v in ocz.items()}
    ok["X11"] = ok["X11"] and sum(X["X11"]["odczyty_pikseli"].values()) == 0
    ok["X17"] = X["X17"] == ["E_NIEZGODNA_OBSERWACJA"]
    ok["X18"] = X["X18"] == ["E_PROGNOZA"]
    ok["X19"] = ok["X19"] and not X["X19"]["katalog_powstal"]
    ok["X20"] = X["X20"] == ["E_ZAMIENNIK"]
    return {"przypadki": X, "oczekiwane": ocz | {"X17": ["E_NIEZGODNA_OBSERWACJA"], "X18": ["E_PROGNOZA"], "X20": ["E_ZAMIENNIK"]},
            "zgodne": ok, "status": _status(all(ok.values()) and len(ok) == 10)}


# ======================= przebieg =======================
def _przebieg(out: Path, res: dict, p_run: Path) -> None:
    K = res["kontrole"]
    praca = ROOT / PRACA_REL
    karta_pre_p, karta_x_p = ROOT / KARTA_PRE_REL, ROOT / KARTA_X_REL
    wej = out / "wejscia"
    wej.mkdir()
    sledzone = {rel: sha256_file(ROOT / rel) for rel in (KARTA_PRE_REL, KARTA_X_REL, PDF_REL, ETAP0_K072, k08_4p.K083D_RES,
                                                           k08_4p.REK_CSV, k08_4p.ZAM_E3_REL, k08_4p.ZAM_V2_REL, UZUP_REL, zg_v3_plik())}
    for rel in (KARTA_PRE_REL, KARTA_X_REL):
        shutil.copyfile(ROOT / rel, wej / Path(rel).name)
    # K2: kolejność (przed pikselami)
    zg = sprawdz_kolejnosc(praca, p_run, karta_pre_p, res["started"])
    pr = zg["predykcja"]
    rP = _json(p_run / "results.json")
    K["K2"] = {"wpis_predykcji": zg["wpis_predykcji"], "wpis_karty": zg["wpis_karty"], "hash_manifestu": pr["hash"],
               "przebieg_P": {"run_id": rP["run_id"], "tryb": rP["tryb"], "odbior": rP["odbior"]},
               "kod_P_zgodny": all(sha256_file(ROOT / f) == s for f, s in pr["kod"].items()), "status": "PASS"}
    # K3: karta PRE (przed pikselami)
    karta_pre, karta_x = _json(wej / Path(KARTA_PRE_REL).name), _json(wej / Path(KARTA_X_REL).name)
    wal = waliduj_karte_PRE(karta_pre, karta_x_p)
    p = dict(karta_pre["panel"])
    # piksele
    pdf_b = (ROOT / PDF_REL).read_bytes()
    import hashlib
    if hashlib.sha256(pdf_b).hexdigest() != PDF_SHA:
        raise K084Error("E_WEJSCIE", "SHA PDF S07 ≠ spec.")
    doc = fitz.open(stream=pdf_b, filetype="pdf")
    page = doc[karta_x["zrodlo"]["strona_pdf"] - 1]
    img = obraz_pelny(doc, karta_x, zg)
    R = render_B_pelny(page, karta_x, zg)
    ex = ekstrakcje(img, R, karta_x, p)
    A, B, kalA, kalB = ex["A"], ex["B"], ex["kalA"], ex["kalB"]
    r3d = _json(ROOT / k08_4p.K083D_RES)
    kx3d = r3d["kontrole"]["K4"]
    x_zg = {s_: abs(ex[f"kal{s_}"]["x"]["a"] - kx3d[s_]["x"]["a"]) <= 1e-12 and abs(ex[f"kal{s_}"]["x"]["b"] - kx3d[s_]["x"]["b"]) <= 1e-15
            for s_ in ("A", "B")}
    K["K3"] = {**wal, "os_x_karta_K083_sha": karta_pre["karta_osi_x"]["sha256"], "kalibracja_x_jak_K083d": x_zg,
               "kalibracja_y": {s_: {k: ex[f"kal{s_}"][p["kanal_id"]][k] for k in ("a", "b", "n_podzialek", "reszta_max_pp", "pary_px")}
                                for s_ in ("A", "B")},
               "kalibracja_x": {s_: {k: ex[f"kal{s_}"]["x"][k] for k in ("a", "b", "reszta_max_pp")} for s_ in ("A", "B")},
               "status": _status(all(x_zg.values()))}
    kat = out / "kanaly"
    kat.mkdir()
    nag = "t_s,cisnienie_Pa"
    shaA = zapisz_csv(kat / f"{KANAL}_A.csv", nag, A["t"], A["y"])
    shaB = zapisz_csv(kat / f"{KANAL}_B.csv", nag, B["t"], B["y"])
    K["K4"] = {"rozrzut_AB": ex["rozrzut_AB"], "n_A": int(len(A["t"])), "n_B": int(len(B["t"])), "warunek_pokrycia": "n_B > 1,5·n_A",
               "prog_max_px": K83.PROG_AB_MAX_PX, "prog_p95_px": K83.PROG_AB_P95_PX, "csv": {"A": shaA, "B": shaB},
               "A": {k: A[k] for k in ("luki_s", "pasmo_zera_wiersz_px", "n_kresek_zera", "kolumny_korekty_pasma", "kolumny_pominiete_pasmo")},
               "B": {k: B[k] for k in ("luki_s", "pasmo_zera_B", "n_kresek_zera", "kolumny_pominiete_pasmo", "kolumny_sladu_zera", "ciagi_pasma")},
               "status": ex["K4"]}
    # K5: zegar, okno, seria modelu
    zeg = zegar(kalA, kalB, karta_x, A["t"])
    ok = okno(A, B, zeg["a_s"])
    U, T = ok["U"], ok["T_s"]
    krA, krB = krzywa(A["t"], A["y"], f"{KANAL} A"), krzywa(B["t"], B["y"], f"{KANAL} B")
    m = seria_modelu(p_run / "seria_S_E3.csv", U)
    tP, mP = KC.czytaj_serie(p_run / "seria_S_E3.csv")
    pref = bool(np.array_equal(m, mP[:U.size]))
    K["K5"] = {"zegar": zeg, "okno": {k: v for k, v in ok.items() if k != "U"}, "konwencja_A": krA.konwencja, "konwencja_B": krB.konwencja,
               "seria_prefiks_bitowo": pref, "U_w_siatce_predykcji": bool(float(np.max(np.abs(tP[:U.size] - U))) <= KC.TOL_SIATKI_S),
               "status": _status(pref and T <= T_REK and U.size >= 1)}
    # metryki (R-E3-10 = P7/K08.1 §4)
    ms = k08_1.metryki_strzalu(U, m, krA, T)
    Mm, Mr, e = ms["Mm"], ms["Mr"], ms["e"]
    # składniki modelu (R-E3-11, v1.1 schemat)
    e072 = _json(ROOT / ETAP0_K072)
    hd, sondy = (p_run / "sondy_E3.csv").read_text(encoding="utf-8").splitlines()[0].split(","), np.loadtxt(p_run / "sondy_E3.csv",
                                                                                                          delimiter=",", skiprows=1)
    ids = hd[1:]
    poz = k08_4p.polozenie(sondy[:, 0], sondy[:, 1:], ids, T)          # pełne serie; okno (0; T] wybiera funkcja (T poza siatką 10 µs)
    v3 = _json(ROOT / zg_v3_plik())
    sk = skladniki_modelu(e072, poz, v3["skladnik_U95_schemat"])
    # składniki referencji (R-E3-12, K06.9 §6): AB, rozdzielczość, zegar, rozbieżność 0 („jeden render”)
    fsi = K83.wspolczynnik_si(p)
    kalr = kal_rozdzielczosci(kalA, kalB, p, fsi)
    ref = k06_9.referencja("E3-EXP", {"A": krA, "B": krB}, kalr, zeg["a_s"], T, D_S, M_WYG, None)
    skl_ref = {s_: {q: ref["skladniki"][s_][q] for q in METRYKI} for s_ in k06_9.SKLADNIKI}
    # X_E (R-E3-8)
    tp_, P_ = np.loadtxt(ROOT / k08_4p.REK_CSV, delimiter=",", skiprows=1, unpack=True)
    E_pub = float(r3d["kontrole"]["K7"]["E_ENG_J"])
    xe = x_e(U, tp_, P_, E_pub, m)
    lvl = poziom(xe, Mr)
    Up = u95_por(sk, skl_ref, xe["X_E"], lvl, Mm, Mr)
    dec = k08_1.decyzje(e, Up)
    if ex["K4"] != "PASS":
        for q in METRYKI:
            dec[q].update(werdykt="BLOCKED", powod="referencja niezakwalifikowana (K4: digitalizacja ΔPRE)")
    werdykt = k08_1.werdykt_strzalu([dec[q]["werdykt"] for q in METRYKI])
    Up10 = u95_por(sk, skl_ref, xe["X_E"], lvl, Mm, Mr, mnoznik_mod=10.0)
    O3 = {q: {"U95": Up10[q]["U95"], **dict(zip(("e_lo_pp", "e_hi_pp"), ocena.przedzial(100 * e[q], 100 * Up10[q]["U95"]))),
              "werdykt": ocena.decyzja(*ocena.przedzial(100 * e[q], 100 * Up10[q]["U95"]), 100 * LIMIT)[0]} for q in METRYKI}
    # M18 (spec. §7)
    md = out / "m18"
    fr = pakiet_prognozy_W(md / "prognoza", U, m)
    mag = md / "magazyn"
    mt = {k: {"U95_pp": 100.0 * Up[q]["U95"], "skala_min": k08_1.SKALA_MIN[k]} for k, q in k08_1.M18_Q.items()}
    t_mag0 = _now()
    while dt.datetime.fromisoformat(t_mag0) <= dt.datetime.fromisoformat(fr["czas_zamrozenia"]):   # ziarno zegara ~1 ms (Windows,
        t_mag0 = _now()                                    # GetSystemTimeAsFileTime): równe znaczniki nie dowodzą kolejności freeze < magazyn
    kref = k08_1.karta_ref(mag, "R_E3_EXP", "EXP", klucz_E3(U[-1]), krA, T, mt, f"K08.4 ścieżka A {KANAL}_A.csv (rys. 2 Tanaka 2008), {ETYKIETA_REF}")
    w18 = ocena.ocen(md / "prognoza", mag, md / "wynik", ocena.METRYKI_T22)
    spr = ocena.sprawdz_prognoze(md / "prognoza")
    rek = w18["rekordy"]
    O1 = {f"{r['obs_id']}/{r['etykieta']}/{r['metryka']}": {k: r.get(k) for k in ("werdykt", "kod", "e_pp", "U95_pp", "przedzial_pp",
                                                                                   "wart_pred", "wart_ref", "mianownik")} for r in rek}
    pik_M18 = next((r.get("wart_ref") for r in rek if r["metryka"] == "pik_dp" and r["etykieta"] == "EXP"), None)
    # przypadki błędne
    s_bl = {"doc": doc, "karta_x": karta_x, "p_run": p_run, "karta_pre_p": karta_pre_p, "karta_pre": karta_pre, "start": res["started"],
            "krA": krA, "ok": ok, "mag": mag, "prog": md / "prognoza"}
    K["K11"] = przypadki_bledne(out, s_bl)
    # obserwacje
    V_k = float(_json(ROOT / k08_4p.D0_REL)["objetosc"]["V_m3"])
    def _e(mm_):
        q_ = k08_1.metryki_strzalu(U, mm_, krA, T)["e"]
        return {q: q_[q] for q in METRYKI}
    S_A = k06_9.wygladz(krA, T, D_S, M_WYG)
    anP = _json(p_run / "analiza.json")
    obs = {"O1_M18": O1, "O1_pik_ref_M18_wobec_P7": None if pik_M18 is None else (pik_M18 - Mr["pik_Pa"]) / Mr["pik_Pa"],
           "O2_V_0_32": {"mnoznik": V_k / V_PLAN, "e": _e(m * V_k / V_PLAN)}, "O3_model_x10": O3,
           "O4_piki": {"t_piku_modelu_s": Mm["t_piku_s"], "t_piku_ref_s": Mr["t_piku_s"], "max_S_ref_Pa": float(np.max(S_A)),
                       "t_max_S_s": float(U[int(np.argmax(S_A))]), "e_pik_wobec_max_S": abs(Mm["pik_Pa"] - float(np.max(S_A))) / float(np.max(S_A))},
           "O5_konwencja_energii_Li": {"mnoznik": 1.0 / LI_E_PUB_DO_E_DOL, "e": _e(m / LI_E_PUB_DO_E_DOL)},
           "O6_czas_solvera_s": (anP.get("solver") or {}).get("czas_s"),
           "O7_polozenie": {q: {"E3": sk[q]["polozenie_E3"], "E1": sk[q]["polozenie_E1"], "punkt_E3": sk[q]["polozenie_punkt_E3"]} for q in METRYKI},
           "O8_NRMSE_a_szum": {"NRMSE": e["krzywa"], "sigma_n_do_zakresu": k06_9.szum(krA, T, D_S, M_WYG) / Mr["zakres_Pa"]},
           "O9_T_max_masa_ponad_karta": o9(p_run),
           "O10_srednia_A_przed_zerem_Pa": float(np.mean(A["y"][A["t"] <= 0.0])) if np.any(A["t"] <= 0.0) else None}
    res["wynik"] = {"etykiety": list(k08_4p.ETYKIETY), "etykieta_referencji": ETYKIETA_REF, "kp_CAL": pr["kp"], "run_P": pr["run_id"],
                    "metryki_modelu": Mm, "metryki_referencji": Mr, "e": e, "U95_por": Up, "decyzje": dec, "werdykt_strzalu": werdykt,
                    "skladniki_modelu": sk, "skladniki_referencji": ref["skladniki"], "U95_referencji": ref["U95"], "nominal_referencji": ref["nominal"],
                    "X_E": xe, "poziom": lvl,
                    "T09_E3": {"status": "BLOCKED", "przyczyna": "brak serii h2, h3, dt2, dt3 dla E3 (jeden bieg B′)",
                               "warunek_odblokowania": "4 biegi CFD E3 poza budżetem CAL; próg T09 bez zmian"},
                    "M18": {"tabela": w18["tabela"], "liczba_porownan": w18["liczba_porownan"], "polaczone": w18["polaczone"],
                            "hash_freeze": fr["hash_freeze"], "czas_zamrozenia": fr["czas_zamrozenia"], "magazyn_utworzony": t_mag0,
                            "prognoza_ok": spr["ok"], "karta": {"ref_id": kref["ref_id"], "sha256": kref["sha256"], "metryki": kref["metryki"]}},
                    "obserwacje": obs}
    # ---------- kryteria ----------
    po = {rel: sha256_file(ROOT / rel) for rel in sledzone}
    kop = {Path(rel).name: sha256_file(wej / Path(rel).name) == sledzone[rel] for rel in (KARTA_PRE_REL, KARTA_X_REL)}
    sha_spec = {k08_4p.K083D_RES: k08_4p.SHA_WEJSC[k08_4p.K083D_RES], k08_4p.REK_CSV: k08_4p.SHA_WEJSC[k08_4p.REK_CSV],
                k08_4p.ZAM_E3_REL: k08_4p.SHA_WEJSC[k08_4p.ZAM_E3_REL], k08_4p.ZAM_V2_REL: k08_4p.SHA_WEJSC[k08_4p.ZAM_V2_REL], PDF_REL: PDF_SHA,
                KARTA_X_REL: KARTA_X_SHA, ETAP0_K072: ETAP0_SHA}
    if r3d["wejscia"][KARTA_X_REL]["sha256"] != KARTA_X_SHA:
        sha_spec[KARTA_X_REL] = "≠ K08.3d"
    # uzupełnienie etapu O (ostatni wpis uzupelnienie_spec K08.4 przed startem) i manifest E3 v3 (składnik „schemat”) = wpisy rejestru
    wu = _wpisy(praca, "uzupelnienie_spec")
    sha_spec[UZUP_REL] = (wu[-1].get("sha256") if wu and wu[-1].get("plik") == UZUP_REL
                          and dt.datetime.fromisoformat(wu[-1]["czas"]) < dt.datetime.fromisoformat(res["started"]) else "brak wpisu przed startem")
    sha_spec[zg_v3_plik()] = zg_v3_wpis()["sha256"]
    K["K1"] = {"sha_przed": sledzone, "przed_rowne_po": sledzone == po, "kopie_rowne": kop, "zgodne_ze_spec": {r: sledzone[r] == s_ for r, s_ in sha_spec.items()},
               "karta_PRE_wpis": zg["wpis_karty"]["sha256"] == sledzone[KARTA_PRE_REL],
               "status": _status(sledzone == po and all(kop.values()) and all(sledzone[r] == s_ for r, s_ in sha_spec.items())
                                 and zg["wpis_karty"]["sha256"] == sledzone[KARTA_PRE_REL])}
    K["K6"] = {"e": e, "uwaga": "odtworzenie niezależnym kodem: tests/test_k08_4.py", "status": _status(all(np.isfinite(v) and v >= 0 for v in e.values()))}
    K["K7"] = {"X_E": xe["X_E"], "c_lvl": xe["c_lvl"], "E_pub_J": E_pub, "E_pub_spec_J": E_PUB_SPEC,
               "status": _status(abs(E_pub - E_PUB_SPEC) <= 0.005 and all(np.isfinite(v) and v >= 0 for v in xe["X_E"].values()))}
    zg8 = all(sk[q][x] == e072["skladniki_modelu"][q][x] for q in METRYKI for x in ("h", "dt", "strefa"))
    zg8 = zg8 and all(sk[q]["polozenie"] == max(e072["skladniki_modelu"][q]["polozenie"], poz[q]["wartosc"]) for q in METRYKI)
    zg8 = zg8 and all(sk[q]["schemat"] == v3["skladnik_U95_schemat"][q] for q in METRYKI)
    K["K8"] = {"skladniki_modelu": sk, "T09_E3": res["wynik"]["T09_E3"], "status": _status(zg8)}
    okc = all(len(Up[q]["kolejnosc"]) == 11 and len(Up[q]["skladniki"]) == 11 and all(np.isfinite(Up[q]["skladniki"]))
              and min(Up[q]["skladniki"]) >= 0 and np.isfinite(Up[q]["U95"]) and Up[q]["ziarno"] == MC["ziarno"] for q in METRYKI)
    zgw = all(dec[q]["werdykt"] == (ocena.decyzja(*ocena.przedzial(100 * e[q], 100 * Up[q]["U95"]), 100 * LIMIT)[0] if ex["K4"] == "PASS"
                                    else "BLOCKED") for q in METRYKI)
    K["K9"] = {"U95_por": {q: Up[q]["U95"] for q in METRYKI}, "ziarno": MC["ziarno"], "werdykty": {q: dec[q]["werdykt"] for q in METRYKI},
               "werdykt_strzalu": werdykt, "status": _status(okc and zgw)}
    tz = dt.datetime.fromisoformat
    polacz = sorted((r["obs_id"], r["etykieta"], r["metryka"]) for r in rek if r["polaczenie"])
    niezg = [r for r in rek if r.get("kod") == "E_NIEZGODNA_OBSERWACJA"]
    K["K10"] = {"prognoza_ok": spr["ok"], "freeze_przed_magazynem": tz(fr["czas_zamrozenia"]) < tz(t_mag0), "polaczone": polacz,
                "niezgodne_kluczem": len(niezg), "rejestr_wierszy": len((md / "wynik" / "rejestr_porownan.jsonl").read_text(encoding="utf-8").splitlines()),
                "status": _status(spr["ok"] and tz(fr["czas_zamrozenia"]) < tz(t_mag0) and not niezg
                                  and polacz == sorted(("E3", "EXP", q) for q in ("impuls_dp", "nrmse", "pik_dp")))}
    res["_wykres"] = {"U": U, "m": m, "A": A, "B": B, "T": T, "dec": dec, "Mm": Mm, "Mr": Mr, "luki_A": K["K4"]["A"]["luki_s"],
                      "U95_ref_krzywa": ref["U95"]["krzywa"]["U95"]}


def zg_v3_wpis() -> dict:
    wp = [json.loads(x) for x in (ROOT / PRACA_REL).read_text(encoding="utf-8").splitlines() if x.strip()]
    w = [x for x in wp if x.get("zadanie") == k08_4p.ZAM_V3["zadanie"] and x.get("rodzaj") == k08_4p.ZAM_V3["rodzaj"]]
    if len(w) != 1:
        raise K084Error("E_ZAMROZENIE", f"{len(w)} wpisów zamrożenia E3 v3")
    return w[0]


def zg_v3_plik() -> str:
    return zg_v3_wpis()["plik"]


def o9(p_run: Path) -> dict:
    """T_max i udział masy gazu powyżej karty gazu (2000 K) w zapisanych chwilach biegu P (pola T, p i V; ρ = p/(R·T))."""
    from . import oss
    case = p_run / "cfd" / "bieg" / "case"
    try:
        V = oss.read_foam_scalar_field(case / "0" / "V")
        R = float(_json(ROOT / k08_4p.D0_REL)["fluid"]["R_J_kgK"])
        chw = sorted((d for d in case.iterdir() if d.is_dir() and d.name.replace(".", "", 1).isdigit() and float(d.name) > 0),
                     key=lambda d: float(d.name))
        out = []
        for d in chw:
            T = oss.read_foam_scalar_field(d / "T")
            p = oss.read_foam_scalar_field(d / "p")
            mk = p / (R * T) * V
            out.append({"t_s": float(d.name), "T_max_K": float(T.max()), "udzial_masy_T_ponad_2000K": float(mk[T > T_KARTY_GAZU_K].sum() / mk.sum())})
        return {"chwile": out, "T_max_K": max(o["T_max_K"] for o in out) if out else None}
    except Exception as ex:  # obserwacja bez progu
        return {"blad": repr(ex)}


def _plot(out: Path, res: dict, w: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [2.2, 1]})
    # ścieżka A przerwana w lukach ucięcia (bez interpolacji na rysunku; metryki: łamana k06_9 przez lukę — raport K08.4, uwaga recenzenta 1)
    tA, yA = np.asarray(w["A"]["t"], float), np.asarray(w["A"]["y"], float)
    for lo, hi in w["luki_A"]:
        k = int(np.searchsorted(tA, 0.5 * (lo + hi)))
        tA, yA = np.insert(tA, k, np.nan), np.insert(yA, k, np.nan)
        ax[0].axvspan(lo * 1e3, hi * 1e3, color="#f2c14e", alpha=0.25, lw=0)
    u = w["U95_ref_krzywa"] * w["Mr"]["zakres_Pa"]
    ax[0].fill_between(tA * 1e3, (yA - u) / 1e3, (yA + u) / 1e3, color="#9e9e9e", alpha=0.25, lw=0,
                       label=f"pasmo U95 referencji (krzywa): ±{u / 1e3:.1f} kPa")
    ax[0].plot([], [], color="#f2c14e", alpha=0.5, lw=6, label="luka ścieżki A (ślad ucięty ramką rysunku)")
    ax[0].plot(tA * 1e3, yA / 1e3, color="#7f7f7f", lw=1.0, label="ΔPRE pomiar (rys. 2 Tanaki), ścieżka A")
    ax[0].plot(w["B"]["t"] * 1e3, w["B"]["y"] / 1e3, color="#bfbfbf", lw=0.6, ls="--", label="ΔPRE pomiar, ścieżka B")
    ax[0].plot(w["U"] * 1e3, w["m"] / 1e3, color="#1f4e79", lw=1.4, label="predykcja zamrożona (CFD B′, kₚ_CAL z Li E1)")
    ax[0].axvline(w["T"] * 1e3, color="k", lw=0.6, ls=":")
    ax[0].set_xlabel("t [ms] (zero = początek przepływu prądu)")
    ax[0].set_ylabel("Δp czujnika [kPa]")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="upper left")
    ax[0].set_title("K08.4 — sprawdzian E3 (Tanaka): predykcja przed odczytem pomiaru; jawne, bez powiernika", fontsize=9)
    nazwy = {"pik_Pa": "pik", "impuls_Pa_s": "impuls", "krzywa": "NRMSE"}
    kol = {"PASS": "#2e7d32", "FAIL": "#c62828", "BLOCKED": "#ef6c00"}
    for i, q in enumerate(METRYKI):
        d = w["dec"][q]
        ax[1].errorbar([100 * d["e"]], [i], xerr=[[100 * d["e"] - d["e_lo_pp"]], [d["e_hi_pp"] - 100 * d["e"]]], fmt="o",
                       color=kol.get(d["werdykt"], "k"), capsize=4)
        ax[1].annotate(d["werdykt"], (100 * d["e"], i + 0.18), fontsize=8, ha="center")
    ax[1].axvline(100 * LIMIT, color="k", lw=0.8, ls="--", label="limit D02 15%")
    ax[1].set_yticks(range(3), [nazwy[q] for q in METRYKI])
    ax[1].set_xlabel("e ± U95 [%]")
    ax[1].set_ylim(-0.6, 2.6)
    ax[1].legend(fontsize=8)
    ax[1].set_title(f"werdykt strzału: {res['wynik']['werdykt_strzalu']}", fontsize=9)
    fig.text(0.01, 0.01, "Etykiety: " + "; ".join(res["wynik"]["etykiety"]), fontsize=7, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "K08_4.png", dpi=130)
    plt.close(fig)


def run(runs: Path, p_run: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K08.4-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    import scipy
    import matplotlib
    res = {"run_id": run_id, "stage": "K08", "increment": "K08.4 etap O: digitalizacja ΔPRE i ocena predykcji E3 (P11)",
           "etykiety": list(k08_4p.ETYKIETY), "started": t0.isoformat(), "code_sha256": code_hash(),
           "env": env_versions() | {"scipy": scipy.__version__, "pymupdf": fitz.VersionBind, "matplotlib": matplotlib.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL),
                    "uzupelnienie_O": {"file": UZUP_REL, "sha256": sha256_file(ROOT / UZUP_REL)}}, "p_run": str(Path(p_run)),
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k08_4"] + sys.argv[1:]), "kontrole": {}, "blad": None}
    K = res["kontrole"]
    n_solv0 = len(cfd.WYWOLANIA_SOLVERA)
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res, Path(p_run))
        except Exception as e:  # zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_kod"] = getattr(e, "kod", None)
            res["blad_slad"] = traceback.format_exc()[-3000:]
    wyk = res.pop("_wykres", None)
    pl = list(audyt)
    zakazane = [q for q in pl if q.startswith("tests/") or "technical-oracles" in q]
    res["audyt_otwarc"] = {"n": len(pl), "zakazane": zakazane, "pliki": pl, "odczyty_pikseli_O": dict(ODCZYTY_O)}
    try:
        if wyk is not None:
            _plot(out, res, wyk)
    except Exception as e:  # brak obrazu wykrywa K12
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    K["K12"] = {"zakazane_otwarcia": zakazane, "obraz": (out / "K08_4.png").is_file(), "wersje": res["env"],
                "status": _status(not zakazane and (out / "K08_4.png").is_file() and res["blad"] is None)}
    n_solv = len(cfd.WYWOLANIA_SOLVERA) - n_solv0
    kpm = (res.get("wynik") or {}).get("kp_CAL")
    K["K13"] = {"wywolania_solvera": n_solv, "kp_manifestu": kpm, "kp_CAL": K82.KP_CAL, "M16_wywolania": 0,
                "status": _status(n_solv == 0 and kpm == K82.KP_CAL)}
    wymagane = ("K1", "K2", "K3", "K5", "K6", "K7", "K8", "K9", "K10", "K11", "K12", "K13")
    ok = res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wymagane)
    w = res.get("wynik") or {}
    res["odbior"] = {"przebieg_O": _status(ok), "wymagane": list(wymagane), "K4": K.get("K4", {}).get("status"),
                     "T22": (w.get("werdykt_strzalu") if ok else "FAIL (przebieg)"),
                     "T51": _status(ok and all(K.get(x, {}).get("status") == "PASS" for x in ("K1", "K2", "K10", "K11")))}
    res["finished"] = _now()
    _wjson(out / "results.json", res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-run", required=True)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs), Path(a.p_run))
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), "odbior": r["odbior"], "blad": r["blad"], "kontrole": {k: v.get("status") for k, v in r["kontrole"].items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

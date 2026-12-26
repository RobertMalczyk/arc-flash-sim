"""Przebieg K01.7 — T35: kanały Li 2017 E1 (6 kV) i E2 (4,35 kV) z PDF publikacji narzędziem K01.6 (A wektor, B raster), w SI z kartą
pochodzenia M02; kanały pochodne „przyrost” z rys. 11 (odjęta baza sprzed łuku); kontrole: zegar U–I rys. 9 (C2), powtórzenie rys. 14
a 11b (C3), wartość cytowana 18,37 kPa (C4); składniki U95 „digitalizacja” (C6).

Uruchomienie:  python -X utf8 -m arcflash.k01_7 [--runs runs]
Kryteria: raporty/K01_7_specyfikacja.md. Karty rysunków: zrodla/karty_rysunkow/LI2017/ (zarejestrowane przed ekstrakcją).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import traceback
from pathlib import Path

import fitz
import numpy as np

from . import dataset
from . import digit_karta as DK
from . import digit_wspolne as W
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

KARTY_DIR = ROOT / "zrodla/karty_rysunkow/LI2017"
KARTY = ("LI-9b", "LI-9c", "LI-11a", "LI-11b", "LI-13", "LI-14")
PDF_REL = "inputs/energies-10-00294.pdf"
SPEC_REL = "raporty/K01_7_specyfikacja.md"
PROG_AB_PP = 0.5
KARTA_REJESTRU = "LI2017"
CHARAKTER = "pomiar (digitalizacja rysunku publikacji Li 2017)"
POCHODNE = {"LI-E2-p11a": ("LI-E2-dp11a", "LI-11a"), "LI-E1-p11b": ("LI-E1-dp11b", "LI-11b")}
ZEGAR = (("LI-9b", "LI-E2-i", "LI-E2-u"), ("LI-9c", "LI-E1-i", "LI-E1-u"))
ZEGAR_T_MIN_S, ZEGAR_I_MIN_A, ZEGAR_TOL_S, ZEGAR_N_MIN = 1e-3, 500.0, 1e-3, 4
BAZA_OD_S, BAZA_PRZED_S = 5e-3, 10e-3
OKNO_S, N_OKIEN, T0_ZAKRES_S, T0_KROK_S, N_MIN_OKIEN = 5e-3, 12, 10e-3, 5e-5, 8
C4_OKNO_S, C4_CYTAT_PA, C4_TOL = (55e-3, 60e-3), 18.37e3, 0.10
CYTATY = {
    "strzaly": {"strona": 10, "tekst": "charging voltages are 4.35 and 6 kV (g = 10 cm)"},
    "czujnik": {"strona": 8, "tekst": "Omega PX409-100G-5 V"},
    "c4": {"strona": 13, "tekst": "the average pressure rise obtained by measurement and calculation are about 18.37 and 17.89 kPa"},
}

_AKT: list[list[str]] = []
_HOOK = [False]


def _hook(ev: str, args) -> None:
    if _AKT and ev == "open":
        try:
            _AKT[-1].append(os.path.abspath(str(args[0])))
        except Exception:
            pass


def csv(p: Path):
    d = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
    return d[:, 0], d[:, 1]


def plik(out: Path, s: str) -> Path:
    return out / s[len("<przebieg>/"):] if s.startswith("<przebieg>/") else ROOT / s


def srednia(t, y, a: float, b: float) -> float:
    """Średnia całkowa łamanej na [a, b] (odcinki pionowe bez wagi)."""
    t0, t1, y0, y1 = t[:-1], t[1:], y[:-1], y[1:]
    m = t1 > t0
    t0, t1, y0, y1 = t0[m], t1[m], y0[m], y1[m]
    lo, hi = np.maximum(t0, a), np.minimum(t1, b)
    k = hi > lo
    t0, t1, y0, y1, lo, hi = t0[k], t1[k], y0[k], y1[k], lo[k], hi[k]
    ylo = y0 + (y1 - y0) * (lo - t0) / (t1 - t0)
    yhi = y0 + (y1 - y0) * (hi - t0) / (t1 - t0)
    return float(np.sum(0.5 * (ylo + yhi) * (hi - lo)) / (b - a))


def przecina(a: float, b: float, przedzialy) -> bool:
    return any(p0 <= b and p1 >= a for p0, p1, *_ in przedzialy)


def baza_i_ts(v: dict, karta: dict, opis: dict, out: Path) -> dict:
    """t_s z lewej krawędzi prostokąta adnotacji (kalibracja A osi x) i baza = średnia A na [5 ms; t_s − 10 ms]."""
    kx = opis["A"]["kalibracja"]["x"]
    t_s = (kx["a"] + kx["b"] * karta["adnotacja_luku"]["x_lewa_pt"]) * v["jednostki_SI"]["mnoznik_t"]
    tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    okno = (BAZA_OD_S, t_s - BAZA_PRZED_S)
    if przecina(*okno, v["przedzialy_uciete"]["A"] + v["przedzialy_uciete"]["B"]):
        raise ValueError(f"{v['kanal_id']}: okno bazy przecina przedział ucięcia")
    return {"t_s_s": t_s, "okno_bazy_s": list(okno), "baza_SI": srednia(tA, yA, *okno)}


def kanal_pochodny(v: dict, nowy: str, baza: dict, out: Path, kat: Path) -> dict:
    """Kanał 'przyrost' = surowy − baza (A i B), z pochodzeniem i typem."""
    pliki = {}
    for m in ("A", "B"):
        t, y = csv(plik(out, v["pliki"][m]["plik"]))
        f = kat / f"{nowy}_{m}.csv"
        nag = v["pliki"][m]["naglowek"]
        pliki[m] = {"plik": DK.wzgl(f, out, ROOT), "sha256": W.zapisz_csv(f, nag, t, y - baza["baza_SI"]), "naglowek": nag}
    rej = dict(v["rejestr"], kanal_id=nowy, typ_cisnienia="przyrost")
    return {"kanal_id": nowy, "status": "przyjety", "kody": list(v["kody"]), "pochodny_z": v["kanal_id"], "operacja": "kanał surowy − baza sprzed łuku (A i B)",
            **baza, "typ_cisnienia": "przyrost", "wielkosc": v["wielkosc"], "strzal": v.get("strzal"), "podpis": v.get("podpis"),
            "pdf": v["pdf"], "sha256_pdf": v["sha256_pdf"], "przedzialy_uciete": v["przedzialy_uciete"], "pliki": pliki, "rejestr": rej}


def przejscia(t, y, przedzialy=()):
    """Czasy zmian znaku łamanej (interpolacja liniowa); pary wierzchołków po obu stronach przedziału ucięcia pomijane."""
    out = []
    for i in range(len(t) - 1):
        if y[i] == 0 or np.sign(y[i]) == np.sign(y[i + 1]) or y[i + 1] == 0:
            continue
        if any(t[i] <= p1 and t[i + 1] >= p0 for p0, p1, *_ in przedzialy):
            continue
        out.append(float(t[i] + (t[i + 1] - t[i]) * (0 - y[i]) / (y[i + 1] - y[i])))
    return out


def zegar(vi: dict, vu: dict, out: Path) -> dict:
    """C2: zera prądu (≥ 1 ms, półfala przed zerem z |i| > 0,5 kA) i najbliższe przejście napięcia przez 0 V."""
    ti, yi = csv(plik(out, vi["pliki"]["A"]["plik"]))
    tu, yu = csv(plik(out, vu["pliki"]["A"]["plik"]))
    zi = [z for z in przejscia(ti, yi) if z >= ZEGAR_T_MIN_S]
    zu = przejscia(tu, yu, vu["przedzialy_uciete"]["A"])
    pary, pop = [], ZEGAR_T_MIN_S
    for z in zi:
        m = (ti >= pop) & (ti <= z)
        if m.any() and np.abs(yi[m]).max() > ZEGAR_I_MIN_A:
            dz = min(zu, key=lambda u: abs(u - z)) if zu else None
            pary.append({"t_zero_i_s": z, "t_zero_u_s": dz, "dt_s": (dz - z) if dz is not None else None})
        pop = z
    ok = len(pary) >= ZEGAR_N_MIN and all(p["dt_s"] is not None and abs(p["dt_s"]) <= ZEGAR_TOL_S for p in pary)
    return {"pary": pary, "n_zer_pradu": len(pary), "max_abs_dt_s": max((abs(p["dt_s"]) for p in pary if p["dt_s"] is not None), default=None),
            "kryterium": f"≥ {ZEGAR_N_MIN} zera prądu i |Δt| ≤ {ZEGAR_TOL_S * 1e3:g} ms", "status": "PASS" if ok else "FAIL"}


def _u2(tA, yA, tB, yB, a, b, q, przes=0.0) -> tuple[float, float, float]:
    """(średnia A − przes, u², n) okna [a, b]: u² = (śr. A − śr. B)² + s²/n."""
    mA, mB = srednia(tA, yA, a, b), srednia(tB, yB, a, b)
    w = (tA >= a) & (tA <= b)
    s = float(np.std(yA[w])) if w.sum() > 1 else 0.0
    n = (b - a) / q if q else float(len(np.unique(tA[w])))
    return mA - przes, (mA - mB) ** 2 + s * s / max(n, 1.0), n


def powtorzenie(v14: dict, v11: dict, baza: dict, out: Path) -> dict:
    """C3: okna 5 ms rys. 14 a 11b po odjęciu bazy; t₀ = argmin Σz² na siatce 0,05 ms w [t_s ± 10 ms]; okna przez przedziały pomijane."""
    from scipy.stats import chi2
    tA14, yA14 = csv(plik(out, v14["pliki"]["A"]["plik"]))
    tB14, yB14 = csv(plik(out, v14["pliki"]["B"]["plik"]))
    tA11, yA11 = csv(plik(out, v11["pliki"]["A"]["plik"]))
    tB11, yB11 = csv(plik(out, v11["pliki"]["B"]["plik"]))
    q14, q11 = v14["kwant"]["x"]["q_SI"], v11["kwant"]["x"]["q_SI"]
    p14 = v14["przedzialy_uciete"]["A"] + v14["przedzialy_uciete"]["B"]
    p11 = v11["przedzialy_uciete"]["A"] + v11["przedzialy_uciete"]["B"]
    b11 = baza["baza_SI"]
    okna = [(k * OKNO_S, (k + 1) * OKNO_S) for k in range(N_OKIEN)]
    w14 = {k: _u2(tA14, yA14, tB14, yB14, a, b, q14) for k, (a, b) in enumerate(okna) if not przecina(a, b, p14)}

    def ocena(t0):
        wyn = []
        for k, (a, b) in enumerate(okna):
            if k not in w14 or przecina(t0 + a, t0 + b, p11):
                continue
            m11, u11, n11 = _u2(tA11, yA11, tB11, yB11, t0 + a, t0 + b, q11, b11)
            m14, u14, n14 = w14[k]
            d = m14 - m11
            wyn.append({"okno_s": [a, b], "m14_SI": m14, "m11_SI": m11, "d_SI": d, "u14_SI": u14 ** 0.5, "u11_SI": u11 ** 0.5,
                        "n14": n14, "n11": n11, "z": d / (u14 + u11) ** 0.5})
        return wyn
    siatka = baza["t_s_s"] + np.arange(-round(T0_ZAKRES_S / T0_KROK_S), round(T0_ZAKRES_S / T0_KROK_S) + 1) * T0_KROK_S
    sumy = []
    for t0 in siatka:
        w = ocena(float(t0))
        sumy.append(sum(x["z"] ** 2 for x in w) if len(w) >= N_MIN_OKIEN else np.inf)
    i = int(np.argmin(sumy))
    t0 = float(siatka[i])
    w = ocena(t0)
    n = len(w)
    s = float(sum(x["z"] ** 2 for x in w))
    prog = float(chi2.ppf(0.95, n - 1)) if n >= 2 else None
    if n < N_MIN_OKIEN or not np.isfinite(sumy[i]):
        st, pow_ = "BLOCKED", f"za mało okien ({n} < {N_MIN_OKIEN})"
    elif i in (0, len(siatka) - 1):
        st, pow_ = "BLOCKED", "optimum t₀ na brzegu przedziału przeszukiwania (wyrównanie nieustalone)"
    else:
        st, pow_ = ("PASS" if s <= prog else "FAIL"), ""
    return {"t_s_s": baza["t_s_s"], "t0_s": t0, "t0_minus_ts_s": t0 - baza["t_s_s"], "baza_11b_SI": b11, "n_okien": n, "suma_z2": s,
            "prog_chi2_095": prog, "max_abs_d_SI": max(abs(x["d_SI"]) for x in w) if w else None, "okna": w, "status": st, "powod": pow_}


def wartosc_cytowana(v14: dict, out: Path, v11: dict | None = None, c3: dict | None = None) -> dict:
    """C4: średnia A rys. 14 na [55; 60] ms wobec 18,37 kPa; diagnostyka (bez kryterium): ta sama średnia z 11b po wyrównaniu t₀ z C3."""
    tA, yA = csv(plik(out, v14["pliki"]["A"]["plik"]))
    m = srednia(tA, yA, *C4_OKNO_S)
    e = (m - C4_CYTAT_PA) / C4_CYTAT_PA
    wyn = {"okno_s": list(C4_OKNO_S), "srednia_SI": m, "cytat_SI": C4_CYTAT_PA, "blad_wzgl": e, "tolerancja_wzgl": C4_TOL,
           "status": "PASS" if abs(e) <= C4_TOL else "FAIL", "cytat": CYTATY["c4"]}
    if v11 is not None and c3 and c3.get("t0_s") is not None:
        t11, y11 = csv(plik(out, v11["pliki"]["A"]["plik"]))
        m11 = srednia(t11, y11, c3["t0_s"] + C4_OKNO_S[0], c3["t0_s"] + C4_OKNO_S[1]) - c3["baza_11b_SI"]
        wyn["diagnostyka_11b"] = {"srednia_SI": m11, "blad_wzgl": (m11 - C4_CYTAT_PA) / C4_CYTAT_PA, "t0_s": c3["t0_s"]}
    return wyn


def _liczba(x):
    return None if x is None or not np.isfinite(x) else x


def skladniki(v: dict, opis: dict) -> dict:
    """Składniki U95 'digitalizacja'; miara niezdefiniowana narzędziem K01.6 (A niemonotoniczne w t) = null z powodem."""
    rz, ro = v["rozrzut_AB"], v["rozrzut_okna"]
    ab = {k: _liczba(rz[k]) for k in ("max_pp", "p95_pp", "max_abs_dy_SI")}
    if ab["max_abs_dy_SI"] is None:
        ab["powod_braku"] = "max |Δy| przy stałym t niezdefiniowane: ścieżka A niemonotoniczna w t (narzędzie K01.6)"
    ab["max_pp_razy_rozpietosc_y_SI"] = rz["max_pp"] / 100 * v["rozpietosc_SI"]["y"]
    okn = {k: ro[k] for k in ("szer_okna_s", "n_okien", "max_abs_SI", "p95_abs_SI", "max_pp", "p95_pp")}
    if ro.get("uwaga"):
        okn["powod_braku"] = ro["uwaga"]
    return {"rozrzut_AB": ab, "rozrzut_okienkowy": okn,
            "reszta_kalibracji_pp": {m: {o: v["kalibracja"][m][o]["reszta_max_pp"] for o in ("x", v["os"])} for m in ("A", "B")},
            "kwant_SI": {o: v["kwant"][o]["q_SI"] for o in ("x", "y")}, "przedzialy_uciete": v["przedzialy_uciete"]}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K01.7-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = [ROOT / PDF_REL] + [KARTY_DIR / f"{k}.json" for k in KARTY]
    env = env_versions() | {"pymupdf": fitz.VersionBind, "mupdf": fitz.VersionFitz}
    import scipy
    env["scipy"] = scipy.__version__
    res = {"run_id": run_id, "stage": "K01", "increment": "K01.7 T35: kanały Li E1/E2 z PDF publikacji", "rodzaj": "digitalizacja jawnej publikacji",
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env, "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k01_7"] + sys.argv[1:])}
    if not _HOOK[0]:
        sys.addaudithook(_hook)
        _HOOK[0] = True
    log: list[str] = []
    _AKT.append(log)
    kat = out / "kanaly"
    kat.mkdir()
    karty, rysunki, kanaly, kontrole = {}, {}, {}, {}
    try:
        tresc = {}
        for k in KARTY:
            p = KARTY_DIR / f"{k}.json"
            try:
                karta = W.wczytaj_karte(p, ROOT)
                tresc[k] = karta
                karty[k] = DK.wzgl(p, out, ROOT)
                w = DK.karta_wynik(karta, out, kat, ROOT, KARTA_REJESTRU, CHARAKTER, PROG_AB_PP)
                rysunki[k] = w["opis"]
                for kid, v in w["kanaly"].items():
                    v.update(strzal=karta["strzal"], podpis={"strona": karta["strona"], "tekst": karta["podpis"]},
                             cytaty={"strzaly": CYTATY["strzaly"], **({"czujnik": CYTATY["czujnik"]} if v.get("wielkosc") == "cisnienie" or
                                                                     karta["osie"].get("lewa", {}).get("wielkosc") == "cisnienie" else {})})
                    if "rejestr" in v:
                        v["rejestr"]["strzal"] = karta["strzal"]["strzal"]
                kanaly.update(w["kanaly"])
            except Exception as e:  # błąd jednej karty nie wywraca przebiegu — brak kanałów wykrywają testy
                rysunki[k] = {"blad": repr(e), "slad": traceback.format_exc()[-1500:]}
        for surowy, (nowy, kk) in POCHODNE.items():
            v = kanaly.get(surowy)
            if v and v["status"] == "przyjety":
                try:
                    b = baza_i_ts(v, tresc[kk], rysunki[kk], out)
                    kanaly[nowy] = kanal_pochodny(v, nowy, b, out, kat)
                except Exception as e:
                    kontrole[f"pochodny {nowy}"] = {"status": "FAIL", "blad": repr(e)}
        for kk, ki, ku in ZEGAR:
            if all(kanaly.get(x, {}).get("status") == "przyjety" for x in (ki, ku)):
                kontrole[f"C2 {kk}"] = zegar(kanaly[ki], kanaly[ku], out)
            else:
                kontrole[f"C2 {kk}"] = {"status": "BLOCKED", "powod": "kanał U lub I nieprzyjęty"}
        if all(kanaly.get(x, {}).get("status") == "przyjety" for x in ("LI-E1-dp14", "LI-E1-dp11b")):
            v11 = kanaly["LI-E1-dp11b"]
            kontrole["C3"] = powtorzenie(kanaly["LI-E1-dp14"], kanaly["LI-E1-p11b"],
                                         {"t_s_s": v11["t_s_s"], "baza_SI": v11["baza_SI"]}, out)
            kontrole["C4"] = wartosc_cytowana(kanaly["LI-E1-dp14"], out, kanaly["LI-E1-p11b"], kontrole["C3"])
        else:
            kontrole["C3"] = kontrole["C4"] = {"status": "BLOCKED", "powod": "kanał 14 lub 11b nieprzyjęty"}
    finally:
        _AKT.remove(log)
    surowe = [k for k, v in kanaly.items() if "pochodny_z" not in v]
    przyjete = [k for k, v in kanaly.items() if v["status"] == "przyjety"]
    kw = [{"kanal_id": k, "karta": v["karta"], "kody": v["kody"], "kody_A": v["kody_A"], "kody_B": v["kody_B"], "rozrzut_AB": v.get("rozrzut_AB"),
           "opis": "; ".join(x for x in (v["opis_A"], v["opis_B"], v.get("opis_AB")) if x) or "kody karty: " + ",".join(v["kody_karty"])}
          for k, v in kanaly.items() if v["status"] != "przyjety"]
    DK.zapisz_json(out / "karty_pochodzenia.json", [kanaly[k] for k in przyjete])
    DK.zapisz_json(out / "kwarantanna.json", kw)
    rejestr = dataset.build_registry([kanaly[k]["rejestr"] for k in przyjete], {KARTA_REJESTRU: {"kanaly": przyjete}}, ROOT)
    DK.zapisz_json(out / "rejestr.json", rejestr)
    skl = {k: skladniki(kanaly[k], rysunki.get(kanaly[k]["karta"], {})) for k in surowe if k in przyjete}
    c3 = kontrole.get("C3", {})
    for k in ("LI-E1-p11b", "LI-E1-dp14"):
        if k in skl and "okna" in c3:
            skl[k]["C3_powtorzenie_14_11b"] = {"status": c3["status"], "suma_z2": c3["suma_z2"], "prog_chi2_095": c3["prog_chi2_095"],
                                               "max_abs_d_SI": c3["max_abs_d_SI"], "t0_minus_ts_s": c3["t0_minus_ts_s"],
                                               "okna": [{z: x[z] for z in ("okno_s", "d_SI", "u14_SI", "u11_SI", "z")} for x in c3["okna"]]}
    DK.zapisz_json(out / "skladniki_U95.json", skl)
    kontrole["C1"] = {"n_kanalow": len(surowe), "n_przyjetych": sum(1 for k in surowe if k in przyjete),
                      "status": "PASS" if len(surowe) == 8 and all(k in przyjete for k in surowe) else "FAIL"}
    st = [c["status"] for c in kontrole.values()]
    res.update({"karty": karty, "rysunki": rysunki, "kanaly": kanaly, "przyjete": przyjete, "kwarantanna": [x["kanal_id"] for x in kw],
                "kontrole": kontrole,
                "status_kontroli_przebiegu": "FAIL" if "FAIL" in st else "BLOCKED" if "BLOCKED" in st else "PASS",
                "status_kontroli_uwaga": "kontrole liczone przebiegiem (C1–C4); C5–C7 i regresję ocenia tests/test_k01_7.py i odbiór",
                "rejestr": {z: rejestr[z] for z in ("n_kanalow", "n_przyjetych", "n_kwarantanna", "udzial_z_pochodzeniem", "udzial_cisnienia_z_typem")},
                "progi_pp": {"A": 0.02, "B": 0.5, "AB": PROG_AB_PP},
                "audyt_otwarc": {"pliki": sorted({DK.wzgl(p, out, ROOT) for p in log}),
                                 "pod_tests": sorted({DK.wzgl(p, out, ROOT) for p in log if Path(p).is_relative_to(ROOT / "tests")})}})
    res["wejscia_sha256_po"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej}
    res["zakres"] = ("Digitalizacja jawnej publikacji Li 2017 (E1 6 kV, E2 4,35 kV; g = 10 cm): przebiegi zmierzone przez autorów, odczytane z rysunków. "
                     "Niepewność digitalizacji = składniki w skladniki_U95.json; progi techniczne (nie D02). Energia ∫U·I → P4.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    DK.zapisz_json(out / "results.json", res)
    try:
        _plot(out, res)
    except Exception as e:  # obraz nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


KOL_A, KOL_B = "#111111", "#ff8c00"


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 2, figsize=(16, 17))
    for ax, k in zip(axs.ravel(), KARTY):
        karta = json.loads((KARTY_DIR / f"{k}.json").read_text(encoding="utf-8"))
        doc, pg = DK.strona(karta, ROOT)
        x0, y0, x1, y1 = karta["obszar_pt"]
        pix = pg.get_pixmap(dpi=200, clip=fitz.Rect(x0, y0, x1, y1), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
        doc.close()
        ax.imshow(img, extent=(x0, x1, y1, y0), alpha=0.4)
        r = res["rysunki"].get(k, {})
        linie = []
        for c in karta["krzywe"]:
            v = res["kanaly"].get(c["kanal_id"])
            if v is None or "blad" in r:
                linie.append(f"{c['kanal_id']}: BŁĄD karty")
                continue
            if v["status"] != "przyjety":
                linie.append(f"{c['kanal_id']}: KWARANTANNA {'+'.join(v['kody'])}")
                continue
            for m, kol, ms in (("A", KOL_A, 1.0), ("B", KOL_B, 0.4)):
                d = np.loadtxt(out / v["pliki"][m]["plik"].replace("<przebieg>/", ""), delimiter=",", skiprows=1, ndmin=2)
                kx, ky = r[m]["kalibracja"]["x"], r[m]["kalibracja"][c["os"]]
                fx, fy = v["jednostki_SI"]["mnoznik_t"], v["jednostki_SI"]["mnoznik_y"]
                px = (d[:, 0] / fx - kx["a"]) / kx["b"]
                py = (d[:, 1] / fy - ky["a"]) / ky["b"]
                if m == "B":
                    (ox, oy), s = r["B"]["poczatek_px"], r["B"]["skala_px_na_pt"]
                    px, py = (ox + px) / s, (oy + py) / s
                ax.plot(px, py, "o", ms=ms, color=kol, mew=0)
                for t0_, t1_, _ in v["przedzialy_uciete"][m]:
                    xa, xb = ((t0_ / fx - kx["a"]) / kx["b"], (t1_ / fx - kx["a"]) / kx["b"])
                    if m == "B":
                        xa, xb = (ox + xa) / s, (ox + xb) / s
                    ax.axvspan(xa, xb, color="red" if m == "A" else "orange", alpha=0.25)
            linie.append(f"{c['kanal_id']}: A {v['n_A']} / B {v['n_B']} pkt, A–B max {v['rozrzut_AB']['max_pp']:.3f}%, ucięcia A {len(v['przedzialy_uciete']['A'])}")
        ax.set(xlim=(x0, x1), ylim=(y1, y0), title=f"{karta['rysunek']} ({karta['strzal']['strzal']} {karta['strzal']['napiecie_ladowania_kV']} kV): "
                                                     f"A czarne, B pomarańczowe ({karta['dpi_raster']} dpi)")
        ax.text(0.01, 0.01, "\n".join(linie), transform=ax.transAxes, fontsize=8, family="monospace", va="bottom",
                bbox={"fc": "white", "ec": "0.6", "alpha": 0.9})
    k = res["kontrole"]
    fig.suptitle(f"K01.7 (T35): kanały Li E1/E2 — {res['run_id']}\nC1 {k['C1']['status']}, C2 9b {k['C2 LI-9b']['status']}, "
                 f"C2 9c {k['C2 LI-9c']['status']}, C3 {k['C3']['status']}, C4 {k['C4']['status']}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "K01_7_nakladka.png", dpi=80)
    plt.close(fig)
    c3 = k["C3"]
    if "okna" not in c3:
        return
    v14, v11 = res["kanaly"]["LI-E1-dp14"], res["kanaly"]["LI-E1-p11b"]
    t14, y14 = csv(plik(out, v14["pliki"]["A"]["plik"]))
    t11, y11 = csv(plik(out, v11["pliki"]["A"]["plik"]))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": (2, 1)})
    a1.plot(t14 * 1e3, y14 / 1e3, lw=0.5, color="tab:blue", label="rys. 14 'Measured' (A)")
    a1.plot((t11 - c3["t0_s"]) * 1e3, (y11 - c3["baza_11b_SI"]) / 1e3, lw=0.8, color="tab:orange",
            label=f"rys. 11b − baza {c3['baza_11b_SI'] / 1e3:.2f} kPa, t − t₀ (t₀ = {c3['t0_s'] * 1e3:.2f} ms)")
    sr = [0.5 * (x["okno_s"][0] + x["okno_s"][1]) * 1e3 for x in c3["okna"]]
    a1.errorbar(sr, [x["m14_SI"] / 1e3 for x in c3["okna"]], [x["u14_SI"] / 1e3 for x in c3["okna"]], fmt="s", color="navy", ms=4, label="średnia okna 14 ± u")
    a1.errorbar(sr, [x["m11_SI"] / 1e3 for x in c3["okna"]], [x["u11_SI"] / 1e3 for x in c3["okna"]], fmt="o", color="darkred", ms=4, label="średnia okna 11b ± u")
    a1.axhline(C4_CYTAT_PA / 1e3, color="0.5", ls=":", lw=0.8)
    a1.set(xlim=(-5, 62), ylabel="przyrost ciśnienia [kPa]", title=f"C3 {c3['status']}: Σz² = {c3['suma_z2']:.2f}, próg χ²₀,₉₅({c3['n_okien'] - 1}) = {c3['prog_chi2_095']:.3f}")
    a1.legend(fontsize=8, loc="lower right")
    a2.bar(sr, [x["z"] for x in c3["okna"]], width=4, color="0.4")
    a2.axhline(0, color="k", lw=0.5)
    a2.set(xlabel="czas od początku łuku (oś rys. 14) [ms]", ylabel="zₖ")
    fig.tight_layout()
    fig.savefig(out / "K01_7_C3.png", dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()

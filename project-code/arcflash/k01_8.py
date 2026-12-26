"""Przebieg K01.8 — T35: krzywa „Calculated” rys. 14 Li 2017 (symulacja autorów, D-DIGIT v3) narzędziem K01.6 (A wektor, B raster),
w SI z kartą M02; kontrole: wartość cytowana 17,89 kPa (C2), różnica Calculated − Measured w oknach 5 ms (C3, diagnostyka).

Uruchomienie:  python -X utf8 -m arcflash.k01_8 [--runs runs] [--k017 runs/K01.7-20261211T080952-2edb5ae8]
Kryteria: raporty/K01_8_specyfikacja.md. Karta: zrodla/karty_rysunkow/LI2017/LI-14c.json (zarejestrowana przed ekstrakcją).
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
from .k01_7 import csv, plik, skladniki
from .manifest import sha256_file

KARTA_REL = "zrodla/karty_rysunkow/LI2017/LI-14c.json"
PDF_REL = "inputs/energies-10-00294.pdf"
SPEC_REL = "raporty/K01_8_specyfikacja.md"
K017_DOMYSLNY = "runs/K01.7-20261211T080952-2edb5ae8"
KANAL, KANAL_POMIAR = "LI-E1-dp14-calc", "LI-E1-dp14"
PROG_AB_PP = 0.5
KARTA_REJESTRU = "LI2017"
CHARAKTER = "symulacja (model autorów Li 2017, digitalizacja rysunku publikacji)"
C2_OKNO_S, C2_CYTAT_PA, C2_TOL = (55e-3, 60e-3), 17.89e3, 0.10
OKNO_S, N_OKIEN = 5e-3, 12
CYTATY = {
    "strzaly": {"strona": 10, "tekst": "charging voltages are 4.35 and 6 kV (g = 10 cm)"},
    "czujnik": {"strona": 8, "tekst": "Omega PX409-100G-5 V"},
    "c2": {"strona": 13, "tekst": "the average pressure rise obtained by measurement and calculation are about 18.37 and 17.89 kPa"},
}

_AKT: list[list[str]] = []
_HOOK = [False]


def _hook(ev: str, args) -> None:
    if _AKT and ev == "open":
        try:
            _AKT[-1].append(os.path.abspath(str(args[0])))
        except Exception:
            pass


def srednia(t, y, a: float, b: float) -> float:
    """Średnia łamanej na [a, b] ważona pokryciem: Σ pól trapezów odcinków o rosnącym t / Σ ich szerokości (spec. K01.8 C2,
    uzupełnienie: ścieżka cofająca się w t nie liczy przedziału podwójnie; dla ścieżki monotonicznej bez przerw = średnia całkowa K01.7)."""
    t0, t1, y0, y1 = t[:-1], t[1:], y[:-1], y[1:]
    m = t1 > t0
    t0, t1, y0, y1 = t0[m], t1[m], y0[m], y1[m]
    lo, hi = np.maximum(t0, a), np.minimum(t1, b)
    k = hi > lo
    t0, t1, y0, y1, lo, hi = t0[k], t1[k], y0[k], y1[k], lo[k], hi[k]
    ylo = y0 + (y1 - y0) * (lo - t0) / (t1 - t0)
    yhi = y0 + (y1 - y0) * (hi - t0) / (t1 - t0)
    return float(np.sum(0.5 * (ylo + yhi) * (hi - lo)) / np.sum(hi - lo))


def wartosc_cytowana(v: dict, out: Path) -> dict:
    tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    m = srednia(tA, yA, *C2_OKNO_S)
    e = (m - C2_CYTAT_PA) / C2_CYTAT_PA
    return {"okno_s": list(C2_OKNO_S), "srednia_SI": m, "cytat_SI": C2_CYTAT_PA, "blad_wzgl": e, "tolerancja_wzgl": C2_TOL,
            "status": "PASS" if abs(e) <= C2_TOL else "FAIL", "cytat": CYTATY["c2"]}


def roznica_z_pomiarem(v: dict, out: Path, p_pom: Path) -> dict:
    """C3 (diagnostyka): dₖ = średnia całkowa A Calculated − średnia całkowa A Measured w oknach 5 ms na [0; 60] ms."""
    tc, yc = csv(plik(out, v["pliki"]["A"]["plik"]))
    tm, ym = csv(p_pom)
    okna = []
    for k in range(N_OKIEN):
        a, b = k * OKNO_S, (k + 1) * OKNO_S
        mc, mm = srednia(tc, yc, a, b), srednia(tm, ym, a, b)
        okna.append({"okno_s": [a, b], "calc_SI": mc, "pomiar_SI": mm, "d_SI": mc - mm})
    d = [x["d_SI"] for x in okna]
    return {"okna": okna, "max_abs_d_SI": float(max(abs(x) for x in d)), "srednia_d_SI": float(np.mean(d)), "status": "DIAGNOSTYKA",
            "pomiar": {"kanal": KANAL_POMIAR, "plik": p_pom.relative_to(ROOT).as_posix(), "sha256": sha256_file(p_pom)}}


def run(runs: Path, k017: str = K017_DOMYSLNY, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K01.8-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    p_pom = ROOT / k017 / "kanaly" / f"{KANAL_POMIAR}_A.csv"
    wej = [ROOT / PDF_REL, ROOT / KARTA_REL, p_pom]
    env = env_versions() | {"pymupdf": fitz.VersionBind, "mupdf": fitz.VersionFitz}
    import scipy
    env["scipy"] = scipy.__version__
    res = {"run_id": run_id, "stage": "K01", "increment": "K01.8 T35: krzywa 'Calculated' rys. 14 Li (symulacja autorów)",
           "rodzaj": "digitalizacja jawnej publikacji (wynik modelu autorów, NUM)", "started": t0.isoformat(), "code_sha256": code_hash(),
           "env": env, "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k01_8"] + sys.argv[1:])}
    if not _HOOK[0]:
        sys.addaudithook(_hook)
        _HOOK[0] = True
    log: list[str] = []
    _AKT.append(log)
    kat = out / "kanaly"
    kat.mkdir()
    kanaly, kontrole, opis = {}, {}, {}
    try:
        try:
            karta = W.wczytaj_karte(ROOT / KARTA_REL, ROOT)
            w = DK.karta_wynik(karta, out, kat, ROOT, KARTA_REJESTRU, CHARAKTER, PROG_AB_PP)
            opis = w["opis"]
            for kid, v in w["kanaly"].items():
                v.update(strzal=karta["strzal"], podpis={"strona": karta["strona"], "tekst": karta["podpis"]},
                         cytaty={"strzaly": CYTATY["strzaly"], "czujnik": CYTATY["czujnik"], "c2": CYTATY["c2"]}, charakter=CHARAKTER)
                if "rejestr" in v:
                    v["rejestr"]["strzal"] = karta["strzal"]["strzal"]
            kanaly.update(w["kanaly"])
        except Exception as e:  # błąd karty nie wywraca przebiegu — brak kanału wykrywają testy
            opis = {"blad": repr(e), "slad": traceback.format_exc()[-1500:]}
        v = kanaly.get(KANAL)
        if v and v["status"] == "przyjety":
            kontrole["C2"] = wartosc_cytowana(v, out)
            kontrole["C3"] = roznica_z_pomiarem(v, out, p_pom)
        else:
            kontrole["C2"] = {"status": "BLOCKED", "powod": "kanał nieprzyjęty"}
            kontrole["C3"] = {"status": "BLOCKED", "powod": "kanał nieprzyjęty"}
    finally:
        _AKT.remove(log)
    przyjete = [k for k, v in kanaly.items() if v["status"] == "przyjety"]
    kw = [{"kanal_id": k, "karta": v["karta"], "kody": v["kody"], "opis": "; ".join(x for x in (v["opis_A"], v["opis_B"], v.get("opis_AB")) if x)}
          for k, v in kanaly.items() if v["status"] != "przyjety"]
    DK.zapisz_json(out / "karty_pochodzenia.json", [kanaly[k] for k in przyjete])
    DK.zapisz_json(out / "kwarantanna.json", kw)
    rejestr = dataset.build_registry([kanaly[k]["rejestr"] for k in przyjete], {KARTA_REJESTRU: {"kanaly": przyjete}}, ROOT)
    DK.zapisz_json(out / "rejestr.json", rejestr)
    DK.zapisz_json(out / "skladniki_U95.json", {k: skladniki(kanaly[k], opis) for k in przyjete})
    kontrole["C1"] = {"n_kanalow": len(kanaly), "n_przyjetych": len(przyjete),
                      "status": "PASS" if KANAL in przyjete and len(kanaly) == 1 else "FAIL"}
    st = [c["status"] for c in kontrole.values() if c["status"] != "DIAGNOSTYKA"]
    res.update({"karty": {"LI-14c": DK.wzgl(ROOT / KARTA_REL, out, ROOT)}, "rysunki": {"LI-14c": opis}, "kanaly": kanaly,
                "przyjete": przyjete, "kwarantanna": [x["kanal_id"] for x in kw], "kontrole": kontrole,
                "status_kontroli_przebiegu": "FAIL" if "FAIL" in st else "BLOCKED" if "BLOCKED" in st else "PASS",
                "rejestr": {z: rejestr[z] for z in ("n_kanalow", "n_przyjetych", "n_kwarantanna", "udzial_z_pochodzeniem", "udzial_cisnienia_z_typem")},
                "progi_pp": {"A": 0.02, "B": 0.5, "AB": PROG_AB_PP},
                "audyt_otwarc": {"pliki": sorted({DK.wzgl(p, out, ROOT) for p in log}),
                                 "pod_tests": sorted({DK.wzgl(p, out, ROOT) for p in log if Path(p).is_relative_to(ROOT / "tests")})}})
    res["wejscia_sha256_po"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej}
    res["zakres"] = ("Digitalizacja krzywej 'Calculated' rys. 14 Li 2017: wynik modelu autorów (NUM), nie pomiar. Odniesienie modelu wg "
                     "D-DIGIT v3. Niepewność digitalizacji = skladniki_U95.json; progi techniczne (nie D02).")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    DK.zapisz_json(out / "results.json", res)
    try:
        _plot(out, res)
    except Exception as e:  # obraz nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    karta = json.loads((ROOT / KARTA_REL).read_text(encoding="utf-8"))
    v = res["kanaly"][KANAL]
    r = res["rysunki"]["LI-14c"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.5))
    doc, pg = DK.strona(karta, ROOT)
    x0, y0, x1, y1 = karta["obszar_pt"]
    pix = pg.get_pixmap(dpi=200, clip=fitz.Rect(x0, y0, x1, y1), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    doc.close()
    a1.imshow(img, extent=(x0, x1, y1, y0), alpha=0.4)
    for m, kol, ms in (("A", "#111111", 1.2), ("B", "#ff8c00", 0.5)):
        d = np.loadtxt(out / v["pliki"][m]["plik"].replace("<przebieg>/", ""), delimiter=",", skiprows=1, ndmin=2)
        kx, ky = r[m]["kalibracja"]["x"], r[m]["kalibracja"]["lewa"]
        fx, fy = v["jednostki_SI"]["mnoznik_t"], v["jednostki_SI"]["mnoznik_y"]
        px, py = (d[:, 0] / fx - kx["a"]) / kx["b"], (d[:, 1] / fy - ky["a"]) / ky["b"]
        if m == "B":
            (ox, oy), s = r["B"]["poczatek_px"], r["B"]["skala_px_na_pt"]
            px, py = (ox + px) / s, (oy + py) / s
        a1.plot(px, py, "o", ms=ms, color=kol, mew=0, label=f"{m}: {len(d)} pkt")
    a1.set(xlim=(x0, x1), ylim=(y1, y0), title=f"rys. 14 'Calculated': A czarne, B pomarańczowe; A–B max {v['rozrzut_AB']['max_pp']:.3f}%")
    a1.legend(frameon=False, loc="upper left")
    tc, yc = csv(plik(out, v["pliki"]["A"]["plik"]))
    tm, ym = csv(ROOT / res["kontrole"]["C3"]["pomiar"]["plik"])
    a2.plot(tm * 1e3, ym / 1e3, lw=0.7, color="#257de0", label="pomiar: rys. 14 'Measured' (K01.7)")
    a2.plot(tc * 1e3, yc / 1e3, lw=2, color="#f47230", label="symulacja autorów: rys. 14 'Calculated' (K01.8)")
    c2 = res["kontrole"]["C2"]
    a2.hlines(C2_CYTAT_PA / 1e3, *(np.array(C2_OKNO_S) * 1e3), color="0.3", lw=2)
    a2.annotate(f"tekst s. 13: 17,89 kPa; średnia 55–60 ms {c2['srednia_SI'] / 1e3:.2f} kPa ({c2['blad_wzgl'] * 100:+.2f}%)",
                (55, C2_CYTAT_PA / 1e3), xytext=(1, 21), textcoords="data", color="0.3", fontsize=9,
                arrowprops={"arrowstyle": "-", "color": "0.6", "lw": 0.6})
    a2.set(xlabel="czas od początku łuku [ms]", ylabel="Δp [kPa]", title=f"Li E1 6 kV: dwie referencje z publikacji — C2 {c2['status']}")
    a2.legend(frameon=False, loc="lower right")
    a2.grid(color="0.9")
    fig.suptitle(f"K01.8 (T35): krzywa 'Calculated' rys. 14 Li — {res['run_id']}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "K01_8_nakladka.png", dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--k017", default=K017_DOMYSLNY)
    a = ap.parse_args(argv)
    print(run(Path(a.runs), a.k017))


if __name__ == "__main__":
    main()

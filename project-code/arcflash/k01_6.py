"""Przebieg K01.6 — T35 TECH: rozszerzenia narzędzia digitalizacji (R1–R4, R6–R9) na syntetycznym wzorcu o budowie rysunków Li
(rodzina SYN-K01.6). Kanały w SI z kartą pochodzenia M02, przedziały ucięcia, kwant, rozrzut A–B i okienkowy, kwarantanna przypadku N1.

Uruchomienie:  python -X utf8 -m arcflash.k01_6 [--runs runs]
Kryteria: raporty/K01_6_specyfikacja.md. Kod nie czyta wzorca (tests/fixtures/K01_6_wzorzec.json; audyt otwarć Pythona w results).
Karta N1 to kopia karty L1 bez pola `uciecie` przy napięciu, zapisana w katalogu przebiegu; oryginały inputs/fixture_TECH/K01_6/ bez zmian.
"""
from __future__ import annotations

import argparse
import copy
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

FIX = ROOT / "inputs/fixture_TECH/K01_6"
SPEC_REL = "raporty/K01_6_specyfikacja.md"
KARTY = ("L1", "L2")
PROG_AB_PP = 0.5
KARTA_REJESTRU = "SYN-K01.6"
CHARAKTER = "TECH digitalizacja syntetyczna (K01.6), nie pomiar"

_AKT: list[list[str]] = []
_HOOK = [False]


def _hook(ev: str, args) -> None:
    if _AKT and ev == "open":
        try:
            _AKT[-1].append(os.path.abspath(str(args[0])))
        except Exception:
            pass


def karta_n1(out: Path) -> Path:
    """N1: karta L1 bez dopuszczenia przedziałów ucięcia przy napięciu (oczekiwane E_POZA_RAMKA w A i B)."""
    l1 = json.loads((FIX / "karty/L1.json").read_text(encoding="utf-8"))
    n1 = copy.deepcopy(l1)
    n1["karta_id"], n1["rysunek"] = "N1", "rys. 1 (karta bez dopuszczenia ucięcia)"
    for c, n in zip(n1["krzywe"], ("SYN6-N1-i", "SYN6-N1-u")):
        c["kanal_id"] = n
        c.pop("uciecie", None)
        c.pop("uciecie_powod", None)
    d = out / "N1" / "karty"
    d.mkdir(parents=True)
    DK.zapisz_json(d / "N1.json", n1)
    return d / "N1.json"


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K01.6-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = sorted(p for p in FIX.rglob("*") if p.is_file())
    env = env_versions() | {"pymupdf": fitz.VersionBind, "mupdf": fitz.VersionFitz}
    import scipy
    env["scipy"] = scipy.__version__
    res = {"run_id": run_id, "stage": "K01", "increment": "K01.6 T35 TECH: rozszerzenia narzędzia digitalizacji dla budowy rysunków Li",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env,
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k01_6"] + sys.argv[1:])}
    if not _HOOK[0]:
        sys.addaudithook(_hook)
        _HOOK[0] = True
    log: list[str] = []
    _AKT.append(log)
    kat = out / "kanaly"
    kat.mkdir()
    karty, rysunki, kanaly = {}, {}, {}
    try:
        sciezki = {k: FIX / "karty" / f"{k}.json" for k in KARTY} | {"N1": karta_n1(out)}
        for k, p in sciezki.items():
            try:
                karta = W.wczytaj_karte(p, ROOT)
                karty[k] = DK.wzgl(p, out, ROOT)
                w = DK.karta_wynik(karta, out, kat, ROOT, KARTA_REJESTRU, CHARAKTER, PROG_AB_PP)
                rysunki[k] = w["opis"]
                kanaly.update(w["kanaly"])
            except Exception as e:  # błąd jednej karty nie wywraca przebiegu — brak kanałów wykrywają testy
                rysunki[k] = {"blad": repr(e), "slad": traceback.format_exc()[-1500:]}
    finally:
        _AKT.remove(log)
    przyjete = [k for k, v in kanaly.items() if v["status"] == "przyjety"]
    kw = [{"kanal_id": k, "karta": v["karta"], "kody": v["kody"], "kody_karty": v["kody_karty"], "kody_A": v["kody_A"], "kody_B": v["kody_B"],
           "rozrzut_AB": v.get("rozrzut_AB"),
           "opis": "; ".join(x for x in (v["opis_A"], v["opis_B"], v.get("opis_AB")) if x) or "kody karty: " + ",".join(v["kody_karty"])}
          for k, v in kanaly.items() if v["status"] != "przyjety"]
    DK.zapisz_json(out / "karty_pochodzenia.json", [kanaly[k] for k in przyjete])
    DK.zapisz_json(out / "kwarantanna.json", kw)
    rejestr = dataset.build_registry([kanaly[k]["rejestr"] for k in przyjete], {KARTA_REJESTRU: {"kanaly": przyjete}}, ROOT)
    DK.zapisz_json(out / "rejestr.json", rejestr)
    res.update({"karty": karty, "rysunki": rysunki, "kanaly": kanaly, "przyjete": przyjete, "kwarantanna": [x["kanal_id"] for x in kw],
                "rejestr": {z: rejestr[z] for z in ("n_kanalow", "n_przyjetych", "n_kwarantanna", "udzial_z_pochodzeniem", "udzial_cisnienia_z_typem")},
                "progi_pp": {"A": 0.02, "B": 0.5, "AB": PROG_AB_PP},
                "audyt_otwarc": {"pliki": sorted({DK.wzgl(p, out, ROOT) for p in log}),
                                 "pod_tests": sorted({DK.wzgl(p, out, ROOT) for p in log if Path(p).is_relative_to(ROOT / "tests")})}})
    res["wejscia_sha256_po"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(q for q in FIX.rglob("*") if q.is_file())}
    res["zakres"] = ("TECH: rozszerzenia narzędzia digitalizacji na jawnym wzorcu syntetycznym (rodzina SYN-K01.6) o budowie rysunków Li; "
                     "bez danych Li. Progi techniczne K01.5/K01.6 (nie D02). Kanały Li → K01.7.")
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
    pokaz = [k for k in KARTY if "blad" not in res["rysunki"].get(k, {"blad": 1})]
    fig, axs = plt.subplots(len(pokaz), 1, figsize=(13, 6.0 * len(pokaz)))
    for ax, k in zip(np.atleast_1d(axs), pokaz):
        karta = json.loads((FIX / "karty" / f"{k}.json").read_text(encoding="utf-8"))
        doc, pg = DK.strona(karta, ROOT)
        x0, y0, x1, y1 = karta["obszar_pt"]
        pix = pg.get_pixmap(dpi=150, clip=fitz.Rect(x0, y0, x1, y1), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
        doc.close()
        ax.imshow(img, extent=(x0, x1, y1, y0), alpha=0.45)
        r = res["rysunki"][k]
        linie = []
        for c in karta["krzywe"]:
            v = res["kanaly"][c["kanal_id"]]
            if v["status"] != "przyjety":
                linie.append(f"{c['kanal_id']}: KWARANTANNA {'+'.join(v['kody'])}")
                continue
            for m, kol, ms in (("A", KOL_A, 1.6), ("B", KOL_B, 0.5)):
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
            linie.append(f"{c['kanal_id']}: przyjęty, A {v['n_A']} pkt, B {v['n_B']} pkt, rozrzut A–B max {v['rozrzut_AB']['max_pp']:.3f}%, "
                         f"ucięcia A {len(v['przedzialy_uciete']['A'])} B {len(v['przedzialy_uciete']['B'])}")
        ax.set(xlim=(x0, x1), ylim=(y1, y0), title=f"{k} ({karta['rysunek']}): czarne = A (wektor), pomarańczowe = B (raster {r['B']['dpi']} dpi); "
                                                     "pasy: przedziały ucięcia (czerwony A, pomarańczowy B)")
        ax.text(0.01, 0.01, "\n".join(linie), transform=ax.transAxes, fontsize=8, family="monospace", va="bottom",
                bbox={"fc": "white", "ec": "0.6", "alpha": 0.9})
    fig.suptitle(f"K01.6 (T35 TECH): rozszerzenia narzędzia na wzorcu syntetycznym — {res['run_id']}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out / "K01_6_nakladka.png", dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()

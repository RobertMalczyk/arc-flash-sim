"""Przebieg K01.5 — T35 TECH: narzędzie digitalizacji krzywych z PDF, ścieżka A (wektor) i B (raster), na syntetycznym rysunku
o znanych krzywych (rodzina SYN-K01.5). Kanały w SI z kartą pochodzenia M02, rozrzut A–B, kwarantanna przypadków błędnych.

Uruchomienie:  python -X utf8 -m arcflash.k01_5 [--runs runs]
Kryteria: raporty/K01_5_specyfikacja.md. Kod nie czyta wzorca (tests/fixtures/K01_5_wzorzec.json; audyt otwarć Pythona w results).
Karty X2 i X3 to kopie karty F1 ze zmianą, zapisane w katalogu przebiegu; oryginały inputs/fixture_TECH/K01_5/ bez zmian.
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
from . import digit_raster as B
from . import digit_wektor as A
from . import digit_wspolne as W
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K01_5"
SPEC_REL = "raporty/K01_5_specyfikacja.md"
KARTY = ("F1", "F2", "X1", "X4", "X5")
PROG_AB_PP = 0.5                      # rozrzut A–B, % rozpiętości (próg techniczny K01.5)
KARTA_REJESTRU = "SYN-K01.5"
CHARAKTER = "TECH digitalizacja syntetyczna (K01.5), nie pomiar"

_AKT: list[list[str]] = []
_HOOK = [False]


def _hook(ev: str, args) -> None:
    if _AKT and ev == "open":
        try:
            _AKT[-1].append(os.path.abspath(str(args[0])))
        except Exception:
            pass


def _wzgl(p: str | Path, out: Path) -> str:
    p, o, r = Path(os.path.abspath(p)), Path(os.path.abspath(out)), Path(os.path.abspath(ROOT))
    if p == o or o in p.parents:
        return "<przebieg>/" + p.relative_to(o).as_posix()
    return p.relative_to(r).as_posix() if r in p.parents else p.as_posix()


def _zapisz_json(p: Path, o) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(o, indent=2, ensure_ascii=False, default=float) + "\n")


def karty_x(out: Path) -> dict[str, Path]:
    """X2: deklaracje osi x i lewej zamienione; X3: SYN-u przypisane do osi lewej. Kopie karty F1 w przebiegu."""
    f1 = json.loads((FIX / "karty/F1.json").read_text(encoding="utf-8"))
    x2 = copy.deepcopy(f1)
    x2["karta_id"], x2["rysunek"] = "X2", "rys. 1a (karta z zamienionymi osiami x i lewą)"
    x2["osie"]["x"], x2["osie"]["lewa"] = f1["osie"]["lewa"], f1["osie"]["x"]
    for c, n in zip(x2["krzywe"], ("SYN-X2-i", "SYN-X2-u")):
        c["kanal_id"] = n
    x3 = copy.deepcopy(f1)
    x3["karta_id"], x3["rysunek"] = "X3", "rys. 1a (karta: napięcie przy osi lewej)"
    for c, n in zip(x3["krzywe"], ("SYN-X3-i", "SYN-X3-u")):
        c["kanal_id"] = n
    x3["krzywe"][1]["os"] = "lewa"
    out_k = {}
    for k, c in (("X2", x2), ("X3", x3)):
        d = out / k / "karty"
        d.mkdir(parents=True)
        _zapisz_json(d / f"{k}.json", c)
        out_k[k] = d / f"{k}.json"
    return out_k


def _strona(karta: dict):
    dane = (ROOT / karta["pdf"]).read_bytes()
    doc = fitz.open(stream=dane, filetype="pdf")
    return doc, doc[karta["strona"] - 1]


def _opis_osi(kl: dict, karta: dict) -> dict:
    out = {}
    for o in ("x", "lewa", "prawa"):
        e = kl.get(f"etykieta_{o}")
        if o in karta["osie"] or e is not None:
            out[o] = {"etykieta": e["tekst"] if e else None, "jednostka_rysunek": W.jednostka(e["tekst"]) if e else None,
                      "barwa": list(W.kolor_osi(kl, o)) if W.kolor_osi(kl, o) else None,
                      "deklaracja_karty": karta["osie"].get(o), "n_etykiet_podzialek": len(kl[o])}
    return out


def karta_wynik(karta: dict, out: Path, kat: Path) -> dict:
    """Obie ścieżki dla jednej karty; zwraca opis rysunku i rekordy kanałów (przyjęte z plikami CSV albo kwarantanna)."""
    doc, pg = _strona(karta)
    try:
        tx = W.teksty(pg, karta["obszar_pt"])
        rama_a = A.ramka(A.odcinki(pg, karta["obszar_pt"]), karta["obszar_pt"])
        kl = W.klasyfikuj(tx, rama_a)
        kk = W.kontrola_karty(karta, kl)
        pomin = {k for k, v in kk.items() if v["kody"]}
        ra = A.digitalizuj(pg, karta, lambda r: W.klasyfikuj(tx, r), pomin=pomin)
        rb = B.digitalizuj(pg, karta, lambda r: W.klasyfikuj(tx, r), pomin=pomin)
    finally:
        doc.close()
    opis = {"karta_id": karta["karta_id"], "strona": karta["strona"], "rysunek": karta["rysunek"], "osie": _opis_osi(kl, karta),
            "kontrola_karty": kk, "A": {k: v for k, v in ra.items() if k != "krzywe"}, "B": {k: v for k, v in rb.items() if k != "krzywe"}}
    kanaly = {}
    for c in karta["krzywe"]:
        k = c["kanal_id"]
        a, b = ra["krzywe"][k], rb["krzywe"][k]
        rec = {"kanal_id": k, "karta": karta["karta_id"], "kody_karty": kk[k]["kody"], "kody_A": a["kody"], "kody_B": b["kody"],
               "opis_A": a.get("opis"), "opis_B": b.get("opis"), "przypisanie_osi": kk[k]["przypisanie_osi"]}
        kody = sorted(set(rec["kody_karty"]) | set(a["kody"]) | set(b["kody"]))
        if not kody:
            tA, yA, ft, fy = W.do_si(a["t"], a["y"], karta, c)
            tB, yB, _, _ = W.do_si(b["t"], b["y"], karta, c)
            sx, sy = ra["rozpietosc"]["x"] * ft, ra["rozpietosc"][c["os"]] * fy
            rz = W.rozrzut(tA, yA, tB, yB, sx, sy)
            rec["rozrzut_AB"] = rz
            if rz["max_pp"] > PROG_AB_PP:
                kody = ["E_ROZRZUT"]
                rec["opis_AB"] = f"rozrzut A–B {rz['max_pp']:.3f}% rozpiętości > próg {PROG_AB_PP}%"
            else:
                nag = W.naglowek(c)
                fa, fb = kat / f"{k}_A.csv", kat / f"{k}_B.csv"
                rec.update(_karta_pochodzenia(karta, c, opis, ra, rb, a, b, ft, fy, sx, sy, rz, nag, fa, W.zapisz_csv(fa, nag, tA, yA),
                                              fb, W.zapisz_csv(fb, nag, tB, yB), tB, out))
        rec["status"] = "kwarantanna" if kody else "przyjety"
        rec["kody"] = kody
        kanaly[k] = rec
    return {"opis": opis, "kanaly": kanaly}


def _karta_pochodzenia(karta, c, opis, ra, rb, a, b, ft, fy, sx, sy, rz, nag, fa, sha_a, fb, sha_b, tB, out) -> dict:
    os_ = c["os"]
    kal = {m: {o: r["kalibracja"][o] for o in ("x", os_)} for m, r in (("A", ra), ("B", rb))}
    for m in kal:
        for o in kal[m]:
            kal[m][o] = {z: kal[m][o][z] for z in ("a", "b", "n_podzialek", "reszta_max_pp")}
    return {"pdf": karta["pdf"], "sha256_pdf": karta["sha256_pdf"], "strona": karta["strona"], "rysunek": karta["rysunek"],
            "obszar_pt": karta["obszar_pt"], "osie": {o: opis["osie"].get(o) for o in ("x", os_)}, "kalibracja": kal,
            "kolor": c["kolor"], "szerokosc_pt": c["szerokosc_pt"], "os": os_, "wielkosc": c["wielkosc"],
            **({"typ_cisnienia": c["typ_cisnienia"]} if "typ_cisnienia" in c else {}),
            "metoda": {"A": ra["metoda"], "B": rb["metoda"]},
            "rozdzielczosc": {"A": "współrzędne wektorowe z pliku PDF (pt)", "B_dpi": rb["dpi"], "B_piksel_pt": rb["piksel_pt"],
                              "B_piksel_pp_x": rb["piksel_pt"] / (rb["rama_pt"][2] - rb["rama_pt"][0]) * 100,
                              "B_piksel_pp_y": rb["piksel_pt"] / (rb["rama_pt"][3] - rb["rama_pt"][1]) * 100},
            "jednostki_SI": {"czas": "s", c["wielkosc"]: dataset.SI[c["wielkosc"]], "mnoznik_t": ft, "mnoznik_y": fy},
            "rozpietosc_SI": {"x": sx, "y": sy},
            "n_A": len(a["t"]), "n_B": len(b["t"]), "zakres_t_B_s": [float(tB[0]), float(tB[-1])],
            "luki_B_s": [[u * ft, v * ft] for u, v in b["luki"]], "kolumny_niejednoznaczne_B": b["kolumny_niejednoznaczne"],
            "kolumny_wierzcholkow_B": b["kolumny_wierzcholkow"],
            "wykluczenia": {"A_tekst": a["wykluczone_tekst"], "A_poza_ramka_x": a["poza_ramka_x"], "B_tekst": b["wykluczone_tekst"]},
            "pliki": {"A": {"plik": _wzgl(fa, out), "sha256": sha_a, "naglowek": nag}, "B": {"plik": _wzgl(fb, out), "sha256": sha_b, "naglowek": nag}},
            "rejestr": {"kanal_id": c["kanal_id"], "karta": KARTA_REJESTRU, "wielkosc": c["wielkosc"], "jednostka": dataset.SI[c["wielkosc"]],
                        "jednostka_czasu": "s", "charakter": CHARAKTER, "pochodzenie": {"plik": karta["pdf"], "sha256": karta["sha256_pdf"]},
                        **({"typ_cisnienia": c["typ_cisnienia"]} if "typ_cisnienia" in c else {})}}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K01.5-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = sorted(p for p in FIX.rglob("*") if p.is_file())
    env = env_versions() | {"pymupdf": fitz.VersionBind, "mupdf": fitz.VersionFitz}
    import scipy
    env["scipy"] = scipy.__version__
    res = {"run_id": run_id, "stage": "K01", "increment": "K01.5 T35 TECH: narzędzie digitalizacji krzywych z PDF (A wektor, B raster)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env,
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k01_5"] + sys.argv[1:])}
    if not _HOOK[0]:
        sys.addaudithook(_hook)
        _HOOK[0] = True
    log: list[str] = []
    _AKT.append(log)
    kat = out / "kanaly"
    kat.mkdir()
    karty, rysunki, kanaly = {}, {}, {}
    try:
        sciezki = {k: FIX / "karty" / f"{k}.json" for k in KARTY} | karty_x(out)
        for k, p in sciezki.items():
            try:
                karta = W.wczytaj_karte(p, ROOT)
                karty[k] = _wzgl(p, out)
                w = karta_wynik(karta, out, kat)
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
    _zapisz_json(out / "karty_pochodzenia.json", [kanaly[k] for k in przyjete])
    _zapisz_json(out / "kwarantanna.json", kw)
    rejestr = dataset.build_registry([kanaly[k]["rejestr"] for k in przyjete], {KARTA_REJESTRU: {"kanaly": przyjete}}, ROOT)
    _zapisz_json(out / "rejestr.json", rejestr)
    res.update({"karty": karty, "rysunki": rysunki, "kanaly": kanaly, "przyjete": przyjete, "kwarantanna": [x["kanal_id"] for x in kw],
                "rejestr": {z: rejestr[z] for z in ("n_kanalow", "n_przyjetych", "n_kwarantanna", "udzial_z_pochodzeniem", "udzial_cisnienia_z_typem")},
                "progi_pp": {"A": 0.02, "B": 0.5, "AB": PROG_AB_PP},
                "audyt_otwarc": {"pliki": sorted({_wzgl(p, out) for p in log}),
                                 "pod_tests": sorted({_wzgl(p, out) for p in log if Path(p).is_relative_to(ROOT / "tests")})}})
    res["wejscia_sha256_po"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(q for q in FIX.rglob("*") if q.is_file())}
    res["zakres"] = ("TECH: narzędzie digitalizacji na jawnym rysunku syntetycznym Matplotlib (rodzina SYN-K01.5); bez danych Li, Tanaki ani innej "
                     "publikacji. Progi techniczne K01.5 (nie D02). Kanały Li → K01.6 (P3).")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _zapisz_json(out / "results.json", res)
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
    fig, axs = plt.subplots(len(pokaz), 1, figsize=(13, 5.2 * len(pokaz)))
    for ax, k in zip(np.atleast_1d(axs), pokaz):
        karta = json.loads((FIX / "karty" / f"{k}.json").read_text(encoding="utf-8"))
        doc, pg = _strona(karta)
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
            for m, kol, ms in (("A", KOL_A, 2.2), ("B", KOL_B, 0.6)):
                d = np.loadtxt(out / v["pliki"][m]["plik"].replace("<przebieg>/", ""), delimiter=",", skiprows=1, ndmin=2)
                kx, ky = r[m]["kalibracja"]["x"], r[m]["kalibracja"][c["os"]]
                fx, fy = v["jednostki_SI"]["mnoznik_t"], v["jednostki_SI"]["mnoznik_y"]
                px = (d[:, 0] / fx - kx["a"]) / kx["b"]
                py = (d[:, 1] / fy - ky["a"]) / ky["b"]
                if m == "B":                       # B: kalibracja w pikselach rastra → pt strony
                    (ox, oy), s = r["B"]["poczatek_px"], r["B"]["skala_px_na_pt"]
                    px, py = (ox + px) / s, (oy + py) / s
                ax.plot(px, py, "o", ms=ms, color=kol, mew=0)
            linie.append(f"{c['kanal_id']}: przyjęty, A {v['n_A']} pkt, B {v['n_B']} pkt, rozrzut A–B max {v['rozrzut_AB']['max_pp']:.3f}%")
        ax.set(xlim=(x0, x1), ylim=(y1, y0), title=f"{k} ({karta['rysunek']}): czarne = A (wektor), pomarańczowe = B (raster {r['B']['dpi']} dpi)")
        ax.text(0.01, 0.01, "\n".join(linie), transform=ax.transAxes, fontsize=8, family="monospace", va="bottom",
                bbox={"fc": "white", "ec": "0.6", "alpha": 0.9})
    fig.suptitle(f"K01.5 (T35 TECH): digitalizacja wzorca syntetycznego — {res['run_id']}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out / "K01_5_nakladka.png", dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()

"""Digitalizacja krzywych z PDF (M02): orkiestracja jednej karty rysunku — obie ścieżki (A wektor, B raster), kanały w SI, rozrzut A–B,
przedziały ucięcia, kwant, rozrzut okienkowy i karta pochodzenia. Rozszerzona kopia `k01_5.karta_wynik` (K01.6); `k01_5.py` zostaje
w wersji odebranej. Kryteria: raporty/K01_6_specyfikacja.md (R4, R7, R8) i raporty/K01_5_specyfikacja.md.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import fitz

from . import dataset
from . import digit_raster as B
from . import digit_wektor as A
from . import digit_wspolne as W


def zapisz_json(p: Path, o) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(o, indent=2, ensure_ascii=False, default=float) + "\n")


def wzgl(p: str | Path, out: Path, root: Path) -> str:
    p, o, r = Path(os.path.abspath(p)), Path(os.path.abspath(out)), Path(os.path.abspath(root))
    if p == o or o in p.parents:
        return "<przebieg>/" + p.relative_to(o).as_posix()
    return p.relative_to(r).as_posix() if r in p.parents else p.as_posix()


def strona(karta: dict, root: Path):
    doc = fitz.open(stream=(root / karta["pdf"]).read_bytes(), filetype="pdf")
    return doc, doc[karta["strona"] - 1]


def opis_osi(kl: dict, karta: dict) -> dict:
    out = {}
    for o in ("x", "lewa", "prawa"):
        e = kl.get(f"etykieta_{o}")
        if o in karta["osie"] or e is not None:
            out[o] = {"etykieta": e["tekst"] if e else None, "jednostka_rysunek": W.jednostka(e["tekst"]) if e else None,
                      "barwa": list(W.kolor_osi(kl, o)) if W.kolor_osi(kl, o) else None,
                      "deklaracja_karty": karta["osie"].get(o), "n_etykiet_podzialek": len(kl[o])}
    return out


def _przecina(a, lista) -> bool:
    return any(a[0] <= b[1] and a[1] >= b[0] and a[2] == b[2] for b in lista)


def karta_wynik(karta: dict, out: Path, kat: Path, root: Path, karta_rejestru: str, charakter: str, prog_ab: float = 0.5) -> dict:
    """Obie ścieżki dla jednej karty; zwraca opis rysunku i rekordy kanałów (przyjęte z plikami CSV albo kwarantanna)."""
    doc, pg = strona(karta, root)
    try:
        tx = W.teksty(pg, karta["obszar_pt"])
        widoczne, _ = A.sciezki_widoczne(pg)
        rama_a = A.ramka(A.odcinki(pg, karta["obszar_pt"], widoczne), karta["obszar_pt"])
        kl = W.klasyfikuj(tx, rama_a)
        kk = W.kontrola_karty(karta, kl)
        pomin = {k for k, v in kk.items() if v["kody"]}
        ra = A.digitalizuj(pg, karta, lambda r: W.klasyfikuj(tx, r), pomin=pomin)
        rb = B.digitalizuj(pg, karta, lambda r: W.klasyfikuj(tx, r), pomin=pomin)
    finally:
        doc.close()
    opis = {"karta_id": karta["karta_id"], "strona": karta["strona"], "rysunek": karta["rysunek"], "osie": opis_osi(kl, karta),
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
            pA = [[u * ft, v * ft, e] for u, v, e in a["przedzialy"]]
            pB = [[u * ft, v * ft, e] for u, v, e in b["przedzialy"]]
            sx, sy = ra["rozpietosc"]["x"] * ft, ra["rozpietosc"][c["os"]] * fy
            rz = W.rozrzut(tA, yA, tB, yB, sx, sy)
            rec["rozrzut_AB"] = rz
            if not all(_przecina(p, pB) for p in pA) or not all(_przecina(p, pA) for p in pB):
                kody = ["E_UCIECIE_AB"]
                rec["opis_AB"] = f"przedziały ucięcia A {pA} i B {pB} nie przecinają się parami"
            elif rz["max_pp"] > prog_ab:
                kody = ["E_ROZRZUT"]
                rec["opis_AB"] = f"rozrzut A–B {rz['max_pp']:.3f}% rozpiętości > próg {prog_ab}%"
            else:
                kol_s = abs(rb["kalibracja"]["x"]["b"]) * ft
                rec["rozrzut_okna"] = W.rozrzut_okna(tA, yA, tB, yB, sx, sy, [p[:2] for p in pA + pB], kol_s)
                nag = W.naglowek(c)
                fa, fb = kat / f"{k}_A.csv", kat / f"{k}_B.csv"
                rec.update(karta_pochodzenia(karta, c, opis, ra, rb, a, b, ft, fy, sx, sy, rz, nag, fa, W.zapisz_csv(fa, nag, tA, yA),
                                             fb, W.zapisz_csv(fb, nag, tB, yB), tB, pA, pB, out, root, karta_rejestru, charakter))
        rec["status"] = "kwarantanna" if kody else "przyjety"
        rec["kody"] = kody
        kanaly[k] = rec
    return {"opis": opis, "kanaly": kanaly}


def karta_pochodzenia(karta, c, opis, ra, rb, a, b, ft, fy, sx, sy, rz, nag, fa, sha_a, fb, sha_b, tB, pA, pB, out, root,
                      karta_rejestru, charakter) -> dict:
    os_ = c["os"]
    kal = {m: {o: {z: r["kalibracja"][o][z] for z in ("a", "b", "n_podzialek", "reszta_max_pp")} for o in ("x", os_)} for m, r in (("A", ra), ("B", rb))}
    fq = {"x": ft, "y": fy}
    kwant = {o: {"q_pt": a["kwant"][o]["q_pt"], "udzial": a["kwant"][o]["udzial"],
                 "q_SI": a["kwant"][o]["q_jedn"] * fq[o] if a["kwant"][o]["q_jedn"] is not None else None} for o in ("x", "y")}
    rec = {"pdf": karta["pdf"], "sha256_pdf": karta["sha256_pdf"], "strona": karta["strona"], "rysunek": karta["rysunek"],
           "obszar_pt": karta["obszar_pt"], "osie": {o: opis["osie"].get(o) for o in ("x", os_)}, "kalibracja": kal,
           "kolor": c["kolor"], "szerokosc_pt": c["szerokosc_pt"], "os": os_, "wielkosc": c["wielkosc"],
           **({"typ_cisnienia": c["typ_cisnienia"]} if "typ_cisnienia" in c else {}),
           "metoda": {"A": ra["metoda"], "B": rb["metoda"]},
           "rozdzielczosc": {"A": "współrzędne wektorowe z pliku PDF (pt)", "B_dpi": rb["dpi"], "B_piksel_pt": rb["piksel_pt"],
                             "B_piksel_pp_x": rb["piksel_pt"] / (rb["rama_pt"][2] - rb["rama_pt"][0]) * 100,
                             "B_piksel_pp_y": rb["piksel_pt"] / (rb["rama_pt"][3] - rb["rama_pt"][1]) * 100,
                             **({"B_dpi_powod": karta["dpi_powod"]} if "dpi_powod" in karta else {})},
           "kwant": kwant,
           "jednostki_SI": {"czas": "s", c["wielkosc"]: dataset.SI[c["wielkosc"]], "mnoznik_t": ft, "mnoznik_y": fy},
           "rozpietosc_SI": {"x": sx, "y": sy},
           "n_A": len(a["t"]), "n_B": len(b["t"]), "zakres_t_B_s": [float(tB[0]), float(tB[-1])],
           "luki_B_s": [[u * ft, v * ft] for u, v in b["luki"]], "kolumny_niejednoznaczne_B": b["kolumny_niejednoznaczne"],
           "kolumny_wierzcholkow_B": b["kolumny_wierzcholkow"], "kolumny_kresek_pionowych_B": b["kolumny_kresek_pionowych"],
           "przedzialy_uciete": {"A": pA, "B": pB, **({"powod_karty": c["uciecie_powod"]} if "uciecie_powod" in c else {})},
           "wykluczenia": {"A_tekst_i_karta": a["wykluczone_tekst"], "A_karta": a["wykluczone_karta"], "A_poza_ramka_x": a["poza_ramka_x"],
                           "B_tekst_i_karta": b["wykluczone_tekst"], "strefy_karty": karta.get("wykluczenia_pt", [])},
           "rozrzut_AB": rz,
           "pliki": {"A": {"plik": wzgl(fa, out, root), "sha256": sha_a, "naglowek": nag}, "B": {"plik": wzgl(fb, out, root), "sha256": sha_b, "naglowek": nag}},
           "rejestr": {"kanal_id": c["kanal_id"], "karta": karta_rejestru, "wielkosc": c["wielkosc"], "jednostka": dataset.SI[c["wielkosc"]],
                       "jednostka_czasu": "s", "charakter": charakter, "pochodzenie": {"plik": karta["pdf"], "sha256": karta["sha256_pdf"]},
                       **({"typ_cisnienia": c["typ_cisnienia"]} if "typ_cisnienia" in c else {})}}
    if a["granica"]:
        rec["wartosc_graniczna_SI"] = {e: v * fy for e, v in a["granica"].items()}
    return rec

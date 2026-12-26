"""WIZ-01.2 (M15, wczesny): wykresy max T i max Δp(t) z kursorem chwili, scena pvbatch (ParaView 6.2.1). Nie importować na Windows.

pvbatch --force-offscreen-rendering pv_wiz01_2.py SCENA_WEJSCIE.json
Wejście (arcflash/wiz01_2.py): seria M14 `wykres_max.csv` (typ maksimum_domeny), case.foam kopii wejść, chwila kursora,
zakresy osi, tytuły. Kryteria: raporty/WIZ01_2_specyfikacja.md. Scena:
- przyjmuje tylko serię tego wykresu i tego źródła (kod 45 E_RUN_ID) typu maksimum_domeny z operatorem maksimum_po_komorkach
  (kod 46 E_TYP_OBSERWACJI), z flagami OK (44);
- chwila kursora i każda chwila serii muszą być zapisami czytnika (42 E_BRAK_CHWILI; ParaView sam podałby po cichu najbliższy
  zapis), t = 0 i jednorodne p0 (43 E_ODNIESIENIE);
- liczy niezależne maksimum po komórkach z czytnika OpenFOAM (float32) dla każdego zapisu;
- rysuje punkty zapisów bez linii łączącej (bez interpolacji), kursor jako odcinek pionowy, stałe osie.
Przy kodzie ≠ 0 nie powstaje żaden PNG.
"""
import csv
import json
import os
import sys
import unicodedata

import numpy as np
from paraview import servermanager as sm
from paraview import simple as ps
from vtk.numpy_interface import dataset_adapter as dsa
from vtkmodules.vtkRenderingCore import vtkTextProperty, vtkTextRenderer
import vtkmodules.vtkRenderingFreeType  # noqa: F401  (rejestruje implementację vtkTextRenderer)

TOL_CHWILI = 1e-12
TYP, OPERATOR = "maksimum_domeny", "maksimum_po_komorkach"


def koniec(kod: int, nazwa: str, msg: str, out: str | None = None, info: dict | None = None):
    print(f"{nazwa}: {msg}", file=sys.stderr)
    if out:
        with open(os.path.join(out, "scena_blad.json"), "w", encoding="utf-8") as f:
            json.dump({"kod_wyjscia": kod, "kod": nazwa, "komunikat": msg, **(info or {})}, f, ensure_ascii=False, indent=1)
    sys.stdout.flush()
    os._exit(kod)


def main(wej_path: str):
    with open(wej_path, encoding="utf-8") as f:
        W = json.load(f)
    out = W["out"]
    os.makedirs(out, exist_ok=True)

    # --- seria M14: pochodzenie i typ ---
    with open(W["seria_csv"], encoding="utf-8", newline="") as f:
        rek = list(csv.DictReader(f, delimiter=";"))
    obce = sorted({r["zrodlo_run_id"] for r in rek} - {W["zrodlo_run_id"]})
    obce_wyk = sorted({r["run_id"] for r in rek} - {W["run_id"]})
    if not rek or obce or obce_wyk:
        koniec(45, "E_RUN_ID", f"seria z obcego przebiegu: źródła {obce}, wykresy {obce_wyk} (oczekiwane {W['zrodlo_run_id']}, {W['run_id']}); bez obrazu", out)
    zly = sorted({(r["sensor_id"], r["typ_obserwacji"], r["operator"]) for r in rek if r["typ_obserwacji"] != TYP or r["operator"] != OPERATOR})
    if zly:
        koniec(46, "E_TYP_OBSERWACJI", f"seria innego typu niż {TYP}/{OPERATOR}: {zly}; bez obrazu", out)
    if any(r["flaga"] != "OK" for r in rek):
        koniec(44, "E_SCENA", "seria z rekordami bez wartości (flaga ≠ OK); bez obrazu", out)

    # --- czytnik: jawne ustawienia, lista zapisów ---
    r = ps.OpenFOAMReader(FileName=W["case_foam"])
    r.SkipZeroTime = 0
    r.Createcelltopointfiltereddata = 0
    r.MeshRegions = ["internalMesh"]
    r.CellArrays = ["p", "T"]
    r.Refresh()
    r.UpdatePipelineInformation()
    czasy = [float(x) for x in r.TimestepValues]

    def na_liscie(t: float) -> bool:
        return any(abs(c - t) <= TOL_CHWILI for c in czasy)

    tk = float(W["kursor_s"])
    if not na_liscie(tk):
        koniec(42, "E_BRAK_CHWILI", f"kursor {tk!r} s nie jest zapisem czytnika (lista {czasy}); bez obrazu", out, {"czasy": czasy})
    poza = sorted({float(x["t_s"]) for x in rek if not na_liscie(float(x["t_s"]))})
    if poza:
        koniec(42, "E_BRAK_CHWILI", f"chwile serii {poza} nie są zapisami czytnika; bez obrazu", out, {"czasy": czasy})
    if not na_liscie(0.0):
        koniec(43, "E_ODNIESIENIE", f"brak chwili 0 na liście czytnika ({czasy}) — p0 nieokreślone; bez obrazu", out, {"czasy": czasy})

    wewn = ps.MergeBlocks(Input=r)
    wewn.UpdatePipeline(0.0)
    d0 = dsa.WrapDataObject(sm.Fetch(wewn))
    p0_pole = np.asarray(d0.CellData["p"])
    if p0_pole.size == 0 or float(p0_pole.min()) != float(p0_pole.max()):
        koniec(43, "E_ODNIESIENIE", "p w t = 0 niejednorodne lub puste — p0 niejednoznaczne", out)
    p0 = float(p0_pole[0])

    # --- niezależne maksimum po komórkach z czytnika ParaView (float32) ---
    max_czytnik = []
    for c in czasy:
        wewn.UpdatePipeline(c)
        do = sm.Fetch(wewn)
        inf = do.GetInformation()
        dd = dsa.WrapDataObject(do)
        T = np.asarray(dd.CellData["T"])
        p = np.asarray(dd.CellData["p"])
        dp = p.astype(float) - p0_pole.astype(float)
        max_czytnik.append({"t_s": c, "czas_danych_s": inf.Get(do.DATA_TIME_STEP()) if inf.Has(do.DATA_TIME_STEP()) else None,
                            "n_komorek": int(do.GetNumberOfCells()), "typ": str(T.dtype),
                            "max_T_K": float(T.max()), "komorka_T": int(T.argmax()), "max_dp_Pa": float(dp.max()), "komorka_dp": int(dp.argmax())})

    # --- tabele wykresu (repr double) ---
    tabele = []
    for wd in W["wykresy"]:
        rs = sorted((x for x in rek if x["sensor_id"] == wd["sensor_id"]), key=lambda x: float(x["t_s"]))
        if not rs:
            koniec(44, "E_SCENA", f"brak rekordów sondy {wd['sensor_id']} w serii", out)
        kol = "max_" + wd["id"]
        fd = os.path.join(out, f"dane_{wd['id']}.csv")
        with open(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"t_ms,{kol}\n")
            for x in rs:
                f.write(f"{float(x['t_s']) * 1000.0!r},{float(x['wartosc']) / float(wd['dzielnik'])!r}\n")
        fk = os.path.join(out, f"kursor_{wd['id']}.csv")
        with open(fk, "w", encoding="utf-8", newline="\n") as f:
            f.write("t_ms,kursor\n")
            for y in wd["skala_y"]:
                f.write(f"{tk * 1000.0!r},{float(y)!r}\n")
        tabele.append((wd, kol, ps.CSVReader(registrationName=f"dane_{wd['id']}", FileName=[fd]),
                       ps.CSVReader(registrationName=f"kursor_{wd['id']}", FileName=[fk])))

    # --- wykresy ---
    Wpx, Hpx = W["rozdzielczosc"]
    lay = ps.CreateLayout("WIZ-01.2")
    widoki = []
    czarny = [0.0, 0.0, 0.0]
    for k, (wd, kol, rd, rk) in enumerate(tabele):
        v = ps.CreateView("XYChartView")
        ps.AssignViewToLayout(view=v, layout=lay, hint=k)
        v.HideTimeMarker = 1                      # własny kursor; znacznik czasu widoku ParaView wyłączony
        dk = ps.Show(rk, v)
        dk.UseIndexForXAxis = 0
        dk.XArrayName = "t_ms"
        dk.SeriesVisibility = ["kursor"]
        dk.SeriesLabel = ["kursor", W["legenda_kursora"]]
        dk.SeriesColor = ["kursor"] + [str(a) for a in W["barwa_kursora"]]
        dk.SeriesLineStyle = ["kursor", "1"]
        dk.SeriesLineThickness = ["kursor", "2"]
        dk.SeriesMarkerStyle = ["kursor", "0"]
        d = ps.Show(rd, v)
        d.UseIndexForXAxis = 0
        d.XArrayName = "t_ms"
        d.SeriesVisibility = [kol]
        d.SeriesLabel = [kol, wd["etykieta"]]
        d.SeriesColor = [kol] + [str(a) for a in wd["barwa"]]
        d.SeriesLineStyle = [kol, "0"]
        d.SeriesMarkerStyle = [kol, str(W["marker"]["styl"])]
        d.SeriesMarkerSize = [kol, str(W["marker"]["rozmiar"])]
        v.LeftAxisUseCustomRange = 1
        v.LeftAxisRangeMinimum, v.LeftAxisRangeMaximum = [float(a) for a in wd["skala_y"]]
        v.BottomAxisUseCustomRange = 1
        v.BottomAxisRangeMinimum, v.BottomAxisRangeMaximum = [float(a) for a in W["os_t_ms"]]
        v.ChartTitle = wd["tytul"]
        v.ChartTitleFontSize = 15
        v.LeftAxisTitle = wd["tytul_osi"]
        v.BottomAxisTitle = "t (ms)"
        for a in ("ChartTitleColor", "LeftAxisTitleColor", "BottomAxisTitleColor", "LeftAxisLabelColor", "BottomAxisLabelColor"):
            setattr(v, a, czarny)
        v.LeftAxisTitleFontSize = v.BottomAxisTitleFontSize = 16
        v.LeftAxisLabelFontSize = v.BottomAxisLabelFontSize = 14
        v.ShowLegend = 1
        v.LegendLocation = "BottomRight"
        v.LegendFontSize = 14
        widoki.append((v, d, dk, wd, kol, rd, rk))
    lay.SetSize(Wpx, Hpx)
    for v, *_ in widoki:
        ps.Render(v)
    ps.SaveScreenshot(os.path.join(out, "wykres.png"), lay, ImageResolution=[Wpx, Hpx], TransparentBackground=0)

    # --- odczyt sceny po renderze ---
    opis = []
    for v, d, dk, wd, kol, rd, rk in widoki:
        ps.SaveScreenshot(os.path.join(out, f"wykres_{wd['id']}.png"), v, ImageResolution=list(v.ViewSize), TransparentBackground=0)
        ch = v.GetClientSideObject().GetChart()
        osie = {}
        for i, nm in ((0, "lewa"), (1, "dolna")):
            a = ch.GetAxis(i)
            osie[nm] = {"p1_px": [float(x) for x in a.GetPoint1()], "p2_px": [float(x) for x in a.GetPoint2()],
                        "min": float(a.GetMinimum()), "max": float(a.GetMaximum()), "tytul": a.GetTitle()}

        def tab(src):
            src.UpdatePipeline()
            t_ = sm.Fetch(src)
            return {t_.GetColumnName(i): [float(t_.GetColumn(i).GetValue(j)) for j in range(t_.GetNumberOfRows())]
                    for i in range(t_.GetNumberOfColumns())}, {t_.GetColumnName(i): t_.GetColumn(i).GetClassName() for i in range(t_.GetNumberOfColumns())}
        dane, typy = tab(rd)
        kur, _ = tab(rk)
        opis.append({
            "id": wd["id"], "sensor_id": wd["sensor_id"], "kolumna": kol, "rozmiar": [int(a) for a in v.ViewSize],
            "dane": dane, "typy_kolumn": typy, "kursor": kur,
            "seria": {"widoczne": list(d.SeriesVisibility), "styl_linii": list(d.SeriesLineStyle), "marker": list(d.SeriesMarkerStyle),
                      "rozmiar_markera": list(d.SeriesMarkerSize), "barwa": list(d.SeriesColor), "etykieta": list(d.SeriesLabel),
                      "XArrayName": str(d.XArrayName).strip("'"), "UseIndexForXAxis": int(d.UseIndexForXAxis)},
            "seria_kursora": {"widoczne": list(dk.SeriesVisibility), "styl_linii": list(dk.SeriesLineStyle), "barwa": list(dk.SeriesColor),
                              "etykieta": list(dk.SeriesLabel), "grubosc": list(dk.SeriesLineThickness)},
            "osie_widoku": {"lewa": {"stala": int(v.LeftAxisUseCustomRange), "zakres": [float(v.LeftAxisRangeMinimum), float(v.LeftAxisRangeMaximum)],
                                     "tytul": str(v.LeftAxisTitle)},
                            "dolna": {"stala": int(v.BottomAxisUseCustomRange), "zakres": [float(v.BottomAxisRangeMinimum), float(v.BottomAxisRangeMaximum)],
                                      "tytul": str(v.BottomAxisTitle)}},
            "osie_wykresu": osie, "tytul": str(v.ChartTitle), "znacznik_czasu_ukryty": int(v.HideTimeMarker),
            "legenda": {"widoczna": int(v.ShowLegend), "polozenie": str(v.LegendLocation)}})
    ps.SaveScreenshot(os.path.join(out, "wykres_drugi_zrzut.png"), lay, ImageResolution=[Wpx, Hpx], TransparentBackground=0)
    sep = int(lay.SeparatorWidth) if hasattr(lay, "SeparatorWidth") else None

    # V5g: glif każdego znaku tytułów, osi i legendy (znak bez glifu znika po cichu)
    tr = vtkTextRenderer.GetInstance()
    tp = vtkTextProperty()
    tp.SetFontFamilyToArial()
    tp.SetFontSize(18)

    def szer(s: str) -> int:
        bb = [0, 0, 0, 0]
        tr.GetBoundingBox(tp, s, bb, 72)
        return int(bb[1] - bb[0])

    teksty = []
    for o in opis:
        teksty += [o["tytul"], o["osie_widoku"]["lewa"]["tytul"], o["osie_widoku"]["dolna"]["tytul"], o["seria"]["etykieta"][1], o["seria_kursora"]["etykieta"][1]]
    # W5w: szerokość każdej linii tytułu czcionką i rozmiarem tytułu wykresu wobec szerokości widoku (ucięty run_id)
    tpt = vtkTextProperty()
    tpt.SetFontFamilyToArial()
    for o, (v, *_r) in zip(opis, widoki):
        tpt.SetFontSize(int(v.ChartTitleFontSize))
        lin = []
        for ln in o["tytul"].split("\n"):
            bb = [0, 0, 0, 0]
            tr.GetBoundingBox(tpt, ln, bb, int(v.PPI))
            lin.append({"tekst": ln, "szerokosc_px": int(bb[1] - bb[0])})
        o["tytul_linie"] = {"rozmiar_czcionki": int(v.ChartTitleFontSize), "PPI": int(v.PPI), "linie": lin}
    znaki = sorted({c for s in teksty for c in s if not c.isspace()})
    s0 = szer("aa")
    glify = {c: {"szerokosc_px": szer("a" + c + "a") - s0, "kategoria": unicodedata.category(c)} for c in znaki}
    bez_glifu = [c for c, g in glify.items() if g["szerokosc_px"] <= 0 or g["kategoria"].startswith("M")]

    potok = {nazwa: prx.GetXMLName() for (nazwa, _id), prx in ps.GetSources().items()}
    scena = {
        "czytnik": {"SkipZeroTime": int(r.SkipZeroTime), "Createcelltopointfiltereddata": int(r.Createcelltopointfiltereddata),
                    "MeshRegions": list(r.MeshRegions), "CellArrays": list(r.CellArrays), "czasy": czasy, "plik": W["case_foam"]},
        "p0_Pa": p0, "kursor_s": tk, "max_czytnik": max_czytnik,
        "seria": {"plik": W["seria_csv"], "n_rekordow": len(rek), "zrodlo_run_id": sorted({x["zrodlo_run_id"] for x in rek}),
                  "run_id": sorted({x["run_id"] for x in rek})},
        "wykresy": opis, "uklad": {"rozmiar": [Wpx, Hpx], "separator_px": sep},
        "glify": {"znaki": glify, "bez_glifu": bez_glifu, "czcionka": "Arial (ParaView, FreeType), 18 pt, 72 dpi"},
        "potok": potok, "pliki": ["wykres.png", "wykres_drugi_zrzut.png"] + [f"wykres_{o['id']}.png" for o in opis],
        "wejscie": W,
    }
    with open(os.path.join(out, "scena.json"), "w", encoding="utf-8") as f:
        json.dump(scena, f, ensure_ascii=False, indent=1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1])

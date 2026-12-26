"""K14.3b (C2b): widoki przekroju V3 dla pvbatch (ParaView 6.2.1, OSMesa). Nie importować na Windows.

pvbatch --force-offscreen-rendering pv_k14_3b.py SCENA_WEJSCIE.json (budowane przez arcflash/k14_3b.py; spec. raporty/K14_3b_specyfikacja.md).
Wyjście w katalogu W["out"]: widok_<nazwa>.png, odczyt_sceny.json (odczyt potoku po renderze: czasy czytnika, zakresy przekroju,
liczniki barw poza skalą [K7], punkty klapy [K6], panel [K12]) oraz pv_pola.npz (wartości komórek czytnika w t*, [K8]).
Kody wyjścia: 42 E_BRAK_CHWILI (chwila nie jest zapisem czytnika — ParaView po cichu podałby najbliższy zapis), 43 E_NAN,
44 E_SCENA (liczba komórek ≠ adapter); przy kodzie ≠ 0 nie ma PNG.
"""
import json
import math
import os
import sys

import numpy as np
from paraview import simple as ps
from paraview import servermanager as sm
from vtk.numpy_interface import dataset_adapter as dsa

TOL_CHWILI = 1e-12
BELOW = [0.0, 1.0, 1.0]   # S1: barwa poniżej skali (turkus)
ABOVE = [1.0, 0.0, 1.0]   # S1: barwa powyżej skali (magenta)


def koniec(kod, nazwa, msg, out):
    print(f"{nazwa}: {msg}", file=sys.stderr)
    with open(os.path.join(out, "scena_blad.json"), "w", encoding="utf-8") as f:
        json.dump({"kod_wyjscia": kod, "kod": nazwa, "komunikat": msg}, f, ensure_ascii=False)
    sys.stdout.flush()
    os._exit(kod)


def kolory_specjalne(lut_vtk, arr, log):
    """[K7] liczba komórek, którym tablica barw potoku nadaje barwę poniżej/powyżej skali (odczyt barwy, nie porównanie wartości)."""
    nb = na = 0
    c = [0.0, 0.0, 0.0]
    for v in np.asarray(arr, dtype=float).ravel():
        lut_vtk.GetColor(float(v), c)
        if list(c) == BELOW:
            nb += 1
        elif list(c) == ABOVE:
            na += 1
    return nb, na


def obrys(rv, b, kolor, szer=2.0):
    bx = ps.Box(XLength=b[1] - b[0], YLength=b[3] - b[2], ZLength=b[5] - b[4],
                Center=[0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])])
    o = ps.Show(bx, rv)
    o.Representation = "Outline"
    o.AmbientColor = kolor
    o.DiffuseColor = kolor
    o.LineWidth = szer


def linia(rv, p1, p2, kolor, szer=2.0):
    ln = ps.Line(Point1=p1, Point2=p2)
    o = ps.Show(ln, rv)
    o.AmbientColor = kolor
    o.DiffuseColor = kolor
    o.LineWidth = szer
    return ln


def napis(rv, tekst, pos, kolor, skala=0.05):
    tx = ps.a3DText(Text=tekst)
    tr = ps.Transform(Input=tx)
    tr.Transform.Rotate = [90, 0, 90]
    tr.Transform.Scale = [skala, skala, skala]
    tr.Transform.Translate = pos
    o = ps.Show(tr, rv)
    o.AmbientColor = kolor
    o.DiffuseColor = kolor


def main(wej):
    W = json.load(open(wej, encoding="utf-8"))
    out = W["out"]
    os.makedirs(out, exist_ok=True)
    ps._DisableFirstRenderCameraReset()
    t = float(W["chwila_s"])
    odczyt = {"chwila_s": t}

    # --- czytnik pól (jawne ustawienia: bez pominięcia t = 0, bez filtrowania do węzłów) ---
    r = ps.OpenFOAMReader(FileName=W["case_foam"])
    r.SkipZeroTime = 0
    r.Createcelltopointfiltereddata = 0
    r.MeshRegions = ["internalMesh"]
    r.CellArrays = ["p", "T", "U"]
    r.Refresh()
    r.UpdatePipelineInformation()
    tv = r.TimestepValues
    czasy = [float(c) for c in tv] if hasattr(tv, "__len__") else [float(tv)]
    odczyt["czasy_czytnika"] = czasy
    if not any(abs(c - t) <= TOL_CHWILI * max(1.0, t) for c in czasy):
        koniec(42, "E_BRAK_CHWILI", f"chwila {t} nie jest zapisem czytnika {czasy}", out)
    wewn = ps.MergeBlocks(Input=r)
    p0 = float(W["p0_Pa"])
    calc = ps.Calculator(Input=wewn, AttributeType="Cell Data", ResultArrayName="dp_kPa", Function=f"(p-{p0!r})/1000",
                         ResultArrayType="Double")
    calc2 = ps.Calculator(Input=calc, AttributeType="Cell Data", ResultArrayName="magU", Function="mag(U)", ResultArrayType="Double")
    calc2.UpdatePipeline(t)
    dobj = sm.Fetch(calc2)
    info = dobj.GetInformation()
    odczyt["czas_danych"] = info.Get(dobj.DATA_TIME_STEP()) if info.Has(dobj.DATA_TIME_STEP()) else None
    dd = dsa.WrapDataObject(dobj)
    n_kom = int(dobj.GetNumberOfCells())
    odczyt["n_komorek"] = n_kom
    if n_kom != int(W["n_komorek"]):
        koniec(44, "E_SCENA", f"internalMesh czytnika ma {n_kom} komórek, adapter {W['n_komorek']}", out)
    P, T, U = np.asarray(dd.CellData["p"]), np.asarray(dd.CellData["T"]), np.asarray(dd.CellData["U"])
    if not (np.all(np.isfinite(P)) and np.all(np.isfinite(T)) and np.all(np.isfinite(U))):
        koniec(43, "E_NAN", "pole nieskończone w czytniku", out)
    np.savez(os.path.join(out, "pv_pola.npz"), p=P, T=T, U=U)   # [K8] wartości czytnika (float32) do porównania z parserem

    sl = ps.Slice(Input=calc2, SliceType="Plane")
    sl.SliceType.Origin = W["przekroj"]["origin"]
    sl.SliceType.Normal = W["przekroj"]["normal"]
    sl.Triangulatetheslice = 0
    sl.UpdatePipeline(t)
    ds = dsa.WrapDataObject(sm.Fetch(sl))
    przek = {"T": np.asarray(ds.CellData["T"], dtype=float), "dp_kPa": np.asarray(ds.CellData["dp_kPa"], dtype=float),
             "magU": np.asarray(ds.CellData["magU"], dtype=float)}
    odczyt["n_komorek_przekroju"] = int(przek["T"].size)
    for k, v in przek.items():
        odczyt[f"{k}_min"], odczyt[f"{k}_max"] = float(v.min()), float(v.max())

    # --- wektory kierunku U (długość stała) na środkach komórek przekroju ---
    cc = ps.CellCenters(Input=sl)
    msk = ps.MaskPoints(Input=cc, OnRatio=int(W["wektory"]["co_ktory"]), MaximumNumberofPoints=100000, GenerateVertices=0,
                        RandomSampling=0)
    gl = ps.Glyph(Input=msk, GlyphType="Arrow", OrientationArray=["POINTS", "U"], ScaleArray=["POINTS", "No scale array"])
    gl.ScaleFactor = float(W["wektory"]["dlugosc_m"])
    gl.GlyphMode = "All Points"
    gl.UpdatePipeline(t)

    # --- klapa (S3): płyta z punktów karty; odczyt punktów po renderze [K6] ---
    kl = W["klapa"]
    pl = ps.Plane(Origin=kl["origin"], Point1=kl["point1"], Point2=kl["point2"])
    pl.UpdatePipeline()
    pts = np.asarray(dsa.WrapDataObject(sm.Fetch(pl)).Points, dtype=float)
    odczyt["klapa"] = {"origin": [float(x) for x in pl.Origin], "point1": [float(x) for x in pl.Point1],
                       "point2": [float(x) for x in pl.Point2], "n_punktow": int(pts.shape[0]),
                       "y_rozpietosc": [float(pts[:, 1].min()), float(pts[:, 1].max())],
                       "z_rozpietosc": [float(pts[:, 2].min()), float(pts[:, 2].max())]}

    # --- panel (S6): VTU K15.4a w t*, przemieszczenie ×k, przekrój x; odczyt węzła środka [K12] ---
    pn = W.get("panel")
    panel_src = None
    if pn:
        vr = ps.XMLUnstructuredGridReader(FileName=[pn["vtu"]])
        vr.PointArrayStatus = [pn["pole_u"]]
        warp = ps.WarpByVector(Input=vr, Vectors=["POINTS", pn["pole_u"]], ScaleFactor=float(pn["skala"]))
        warp.UpdatePipeline()
        d0 = dsa.WrapDataObject(sm.Fetch(vr))
        d1 = dsa.WrapDataObject(sm.Fetch(warp))
        X0 = np.asarray(d0.Points, dtype=float)
        X1 = np.asarray(d1.Points, dtype=float)
        Ux = np.asarray(d0.PointData[pn["pole_u"]], dtype=float)
        j = int(np.argmin(np.linalg.norm(X0 - np.asarray(pn["punkt_odczytu"]), axis=1)))
        odczyt["panel"] = {"wezel_indeks": j, "xyz_wezla": X0[j].tolist(), "U_wezla": Ux[j].tolist(), "xyz_po_warp": X1[j].tolist(),
                           "skala_uzyta": float(warp.ScaleFactor), "n_wezlow": int(X0.shape[0])}
        panel_src = ps.Slice(Input=warp, SliceType="Plane")
        # przekrój panelu o 0,1 mm obok płaszczyzny przekroju: x = 0,4572 m leży na linii węzłów siatki 40×56 (cięcie zdegenerowane)
        panel_src.SliceType.Origin = [W["przekroj"]["origin"][0] + 1e-4] + list(W["przekroj"]["origin"][1:])
        panel_src.SliceType.Normal = W["przekroj"]["normal"]

    # Jeden widok dla wszystkich pól (OSMesa: kolejne widoki renderowały pustą scenę); warstwy stałe pokazane raz,
    # napisy rysuje skład matplotlib (rzut kamery równoległej zapisany w odczycie), bo tekst 3D gubi polskie znaki.
    rv = ps.CreateRenderView()
    rv.ViewSize = W["rozmiar_widoku"]
    rv.OrientationAxesVisibility = 0
    rv.UseColorPaletteForBackground = 0
    rv.Background = [1, 1, 1]
    rv.ViewTime = t
    dsp = ps.Show(sl, rv)
    dsp.Ambient = 1.0     # S1: bez cieniowania — barwa piksela = barwa tablicy
    dsp.Diffuse = 0.0
    g = ps.Show(gl, rv)
    g.ColorArrayName = ["POINTS", ""]
    g.AmbientColor = [0.0, 0.0, 0.0]
    g.DiffuseColor = [0.0, 0.0, 0.0]
    for ob in W["obrysy"]:
        if ob["typ"] == "box":
            obrys(rv, ob["bbox"], ob["kolor"], ob.get("szer", 2.0))
        else:
            linia(rv, ob["p1"], ob["p2"], ob["kolor"], ob.get("szer", 2.0))
    o = ps.Show(pl, rv)   # płyta widziana z boku: krawędzie siatki płyty rzutują się na odcinek oś → krawędź swobodna
    o.Representation = "Wireframe"
    o.AmbientColor = [0.0, 0.6, 0.0]
    o.DiffuseColor = [0.0, 0.6, 0.0]
    o.LineWidth = 7.0
    if panel_src is not None:
        o = ps.Show(panel_src, rv)
        o.Representation = "Wireframe"
        o.ColorArrayName = ["POINTS", ""]
        o.AmbientColor = [0.85, 0.0, 0.85]
        o.DiffuseColor = [0.85, 0.0, 0.85]
        o.LineWidth = 5.0
        o.Ambient = 1.0
        o.Diffuse = 0.0
    sondy_rep = []
    for s in W["sondy"]:
        o = ps.Show(ps.Sphere(Center=s["punkt_m"], Radius=0.035), rv)
        sondy_rep.append(o)
    rv.CameraPosition = W["kamera"]["pozycja"]
    rv.CameraFocalPoint = W["kamera"]["cel"]
    rv.CameraViewUp = W["kamera"]["gora"]
    rv.CameraParallelProjection = 1
    rv.CameraParallelScale = W["kamera"]["skala"]
    odczyt["kamera"] = {"pozycja": list(rv.CameraPosition), "cel": list(rv.CameraFocalPoint), "gora": list(rv.CameraViewUp),
                        "skala_rownolegla": float(rv.CameraParallelScale), "rozmiar": list(W["rozmiar_widoku"])}
    for widok in W["widoki"]:
        g.Visibility = 1 if widok.get("wektory") else 0
        for o in sondy_rep:
            o.AmbientColor = widok["kolor_opisu"]
            o.DiffuseColor = widok["kolor_opisu"]
        pole = widok["pole"]
        ps.ColorBy(dsp, ("CELLS", pole))
        lut = ps.GetColorTransferFunction(pole)
        lut.ApplyPreset(widok["paleta"], True)
        lut.AutomaticRescaleRangeMode = "Never"
        lo, hi = W["skale"][widok["skala"]]
        lut.RescaleTransferFunction(lo, hi)
        if widok["log"]:
            lut.UseLogScale = 1
        lut.UseAboveRangeColor = 1
        lut.AboveRangeColor = ABOVE
        lut.UseBelowRangeColor = 1 if widok["ponizej"] else 0
        lut.BelowRangeColor = BELOW
        dsp.SetScalarBarVisibility(rv, True)
        bar = ps.GetScalarBar(lut, rv)
        bar.Title = ""
        bar.ComponentTitle = ""
        bar.LabelColor = [0, 0, 0]
        bar.AddRangeLabels = 1
        bar.RangeLabelFormat = widok.get("format_zakresu", "%.0f")
        bar.LabelFontSize = 15
        bar.ScalarBarThickness = 18
        bar.WindowLocation = "Any Location"
        bar.Position = [0.86, 0.08]
        bar.ScalarBarLength = 0.84
        lut_vtk = lut.GetClientSideObject()
        rng = list(lut_vtk.GetRange())
        nb, na = kolory_specjalne(lut_vtk, przek[pole], widok["log"])
        odczyt[f"widok_{widok['nazwa']}"] = {"pole": pole, "zakres_lut": rng, "log": int(lut.UseLogScale),
                                             "auto_skala": str(lut.AutomaticRescaleRangeMode),
                                             "barwa_ponizej": nb, "barwa_powyzej": na,
                                             "wartosci_ponizej": int((przek[pole] < lo).sum()),
                                             "wartosci_powyzej": int((przek[pole] > hi).sum()),
                                             "paleta": widok["paleta"]}
        ps.Render(rv)
        ps.SaveScreenshot(os.path.join(out, widok["plik"]), rv, ImageResolution=W["rozmiar_widoku"])
        dsp.SetScalarBarVisibility(rv, False)
    with open(os.path.join(out, "odczyt_sceny.json"), "w", encoding="utf-8") as f:
        json.dump(odczyt, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

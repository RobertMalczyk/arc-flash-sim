"""WIZ-01.1 (M15, wczesny): scena klatki statycznej dla pvbatch (ParaView 6.2.1, Python ParaView). Nie importować na Windows.

pvbatch --force-offscreen-rendering pv_wiz01_1.py SCENA_WEJSCIE.json
Wejście (przygotowane przez arcflash/wiz01_1.py): case.foam kopii wejść, chwila (s), skale, przekrój, kamera, napisy, obrys
strefy z adaptera. Kryteria: raporty/WIZ01_1_specyfikacja.md. Pułapki ParaView sprawdzone w próbie rozpoznawczej:
- SkipZeroTime domyślnie 1 i działa dopiero po Refresh() — bez tego chwila 0 (p₀) znika po cichu;
- chwila bez zapisu jest po cichu zastępowana najbliższym zapisem z fałszywym czasem — własna kontrola listy czasów;
- pola i punkty czytnika są float32; blok strefy ma wszystkie punkty siatki (obrys strefy z węzłów jej komórek).
Kody wyjścia: 0 dobrze; 42 E_BRAK_CHWILI; 43 E_ODNIESIENIE; 44 E_SCENA. Przy kodzie ≠ 0 nie powstaje żaden PNG.
"""
import json
import os
import sys
import unicodedata

import numpy as np
from paraview import servermanager as sm
from paraview import simple as ps
from vtk.numpy_interface import dataset_adapter as dsa
from vtkmodules.vtkCommonCore import vtkDoubleArray
from vtkmodules.vtkRenderingCore import vtkTextProperty, vtkTextRenderer
import vtkmodules.vtkRenderingFreeType  # noqa: F401  (rejestruje implementację vtkTextRenderer)

TOL_CHWILI = 1e-12


def koniec(kod: int, nazwa: str, msg: str, out: str | None = None, info: dict | None = None):
    print(f"{nazwa}: {msg}", file=sys.stderr)
    if out:
        with open(os.path.join(out, "scena_blad.json"), "w", encoding="utf-8") as f:
            json.dump({"kod_wyjscia": kod, "kod": nazwa, "komunikat": msg, **(info or {})}, f, ensure_ascii=False, indent=1)
    sys.stdout.flush()
    os._exit(kod)                     # pvbatch: sys.exit nie przenosi kodu wyjścia pewnie; os._exit tak


def main(wej_path: str):
    with open(wej_path, encoding="utf-8") as f:
        W = json.load(f)
    out = W["out"]
    os.makedirs(out, exist_ok=True)
    t = float(W["chwila_s"])
    ps._DisableFirstRenderCameraReset()

    # --- czytnik: jawne ustawienia (V7) ---
    r = ps.OpenFOAMReader(FileName=W["case_foam"])
    r.SkipZeroTime = 0
    r.Createcelltopointfiltereddata = 0
    r.Readzones = 1
    r.MeshRegions = ["internalMesh"]
    r.CellArrays = ["p", "T"]
    r.Refresh()
    r.UpdatePipelineInformation()
    czasy = [float(x) for x in r.TimestepValues]
    if not any(abs(c - t) <= TOL_CHWILI for c in czasy):
        koniec(42, "E_BRAK_CHWILI", f"chwila {t!r} s nie jest zapisem czytnika (lista {czasy}); bez obrazu", out, {"czasy": czasy})
    if not any(abs(c) <= TOL_CHWILI for c in czasy):
        koniec(43, "E_ODNIESIENIE", f"brak chwili 0 na liście czytnika ({czasy}) — p₀ nieokreślone; bez obrazu", out, {"czasy": czasy})

    wewn = ps.MergeBlocks(Input=ps.ExtractBlock(Input=r, Selectors=["/Root/internalMesh"]))
    strefa = ps.MergeBlocks(Input=ps.ExtractBlock(Input=r, Selectors=["//" + W["strefa"]]))

    # p₀ z czytnika w t = 0 (V2)
    wewn.UpdatePipeline(0.0)
    d0 = dsa.WrapDataObject(sm.Fetch(wewn))
    p0_pole = np.asarray(d0.CellData["p"], dtype=float)
    T0_pole = np.asarray(d0.CellData["T"])
    if p0_pole.size == 0 or float(p0_pole.min()) != float(p0_pole.max()):
        koniec(43, "E_ODNIESIENIE", "p w t = 0 niejednorodne lub puste — p₀ niejednoznaczne", out)
    p0 = float(p0_pole[0])

    calc = ps.Calculator(Input=wewn, AttributeType="Cell Data", ResultArrayName="dp_kPa", Function=f"(p-{p0!r})/1000",
                         ResultArrayType="Double")
    ids = ps.PointAndCellIds(Input=calc, GeneratePointIds=0, GenerateCellIds=1, CellIdsArrayName="CellIds")
    przek = ps.Slice(Input=ids)
    przek.SliceType = "Plane"
    przek.SliceType.Origin = W["przekroj"]["origin_m"]
    przek.SliceType.Normal = W["przekroj"]["normal"]

    calc.UpdatePipeline(t)
    dt_ = sm.Fetch(calc)
    info = dt_.GetInformation()
    czas_danych = info.Get(dt_.DATA_TIME_STEP()) if info.Has(dt_.DATA_TIME_STEP()) else None
    dd = dsa.WrapDataObject(dt_)
    n_kom = int(dt_.GetNumberOfCells())
    if n_kom != int(W["n_komorek"]):
        koniec(44, "E_SCENA", f"internalMesh czytnika ma {n_kom} komórek, adapter {W['n_komorek']}", out)
    np.save(os.path.join(out, "pv_T.npy"), np.asarray(dd.CellData["T"]))
    np.save(os.path.join(out, "pv_p.npy"), np.asarray(dd.CellData["p"]))
    np.save(os.path.join(out, "pv_dp.npy"), np.asarray(dd.CellData["dp_kPa"]))
    np.save(os.path.join(out, "pv_T0.npy"), T0_pole)
    np.save(os.path.join(out, "pv_p0.npy"), np.asarray(d0.CellData["p"]))
    cc = ps.CellCenters(Input=wewn, VertexCells=0)
    cc.UpdatePipeline(t)
    np.save(os.path.join(out, "pv_C.npy"), np.asarray(dsa.WrapDataObject(sm.Fetch(cc)).Points, dtype=float))

    # obrys strefy z węzłów komórek bloku strefy (V6)
    strefa.UpdatePipeline(t)
    sz = sm.Fetch(strefa)
    conn = dsa.vtkDataArrayToVTKArray(sz.GetCells().GetConnectivityArray()) if sz.GetNumberOfCells() else np.zeros(0, int)
    P = np.asarray(dsa.WrapDataObject(sz).Points, dtype=float)
    uz = P[np.unique(np.asarray(conn))] if len(conn) else np.zeros((0, 3))
    obrys_czytnik = [[float(uz[:, i].min()), float(uz[:, i].max())] for i in range(3)] if len(uz) else None

    # --- widoki ---
    Wpx, Hpx = W["rozdzielczosc"]
    lay = ps.CreateLayout("WIZ-01.1")
    widoki = []
    box = ps.Box(XLength=W["obrys_strefy"][0][1] - W["obrys_strefy"][0][0], YLength=W["obrys_strefy"][1][1] - W["obrys_strefy"][1][0],
                 ZLength=W["obrys_strefy"][2][1] - W["obrys_strefy"][2][0],
                 Center=[0.5 * (a + b) for a, b in W["obrys_strefy"]])
    dom = ps.Box(XLength=W["obrys_domeny"][0][1] - W["obrys_domeny"][0][0], YLength=W["obrys_domeny"][1][1] - W["obrys_domeny"][1][0],
                 ZLength=W["obrys_domeny"][2][1] - W["obrys_domeny"][2][0],
                 Center=[0.5 * (a + b) for a, b in W["obrys_domeny"]])
    teksty = {}
    for k, wd in enumerate(W["widoki"]):
        v = ps.CreateView("RenderView")
        ps.AssignViewToLayout(view=v, layout=lay, hint=k)
        v.ViewTime = t
        v.OrientationAxesVisibility = 0
        v.UseColorPaletteForBackground = 0
        v.Background = [1.0, 1.0, 1.0]
        d = ps.Show(przek, v)
        ps.ColorBy(d, ("CELLS", wd["tablica"]))
        d.Ambient, d.Diffuse, d.Specular = 1.0, 0.0, 0.0
        d.Interpolation = "Flat"
        lut = ps.GetColorTransferFunction(wd["tablica"])
        lut.ApplyPreset(W["paleta"], True)
        lut.AutomaticRescaleRangeMode = "Never"
        lut.RescaleTransferFunction(*wd["skala"])
        lut.Discretize = 1
        lut.NumberOfTableValues = int(W["poziomy"])
        d.SetScalarBarVisibility(v, True)
        sb = ps.GetScalarBar(lut, v)
        sb.Title = wd["tytul_skali"]
        sb.ComponentTitle = ""
        sb.Orientation = "Horizontal"
        sb.WindowLocation = "Any Location"
        sb.Position = [0.12, 0.12]
        sb.ScalarBarLength = 0.76
        sb.ScalarBarThickness = 22
        sb.TitleColor = sb.LabelColor = [0.0, 0.0, 0.0]
        sb.TitleFontSize, sb.LabelFontSize = 22, 18
        sb.RangeLabelFormat = wd["format"]
        sb.LabelFormat = wd["format"]
        sb.AutomaticLabelFormat = 0
        for zr, kol, szer in ((box, [1.0, 1.0, 1.0], 2.0), (dom, [0.0, 0.0, 0.0], 2.0)):
            o = ps.Show(zr, v)
            o.SetRepresentationType("Outline")
            o.ColorArrayName = ["POINTS", ""]
            o.AmbientColor = o.DiffuseColor = kol
            o.LineWidth = szer
        for nazwa, (tekst, miejsce, rozmiar) in wd["napisy"].items():
            tx = ps.Text(registrationName=f"{nazwa}_{k}", Text=tekst)
            td = ps.Show(tx, v)
            td.Color = [0.0, 0.0, 0.0]
            td.FontSize = rozmiar
            td.WindowLocation = miejsce
            td.Justification = "Left"
            teksty[f"{nazwa}_{k}"] = tx
        kam = W["kamera"]
        v.CameraParallelProjection = 1
        v.CameraFocalPoint = kam["focal"]
        v.CameraPosition = kam["position"]
        v.CameraViewUp = kam["viewup"]
        v.CameraParallelScale = kam["parallel_scale"]
        widoki.append((v, d, lut, sb, wd))
    lay.SetSize(Wpx, Hpx)
    for v, *_ in widoki:
        ps.Render(v)
    ps.SaveScreenshot(os.path.join(out, "klatka.png"), lay, ImageResolution=[Wpx, Hpx], TransparentBackground=0)

    # --- odczyt sceny po renderze ---
    przek.UpdatePipeline(t)
    ps_ = dsa.WrapDataObject(sm.Fetch(przek))
    pd = sm.Fetch(przek)
    tri = dsa.vtkDataArrayToVTKArray(pd.GetPolys().GetConnectivityArray())
    off = dsa.vtkDataArrayToVTKArray(pd.GetPolys().GetOffsetsArray())
    PP = np.asarray(ps_.Points, dtype=float)
    cid = np.asarray(ps_.CellData["CellIds"])
    poly = []
    for i in range(len(off) - 1):
        q = PP[np.asarray(tri[off[i]:off[i + 1]])]
        c = q.mean(axis=0)
        if len(q) < 3:
            continue
        A = 0.5 * np.linalg.norm(sum(np.cross(q[j] - c, q[(j + 1) % len(q)] - c) for j in range(len(q))))
        obw = sum(np.linalg.norm(q[(j + 1) % len(q)] - q[j]) for j in range(len(q)))
        if obw > 0 and A > 0:                 # wielokąty zdegenerowane (cięcie przez krawędź) pomijane
            poly.append((2 * A / obw, i, c))
    poly.sort(key=lambda x: -x[0])
    nazwy_tablic = {"T": np.asarray(ps_.CellData["T"]), "dp_kPa": np.asarray(ps_.CellData["dp_kPa"])}
    sep = int(lay.SeparatorWidth) if hasattr(lay, "SeparatorWidth") else None
    opis_widokow = []
    for k, (v, d, lut, sb, wd) in enumerate(widoki):
        ps.SaveScreenshot(os.path.join(out, f"widok_{wd['id']}.png"), v, ImageResolution=list(v.ViewSize), TransparentBackground=0)
        ren = v.GetRenderer()
        H = int(v.ViewSize[1])
        pk = []
        for inr, i, c in poly[: int(W["n_punktow_kontrolnych"])]:
            ren.SetWorldPoint(float(c[0]), float(c[1]), float(c[2]), 1.0)
            ren.WorldToDisplay()
            x, y, _ = ren.GetDisplayPoint()
            pk.append({"wielokat": int(i), "komorka": int(cid[i]), "xyz_m": [float(a) for a in c], "promien_wpisany_m": float(inr),
                       "px": int(np.floor(x)), "wiersz": int(H - 1 - np.floor(y)), "wartosc_pv": float(nazwy_tablic[wd["tablica"]][i])})
        ctf = lut.GetClientSideObject()
        lo, hi = ctf.GetRange()
        n = int(lut.NumberOfTableValues)
        srodki = vtkDoubleArray()             # środki poziomów → barwy tą samą drogą co render (MapScalars, uchar RGBA)
        for j in range(n):
            srodki.InsertNextValue(lo + (j + 0.5) * (hi - lo) / n)
        rgba = dsa.vtkDataArrayToVTKArray(ctf.MapScalars(srodki, 0, -1))
        tab = [[int(a) for a in rgba[j][:3]] for j in range(n)]
        opis_widokow.append({
            "id": wd["id"], "tablica": wd["tablica"], "asocjacja": d.ColorArrayName[0], "kolor_po": list(d.ColorArrayName),
            "rozmiar": [int(a) for a in v.ViewSize], "lut": {"zakres": [float(lo), float(hi)], "RGBPoints_zakres": [float(lut.RGBPoints[0]), float(lut.RGBPoints[-4])],
                                                              "tryb": str(lut.AutomaticRescaleRangeMode).strip("'"), "dyskretna": int(lut.Discretize), "n_poziomow": n,
                                                              "paleta": W["paleta"], "tablica_rgb": tab},
            "skala": {"tytul": sb.Title, "widoczna": int(sb.Visibility), "format": sb.LabelFormat},
            "oswietlenie": {"Ambient": float(d.Ambient), "Diffuse": float(d.Diffuse), "Specular": float(d.Specular), "Interpolation": str(d.Interpolation)},
            "kamera": {"focal": list(v.CameraFocalPoint), "position": list(v.CameraPosition), "viewup": list(v.CameraViewUp),
                       "parallel_scale": float(v.CameraParallelScale), "rownolegla": int(v.CameraParallelProjection)},
            "zakres_danych_przekroju": [float(nazwy_tablic[wd["tablica"]].min()), float(nazwy_tablic[wd["tablica"]].max())],
            "punkty_kontrolne": pk})
    # drugi zrzut tej samej sceny (powtarzalność w procesie; między procesami porównuje runner)
    ps.SaveScreenshot(os.path.join(out, "klatka_drugi_zrzut.png"), lay, ImageResolution=[Wpx, Hpx], TransparentBackground=0)

    potok = {}
    for (nazwa, _id), prx in ps.GetSources().items():
        potok[nazwa] = prx.GetXMLName()
    # V5g: glif każdego znaku napisów i tytułów skal (znak bez glifu znika po cichu: „p₀” → „p”)
    tr = vtkTextRenderer.GetInstance()
    tp = vtkTextProperty()
    tp.SetFontFamilyToArial()
    tp.SetFontSize(18)

    def szer(s: str) -> int:
        bb = [0, 0, 0, 0]
        tr.GetBoundingBox(tp, s, bb, 72)
        return int(bb[1] - bb[0])

    znaki = sorted({c for s in [tx.Text for tx in teksty.values()] + [w_["skala"]["tytul"] for w_ in opis_widokow] for c in s if not c.isspace()})
    s0 = szer("aa")
    glify = {c: {"szerokosc_px": szer("a" + c + "a") - s0, "kategoria": unicodedata.category(c)} for c in znaki}
    bez_glifu = [c for c, g in glify.items() if g["szerokosc_px"] <= 0 or g["kategoria"].startswith("M")]
    scena = {
        "czytnik": {"SkipZeroTime": int(r.SkipZeroTime), "Createcelltopointfiltereddata": int(r.Createcelltopointfiltereddata),
                    "Readzones": int(r.Readzones), "MeshRegions": list(r.MeshRegions), "CellArrays": list(r.CellArrays),
                    "CaseType": str(r.CaseType), "czasy": czasy, "plik": W["case_foam"]},
        "chwila_s": t, "czas_danych_s": czas_danych, "n_komorek": n_kom, "p0_Pa": p0,
        "p0_czytnik_min_max": [float(p0_pole.min()), float(p0_pole.max())],
        "typ_tablic": {"T": str(np.asarray(dd.CellData["T"]).dtype), "p": str(np.asarray(dd.CellData["p"]).dtype),
                       "dp_kPa": str(np.asarray(dd.CellData["dp_kPa"]).dtype)},
        "przekroj": {"origin_m": list(przek.SliceType.Origin), "normal": list(przek.SliceType.Normal), "n_wielokatow": int(pd.GetNumberOfCells()),
                     "tablice_komorek": list(ps_.CellData.keys()), "tablice_punktow": list(ps_.PointData.keys())},
        "obrys_strefy_narysowany": [[c - 0.5 * L, c + 0.5 * L] for c, L in zip(box.Center, (box.XLength, box.YLength, box.ZLength))],
        "obrys_domeny_narysowany": [[c - 0.5 * L, c + 0.5 * L] for c, L in zip(dom.Center, (dom.XLength, dom.YLength, dom.ZLength))],
        "obrys_strefy_czytnik": obrys_czytnik, "n_komorek_strefy_czytnik": int(sz.GetNumberOfCells()),
        "napisy": {k: tx.Text for k, tx in teksty.items()},
        "glify": {"znaki": glify, "bez_glifu": bez_glifu, "czcionka": "Arial (ParaView, FreeType), 18 pt, 72 dpi"},
        "uklad": {"rozmiar": [Wpx, Hpx], "separator_px": sep},
        "widoki": opis_widokow, "potok": potok,
        "pliki": ["klatka.png", "klatka_drugi_zrzut.png"] + [f"widok_{wd['id']}.png" for *_, wd in widoki],
        "wejscie": W,
    }
    with open(os.path.join(out, "scena.json"), "w", encoding="utf-8") as f:
        json.dump(scena, f, ensure_ascii=False, indent=1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1])

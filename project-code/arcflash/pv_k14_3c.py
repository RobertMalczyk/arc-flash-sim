"""K14.3c/K14.3d (C2c, C2d): widoki V3 dla wszystkich chwil filmu w JEDNYM procesie pvbatch (ParaView 6.2.1, OSMesa). Nie importować
na Windows. Spec. raporty/K14_3d_specyfikacja.md (C2d; C2c: raporty/K14_3c_specyfikacja.md); funkcje pomocnicze: pv_k14_3b.py (bez zmian).

pvbatch --force-offscreen-rendering pv_k14_3c.py WEJSCIE.json   (budowane przez arcflash/k14_3c.py)
Tryb "render": dla każdej klatki W["klatki"][i] katalog <out>/<katalog>/ z widok_<nazwa>.png, odczyt.json (odczyt potoku po
renderze: czas danych, zakresy przekrojów x i z, liczniki barw poza skalą [K7], zakres tablicy barw [K16], zakres danych każdej
reprezentacji i kamera widoku [K8], punkty klapy [K6], panel [K12]), pv_pola.npz (wartości komórek czytnika [K8]) i — gdy
W["eksport"] — przekroj.vtu (ASCII, [K17]); stan .pvsm w chwili W["stan"]["chwila_s"]. Tryb "stan": LoadState pliku .pvsm.
Ujęcia (C2d, [S2] [S13]): każdy widok ma "kamera" ∈ {przekroj, ukos, gora}; kamera i widoczność warstw ustawiane przed renderem widoku.
Kody wyjścia: 42 E_BRAK_CHWILI, 43 E_NAN, 44 E_SCENA, 45 E_EKSPORT; przy kodzie ≠ 0 plik <out>/scena_blad.json.
"""
import json
import os
import sys

import numpy as np
from paraview import simple as ps
from paraview import servermanager as sm
from vtk.numpy_interface import dataset_adapter as dsa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pv_k14_3b import ABOVE, BELOW, kolory_specjalne   # noqa: E402  (odebrany C2b, bez zmian)

TOL_CHWILI = 1e-12
WARSTWY = {   # [S13] widoczność warstw w ujęciach (przekrój x, przekrój z, strzałki, panel linia/powierzchnia, sondy przekroju/3D)
    "przekroj": {"x": 1, "z": 0, "panel_linia": 1, "panel_pow": 0, "sondy_2d": 1, "sondy_3d": 0, "triada": 0},
    # ukos: sondy na przekroju x (rzut jak w ujęciu przekroj) — kule 3D na ścianie x ≈ 0 zasłania przekrój x (recenzja PVB-1)
    "ukos": {"x": 1, "z": 1, "panel_linia": 0, "panel_pow": 1, "sondy_2d": 1, "sondy_3d": 0, "triada": 1},
    "gora": {"x": 0, "z": 1, "panel_linia": 0, "panel_pow": 1, "sondy_2d": 0, "sondy_3d": 1, "triada": 0},
}


def koniec(kod, nazwa, msg, out):
    print(f"{nazwa}: {msg}", file=sys.stderr)
    with open(os.path.join(out, "scena_blad.json"), "w", encoding="utf-8") as f:
        json.dump({"kod_wyjscia": kod, "kod": nazwa, "komunikat": msg}, f, ensure_ascii=False)
    sys.stdout.flush()
    os._exit(kod)


def zapisz_vtu(obj, plik):
    """[K17] przekrój jako VTU ASCII (zapis obiektu pobranego z potoku w czasie chwili — ten sam obiekt co widok)."""
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridWriter
    w = vtkXMLUnstructuredGridWriter()
    w.SetInputData(obj)
    w.SetDataModeToAscii()
    w.SetFileName(plik)
    if w.Write() != 1:
        return False
    return True


def tryb_stan(W):
    """[K17] ponowne wczytanie .pvsm: liczba chwil czytnika i zakresy tablic barw pól."""
    out = W["out"]
    ps.LoadState(W["pvsm"])
    od = {"czytniki": [], "tablice": {}}
    for (nazwa, _), px in ps.GetSources().items():
        if px.GetXMLName() == "OpenFOAMReader":
            tv = px.TimestepValues
            od["czytniki"].append({"nazwa": nazwa, "plik": str(px.FileName), "n_chwil": len(tv) if hasattr(tv, "__len__") else 1,
                                   "czasy": [float(x) for x in tv] if hasattr(tv, "__len__") else [float(tv)]})
    od["czas_stanu"] = {"TimeKeeper": float(ps.GetTimeKeeper().Time), "AnimationTime": float(ps.GetAnimationScene().AnimationTime)}
    for pole in ("T", "dp_kPa", "magU"):
        lut = ps.GetColorTransferFunction(pole)
        od["tablice"][pole] = {"zakres": list(lut.GetClientSideObject().GetRange()), "log": int(lut.UseLogScale),
                               "auto_skala": str(lut.AutomaticRescaleRangeMode)}
    with open(os.path.join(out, "stan_odczyt.json"), "w", encoding="utf-8") as f:
        json.dump(od, f, ensure_ascii=False, indent=1)


def _pokaz(src, rv, kolor, szer, repr_="Surface"):
    o = ps.Show(src, rv)
    o.Representation = repr_
    o.ColorArrayName = ["POINTS", ""]
    o.AmbientColor = kolor
    o.DiffuseColor = kolor
    o.LineWidth = szer
    return o


def obrys_rep(rv, ob):
    """Obrys (prostopadłościan „box” albo odcinek „linia”) jako reprezentacja z uchwytem (widoczność zależna od ujęcia)."""
    if ob["typ"] == "box":
        b = ob["bbox"]
        src = ps.Box(XLength=max(b[1] - b[0], 1e-6), YLength=max(b[3] - b[2], 1e-6), ZLength=max(b[5] - b[4], 1e-6),
                     Center=[0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])])
        return _pokaz(src, rv, ob["kolor"], ob.get("szer", 2.0), "Outline")
    src = ps.Line(Point1=ob["p1"], Point2=ob["p2"])
    return _pokaz(src, rv, ob["kolor"], ob.get("szer", 2.0), "Surface")


def tryb_render(W):
    out = W["out"]
    os.makedirs(out, exist_ok=True)
    ps._DisableFirstRenderCameraReset()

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
    with open(os.path.join(out, "czasy_czytnika.json"), "w", encoding="utf-8") as f:
        json.dump(czasy, f)
    for k in W["klatki"]:
        t = float(k["t"])
        if not any(abs(c - t) <= TOL_CHWILI * max(1.0, t) for c in czasy):
            koniec(42, "E_BRAK_CHWILI", f"chwila {t} nie jest zapisem czytnika ({len(czasy)} chwil)", out)
    wewn = ps.MergeBlocks(Input=r)
    p0 = float(W["p0_Pa"])
    calc = ps.Calculator(Input=wewn, AttributeType="Cell Data", ResultArrayName="dp_kPa", Function=f"(p-{p0!r})/1000",
                         ResultArrayType="Double")
    calc2 = ps.Calculator(Input=calc, AttributeType="Cell Data", ResultArrayName="magU", Function="mag(U)", ResultArrayType="Double")
    sl = ps.Slice(Input=calc2, SliceType="Plane")
    sl.SliceType.Origin = W["przekroj"]["origin"]
    sl.SliceType.Normal = W["przekroj"]["normal"]
    sl.Triangulatetheslice = 0
    slz = ps.Slice(Input=calc2, SliceType="Plane")   # [S13] przekrój poziomy z (ujęcia ukos, gora)
    slz.SliceType.Origin = W["przekroj_z"]["origin"]
    slz.SliceType.Normal = W["przekroj_z"]["normal"]
    slz.Triangulatetheslice = 0
    slm = ps.MergeBlocks(Input=sl)   # [K17] przekrój jako siatka niestrukturalna (VTU)
    cc = ps.CellCenters(Input=sl)
    msk = ps.MaskPoints(Input=cc, OnRatio=int(W["wektory"]["co_ktory"]), MaximumNumberofPoints=100000, GenerateVertices=0,
                        RandomSampling=0)
    gl = ps.Glyph(Input=msk, GlyphType="Arrow", OrientationArray=["POINTS", "U"], ScaleArray=["POINTS", "No scale array"])
    gl.ScaleFactor = float(W["wektory"]["dlugosc_m"])
    gl.GlyphMode = "All Points"
    k0 = W["klatki"][0]
    pl = ps.Plane(Origin=k0["klapa"]["origin"], Point1=k0["klapa"]["point1"], Point2=k0["klapa"]["point2"])

    # --- panel (S6): czytnik VTU K15.4a, plik zmieniany co klatkę; linia = przekrój 0,1 mm obok płaszczyzny (jak C2b), powierzchnia
    # ugięta ×k (ujęcia ukos, gora) ---
    vr = warp = panel_src = None
    pv_pierwszy = next((k["panel"] for k in W["klatki"] if k.get("panel")), None)
    if pv_pierwszy:
        vr = ps.XMLUnstructuredGridReader(FileName=[pv_pierwszy["vtu"]])
        vr.PointArrayStatus = [pv_pierwszy["pole_u"]]
        warp = ps.WarpByVector(Input=vr, Vectors=["POINTS", pv_pierwszy["pole_u"]], ScaleFactor=float(pv_pierwszy["skala"]))
        panel_src = ps.Slice(Input=warp, SliceType="Plane")
        panel_src.SliceType.Origin = [W["przekroj"]["origin"][0] + 1e-4] + list(W["przekroj"]["origin"][1:])
        panel_src.SliceType.Normal = W["przekroj"]["normal"]

    # --- jeden widok renderowania (OSMesa), warstwy stałe raz; widoczność zależna od ujęcia (WARSTWY) ---
    rv = ps.CreateRenderView()
    rv.OrientationAxesVisibility = 0
    rv.UseColorPaletteForBackground = 0
    rv.Background = [1, 1, 1]
    dsp = ps.Show(sl, rv)
    dsp.Ambient = 1.0     # S1: bez cieniowania — barwa piksela = barwa tablicy
    dsp.Diffuse = 0.0
    dsp_z = ps.Show(slz, rv)
    dsp_z.Ambient = 1.0
    dsp_z.Diffuse = 0.0
    g = ps.Show(gl, rv)
    g.ColorArrayName = ["POINTS", ""]
    g.AmbientColor = [0.0, 0.0, 0.0]
    g.DiffuseColor = [0.0, 0.0, 0.0]
    obrysy = [(ob.get("kamery", ["przekroj"]), obrys_rep(rv, ob)) for ob in W["obrysy"]]
    o_kl = ps.Show(pl, rv)
    o_kl.Representation = "Wireframe"
    o_kl.AmbientColor = [0.0, 0.6, 0.0]
    o_kl.DiffuseColor = [0.0, 0.6, 0.0]
    o_kl.LineWidth = 7.0
    o_pn = o_pw = None
    if panel_src is not None:
        o_pn = _pokaz(panel_src, rv, [0.85, 0.0, 0.85], 5.0, "Wireframe")
        o_pn.Ambient = 1.0
        o_pn.Diffuse = 0.0
        o_pw = _pokaz(warp, rv, [0.85, 0.0, 0.85], 1.0, "Surface")
        o_pw.Opacity = 0.55
    sondy_2d = [ps.Show(ps.Sphere(Center=s["punkt_m"], Radius=0.035), rv) for s in W["sondy"]]
    sondy_3d = [_pokaz(ps.Sphere(Center=s["punkt_3d_m"], Radius=0.04), rv, [0.0, 0.0, 0.0], 1.0)
                for s in W.get("sondy_3d", [])]
    scena = ps.GetAnimationScene()   # czas sceny = chwila klatki (stan .pvsm w chwili wskazanej — recenzja PVBATCH-1)
    scena.UpdateAnimationUsingDataTimeSteps()
    tk = ps.GetTimeKeeper()
    luty = {}
    for widok in W["widoki"]:   # [S1] tablice barw stałe dla wszystkich klatek (zakres z S1, bez automatycznego skalowania)
        pole = widok["pole"]
        if pole in luty:
            continue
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
        luty[pole] = lut

    def ustaw_kamere(kam):
        """[S2] [S13] kamera ujęcia z konfiguracji (równoległa)."""
        K = W["kamery"][kam]
        rv.CameraPosition = K["pozycja"]
        rv.CameraFocalPoint = K["cel"]
        rv.CameraViewUp = K["gora"]
        rv.CameraParallelProjection = 1
        rv.CameraParallelScale = K["skala"]

    ustaw_kamere("przekroj")   # stan .pvsm z kamerą przekroju (jak C2c)
    for k in W["klatki"]:
        t = float(k["t"])
        kat = os.path.join(out, k["katalog"])
        os.makedirs(kat, exist_ok=True)
        sk_k = k.get("skale") or W["skale"]   # [S1] zakres tablic tej klatki = S1 (nadpis tylko w przypadku X8, kontrola K16)
        t_czyt = t  # chwila odczytu czytnika = chwila klatki (bez interpolacji; mutacja Z7: chwila poprzednia)
        t_czyt = min(czasy, key=lambda c: abs(c - t_czyt))   # dokładna wartość chwili czytnika (TimeKeeper przyciąga do kroku czytnika)
        scena.AnimationTime = t_czyt
        rv.ViewTime = t_czyt
        calc2.UpdatePipeline(t_czyt)
        dobj = sm.Fetch(calc2)
        info = dobj.GetInformation()
        od = {"chwila_s": t, "chwila": k["chwila"],
              "czas_danych": info.Get(dobj.DATA_TIME_STEP()) if info.Has(dobj.DATA_TIME_STEP()) else None}
        dd = dsa.WrapDataObject(dobj)
        n_kom = int(dobj.GetNumberOfCells())
        od["n_komorek"] = n_kom
        if n_kom != int(W["n_komorek"]):
            koniec(44, "E_SCENA", f"{k['chwila']}: internalMesh czytnika ma {n_kom} komórek, adapter {W['n_komorek']}", out)
        P, T, U = np.asarray(dd.CellData["p"]), np.asarray(dd.CellData["T"]), np.asarray(dd.CellData["U"])
        if not (np.all(np.isfinite(P)) and np.all(np.isfinite(T)) and np.all(np.isfinite(U))):
            koniec(43, "E_NAN", f"{k['chwila']}: pole nieskończone w czytniku", out)
        np.savez_compressed(os.path.join(kat, "pv_pola.npz"), p=P, T=T, U=U)   # [K8]
        przek = {}
        for nz, src in (("x", sl), ("z", slz)):
            src.UpdatePipeline(t_czyt)
            ds = dsa.WrapDataObject(sm.Fetch(src))
            przek[nz] = {a: np.asarray(ds.CellData[a], dtype=float) for a in ("T", "dp_kPa", "magU")}
        od["n_komorek_przekroju"] = int(przek["x"]["T"].size)
        for a, v in przek["x"].items():
            od[f"{a}_min"], od[f"{a}_max"] = float(v.min()), float(v.max())
        od["przekroj_z"] = {"n_komorek": int(przek["z"]["T"].size), **{f"{a}_{m}": float(getattr(v, m)()) for a, v in przek["z"].items()
                                                                         for m in ("min", "max")}}
        if W.get("eksport"):   # [K17]
            slm.UpdatePipeline(t_czyt)
            eo = sm.Fetch(slm)
            ei = eo.GetInformation()
            plik = os.path.join(W["eksport"], f"przekroj_{k['katalog']}.vtu")
            if not zapisz_vtu(eo, plik):
                koniec(45, "E_EKSPORT", f"{k['chwila']}: zapis VTU nieudany", out)
            od["eksport"] = {"plik": os.path.basename(plik), "n_komorek": int(eo.GetNumberOfCells()),
                             "czas_danych": ei.Get(eo.DATA_TIME_STEP()) if ei.Has(eo.DATA_TIME_STEP()) else None}
        gl.UpdatePipeline(t_czyt)
        # klapa (S3): płyta z punktów karty pod θ chwili; odczyt punktów po aktualizacji [K6]
        kl = k["klapa"]
        pl.Origin, pl.Point1, pl.Point2 = kl["origin"], kl["point1"], kl["point2"]
        pl.UpdatePipeline()
        pts = np.asarray(dsa.WrapDataObject(sm.Fetch(pl)).Points, dtype=float)
        od["klapa"] = {"origin": [float(x) for x in pl.Origin], "point1": [float(x) for x in pl.Point1],
                       "point2": [float(x) for x in pl.Point2], "n_punktow": int(pts.shape[0]),
                       "y_rozpietosc": [float(pts[:, 1].min()), float(pts[:, 1].max())],
                       "z_rozpietosc": [float(pts[:, 2].min()), float(pts[:, 2].max())]}
        # panel (S6): VTU chwili, przemieszczenie ×k; odczyt węzła środka [K12]; t bez VTU → panel ukryty
        pn = k.get("panel")
        if pn:
            vr.FileName = [pn["vtu"]]
            vr.UpdatePipelineInformation()
            warp.ScaleFactor = float(pn["skala"])
            warp.UpdatePipeline()
            d0 = dsa.WrapDataObject(sm.Fetch(vr))
            d1 = dsa.WrapDataObject(sm.Fetch(warp))
            X0 = np.asarray(d0.Points, dtype=float)
            X1 = np.asarray(d1.Points, dtype=float)
            Ux = np.asarray(d0.PointData[pn["pole_u"]], dtype=float)
            j = int(np.argmin(np.linalg.norm(X0 - np.asarray(pn["punkt_odczytu"]), axis=1)))
            od["panel"] = {"vtu": pn["vtu"], "wezel_indeks": j, "xyz_wezla": X0[j].tolist(), "U_wezla": Ux[j].tolist(),
                           "xyz_po_warp": X1[j].tolist(), "skala_uzyta": float(warp.ScaleFactor), "n_wezlow": int(X0.shape[0])}
            panel_src.UpdatePipeline()
        for widok in W["widoki"]:
            kam = widok.get("kamera", "przekroj")
            ws = WARSTWY[kam]
            ustaw_kamere(kam)   # [S2] [S13] mutacja Z16: kamera ujęcia przekroj dla ujęcia ukos
            rv.ViewSize = widok["rozmiar"]
            rv.OrientationAxesVisibility = ws["triada"]
            dsp.Visibility = ws["x"]
            dsp_z.Visibility = ws["z"]
            g.Visibility = 1 if widok.get("wektory") else 0
            for kams, o in obrysy:
                o.Visibility = 1 if kam in kams else 0
            o_kl.Representation = "Surface" if kam == "ukos" else "Wireframe"   # gora: obrys (płyta nad przekrojem nie zasłania pola)
            o_kl.Opacity = 0.6 if kam == "ukos" else 1.0
            if o_pn is not None:
                o_pn.Visibility = 1 if (pn and ws["panel_linia"]) else 0
                o_pw.Visibility = 1 if (pn and ws["panel_pow"]) else 0
            for o in sondy_2d:
                o.Visibility = ws["sondy_2d"]
                o.AmbientColor = widok["kolor_opisu"]
                o.DiffuseColor = widok["kolor_opisu"]
            for o in sondy_3d:
                o.Visibility = ws["sondy_3d"]
            pole = widok["pole"]
            reps = [(nz, d) for nz, d in (("x", dsp), ("z", dsp_z)) if ws[nz]]
            for _, d in reps:
                ps.ColorBy(d, ("CELLS", pole))
            lut = luty[pole]
            lut.AutomaticRescaleRangeMode = "Never"
            lut.RescaleTransferFunction(*sk_k[widok["skala"]])   # po ColorBy (ColorBy przeskalowuje tablicę do danych — DEV 224417)
            d_bar = reps[0][1]
            d_bar.SetScalarBarVisibility(rv, True)
            bar = ps.GetScalarBar(lut, rv)
            bar.Title = ""
            bar.ComponentTitle = ""
            bar.LabelColor = [0, 0, 0]
            bar.AddRangeLabels = 1
            bar.RangeLabelFormat = "%.0f"
            bar.LabelFontSize = int(widok.get("czcionka", 15))
            bar.ScalarBarThickness = int(widok.get("grubosc_paska", 18))
            bar.WindowLocation = "Any Location"
            bar.Position = [0.86, 0.08]
            bar.ScalarBarLength = 0.84
            lut_vtk = lut.GetClientSideObject()
            lo, hi = sk_k[widok["skala"]]
            wart = np.concatenate([przek[nz][pole] for nz, _ in reps])
            nb, na = kolory_specjalne(lut_vtk, wart, widok["log"])   # [K7] barwa z tablicy potoku, wszystkie przekroje widoku
            od[f"widok_{widok['nazwa']}"] = {"pole": pole, "zakres_lut": list(lut_vtk.GetRange()), "log": int(lut.UseLogScale),
                                             "auto_skala": str(lut.AutomaticRescaleRangeMode), "barwa_ponizej": nb, "barwa_powyzej": na,
                                             "wartosci_ponizej": int((wart < lo).sum()),
                                             "wartosci_powyzej": int((wart > hi).sum()), "paleta": widok["paleta"],
                                             "rozmiar": list(widok["rozmiar"]), "ujecie": kam, "przekroje": [nz for nz, _ in reps]}
            ps.Render(rv)
            ps.SaveScreenshot(os.path.join(kat, widok["plik"]), rv, ImageResolution=widok["rozmiar"])
            # [K8] dane faktycznie wyrenderowane: zakres pola każdej reprezentacji po renderze (wiąże obraz z chwilą danych — PVBATCH-2)
            zr = []
            for nz, d in reps:
                ai = d.GetRepresentedDataInformation().GetCellDataInformation().GetArrayInformation(pole)
                zr.append({"przekroj": nz, "zakres": list(ai.GetComponentRange(0)) if ai is not None else None})
            od[f"widok_{widok['nazwa']}"]["zakres_renderu"] = zr[0]["zakres"] if zr else None
            od[f"widok_{widok['nazwa']}"]["reprezentacje"] = zr
            od[f"widok_{widok['nazwa']}"]["czas_renderu"] = {"ViewTime": float(rv.ViewTime), "TimeKeeper": float(tk.Time),
                                                             "AnimationTime": float(scena.AnimationTime)}
            od[f"widok_{widok['nazwa']}"]["kamera"] = {"pozycja": list(rv.CameraPosition), "cel": list(rv.CameraFocalPoint),
                                                       "gora": list(rv.CameraViewUp), "skala": float(rv.CameraParallelScale)}
            d_bar.SetScalarBarVisibility(rv, False)
        ustaw_kamere("przekroj")
        od["kamera"] = {"pozycja": list(rv.CameraPosition), "cel": list(rv.CameraFocalPoint), "gora": list(rv.CameraViewUp),
                        "skala_rownolegla": float(rv.CameraParallelScale)}
        with open(os.path.join(kat, "odczyt.json"), "w", encoding="utf-8") as f:
            json.dump(od, f, ensure_ascii=False, indent=1)
        st = W.get("stan")
        if st and abs(float(st["chwila_s"]) - t) <= TOL_CHWILI:   # [K17] stan ParaView w chwili wskazanej (widoczność jak ujęcie przekroj)
            ws = WARSTWY["przekroj"]
            dsp.Visibility, dsp_z.Visibility = ws["x"], ws["z"]
            for kams, o in obrysy:
                o.Visibility = 1 if "przekroj" in kams else 0
            rv.OrientationAxesVisibility = ws["triada"]   # recenzja PVB-2: pozostałe warstwy też jak ujęcie przekroj
            o_kl.Representation, o_kl.Opacity = "Wireframe", 1.0   # jak w pętli widoków dla ujęcia przekroj
            if o_pn is not None:
                o_pn.Visibility = 1 if (pn and ws["panel_linia"]) else 0
                o_pw.Visibility = 1 if (pn and ws["panel_pow"]) else 0
            for o in sondy_2d:
                o.Visibility = ws["sondy_2d"]
            for o in sondy_3d:
                o.Visibility = ws["sondy_3d"]
            ps.SaveState(st["plik"])
        print(f"klatka {k['katalog']} t={t}", flush=True)


if __name__ == "__main__":
    W = json.load(open(sys.argv[1], encoding="utf-8"))
    if W.get("tryb", "render") == "stan":
        tryb_stan(W)
    else:
        tryb_render(W)

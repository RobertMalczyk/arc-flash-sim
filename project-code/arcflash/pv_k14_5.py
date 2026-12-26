"""K14.5: render 3D jednej części filmu (pvbatch, ParaView 6.2.1, OSMesa). Nie importować na Windows.

pvbatch --force-offscreen-rendering pv_k14_5.py WEJSCIE.json   (budowane przez arcflash/k14_5.py; spec. raporty/K14_5_specyfikacja.md)
Dla każdej chwili: powierzchnie T, linie przepływu, klapa, panel; potem wszystkie klatki kamery tej chwili. Odczyt potoku → odczyt.json.
"""
import json
import os
import sys
import time

import numpy as np
import paraview.simple as ps
from paraview import servermanager as sm
from vtkmodules.numpy_interface import dataset_adapter as dsa


def koniec(kod, nazwa, msg, out):
    with open(os.path.join(out, "scena_blad.json"), "w", encoding="utf-8") as f:
        json.dump({"kod": nazwa, "komunikat": msg}, f)
    print(nazwa, msg, file=sys.stderr, flush=True)
    os._exit(kod)


def pokaz(rv, src, kolor, krycie=1.0, rep="Surface", szer=1.0, swiatlo=None):
    d = ps.Show(src, rv)
    d.Representation = rep
    d.ColorArrayName = ["POINTS", ""]
    d.AmbientColor = d.DiffuseColor = kolor
    d.Opacity, d.LineWidth = krycie, szer
    if swiatlo:
        d.Ambient, d.Diffuse = swiatlo
    return d


def pudlo(b, gr=0.004):
    return ps.Box(XLength=max(b[1] - b[0], gr), YLength=max(b[3] - b[2], gr), ZLength=max(b[5] - b[4], gr),
                  Center=[(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])


def main(W):
    out = W["out"]
    ps._DisableFirstRenderCameraReset()
    r = ps.OpenFOAMReader(FileName=W["case_foam"])
    r.SkipZeroTime = 0
    r.Createcelltopointfiltereddata = 0
    r.MeshRegions = ["internalMesh"]
    r.CellArrays = ["p", "T", "U"]
    r.Refresh()
    r.UpdatePipelineInformation()
    czasy = [float(c) for c in r.TimestepValues]
    for k in W["chwile"]:
        if min(abs(c - k["t"]) for c in czasy) > 1e-9:
            koniec(42, "E_BRAK_CHWILI", f"chwila {k['t']} nie jest zapisem czytnika", out)
    wewn = ps.MergeBlocks(Input=r)
    pkt = ps.CellDatatoPointData(Input=wewn)

    rv = ps.CreateRenderView()
    rv.ViewSize = W["rozmiar"]
    rv.UseColorPaletteForBackground = 0
    rv.Background = W["tlo"]
    rv.OrientationAxesVisibility = 0
    rv.CameraParallelProjection = 0
    szary = [0.75, 0.78, 0.85]
    pokaz(rv, ps.Plane(Origin=[-1.6, -1.2, -0.01], Point1=[2.5, -1.2, -0.01], Point2=[-1.6, 3.2, -0.01]), [0.16, 0.18, 0.23])
    for b, kol, kr in W["bryly"]:
        s = pudlo(b)
        if kr:
            pokaz(rv, s, kol, kr)
        pokaz(rv, s, kol, 1.0, "Outline", 2.0)
    strefa = pokaz(rv, pudlo(W["strefa_luku"]), [1.0, 0.55, 0.0], 1.0, "Outline", 1.5)

    izo = []
    for z in W["izo"]:
        c = ps.Contour(Input=pkt, ContourBy=["POINTS", "T"], Isosurfaces=[z["T_K"]])
        c.ComputeScalars = 1
        izo.append((z, c, pokaz(rv, c, z["kolor"], z["krycie"], swiatlo=(0.6, 0.5))))
    L = W["linie"]
    ziarna = ps.PolyLineSource(Points=[x for p in W["ziarna"] for x in p])
    st = ps.StreamTracerWithCustomSource(Input=pkt, SeedSource=ziarna, Vectors=["POINTS", "U"])
    st.MaximumStreamlineLength = L["dlugosc_m"]
    ca = ps.Calculator(Input=st, ResultArrayName="predkosc", Function="mag(U)")
    # U4: cięcie linii na odcinki; Threshold usuwał całą linię, gdy jeden jej punkt był za wolny
    th = ps.Clip(Input=ca, ClipType="Scalar", Scalars=["POINTS", "predkosc"], Value=L["U_ciecia_m_s"], Invert=0)
    tb = ps.Tube(Input=ps.TriangleStrips(Input=ps.ExtractSurface(Input=th)), Radius=L["promien_m"])
    o_l = None
    pl = ps.Plane()
    pokaz(rv, pl, [0.1, 0.85, 0.3], 0.85)
    pv0 = next((k["panel"] for k in W["chwile"] if k["panel"]), None)
    vr = warp = o_p = None
    if pv0:
        vr = ps.XMLUnstructuredGridReader(FileName=[pv0["vtu"]])
        vr.PointArrayStatus = [pv0["pole_u"]]
        warp = ps.WarpByVector(Input=vr, Vectors=["POINTS", pv0["pole_u"]], ScaleFactor=float(pv0["skala"]))
        o_p = pokaz(rv, warp, [0.85, 0.3, 0.85], W["krycie_panelu"])
    scena = ps.GetAnimationScene()
    scena.UpdateAnimationUsingDataTimeSteps()

    for k in W["chwile"]:
        t_start = time.time()
        t = min(czasy, key=lambda c: abs(c - k["t"]))
        kat = os.path.join(out, k["katalog"])
        os.makedirs(kat, exist_ok=True)
        scena.AnimationTime = t
        rv.ViewTime = t
        wewn.UpdatePipeline(t)
        d = dsa.WrapDataObject(sm.Fetch(wewn))
        pola = {f: np.asarray(d.CellData[f]) for f in ("p", "T", "U")}
        if pola["p"].size != W["n_komorek"]:
            koniec(44, "E_SCENA", f"{k['chwila']}: {pola['p'].size} komórek zamiast {W['n_komorek']}", out)
        if not all(np.isfinite(v).all() for v in pola.values()):
            koniec(43, "E_NAN", k["chwila"], out)
        np.savez_compressed(os.path.join(kat, "pv_pola.npz"), **pola)
        od = {"chwila": k["chwila"], "t_s": t, "izo": [], "kamery": []}
        zapis = {}
        for z, c, o in izo:
            c.UpdatePipeline(t)
            q = sm.Fetch(c)
            n = int(q.GetNumberOfPoints())
            o.Visibility = 1 if n else 0
            e = {"T_K": z["T_K"], "n_punktow": n, "wartosc": list(c.Isosurfaces)}
            if n:
                q = dsa.WrapDataObject(q)
                T = np.asarray(q.PointData["T"], dtype=float)
                e |= {"T_min": float(T.min()), "T_max": float(T.max())}
                zapis[f"izo_{z['T_K']}"] = np.asarray(q.Points, dtype=np.float32)[:: max(1, n // 1500)]
            od["izo"].append(e)
        np.savez_compressed(os.path.join(kat, "izo.npz"), **zapis)
        th.UpdatePipeline(t)
        q = sm.Fetch(th)
        n = int(q.GetNumberOfPoints())
        od["linie"] = {"n_punktow": n}
        q0 = sm.Fetch(ca)
        v0 = np.asarray(dsa.WrapDataObject(q0).PointData["predkosc"], dtype=float) if q0.GetNumberOfPoints() else np.zeros(0)
        szybkie = v0[~(v0 < L["U_ciecia_m_s"])]              # NaN liczy się jako punkt i zostanie wykryty w D7
        od["linie"]["przed"] = {"n_szybkich": int(szybkie.size), "U_max": float(szybkie.max()) if szybkie.size else None}
        if n:
            v = np.asarray(dsa.WrapDataObject(q).PointData["predkosc"], dtype=float)
            od["linie"] |= {"U_min": float(v.min()), "U_max": float(v.max()), "n_szybkich": int((v >= L["U_ciecia_m_s"] * (1 - 1e-6)).sum())}
            if o_l is None:
                o_l = ps.Show(tb, rv)
                ps.ColorBy(o_l, ("POINTS", "predkosc"))
                lut = ps.GetColorTransferFunction("predkosc")
                lut.ApplyPreset(W["paleta_linii"], True)
                lut.AutomaticRescaleRangeMode = "Never"
                o_l.Ambient, o_l.Diffuse, o_l.Opacity = 0.5, 0.6, 0.7
                o_l.SetScalarBarVisibility(rv, False)
            ps.GetColorTransferFunction("predkosc").RescaleTransferFunction(*L["U_skala_m_s"])
            od["linie"]["skala"] = list(ps.GetColorTransferFunction("predkosc").GetClientSideObject().GetRange())
        if o_l is not None:
            o_l.Visibility = 1 if n else 0
        kl = k["klapa"]
        pl.Origin, pl.Point1, pl.Point2 = kl["origin"], kl["point1"], kl["point2"]
        pl.UpdatePipeline()
        od["klapa"] = {a: [float(x) for x in getattr(pl, b)] for a, b in (("origin", "Origin"), ("point1", "Point1"), ("point2", "Point2"))}
        pn = k["panel"]
        if o_p is not None:
            o_p.Visibility = 1 if pn else 0
        if pn:
            vr.FileName = [pn["vtu"]]
            vr.UpdatePipelineInformation()
            warp.UpdatePipeline()
            X0 = np.asarray(dsa.WrapDataObject(sm.Fetch(vr)).Points, dtype=float)
            X1 = np.asarray(dsa.WrapDataObject(sm.Fetch(warp)).Points, dtype=float)
            j = int(np.argmin(np.linalg.norm(X0 - np.asarray(pn["punkt_odczytu"]), axis=1)))
            od["panel"] = {"xyz_wezla": X0[j].tolist(), "xyz_po_warp": X1[j].tolist(), "skala": float(warp.ScaleFactor)}
        strefa.Opacity = 1.0 if k["luk"] else 0.25
        print("dane", round(time.time() - t_start, 1), flush=True)
        for f in k["klatki"]:
            rv.CameraPosition, rv.CameraFocalPoint = f["pozycja"], W["cel"]
            rv.CameraViewUp, rv.CameraViewAngle = [0, 0, 1], W["kat_deg"]
            ps.Render(rv)
            od["kamery"].append({"nr": f["nr"], "pozycja": list(rv.CameraPosition), "cel": list(rv.CameraFocalPoint), "kat": float(rv.CameraViewAngle)})
            ps.SaveScreenshot(os.path.join(kat, f"f{f['nr']:04d}.png"), rv, ImageResolution=W["rozmiar"], CompressionLevel="1")
        with open(os.path.join(kat, "odczyt.json"), "w", encoding="utf-8") as f:
            json.dump(od, f)
        print("ok", k["chwila"], round(time.time() - t_start, 1), "s", len(k["klatki"]), "klatek", flush=True)


if __name__ == "__main__":
    with open(sys.argv[-1], encoding="utf-8") as fh:
        main(json.load(fh))

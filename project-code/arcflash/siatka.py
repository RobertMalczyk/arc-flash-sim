"""M04 Mesh Manager — część K05.1 (T41, F02): domena i strefa źródła z karty, siatka Gmsh z nazwanymi grupami, eksport MSH 2.2.

Kryteria: raporty/K05_1_specyfikacja.md. Zasady:
- domena i strefa jako bryły OCC, fragmentacja → granica strefy konforemna z siatką (komórka należy w całości do jednej grupy),
- grupy fizyczne: objętości <strefa> i `gaz_poza_strefa`, powierzchnia `sciany` (tylko brzeg zewnętrzny),
- `mapa.json`: grupy, liczba elementów 3D w każdej grupie, objętość z geometrii OCC (V_geo) — nie z siatki,
- objętość strefy do normalizacji źródła NIE pochodzi stąd: M08 bierze ją z siatki po imporcie (cfd.strefa_po_imporcie).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

RESZTA = "gaz_poza_strefa"
SCIANY = "sciany"
TOL_M = 1e-6  # Gmsh/OCC poszerza obwiednie o ~1e-7 m
OSIE_WALCA = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])   # K06.7
TOL_STREFY = 1e-9   # K06.7: Σ V po fragmentacji = V domeny (strefa ⊂ domena)


class SiatkaError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _dodatnie(v, ile, co):
    if not isinstance(v, (list, tuple)) or len(v) != ile or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
        raise SiatkaError("E_GEOMETRIA", f"{co}: oczekiwano {ile} liczb, jest {v!r}")
    return [float(x) for x in v]


def wczytaj_karte(path: Path) -> dict:
    """Karta T41: domena (dimensions_m, origin_m), strefa (prostopadłościan lub walec), siatki. Wymiary w metrach."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    dm = d.get("dimensions_m") or {}
    dims = _dodatnie([dm.get("x"), dm.get("y"), dm.get("z")], 3, "dimensions_m")
    org = _dodatnie(d.get("origin_m"), 3, "origin_m")
    if min(dims) <= 0:
        raise SiatkaError("E_GEOMETRIA", f"wymiary domeny muszą być dodatnie: {dims}")
    s = d.get("strefa") or {}
    if not s.get("nazwa") or s.get("nazwa") in (RESZTA, SCIANY):
        raise SiatkaError("E_GEOMETRIA", f"nazwa strefy {s.get('nazwa')!r} pusta lub zajęta")
    if s.get("ksztalt") == "prostopadloscian":
        so, sd = _dodatnie(s.get("origin_m"), 3, "strefa.origin_m"), _dodatnie(s.get("dims_m"), 3, "strefa.dims_m")
        if min(sd) <= 0 or any(so[i] < org[i] - TOL_M or so[i] + sd[i] > org[i] + dims[i] + TOL_M for i in range(3)):
            raise SiatkaError("E_GEOMETRIA", "strefa prostopadłościenna poza domeną lub o zerowym wymiarze")
    elif s.get("ksztalt") == "walec":
        c = _dodatnie(s.get("srodek_podstawy_m"), 3, "strefa.srodek_podstawy_m")
        if _dodatnie(s.get("os"), 3, "strefa.os") != [0.0, 0.0, 1.0]:
            raise SiatkaError("E_GEOMETRIA", "walec: obsługiwana tylko oś +z")
        r, L = float(s.get("promien_m", 0)), float(s.get("dlugosc_m", 0))
        if not (r > 0 and L > 0) or c[0] - r < org[0] or c[0] + r > org[0] + dims[0] or c[1] - r < org[1] or c[1] + r > org[1] + dims[1] \
                or c[2] < org[2] - TOL_M or c[2] + L > org[2] + dims[2] + TOL_M:
            raise SiatkaError("E_GEOMETRIA", "walec poza domeną lub o zerowym wymiarze")
    else:
        raise SiatkaError("E_GEOMETRIA", f"nieobsługiwany kształt strefy {s.get('ksztalt')!r}")
    for m in d.get("siatki") or []:
        if m.get("typ") not in ("hex", "tet") or not (isinstance(m.get("h_m"), (int, float)) and m["h_m"] > 0):
            raise SiatkaError("E_GEOMETRIA", f"siatka {m!r}: typ hex|tet i h_m > 0")
    return d


def wewnatrz_strefy(strefa: dict, xyz) -> "list[bool]":
    """Czy punkty (N×3) leżą w geometrii strefy (z tolerancją TOL_M). Używane do kontroli przynależności komórek."""
    import numpy as np
    P = np.asarray(xyz, float).reshape(-1, 3)
    if strefa["ksztalt"] == "prostopadloscian":
        lo, hi = np.array(strefa["origin_m"]), np.array(strefa["origin_m"]) + np.array(strefa["dims_m"])
        return np.all((P >= lo - TOL_M) & (P <= hi + TOL_M), axis=1)
    c, r, L = np.array(strefa["srodek_podstawy_m"]), strefa["promien_m"], strefa["dlugosc_m"]
    return (np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) <= r + TOL_M) & (P[:, 2] >= c[2] - TOL_M) & (P[:, 2] <= c[2] + L + TOL_M)


def zbuduj(karta: dict, spec: dict, out_dir: Path) -> dict:
    """Siatka 3D (hex: transfinite + rekombinacja; tet: Delaunay) z grupami fizycznymi; zapis <id>.msh (MSH 2.2 ASCII) i mapa.json."""
    import gmsh

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dm, org, s = karta["dimensions_m"], karta["origin_m"], karta["strefa"]
    h = float(spec["h_m"])
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(spec["id"])
        occ = gmsh.model.occ
        dom = occ.addBox(*org, dm["x"], dm["y"], dm["z"])
        if s["ksztalt"] == "prostopadloscian":
            st = occ.addBox(*s["origin_m"], *s["dims_m"])
        else:
            st = occ.addCylinder(*s["srodek_podstawy_m"], 0.0, 0.0, s["dlugosc_m"], s["promien_m"])
        _, mapa = occ.fragment([(3, dom)], [(3, st)])
        occ.synchronize()
        v_strefa = sorted(t for d, t in mapa[1] if d == 3)
        v_reszta = sorted(t for d, t in mapa[0] if d == 3 and t not in v_strefa)
        if not v_strefa or not v_reszta:
            raise SiatkaError("E_GEOMETRIA", f"fragmentacja: strefa {v_strefa}, reszta {v_reszta}")
        brzeg = sorted(t for d, t in gmsh.model.getBoundary([(3, t) for t in v_strefa + v_reszta], combined=True, oriented=False))
        g_s = gmsh.model.addPhysicalGroup(3, v_strefa, name=s["nazwa"])
        g_r = gmsh.model.addPhysicalGroup(3, v_reszta, name=RESZTA)
        g_w = gmsh.model.addPhysicalGroup(2, brzeg, name=SCIANY)
        V_geo = {s["nazwa"]: sum(occ.getMass(3, t) for t in v_strefa), RESZTA: sum(occ.getMass(3, t) for t in v_reszta)}
        if spec["typ"] == "hex":
            for _, c in gmsh.model.getEntities(1):
                a = gmsh.model.getBoundingBox(1, c)
                L = math.dist(a[:3], a[3:])
                gmsh.model.mesh.setTransfiniteCurve(c, max(2, round(L / h) + 1))
            for _, f in gmsh.model.getEntities(2):
                gmsh.model.mesh.setTransfiniteSurface(f)
                gmsh.model.mesh.setRecombine(2, f)
            for _, v in gmsh.model.getEntities(3):
                gmsh.model.mesh.setTransfiniteVolume(v)
        else:
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25 * h)
        gmsh.model.mesh.generate(3)
        n3 = {}
        for nazwa, vols in ((s["nazwa"], v_strefa), (RESZTA, v_reszta)):
            n, typy = 0, {}
            for v in vols:
                et, tags, _ = gmsh.model.mesh.getElements(3, v)
                for e, tg in zip(et, tags):
                    nm = gmsh.model.mesh.getElementProperties(e)[0]
                    typy[nm] = typy.get(nm, 0) + len(tg)
                    n += len(tg)
            n3[nazwa] = {"n_elementow_3D": n, "typy": typy}
        n_sc = sum(len(tg) for f in brzeg for tg in gmsh.model.mesh.getElements(2, f)[1])
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        msh = out_dir / f"{spec['id']}.msh"
        gmsh.write(str(msh))
        wersja = gmsh.__version__
    finally:
        gmsh.finalize()
    mapa_j = {"siatka": spec, "case_id": karta["case_id"], "gmsh": wersja, "plik": msh.name,
              "grupy": {s["nazwa"]: {"wymiar": 3, "tag_fizyczny": g_s, "encje": v_strefa, **n3[s["nazwa"]], "V_geo_m3": V_geo[s["nazwa"]]},
                        RESZTA: {"wymiar": 3, "tag_fizyczny": g_r, "encje": v_reszta, **n3[RESZTA], "V_geo_m3": V_geo[RESZTA]},
                        SCIANY: {"wymiar": 2, "tag_fizyczny": g_w, "encje": brzeg, "n_elementow_2D": n_sc}},
              "jednostki": "m, m³", "uwaga": "V_geo z geometrii OCC; objętość do normalizacji źródła — z siatki po imporcie (M10)"}
    (out_dir / "mapa.json").write_text(json.dumps(mapa_j, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"msh": msh, "mapa": mapa_j}


# ======================= K05.3 (T02, T37; F02): nazwane grupy ścian i siatka płata FEA =======================
def _na_plaszczyznie(bb, os_: str, wartosc: float) -> bool:
    i = "xyz".index(os_)
    return abs(bb[i] - wartosc) <= TOL_M and abs(bb[i + 3] - wartosc) <= TOL_M


def zbuduj_grupy(geo: dict, spec: dict, out_dir: Path, grupy_scian: list[dict], objetosc: str | None = None,
                 strefa: dict | None = None, pomin: tuple = ()) -> dict:
    """Siatka 3D tet z nazwanymi grupami (K05.3). Domena: geo['ksztalt'] = 'prostopadloscian' (origin_m, dims_m) albo 'walec'
    (srodek_podstawy_m, os +x/+y/+z — K06.7, promien_m, dlugosc_m) albo 'dwa_walce' (r, L1 wzdłuż x, L2 wzdłuż z — K08.4). Objętość: jedna grupa `objetosc` albo strefa + RESZTA
    (fragmentacja OCC; strefa musi leżeć w domenie, inaczej E_GEOMETRIA — K06.7).
    Ściany: każda grupa z karty wybierana płaszczyzną {os, wartosc_m} (obwiednia ściany OCC na tej płaszczyźnie) albo `reszta`
    (pozostały brzeg). Grupy z `pomin` nie są tworzone (przypadek błędny). Mapa Gmsh: encje OCC, liczby elementów, V_geo i A_geo z OCC."""
    import gmsh

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h = float(spec["h_m"])
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(spec["id"])
        occ = gmsh.model.occ
        if geo["ksztalt"] == "prostopadloscian":
            dom = occ.addBox(*geo["origin_m"], *geo["dims_m"])
        elif geo["ksztalt"] == "walec":
            os_ = [float(x) for x in geo["os"]]
            if os_ not in OSIE_WALCA:  # K06.7: oś równoległa do osi układu (+x, +y, +z); dla +z argumenty jak w K05.3
                raise SiatkaError("E_GEOMETRIA", f"walec: obsługiwane osie {OSIE_WALCA}, jest {os_}")
            L = float(geo["dlugosc_m"])
            dom = occ.addCylinder(*geo["srodek_podstawy_m"], os_[0] * L, os_[1] * L, os_[2] * L, geo["promien_m"])
        elif geo["ksztalt"] == "dwa_walce":
            # K08.4 (R-E3-1, gałąź dla nowego kształtu): dwa walce o promieniu r, osie +x (długość L1) i +z (L2) przecinające się
            # w początku ramy, w środkach długości — ta sama konstrukcja OCC co model geometryczny K08.2 (`k08_2.zbuduj`)
            r, L1, L2 = float(geo["r"]), float(geo["L1"]), float(geo["L2"])
            wa = occ.addCylinder(-L1 / 2, 0, 0, L1, 0, 0, r)
            wb = occ.addCylinder(0, 0, -L2 / 2, 0, 0, L2, r)
            fz, _ = occ.fuse([(3, wa)], [(3, wb)])
            vols = [t for d, t in fz if d == 3]
            if len(vols) != 1:
                raise SiatkaError("E_GEOMETRIA", f"dwa_walce: fuzja dała {len(vols)} brył")
            dom = vols[0]
        else:
            raise SiatkaError("E_GEOMETRIA", f"nieobsługiwany kształt domeny {geo.get('ksztalt')!r}")
        if strefa is not None:
            st = occ.addBox(*strefa["origin_m"], *strefa["dims_m"])
            occ.synchronize()
            V_dom = occ.getMass(3, dom)
            _, mp = occ.fragment([(3, dom)], [(3, st)])
            occ.synchronize()
            V_po = sum(occ.getMass(3, t) for d, t in gmsh.model.getEntities(3))
            if abs(V_po / V_dom - 1.0) > TOL_STREFY:  # K06.7: strefa wystająca poza domenę powiększyłaby domenę bez błędu
                raise SiatkaError("E_GEOMETRIA", f"strefa {strefa.get('nazwa')!r} poza domeną: V po fragmentacji {V_po!r} m³, domena {V_dom!r} m³")
            v_s = sorted(t for d, t in mp[1] if d == 3)
            v_r = sorted(t for d, t in mp[0] if d == 3 and t not in v_s)
            if not v_s or not v_r:
                raise SiatkaError("E_GEOMETRIA", f"fragmentacja: strefa {v_s}, reszta {v_r}")
            obj = {strefa["nazwa"]: v_s, RESZTA: v_r}
        else:
            occ.synchronize()
            obj = {objetosc: [dom]}
        wszystkie = [t for v in obj.values() for t in v]
        brzeg = sorted(t for d, t in gmsh.model.getBoundary([(3, t) for t in wszystkie], combined=True, oriented=False))
        sc, wolne = {}, list(brzeg)
        for g in grupy_scian:
            if g.get("reszta"):
                continue
            pl = g["plaszczyzna"]
            sc[g["nazwa"]] = [f for f in brzeg if _na_plaszczyznie(gmsh.model.getBoundingBox(2, f), pl["os"], float(pl["wartosc_m"]))]
            wolne = [f for f in wolne if f not in sc[g["nazwa"]]]
        for g in grupy_scian:
            if g.get("reszta"):
                sc[g["nazwa"]] = wolne
        grupy = {}
        for nazwa, vols in obj.items():
            grupy[nazwa] = {"wymiar": 3, "tag_fizyczny": gmsh.model.addPhysicalGroup(3, vols, name=nazwa), "encje": vols,
                            "V_geo_m3": sum(occ.getMass(3, t) for t in vols)}
        for nazwa, fs in sc.items():
            if nazwa in pomin:
                continue
            if not fs:
                raise SiatkaError("E_GEOMETRIA", f"grupa ścian {nazwa!r}: brak ściany OCC")
            grupy[nazwa] = {"wymiar": 2, "tag_fizyczny": gmsh.model.addPhysicalGroup(2, fs, name=nazwa), "encje": fs,
                            "A_geo_m2": sum(occ.getMass(2, f) for f in fs)}
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25 * h)
        gmsh.model.mesh.generate(3)
        for nazwa, g in grupy.items():
            g["n_elementow"] = sum(len(tg) for e in g["encje"] for tg in gmsh.model.mesh.getElements(g["wymiar"], e)[1])
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        msh = out_dir / f"{spec['id']}.msh"
        gmsh.write(str(msh))
        wersja = gmsh.__version__
    finally:
        gmsh.finalize()
    mapa_j = {"siatka": spec, "gmsh": wersja, "plik": msh.name, "grupy": grupy, "pominiete": list(pomin), "jednostki": "m, m², m³",
              "uwaga": "V_geo i A_geo z geometrii OCC (wzorzec pola i objętości adaptera); liczby elementów z Gmsh"}
    (out_dir / "mapa_gmsh.json").write_text(json.dumps(mapa_j, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"msh": msh, "mapa": mapa_j}


def panel_fea(geo: dict, plaszczyzna: dict, spec: dict, out_dir: Path, nazwa: str) -> dict:
    """Siatka 2D płata (czworokąty transfinite, h z karty) na ścianie domeny prostopadłościennej wskazanej płaszczyzną.
    Zwraca węzły (numery Gmsh, współrzędne), elementy (numery Gmsh, węzły w kolejności Gmsh) i A_geo z OCC.
    Zapisuje też surowy eksport INP Gmsh (`<id>_gmsh.inp`, numeracja i zbiory Gmsh) jako artefakt porównawczy."""
    import gmsh

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h = float(spec["h_m"])
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(spec["id"])
        occ = gmsh.model.occ
        dom = occ.addBox(*geo["origin_m"], *geo["dims_m"])
        occ.synchronize()
        fs = [f for _, f in gmsh.model.getBoundary([(3, dom)], oriented=False)
              if _na_plaszczyznie(gmsh.model.getBoundingBox(2, f), plaszczyzna["os"], float(plaszczyzna["wartosc_m"]))]
        if len(fs) != 1:
            raise SiatkaError("E_GEOMETRIA", f"płat {nazwa}: {len(fs)} ścian OCC na płaszczyźnie {plaszczyzna}")
        f = fs[0]
        A_geo = occ.getMass(2, f)
        for _, c in gmsh.model.getBoundary([(2, f)], oriented=False):
            a = gmsh.model.getBoundingBox(1, c)
            gmsh.model.mesh.setTransfiniteCurve(c, max(2, round(math.dist(a[:3], a[3:]) / h) + 1))
        gmsh.model.mesh.setTransfiniteSurface(f)
        gmsh.model.mesh.setRecombine(2, f)
        gmsh.model.addPhysicalGroup(2, [f], name=nazwa)
        gmsh.model.mesh.generate(2)
        ntag, xyz, _ = gmsh.model.mesh.getNodes(2, f, includeBoundary=True)
        et, etag, enod = gmsh.model.mesh.getElements(2, f)
        if len(et) != 1 or gmsh.model.mesh.getElementProperties(et[0])[3] != 4:
            raise SiatkaError("E_GEOMETRIA", f"płat {nazwa}: oczekiwano samych czworokątów, typy {list(et)}")
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.option.setNumber("Mesh.SaveGroupsOfNodes", 1)
        raw = out_dir / f"{spec['id']}_gmsh.inp"
        gmsh.write(str(raw))
        wersja = gmsh.__version__
    finally:
        gmsh.finalize()
    return {"wezly_id": [int(t) for t in ntag], "wezly_xyz": [[float(v) for v in xyz[3 * i:3 * i + 3]] for i in range(len(ntag))],
            "elementy_id": [int(t) for t in etag[0]], "elementy_wezly": [[int(v) for v in enod[0][4 * i:4 * i + 4]] for i in range(len(etag[0]))],
            "A_geo_m2": A_geo, "gmsh": wersja, "surowy_inp": raw, "plaszczyzna": plaszczyzna}

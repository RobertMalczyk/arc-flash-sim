"""Przebieg K15.2b (B2, część 2) — siatka CFD (polyMesh ze strefami i płatami) i siatka FEA panelu z mesh_id; T02, T37; widok do sceny C2.

Uruchomienie:  python -X utf8 -m arcflash.k15_2b [--runs runs]
Kryteria: raporty/K15_2b_specyfikacja.md. Model geometryczny i odmowy karty z K15.2a (`k15_2a.wczytaj_karte`, `k15_2a.zbuduj_model`).
Encje opisuje się z plików eksportu (polyMesh, INP) parserami M04 (`encje`), wzorzec V i pól z wymiarów karty (K15.2a §3) i z OCC.
Przypadki błędne to kopie plików eksportu w `bledne/`; adapter odrzuca, nic nie trafia do `przekazanie/`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from . import cfd, encje, k05_3, k15_2a, port_cfd
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

KARTA_SIATEK_REL = "inputs/przypadki/V3-DEMO/siatki.json"
SPEC_REL = "raporty/K15_2b_specyfikacja.md"
LIMIT_V = 0.01      # T02: ≤ 1% V
LIMIT_A = 0.01      # T37: błąd pola ≤ 1%
PARY_PORTOW = (("otwor_przegrody_wyl", "otwor_przegrody_luk"), ("klapa_luk", "klapa_otoczenie"))


class K152bError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _json(p: Path, d: dict) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                       encoding="utf-8")


def _e(x, ref) -> float:
    return abs(float(x) - float(ref)) / abs(float(ref)) if x is not None else float("inf")


def deklaracje(geo: dict) -> list[dict]:
    """Karta → deklaracje encji CFD: strefy wymagane; płaty z normalną z karty; ściany regionów „na zewnątrz”."""
    return ([{"nazwa": rn, "rodzaj": "cellZone", "wymagana": True} for rn in geo["regiony"]]
            + [{"nazwa": p["nazwa"], "rodzaj": "patch", "wymagana": True, "normalna": p["normalna"]} for p in geo["platy"]]
            + [{"nazwa": s, "rodzaj": "patch", "wymagana": True, "normalna": "na_zewnatrz"} for s in geo["sciany"].values()])


# ======================= CFD =======================
def rozmiary_cfd(geo: dict, h_obudowa: float, h_otoczenie: float) -> dict:
    """Rozmiar w punktach OCC: h_otoczenie dla punktów otoczenia powyżej dachu albo poza obrysem obudowy (narożniki podłogi
    otoczenia), h_obudowa dla pozostałych (obudowa i prostokąt klapy na podłodze otoczenia). Poprawka wobec k15_2a._rozmiary,
    które klasyfikowało tylko po z (narożniki podłogi otoczenia dostawały h_obudowa: 100 tys. ze 181 tys. komórek otoczenia
    w pasie 0,5 m nad podłogą, przebieg roboczy 2026-12-14 19:06)."""
    import gmsh
    tol = k15_2a.TOL_BB
    gmsh.option.setNumber("Mesh.MeshSizeMax", h_otoczenie)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25 * h_obudowa)
    ile = {"otoczenie": 0, "obudowa": 0}
    for _, p in gmsh.model.getEntities(0):
        x, y, z = gmsh.model.getValue(0, p, [])
        poza_obrysem = x < -tol or x > geo["W"] + tol or y < -tol or y > geo["L"] + tol
        w_ot = z > geo["H"] + tol or (poza_obrysem and z >= geo["H"] - tol)
        gmsh.model.mesh.setSize([(0, p)], h_otoczenie if w_ot else h_obudowa)
        ile["otoczenie" if w_ot else "obudowa"] += 1
    return ile


def siatka_cfd(geo: dict, s: dict, out_dir: Path) -> dict:
    """Gmsh 3D tet na modelu OCC K15.2a (rozmiar w obudowie i w otoczeniu z karty siatek) → MSH 2.2; liczby elementów grup."""
    import gmsh
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(s["id"])
        grupy = k15_2a.zbuduj_model(geo)
        punkty = rozmiary_cfd(geo, float(s["h_obudowa_m"]), float(s["h_otoczenie_m"]))
        gmsh.model.mesh.generate(3)
        for g in grupy.values():
            g["n_elementow"] = sum(len(tg) for e in g["encje"] for tg in gmsh.model.mesh.getElements(g["wymiar"], e)[1])
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        msh = out_dir / f"{s['id']}.msh"
        gmsh.write(str(msh))
        wersja = gmsh.__version__
    finally:
        gmsh.finalize()
    _json(out_dir / "mapa_gmsh.json", {"siatka": s, "gmsh": wersja, "grupy": grupy, "punkty_rozmiar": punkty})
    return {"msh": msh, "grupy": grupy, "gmsh": wersja, "punkty_rozmiar": punkty}


def eksport_cfd(geo: dict, s: dict, rama: dict, d: Path) -> dict:
    g = siatka_cfd(geo, s, d / "gmsh")
    case = d / "case"
    patche = [p["nazwa"] for p in geo["platy"]] + list(geo["sciany"].values())
    imp = cfd.importuj_nazwane(g["msh"], case, patche)
    if imp["kod"] != 0:
        raise K152bError("E_IMPORT", f"import OpenFOAM: kod {imp['kod']}")
    dekl = deklaracje(geo)
    opis = encje.opisz_polymesh(case, geo["case_id"], s["id"], dekl)
    geom = {n: ({"V_geo_m3": x["V_geo_m3"]} if x["wymiar"] == 3 else {"A_geo_m2": x["A_geo_m2"]}) for n, x in g["grupy"].items()}
    mapa = encje.mapa_eksportu(opis, geom, s, rama)
    return {"gmsh": g, "case": case, "import": imp, "deklaracje": dekl, "opis": opis, "mapa": mapa, "geom": geom,
            "bledy": encje.sprawdz_eksport(mapa, opis, dekl)}


# ======================= FEA =======================
def siatka_panelu(geo: dict, s: dict, out_dir: Path) -> dict:
    """Prostokąt panelu z karty → czworokąty transfinite (h z karty siatek); węzły i elementy w numeracji Gmsh, A_geo z OCC."""
    import gmsh
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = next(x for x in geo["platy"] if x["nazwa"] == geo["panel"]["nazwa"])
    h = float(s["h_m"])
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(s["id"])
        occ = gmsh.model.occ
        f = k15_2a._prostokat(occ, p["os"], p["wartosc"], p["lo2"], p["hi2"], np.zeros(3))
        occ.synchronize()
        A_geo = occ.getMass(2, f)
        for _, c in gmsh.model.getBoundary([(2, f)], oriented=False):
            a = gmsh.model.getBoundingBox(1, c)
            gmsh.model.mesh.setTransfiniteCurve(c, max(2, round(math.dist(a[:3], a[3:]) / h) + 1))
        gmsh.model.mesh.setTransfiniteSurface(f)
        gmsh.model.mesh.setRecombine(2, f)
        gmsh.model.addPhysicalGroup(2, [f], name=p["nazwa"])
        gmsh.model.mesh.generate(2)
        ntag, xyz, _ = gmsh.model.mesh.getNodes(2, f, includeBoundary=True)
        et, etag, enod = gmsh.model.mesh.getElements(2, f)
        if len(et) != 1 or gmsh.model.mesh.getElementProperties(et[0])[3] != 4:
            raise K152bError("E_GEOMETRIA", f"panel: oczekiwano samych czworokątów, typy {list(et)}")
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.option.setNumber("Mesh.SaveGroupsOfNodes", 1)
        raw = out_dir / f"{s['id']}_gmsh.inp"
        gmsh.write(str(raw))
    finally:
        gmsh.finalize()
    return {"wezly_id": [int(t) for t in ntag], "wezly_xyz": [[float(v) for v in xyz[3 * i:3 * i + 3]] for i in range(len(ntag))],
            "elementy_id": [int(t) for t in etag[0]], "elementy_wezly": [[int(v) for v in enod[0][4 * i:4 * i + 4]] for i in range(len(etag[0]))],
            "A_geo_m2": A_geo, "surowy_inp": raw, "nazwa": p["nazwa"], "normalna": p["normalna"]}


def eksport_fea(path: Path, pf: dict, geo: dict, s: dict, rama: dict, przenumeruj: bool) -> dict:
    ex = encje.eksport_inp(path, pf["wezly_id"], pf["wezly_xyz"], pf["elementy_id"], pf["elementy_wezly"], pf["nazwa"], s["element"],
                           pf["normalna"], geo["case_id"], s["id"], s["przenumerowanie"] if przenumeruj else None)
    dekl = [{"nazwa": pf["nazwa"], "rodzaj": "ELSET+NSET", "wymagana": True, "normalna": pf["normalna"]}]
    opis = encje.opisz_inp(path, geo["case_id"], s["id"], dekl)
    mapa = encje.mapa_eksportu(opis, {pf["nazwa"]: {"A_geo_m2": pf["A_geo_m2"]}}, s, rama)
    return {"eksport": ex, "opis": opis, "mapa": mapa, "deklaracje": dekl, "bledy": encje.sprawdz_eksport(mapa, opis, dekl)}


# ======================= przypadki błędne =======================
def przypadki_bledne(out: Path, geo: dict, sc: dict, cf: dict, fR: dict, fB: dict, pf: dict, sf: dict, rama: dict) -> dict:
    b = out / "bledne"
    b.mkdir()
    res = {}

    def zapisz(klucz, bledy, opis, oczek):
        kody = sorted({x["kod"] for x in bledy})
        res[klucz] = {"opis": opis, "kody": kody, "kody_oczekiwane": oczek, "bledy": bledy, "odrzucony": bool(bledy),
                      "zgodny": bool(bledy) and set(oczek) <= set(kody)}

    dekl = cf["deklaracje"]
    c1 = k05_3._kopia_cfd(cf["case"], b / "D1_bez_strefy" / "case")
    st = cfd.czytaj_strefy(c1)
    k05_3._zapisz_strefy(c1 / "constant" / "polyMesh" / "cellZones", {n: v for n, v in st.items() if n != "przedzial_luku"})
    o1 = encje.opisz_polymesh(c1, geo["case_id"], sc["id"], dekl)
    zapisz("D1", encje.sprawdz_eksport(encje.mapa_eksportu(o1, cf["geom"], sc, rama), o1, dekl),
           "strefa przedzial_luku usunięta z cellZones (mapa wydana z pliku)", ["E_BRAK_ENCJI", "E_POKRYCIE"])
    m2 = json.loads(json.dumps(fB["mapa"]))
    m2["encje"][pf["nazwa"]]["mesh_id"] = fR["mapa"]["mesh_id"]
    _json(b / "D2_stary_mesh_id" / "mapa_FEA.json", m2)
    zapisz("D2", encje.sprawdz_eksport(m2, fB["opis"], fB["deklaracje"]), "płat FEA_B w mapie z mesh_id FEA_R", ["E_MESH_ID"])
    c3 = k05_3._kopia_cfd(cf["case"], b / "D3_przemianowany_patch" / "case")
    pb = c3 / "constant" / "polyMesh" / "boundary"
    tx = pb.read_text(encoding="utf-8")
    if tx.count("klapa_luk\n") != 1:
        raise K152bError("E_GEOMETRIA", "D3: patch klapa_luk nie występuje dokładnie raz w boundary")
    pb.write_text(tx.replace("klapa_luk\n", "klapa_luk_x\n"), encoding="utf-8", newline="\n")
    o3 = encje.opisz_polymesh(c3, geo["case_id"], sc["id"], dekl)
    zapisz("D3", encje.sprawdz_eksport(cf["mapa"], o3, dekl), "patch klapa_luk przemianowany na klapa_luk_x w boundary", ["E_SIEROTA", "E_BRAK_ENCJI"])
    d4 = b / "D4_odwrocony_element"
    d4.mkdir()
    k05_3._przepisz_inp(Path(fB["eksport"]["plik"]), d4 / "FEA_B.inp", k05_3._odwroc_jeden, geo["case_id"], sf["id"])
    o4 = encje.opisz_inp(d4 / "FEA_B.inp", geo["case_id"], sf["id"], fB["deklaracje"])
    zapisz("D4", encje.sprawdz_eksport(encje.mapa_eksportu(o4, {pf["nazwa"]: {"A_geo_m2": pf["A_geo_m2"]}}, sf, rama), o4, fB["deklaracje"]),
           "pierwszy element FEA_B z odwróconą kolejnością węzłów", ["E_ORIENTACJA"])
    return {"status": "PASS" if all(v["zgodny"] for v in res.values()) else "FAIL", "przypadki": res,
            "n_zgodnych": sum(v["zgodny"] for v in res.values()), "n": len(res)}


# ======================= kontrole =======================
def kontrole_cfd(geo: dict, cf: dict) -> dict:
    wz = k15_2a.wzorzec(geo)
    op, cm, pi = cf["opis"], cf["import"]["checkMesh"], cf["import"]["patchIntegrate"]
    k2 = {rn: {"wzorzec_m3": wz["V_m3"][rn], "suma_komorek_m3": op["encje"][rn]["V_m3"], "checkMesh_m3": (cm["strefy"].get(rn) or {}).get("V_m3"),
               "n_komorek": op["encje"][rn]["n_komorek"], "e_suma": _e(op["encje"][rn]["V_m3"], wz["V_m3"][rn]),
               "e_checkMesh": _e((cm["strefy"].get(rn) or {}).get("V_m3"), wz["V_m3"][rn])} for rn in geo["regiony"]}
    ok2 = all(v["e_suma"] <= LIMIT_V and v["e_checkMesh"] <= LIMIT_V for v in k2.values())
    strefy = sorted(n for n, e in op["encje"].items() if e["rodzaj"] == "cellZone")
    patche = sorted(n for n, e in op["encje"].items() if e["rodzaj"] == "patch")
    oczek_p = sorted([p["nazwa"] for p in geo["platy"]] + list(geo["sciany"].values()))
    pk = op["pokrycie"]
    ok3 = (strefy == sorted(geo["regiony"]) and patche == oczek_p and cm["mesh_ok"] and cm["n_bledow_gwiazdka"] == 0 and cm["n_nieudanych"] == 0
           and pk["komorki_bez_strefy"] == 0 and pk["komorki_w_wielu_strefach"] == 0)
    k3 = {"status": "PASS" if ok3 else "FAIL", "strefy": strefy, "patche": patche, "oczekiwane_patche": oczek_p, "mesh_ok": cm["mesh_ok"],
          "n_bledow_gwiazdka": cm["n_bledow_gwiazdka"], "n_nieudanych": cm["n_nieudanych"], "n_komorek": op["n_komorek"],
          "n_komorek_checkMesh": cm["n_komorek"], "komorki_bez_strefy": pk["komorki_bez_strefy"], "komorki_w_wielu_strefach": pk["komorki_w_wielu_strefach"],
          "min_V_komorki_m3": pk["min_V_komorki_m3"]}
    pola = {}
    for n in oczek_p:
        e = op["encje"][n]
        A_geo = cf["geom"][n]["A_geo_m2"]
        pola[n] = {"parser_m2": e["pole_m2"], "A_geo_m2": A_geo, "patchIntegrate_m2": (pi.get(n) or {}).get("pole_m2"),
                   "e_geo": _e(e["pole_m2"], A_geo), "e_patchIntegrate": _e((pi.get(n) or {}).get("pole_m2"), e["pole_m2"]),
                   "zwrot_zgodny": f"{e['orientacja']['n_zgodnych']}/{e['n_scian']}", "na_zewnatrz": f"{e['na_zewnatrz']}/{e['n_scian']}"}
    ok4 = not cf["bledy"] and all(v["e_geo"] <= LIMIT_A and v["e_patchIntegrate"] <= LIMIT_A for v in pola.values())
    k4 = {"status": "PASS" if ok4 else "FAIL", "bledy_adaptera": cf["bledy"], "pola": pola,
          "sciany_brzegowe_na_zewnatrz": f"{pk['sciany_brzegowe_na_zewnatrz']}/{pk['sciany_brzegowe']}", "mesh_id": op["mesh_id"]}
    k5 = {}
    for a, b in PARY_PORTOW:
        try:
            k5[f"{a}/{b}"] = {"przyjeta": True, **port_cfd.sprawdz_pare(cf["case"], a, b)}
        except port_cfd.PortCfdError as ex:
            k5[f"{a}/{b}"] = {"przyjeta": False, "kod": ex.kod, "komunikat": str(ex)}
    V = cfd.oss.read_foam_scalar_field(Path(cf["case"]) / "0" / "V")
    try:
        obj = port_cfd.sprawdz_objetosci(V, cfd.czytaj_strefy(cf["case"]), wz["V_m3"])
    except port_cfd.PortCfdError as ex:
        obj = {"kod": ex.kod, "komunikat": str(ex)}
    return {"K2": {"status": "PASS" if ok2 else "FAIL", "limit": LIMIT_V, "strefy": k2, "port_cfd_objetosci_B3": obj}, "K3": k3, "K4": k4,
            "K5": {"status": "PASS" if all(v["przyjeta"] for v in k5.values()) else "FAIL", "pary": k5}}


def kontrola_fea(fR: dict, fB: dict, pf: dict, tozs: dict) -> dict:
    out = {}
    for kl, f in (("FEA_R", fR), ("FEA_B", fB)):
        e = f["opis"]["encje"][pf["nazwa"]]
        out[kl] = {"mesh_id": f["mapa"]["mesh_id"], "naglowek_mesh_id": f["opis"]["naglowek_mesh_id"], "bledy": f["bledy"],
                   "n_elementow": e["n_elementow"], "n_wezlow": e["n_wezlow"], "pole_m2": e["pole_m2"], "e_pole": _e(e["pole_m2"], pf["A_geo_m2"]),
                   "zwrot_zgodny": f"{e['orientacja']['n_zgodnych']}/{e['n_elementow']}", "nset_rowny_wezlom": e["nset_rowny_wezlom"],
                   "odwrocone_przez_M04": f["eksport"]["odwrocone_przez_M04"]}
    ok = (all(not v["bledy"] and v["e_pole"] <= LIMIT_A for v in out.values()) and tozs["te_same_wezly"] and tozs["te_same_elementy"]
          and tozs["zachowane_numery_wezlow"] < 1 and fR["mapa"]["mesh_id"] != fB["mapa"]["mesh_id"])
    return {"status": "PASS" if ok else "FAIL", **out, "tozsamosc": tozs, "A_geo_m2": pf["A_geo_m2"]}


# ======================= widok =======================
def _plot(out: Path, res: dict, geo: dict, cf: dict, fB: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    pm = encje.czytaj_polymesh(cf["case"])
    fig, ax = plt.subplots(1, 3, figsize=(20, 7.5))
    a = ax[0]
    C = np.asarray(encje._pole_wektor(Path(cf["case"]) / "0" / "C", pm["n_cells"]))
    st = pm["cellZones"]
    xc = geo["klapa"]["srodek_xy_m"][0]
    for n, col in (("przedzial_wylacznika", "#1c7ed6"), ("przedzial_luku", "#e03131"), ("otoczenie", "#868e96")):
        c = C[st[n]]
        sel = np.abs(c[:, 0] - xc) < (0.05 if n != "otoczenie" else 0.3)
        a.scatter(c[sel, 1], c[sel, 2], s=1.5 if n != "otoczenie" else 3, color=col, label=f"{n}: {st[n].size} komórek")
    for nm, col in (("panel_y_max", "#e8590c"), ("klapa_luk", "#1971c2"), ("otwor_przegrody_luk", "#2f9e44")):
        b = pm["boundary"][nm]
        P = pm["points"][np.unique(np.concatenate(pm["faces"][b["startFace"]:b["startFace"] + b["nFaces"]]))]
        a.plot([P[:, 1].min(), P[:, 1].max()], [P[:, 2].min(), P[:, 2].max()] if nm != "klapa_luk" else [geo["H"]] * 2, color=col, lw=4, label=nm)
    a.set(xlim=(-0.6, 2.6), ylim=(-0.2, 4.0), aspect="equal", xlabel="y [m]", ylabel="z [m]",
          title=f"CFD {res['siatki']['CFD']['id']}: środki komórek w pasie x ≈ {xc} m (strefy)\nmesh_id {res['kontrole']['K4']['mesh_id']}")
    a.legend(fontsize=7, loc="upper right")
    a = ax[1]
    b = pm["boundary"]["panel_y_max"]
    fs = pm["faces"][b["startFace"]:b["startFace"] + b["nFaces"]]
    a.add_collection(PolyCollection([pm["points"][f][:, [0, 2]] for f in fs], facecolor="none", edgecolor="C0", lw=0.5))
    fe = encje.czytaj_inp(Path(fB["eksport"]["plik"]))
    a.add_collection(PolyCollection([np.array([fe["wezly"][n] for n in e["wezly"]])[:, [0, 2]] for e in fe["elementy"].values()],
                                    facecolor="none", edgecolor="C3", lw=0.5, ls="--"))
    a.plot([], [], "C0-", label=f"CFD tet: {len(fs)} ścian")
    a.plot([], [], "C3--", label=f"FEA S4: {len(fe['elementy'])} el. (mesh_id {res['kontrole']['K6']['FEA_B']['mesh_id'].split(':')[-1]})")
    a.set(xlim=(0.05, 0.86), ylim=(0.6, 1.7), aspect="equal", xlabel="x [m]", ylabel="z [m]",
          title=f"panel_y_max (y = {geo['L']} m, n = +y): dwie niezgodne siatki\npole CFD {res['kontrole']['K4']['pola']['panel_y_max']['parser_m2']:.6f}, "
                f"FEA {res['kontrole']['K6']['FEA_B']['pole_m2']:.6f} m²; para: {'przyjęta' if res['kontrole']['K7']['przyjeta'] else 'odrzucona'}")
    a.legend(fontsize=7, loc="upper right")
    a = ax[2]
    a.axis("off")
    k = res["kontrole"]
    lin = [f"T02: {res['T02']}   T37: {res['T37']}", "", "V stref (Σ V komórek) wobec karty:"]
    lin += [f"  {n}: {v['suma_komorek_m3']:.9f} m³ (karta {v['wzorzec_m3']:.9f}), e {v['e_suma']:.1e}, {v['n_komorek']} kom."
            for n, v in k["K2"]["strefy"].items()]
    lin += [f"checkMesh: Mesh OK {k['K3']['mesh_ok']}, *** {k['K3']['n_bledow_gwiazdka']}, nieudane {k['K3']['n_nieudanych']}",
            f"ściany brzegowe na zewnątrz {k['K4']['sciany_brzegowe_na_zewnatrz']}", "", "Pola płatów (parser / OCC):"]
    lin += [f"  {n}: {v['parser_m2']:.6f} / {v['A_geo_m2']:.6f} m², zwrot {v['zwrot_zgodny']}" for n, v in k["K4"]["pola"].items()]
    lin += ["", "Pary portów: " + ", ".join(f"{p} {'OK' if v['przyjeta'] else v['kod']}" for p, v in k["K5"]["pary"].items()), "",
            "Przypadki błędne (adapter):"] + [f"  {x}: {v['kody']}" for x, v in res["D"]["przypadki"].items()]
    a.text(0, 1, "\n".join(lin), va="top", family="monospace", fontsize=7.5)
    fig.suptitle(f"K15.2b / V3-DEMO — siatki CFD i FEA z mesh_id (pokaz techniczny V3, geometria demo)  run_id: {res['run_id']}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "K15_2b_siatki.png", dpi=105)
    plt.close(fig)


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K15.2b-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    ks = json.loads((root / KARTA_SIATEK_REL).read_text(encoding="utf-8"))
    geo = k15_2a.wczytaj_karte(root / ks["karta"], root)
    sc, sf, rama = ks["CFD"], ks["FEA"], ks["rama"]
    nist = json.loads((root / ks["karta"]).read_text(encoding="utf-8"))["zrodlo"]["karta"]
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.2b siatki CFD i FEA V3 z mesh_id (T02, T37)", "rodzaj": "TECH",
           "etykieta": "pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4)",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(root / r) for r in (KARTA_SIATEK_REL, ks["karta"], nist, cfd.SKRYPT_NAZWANE_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_2b"] + sys.argv[1:]),
           "siatki": {"CFD": sc, "FEA": sf}, "kontrole": {}}
    cf = eksport_cfd(geo, sc, rama, out / "CFD")
    res["CFD"] = {"case": "CFD/case", "msh": f"CFD/gmsh/{cf['gmsh']['msh'].name}", "mesh_id": cf["opis"]["mesh_id"], "gmsh": cf["gmsh"]["gmsh"],
                  "grupy_gmsh": {n: {kk: v for kk, v in x.items() if kk != "encje"} for n, x in cf["gmsh"]["grupy"].items()},
                  "import": {kk: cf["import"][kk] for kk in ("kod", "czas_s", "checkMesh", "patchIntegrate")}, "encje": cf["opis"]["encje"],
                  "pokrycie": cf["opis"]["pokrycie"]}
    res["kontrole"].update(kontrole_cfd(geo, cf))
    pf = siatka_panelu(geo, sf, out / "FEA" / "gmsh")
    fR = eksport_fea(out / "FEA" / "FEA_R.inp", pf, geo, sf, rama, False)
    fB = eksport_fea(out / "FEA" / "FEA_B.inp", pf, geo, sf, rama, True)
    res["kontrole"]["K6"] = kontrola_fea(fR, fB, pf, k05_3.tozsamosc(out / "FEA" / "FEA_R.inp", out / "FEA" / "FEA_B.inp"))
    para = ks["para_panelu"]
    bp = encje.sprawdz_pare(cf["mapa"], fB["mapa"], para) if not (cf["bledy"] or fB["bledy"]) else [{"kod": "E_EKSPORT", "opis": "eksport odrzucony"}]
    prz = out / "przekazanie"
    prz.mkdir()
    if not bp:
        _json(prz / "para.json", {"para": para, "CFD": {"mesh_id": cf["mapa"]["mesh_id"], "encja": cf["mapa"]["encje"][para["CFD"]]},
                                  "FEA": {"mesh_id": fB["mapa"]["mesh_id"], "encja": fB["mapa"]["encje"][para["FEA"]]}, "rama": rama,
                                  "uwaga": "przyjęte do mapowania obciążeń panelu (M12 → CCX, B4)"})
    res["kontrole"]["K7"] = {"status": "PASS" if not bp else "FAIL", "przyjeta": not bp, "bledy": bp,
                             "opublikowane": sorted(p.name for p in prz.iterdir())}
    _json(out / "mapa_encji.json", {"case_id": geo["case_id"], "rama": rama, "eksporty": {"CFD": cf["mapa"], "FEA": fB["mapa"]}, "pary": [para],
                                    "poprzednie": {"FEA": {"mesh_id": fR["mapa"]["mesh_id"], "plik": "FEA/FEA_R.inp", "uwaga": "numeracja Gmsh"}}})
    res["D"] = przypadki_bledne(out, geo, sc, cf, fR, fB, pf, sf, rama)
    k = res["kontrole"]
    res["T02"] = "PASS" if k["K2"]["status"] == "PASS" and k["K3"]["status"] == "PASS" else "FAIL"
    res["T37"] = "PASS" if all(k[c]["status"] == "PASS" for c in ("K4", "K5", "K6", "K7")) and res["D"]["status"] == "PASS" else "FAIL"
    try:
        _plot(out, res, geo, cf, fB)
        k["K8"] = {"status": "ZAPIS", "plik": "K15_2b_siatki.png", "sha256": sha256_file(out / "K15_2b_siatki.png")}
    except Exception as e:  # widok nie jest kryterium (lekcja K03.3)
        k["K8"] = {"status": "BRAK", "blad": repr(e)}
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".msh", ".json", ".inp") or p.name in encje.PLIKI_POLYMESH + ("V", "C") or p.name.startswith("log."))}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _json(out / "results.json", res)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

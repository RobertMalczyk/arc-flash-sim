"""Przebieg K05.3 — T02 Geometria i grupy + T37 Mesh Manager (M04; F02, F08): tożsamość encji po eksporcie; U6 w T18.

Uruchomienie:  python -X utf8 -m arcflash.k05_3 [--runs runs]
Kryteria: raporty/K05_3_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/T02_T37_wzorzec.json, technical-oracles.json).
T02: walec (karta TECH) → Gmsh z nazwanymi grupami → gmshToFoam → checkMesh, V, C, patchIntegrate → opis z plików → mapa → adapter.
T37: płat x_max karty REF-BOX → CFD (polyMesh) i FEA (INP, numeracja Gmsh i przenumerowana) → mapa encji → adapter → para.
Przypadki błędne to kopie plików eksportu w `T37/bledne/`; adapter odrzuca, nic nie trafia do `przekazanie/`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from . import cfd, encje, k04_2, k05_1, siatka
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

KARTA02_REL = "inputs/fixture_TECH/T02/case_T02.json"
KARTA37_REL = "inputs/fixture_TECH/T37/case_T37.json"
SPEC_REL = "raporty/K05_3_specyfikacja.md"
LIMIT_V = 0.01      # T02: ≤1% V
LIMIT_A = 0.01      # T37: błąd pola ≤1%
TOL_ODCZYTOW = 1e-6


def _karta(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _zapisz(path: Path, d: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(k05_1._jsonable(d), indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _e(x, ref) -> float:
    return abs(float(x) - float(ref)) / abs(float(ref))


# ======================= T02: walec, trzy siatki =======================
def _deklaracje_t02(k: dict) -> list[dict]:
    return [{"nazwa": k["grupy"]["objetosc"]["nazwa"], "rodzaj": "cellZone", "wymagana": True}] + \
           [{"nazwa": s["nazwa"], "rodzaj": "patch", "wymagana": True, "normalna": s["normalna"]} for s in k["grupy"]["sciany"]]


def galaz_t02(out: Path, k: dict, spec: dict) -> dict:
    d = out / "T02" / spec["id"]
    geo = k["domena"]
    g = siatka.zbuduj_grupy(geo, spec, d / "gmsh", k["grupy"]["sciany"], objetosc=k["grupy"]["objetosc"]["nazwa"],
                            pomin=tuple(spec.get("pomin_grupy", ())))
    case = d / "case"
    imp = cfd.importuj_nazwane(g["msh"], case, [s["nazwa"] for s in k["grupy"]["sciany"]])
    wy = {"siatka": spec, "msh": k05_1._rel(g["msh"], out), "case": k05_1._rel(case, out),
          "gmsh_grupy": {n: {kk: v for kk, v in x.items() if kk != "encje"} for n, x in g["mapa"]["grupy"].items()},
          "import": {kk: imp[kk] for kk in ("kod", "czas_s", "checkMesh", "patchIntegrate")}}
    if imp["kod"] != 0:
        return wy | {"status": "BLOCKED", "przyczyna": f"import OpenFOAM: kod {imp['kod']}",
                     "warunek_odblokowania": "naprawić OpenFOAM v2312 w WSL (tools/wsl/instaluj_T29.sh), powtórzyć K05.3"}
    dekl = _deklaracje_t02(k)
    os_walca = (geo["srodek_podstawy_m"], geo["os"])
    opis = encje.opisz_polymesh(case, k["case_id"], spec["id"], dekl, os_walca)
    mapa = encje.mapa_eksportu(opis, g["mapa"]["grupy"], spec, k["rama"])
    _zapisz(d / "mapa_encji.json", mapa)
    _zapisz(d / "opis_z_plikow.json", opis)
    bledy = encje.sprawdz_eksport(mapa, opis, dekl)
    r, L = float(geo["promien_m"]), float(geo["dlugosc_m"])
    V_an = math.pi * r * r * L                       # πr²L z wymiarów karty (wejście), nie z pliku wzorca
    A_an = {"dno": math.pi * r * r, "pokrywa": math.pi * r * r, "sciana_boczna": 2 * math.pi * r * L}
    gaz = k["grupy"]["objetosc"]["nazwa"]
    cm = imp["checkMesh"]
    odczyty = {"suma_komorek": opis["brzeg"]["V_suma_komorek_m3"], "checkMesh_strefa": (cm["strefy"].get(gaz) or {}).get("V_m3"),
               "dywergencja_brzegu": opis["brzeg"]["V_dywergencja_m3"]}
    e_V = _e(odczyty["suma_komorek"], V_an)
    wy.update(status="OBLICZONE", mapa=k05_1._rel(d / "mapa_encji.json", out), bledy=bledy, przyjety=not bledy,
              kody=sorted({b["kod"] for b in bledy}), encje=opis["encje"], pokrycie=opis["pokrycie"], brzeg=opis["brzeg"],
              V={"analityczny_m3": V_an, "odczyty_m3": odczyty, "e_V": e_V, "limit": LIMIT_V, "ocena": "PASS" if e_V <= LIMIT_V else "FAIL",
                 "rozrzut_odczytow": max(_e(v, odczyty["suma_komorek"]) for v in odczyty.values() if v is not None)},
              pola={n: {"analityczne_m2": A_an[n], "parser_m2": opis["encje"][n]["pole_m2"], "e": _e(opis["encje"][n]["pole_m2"], A_an[n]),
                        "patchIntegrate_m2": imp["patchIntegrate"][n]["pole_m2"]}
                    for n in A_an if n in opis["encje"]},
              zle_komorki={"mesh_ok": cm["mesh_ok"], "n_bledow_gwiazdka": cm["n_bledow_gwiazdka"], "n_nieudanych": cm["n_nieudanych"],
                           "n_komorek_checkMesh": cm["n_komorek"], "n_elementow_gmsh": g["mapa"]["grupy"][gaz]["n_elementow"],
                           "min_V_komorki_m3": opis["pokrycie"]["min_V_komorki_m3"]})
    return wy


def zbieznosc(t02: dict, ids: list[str]) -> dict:
    w = [(t02[i]["siatka"]["h_m"], t02[i]["V"]["e_V"]) for i in ids if t02.get(i, {}).get("status") == "OBLICZONE"]
    rz = [math.log(w[j][1] / w[j + 1][1]) / math.log(w[j][0] / w[j + 1][0]) for j in range(len(w) - 1) if w[j + 1][1] > 0]
    return {"h_m": [a for a, _ in w], "e_V": [b for _, b in w], "maleje": len(w) == len(ids) and all(w[j + 1][1] < w[j][1] for j in range(len(w) - 1)),
            "rzad_obserwowany": rz}


# ======================= T37: płat REF-BOX, CFD + FEA =======================
def geometria37(k: dict) -> dict:
    rb = json.loads((ROOT / KARTA37_REL).parent.joinpath(k["geometria_z"]).resolve().read_text(encoding="utf-8"))
    dm = rb["dimensions_m"]
    dims = [float(dm["x"]), float(dm["y"]), float(dm["z"])]
    org = [float(v) for v in rb["origin_m"]]
    face = rb["panel"]["face"]
    i = "xyz".index(face[0])
    wart = org[i] + (dims[i] if face.endswith("max") else 0.0)
    return {"geo": {"ksztalt": "prostopadloscian", "origin_m": org, "dims_m": dims}, "plaszczyzna": {"os": face[0], "wartosc_m": wart},
            "normalna": [float(v) for v in rb["panel"]["normal"]], "case_id_zrodla": rb["case_id"]}


def deklaracje37(k: dict, g37: dict, strona: str) -> list[dict]:
    out = []
    for e in k[f"encje_{strona}"]:
        d = {kk: v for kk, v in e.items() if kk in ("nazwa", "rodzaj", "wymagana")}
        if e.get("plat"):
            d["normalna"] = g37["normalna"]
        elif e.get("reszta"):
            d["normalna"] = "na_zewnatrz"
        out.append(d)
    return out


def grupy_scian37(k: dict, g37: dict) -> list[dict]:
    return [{"nazwa": e["nazwa"], **({"plaszczyzna": g37["plaszczyzna"]} if e.get("plat") else {"reszta": True})}
            for e in k["encje_CFD"] if e["rodzaj"] == "patch"]


def eksport_cfd(d: Path, k: dict, g37: dict, spec: dict, pomin: tuple = ()) -> dict:
    g = siatka.zbuduj_grupy(g37["geo"], spec, d / "gmsh", grupy_scian37(k, g37), strefa=k["strefa"], pomin=pomin)
    case = d / "case"
    patche = [e["nazwa"] for e in k["encje_CFD"] if e["rodzaj"] == "patch"]
    imp = cfd.importuj_nazwane(g["msh"], case, patche)
    if imp["kod"] != 0:
        return {"status": "BLOCKED", "import": imp, "case": case}
    dekl = deklaracje37(k, g37, "CFD")
    opis = encje.opisz_polymesh(case, k["case_id"], spec["id"], dekl)
    mapa = encje.mapa_eksportu(opis, g["mapa"]["grupy"], spec, k["rama"])
    return {"status": "OBLICZONE", "gmsh": g, "import": imp, "case": case, "opis": opis, "mapa": mapa, "deklaracje": dekl,
            "bledy": encje.sprawdz_eksport(mapa, opis, dekl)}


def eksport_fea(path: Path, pf: dict, k: dict, g37: dict, nazwa: str, przenumeruj: bool, dekl: list[dict] | None = None,
                dodatkowe_zbiory: dict | None = None) -> dict:
    s = k["siatka_FEA"]
    ex = encje.eksport_inp(path, pf["wezly_id"], pf["wezly_xyz"], pf["elementy_id"], pf["elementy_wezly"], nazwa, s["element"],
                           g37["normalna"], k["case_id"], s["id"], s["przenumerowanie"] if przenumeruj else None, dodatkowe_zbiory)
    dekl = dekl or deklaracje37(k, g37, "FEA")
    opis = encje.opisz_inp(path, k["case_id"], s["id"], dekl)
    mapa = encje.mapa_eksportu(opis, {n: {"A_geo_m2": pf["A_geo_m2"]} for n in opis["encje"]}, s, k["rama"])
    return {"eksport": ex, "opis": opis, "mapa": mapa, "deklaracje": dekl, "bledy": encje.sprawdz_eksport(mapa, opis, dekl)}


def tozsamosc(pa: Path, pb: Path) -> dict:
    """H6: te same encje geometryczne w dwóch numeracjach (multizbiór węzłów, elementy jako krotki współrzędnych z zachowaniem
    kolejności cyklicznej), odsetek zachowanych numerów węzłów i elementów."""
    A, B = encje.czytaj_inp(pa), encje.czytaj_inp(pb)

    def wez(d):
        return np.array(sorted(map(tuple, d["wezly"].values())))

    def elem(d):
        out = []
        for e in d["elementy"].values():
            X = [tuple(d["wezly"][t]) for t in e["wezly"]]
            j = X.index(min(X))
            out.append(tuple(X[j:] + X[:j]))
        return sorted(out)

    WA, WB = wez(A), wez(B)
    EA, EB = elem(A), elem(B)
    same_w = WA.shape == WB.shape and float(np.max(np.abs(WA - WB))) <= 1e-12
    same_e = len(EA) == len(EB) and all(np.max(np.abs(np.array(a) - np.array(b))) <= 1e-12 for a, b in zip(EA, EB))
    idA = {tuple(v): t for t, v in A["wezly"].items()}
    zach_w = sum(1 for t, v in B["wezly"].items() if idA.get(tuple(v)) == t) / max(1, len(B["wezly"]))
    keyA = {tuple(sorted(tuple(A["wezly"][t]) for t in e["wezly"])): i for i, e in A["elementy"].items()}
    zach_e = sum(1 for i, e in B["elementy"].items() if keyA.get(tuple(sorted(tuple(B["wezly"][t]) for t in e["wezly"]))) == i) / max(1, len(B["elementy"]))
    return {"te_same_wezly": bool(same_w), "te_same_elementy": bool(same_e), "n_wezlow": [len(A["wezly"]), len(B["wezly"])],
            "n_elementow": [len(A["elementy"]), len(B["elementy"])], "zachowane_numery_wezlow": zach_w, "zachowane_numery_elementow": zach_e}


# ---------- przypadki błędne (kopie plików) ----------
def _kopia_cfd(src: Path, dst: Path) -> Path:
    (dst / "constant").mkdir(parents=True)
    shutil.copytree(src / "constant" / "polyMesh", dst / "constant" / "polyMesh")
    shutil.copytree(src / "system", dst / "system")
    (dst / "0").mkdir()
    for f in ("V", "C"):
        shutil.copyfile(src / "0" / f, dst / "0" / f)
    return dst


def _zapisz_strefy(path: Path, strefy: dict) -> None:
    lin = ["FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       regIOobject;\n    location    \"constant/polyMesh\";\n"
           "    object      cellZones;\n}\n// K05.3: kopia z usterką (przypadek błędny)\n", f"{len(strefy)}\n(\n"]
    for n, kom in strefy.items():
        lin.append(f"{n}\n{{\n    type cellZone;\ncellLabels      List<label> {len(kom)}\n(\n" + "".join(f"{int(c)}\n" for c in kom) + ")\n;\n}\n")
    lin.append(")\n")
    Path(path).write_text("".join(lin), encoding="utf-8", newline="\n")


def _przesun_punkt(path: Path, ktory: int, dxyz) -> list[float]:
    s = path.read_text(encoding="utf-8")
    h = s.index("}", s.index("FoamFile")) + 1
    ms = list(re.finditer(r"\(\s*([^()\s]+)\s+([^()\s]+)\s+([^()\s]+)\s*\)", s[h:]))
    m = ms[ktory]
    p = [float(m.group(i)) + float(dxyz[i - 1]) for i in (1, 2, 3)]
    path.write_text(s[:h + m.start()] + "(" + " ".join(repr(v) for v in p) + ")" + s[h + m.end():], encoding="utf-8", newline="\n")
    return p


def _przepisz_inp(src: Path, dst: Path, fn, case_id: str, siatka_id: str) -> str:
    """Kopia INP z usterką w treści i nowym nagłówkiem (M04 wydał wadliwy eksport ze spójnym mesh_id)."""
    lines = src.read_bytes().decode("utf-8").split("\n")[1:]
    tresc = ("\n".join(fn(lines))).encode("utf-8")
    mid = encje.mesh_id_inp_tresci(tresc, case_id, siatka_id)
    dst.write_bytes((encje.NAGLOWEK_INP + mid + "\n").encode("utf-8") + tresc)
    return mid


def _odwroc_jeden(lines):
    i = next(j for j, ln in enumerate(lines) if ln.upper().startswith("*ELEMENT")) + 1
    w = [x.strip() for x in lines[i].split(",")]
    lines[i] = ", ".join([w[0]] + w[1:][::-1])
    return lines


def _y_razy(lines, f=0.98):
    out, blok = [], None
    for ln in lines:
        if ln.startswith("*"):
            blok = ln.split(",")[0].upper()
        elif blok == "*NODE" and ln.strip():
            w = [x.strip() for x in ln.split(",")]
            ln = f"{w[0]}, {w[1]}, {float(w[2]) * f!r}, {w[3]}"
        out.append(ln)
    return out


def przypadki_bledne(out37: Path, k: dict, g37: dict, cfd_ok: dict, fea_R: dict, fea_B: dict, pf: dict, spec_cfd: dict) -> dict:
    b = out37 / "bledne"
    b.mkdir()
    res = {}
    dekl_c, dekl_f = cfd_ok["deklaracje"], fea_B["deklaracje"]
    strefa = k["strefa"]["nazwa"]

    def zapisz(klucz, bledy, opis, extra=None):
        res[klucz] = {"opis": opis, "bledy": bledy, "kody": sorted({x["kod"] for x in bledy}), "odrzucony": bool(bledy),
                      "przekazane": [], **(extra or {})}

    # D1 strefa źródła usunięta (komórki dołączone do gaz_poza_strefa), mapa wydana ponownie z pliku
    c1 = _kopia_cfd(cfd_ok["case"], b / "D1_bez_strefy_zrodla" / "case")
    st = cfd.czytaj_strefy(c1)
    _zapisz_strefy(c1 / "constant" / "polyMesh" / "cellZones",
                   {n: (np.sort(np.concatenate([v, st[strefa]])) if n == siatka.RESZTA else v) for n, v in st.items() if n != strefa})
    o1 = encje.opisz_polymesh(c1, k["case_id"], spec_cfd["id"], dekl_c)
    zapisz("D1", encje.sprawdz_eksport(encje.mapa_eksportu(o1, cfd_ok["gmsh"]["mapa"]["grupy"], spec_cfd, k["rama"]), o1, dekl_c),
           "strefa źródła usunięta: komórki dołączone do gaz_poza_strefa, mapa wydana z pliku", {"case": k05_1._rel(c1, out37)})
    # W: warstwa M10 osobno na kopii D1
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    zr = {"jednostka": "W/m3", "strefa": strefa, "n_komorek": cfd_ok["opis"]["encje"][strefa]["n_komorek"], "t_s": [0.0, 0.1],
          "q_v": [25000.0, 25000.0], "Q_gaz_W": [500.0, 500.0], "V_strefy_m3": cfd_ok["opis"]["encje"][strefa]["V_m3"]}
    r = k05_1._probuj(lambda: cfd.przygotuj(c1, {"fluid": {}}, zr))
    res["W"] = {**{kk: v for kk, v in r.items() if kk != "wynik"}, "starty_solvera": len(cfd.WYWOLANIA_SOLVERA) - n0,
                "fvOptions_zapisany": (c1 / "constant" / "fvOptions").exists(), "opis": "M10 cfd.przygotuj na kopii D1 (rekord źródła dla strefa_luku)"}
    # D2 płat FEA_B oznaczony starym mesh_id (FEA_R, numeracja Gmsh)
    m2 = json.loads(json.dumps(fea_B["mapa"]))
    m2["encje"]["panel_x_max"]["mesh_id"] = fea_R["mapa"]["mesh_id"]
    _zapisz(b / "D2_stary_mesh_id" / "mapa_FEA.json", m2)
    zapisz("D2", encje.sprawdz_eksport(m2, fea_B["opis"], dekl_f), "płat FEA_B w mapie z mesh_id FEA_R (przed przenumerowaniem)",
           {"stary_mesh_id": fea_R["mapa"]["mesh_id"], "biezacy_mesh_id": fea_B["mapa"]["mesh_id"]})
    # D3 punkt płata CFD przesunięty w płaszczyźnie o 1 mm po wydaniu mapy
    c3 = _kopia_cfd(cfd_ok["case"], b / "D3_zmiana_po_mapie" / "case")
    P = encje.czytaj_punkty(c3 / "constant" / "polyMesh" / "points")
    x0 = g37["plaszczyzna"]["wartosc_m"]
    lo, hi = np.array(g37["geo"]["origin_m"]), np.array(g37["geo"]["origin_m"]) + np.array(g37["geo"]["dims_m"])
    wew = np.where((np.abs(P[:, 0] - x0) < 1e-9) & np.all(P[:, 1:] > lo[1:] + 1e-3, axis=1) & np.all(P[:, 1:] < hi[1:] - 1e-3, axis=1))[0]
    nowy = _przesun_punkt(c3 / "constant" / "polyMesh" / "points", int(wew[0]), (0.0, 0.001, 0.0))
    o3 = encje.opisz_polymesh(c3, k["case_id"], spec_cfd["id"], dekl_c)
    zapisz("D3", encje.sprawdz_eksport(cfd_ok["mapa"], o3, dekl_c), "punkt wewnętrzny płata przesunięty o 1 mm w y po wydaniu mapy",
           {"punkt": int(wew[0]), "nowe_xyz": nowy, "case": k05_1._rel(c3, out37)})
    # D4 Gmsh bez grupy `sciany` → gmshToFoam defaultFaces
    e4 = eksport_cfd(b / "D4_bez_scian", k, g37, spec_cfd, pomin=("sciany",))
    zapisz("D4", e4.get("bledy", [{"kod": "BLOCKED", "opis": "import"}]), "Gmsh bez grupy sciany (gmshToFoam: defaultFaces)",
           {"patche": sorted(e4["opis"]["encje"]) if "opis" in e4 else None, "case": k05_1._rel(e4["case"], out37)})
    # D5 INP z dodatkowym zbiorem elementarnym Gmsh (nazwa z surowego eksportu Gmsh)
    raw = encje.czytaj_inp(pf["surowy_inp"])
    elem_gmsh = sorted(raw["nazwy"][n] for n in raw["elset"] if n != "panel_x_max")
    d5 = b / "D5_zbior_gmsh"
    d5.mkdir()
    ids_B = sorted(fea_B["eksport"]["numery_elementow_inp"].values())
    e5 = eksport_fea(d5 / "FEA_B_surface.inp", pf, k, g37, "panel_x_max", True, dodatkowe_zbiory={elem_gmsh[0]: ids_B})
    zapisz("D5", e5["bledy"], f"INP z dodatkowym zbiorem elementarnym Gmsh {elem_gmsh[0]!r}", {"zbiory_gmsh_surowe": elem_gmsh})
    # D6 jeden element z odwróconą kolejnością węzłów (eksport wydany ze spójnym mesh_id)
    d6 = b / "D6_odwrocony_element"
    d6.mkdir()
    _przepisz_inp(Path(fea_B["eksport"]["plik"]), d6 / "FEA_B.inp", _odwroc_jeden, k["case_id"], k["siatka_FEA"]["id"])
    o6 = encje.opisz_inp(d6 / "FEA_B.inp", k["case_id"], k["siatka_FEA"]["id"], dekl_f)
    zapisz("D6", encje.sprawdz_eksport(encje.mapa_eksportu(o6, {"panel_x_max": {"A_geo_m2": pf["A_geo_m2"]}}, k["siatka_FEA"], k["rama"]), o6, dekl_f),
           "pierwszy element: odwrócona kolejność węzłów (normalna −x)")
    # D7 płat FEA ze współrzędną y × 0,98
    d7 = b / "D7_pole"
    d7.mkdir()
    _przepisz_inp(Path(fea_B["eksport"]["plik"]), d7 / "FEA_B.inp", _y_razy, k["case_id"], k["siatka_FEA"]["id"])
    o7 = encje.opisz_inp(d7 / "FEA_B.inp", k["case_id"], k["siatka_FEA"]["id"], dekl_f)
    zapisz("D7", encje.sprawdz_eksport(encje.mapa_eksportu(o7, {"panel_x_max": {"A_geo_m2": pf["A_geo_m2"]}}, k["siatka_FEA"], k["rama"]), o7, dekl_f),
           "współrzędna y węzłów FEA × 0,98 (pole −2%)", {"pole_m2": o7["encje"]["panel_x_max"]["pole_m2"]})
    return res


def pary_bledne(out37: Path, k: dict, g37: dict, cfd_ok: dict) -> dict:
    """P1 (= U6): FEA z tagiem `panel` (karta FEA z tą nazwą — eksport sam w sobie poprawny); P2: FEA `panel_x_max` na ścianie x_min."""
    b = out37 / "pary_bledne"
    para = k["pary"][0]
    res = {}
    s = k["siatka_FEA"]
    for klucz, nazwa, pl, opis in (("P1", "panel", g37["plaszczyzna"], "FEA z tagiem 'panel' zamiast 'panel_x_max' (rozłączne nazwy)"),
                                   ("P2", "panel_x_max", {"os": g37["plaszczyzna"]["os"], "wartosc_m": g37["geo"]["origin_m"][0]},
                                    "FEA 'panel_x_max' zbudowany na ścianie x_min (rozłączna geometria)")):
        d = b / klucz
        pf = siatka.panel_fea(g37["geo"], pl, s, d / "gmsh", nazwa)
        dekl = [{"nazwa": nazwa, "rodzaj": "ELSET+NSET", "wymagana": True, "normalna": g37["normalna"]}]
        ex = eksport_fea(d / "FEA.inp", pf, k, g37, nazwa, True, dekl=dekl)
        _zapisz(d / "mapa_FEA.json", ex["mapa"])
        bp = encje.sprawdz_pare(cfd_ok["mapa"], ex["mapa"], para) if not ex["bledy"] else []
        res[klucz] = {"opis": opis, "eksport_FEA_bledy": ex["bledy"], "bledy": bp, "kody": sorted({x["kod"] for x in bp}),
                      "odrzucona": bool(bp), "opublikowana": False, "plik": k05_1._rel(d / "FEA.inp", out37),
                      "mapa": k05_1._rel(d / "mapa_FEA.json", out37), "tagi_FEA": sorted(ex["mapa"]["encje"]),
                      "obwiednia_FEA": ex["mapa"]["encje"][nazwa]["obwiednia_m"], "odwrocone_przez_M04": ex["eksport"]["odwrocone_przez_M04"]}
    return res


def galaz_t37(out: Path, k: dict) -> dict:
    o = out / "T37"
    g37 = geometria37(k)
    sc, sf = k["siatka_CFD"], k["siatka_FEA"]
    cf = eksport_cfd(o / "CFD", k, g37, sc)
    wy = {"geometria": g37, "CFD": {"case": k05_1._rel(cf["case"], out), "status": cf["status"],
                                    "import": {kk: cf["import"][kk] for kk in ("kod", "czas_s", "checkMesh", "patchIntegrate")}}}
    if cf["status"] != "OBLICZONE":
        return wy | {"status": "BLOCKED", "przyczyna": f"import OpenFOAM: kod {cf['import']['kod']}",
                     "warunek_odblokowania": "naprawić OpenFOAM v2312 w WSL, powtórzyć K05.3"}
    pf = siatka.panel_fea(g37["geo"], g37["plaszczyzna"], sf, o / "FEA" / "gmsh", "panel_x_max")
    fR = eksport_fea(o / "FEA" / "FEA_R.inp", pf, k, g37, "panel_x_max", False)
    fB = eksport_fea(o / "FEA" / "FEA_B.inp", pf, k, g37, "panel_x_max", True)
    mapa = {"case_id": k["case_id"], "rama": k["rama"], "geometria_z": k["geometria_z"], "eksporty": {"CFD": cf["mapa"], "FEA": fB["mapa"]},
            "pary": k["pary"], "poprzednie": {"FEA": {"mesh_id": fR["mapa"]["mesh_id"], "plik": "FEA/FEA_R.inp",
                                                      "uwaga": "numeracja Gmsh; zastąpiona eksportem przenumerowanym"}}}
    _zapisz(o / "mapa_encji.json", mapa)
    _zapisz(o / "CFD" / "opis_z_plikow.json", cf["opis"])
    _zapisz(o / "FEA" / "opis_FEA_R.json", fR["opis"])
    _zapisz(o / "FEA" / "opis_FEA_B.json", fB["opis"])
    para = k["pary"][0]
    bp = encje.sprawdz_pare(cf["mapa"], fB["mapa"], para) if not (cf["bledy"] or fB["bledy"]) else [{"kod": "E_EKSPORT", "opis": "eksport odrzucony"}]
    prz = o / "przekazanie"
    prz.mkdir()
    if not bp:
        _zapisz(prz / "para.json", {"para": para, "CFD": {"mesh_id": cf["mapa"]["mesh_id"], "encja": cf["mapa"]["encje"][para["CFD"]]},
                                    "FEA": {"mesh_id": fB["mapa"]["mesh_id"], "encja": fB["mapa"]["encje"][para["FEA"]]},
                                    "rama": k["rama"], "uwaga": "przyjęte do mapowania obciążeń (M12, K12)"})
    pan = cf["opis"]["encje"]["panel_x_max"]
    case = cf["case"]
    pm = encje.czytaj_polymesh(case)
    b = pm["boundary"]["panel_x_max"]
    pts_cfd = pm["points"][np.unique(np.concatenate(pm["faces"][b["startFace"]:b["startFace"] + b["nFaces"]]))]
    cm, pi = cf["import"]["checkMesh"], cf["import"]["patchIntegrate"]
    wy.update(status="OBLICZONE", mapa="T37/mapa_encji.json",
              CFD=wy["CFD"] | {"mesh_id": cf["mapa"]["mesh_id"], "bledy": cf["bledy"], "przyjety": not cf["bledy"], "encje": cf["opis"]["encje"],
                               "pokrycie": cf["opis"]["pokrycie"], "n_komorek": cf["opis"]["n_komorek"], "gmsh_grupy": {n: {kk: v for kk, v in x.items() if kk != "encje"}
                                                                                  for n, x in cf["gmsh"]["mapa"]["grupy"].items()},
                               "niezalezne": {"checkMesh_patche": cm["patche"], "checkMesh_strefy": cm["strefy"], "patchIntegrate": pi,
                                              "mesh_ok": cm["mesh_ok"]}},
              FEA={kl: {"plik": k05_1._rel(Path(f["eksport"]["plik"]), out), "mesh_id": f["mapa"]["mesh_id"], "bledy": f["bledy"],
                        "przyjety": not f["bledy"], "encje": f["opis"]["encje"], "pokrycie": f["opis"]["pokrycie"],
                        "odwrocone_przez_M04": f["eksport"]["odwrocone_przez_M04"]} for kl, f in (("FEA_R", fR), ("FEA_B", fB))},
              FEA_gmsh={"surowy_inp": k05_1._rel(pf["surowy_inp"], out), "A_geo_m2": pf["A_geo_m2"], "gmsh": pf["gmsh"]},
              pole={"geometria_OCC_m2": pf["A_geo_m2"], "CFD_parser_m2": pan["pole_m2"], "CFD_patchIntegrate_m2": pi["panel_x_max"]["pole_m2"],
                    "FEA_R_m2": fR["opis"]["encje"]["panel_x_max"]["pole_m2"], "FEA_B_m2": fB["opis"]["encje"]["panel_x_max"]["pole_m2"],
                    "z_wymiarow_karty_m2": float(np.prod([g37["geo"]["dims_m"][i] for i in range(3) if "xyz"[i] != g37["plaszczyzna"]["os"]]))},
              tozsamosc=tozsamosc(o / "FEA" / "FEA_R.inp", o / "FEA" / "FEA_B.inp"),
              niezgodnosc={"n_wezlow_CFD_plat": int(len(pts_cfd)), "n_wezlow_FEA": len(pf["wezly_id"]),
                           "wezly_FEA_wspolne_z_CFD": encje.wezly_wspolne(pts_cfd, pf["wezly_xyz"])},
              para={"bledy": bp, "przyjeta": not bp, "opublikowane": sorted(p.name for p in prz.iterdir())},
              bledne=przypadki_bledne(o, k, g37, cf, fR, fB, pf, sc), pary_bledne=pary_bledne(o, k, g37, cf))
    wy["raport_pokrycia"] = raport_pokrycia(wy)
    _zapisz(o / "raport_pokrycia.json", wy["raport_pokrycia"])
    return wy


def raport_pokrycia(w: dict) -> dict:
    c = w["CFD"]
    out = {"CFD": {"mesh_id": c["mesh_id"], "encje_wymagane": {n: bool(c["encje"].get(n, {}).get("n_scian") or c["encje"].get(n, {}).get("n_komorek"))
                                                               for n in ("strefa_luku", "gaz_poza_strefa", "panel_x_max", "sciany")},
                   "komorki_w_strefach": f"{c['encje']['strefa_luku']['n_komorek'] + c['encje']['gaz_poza_strefa']['n_komorek']}/{c['n_komorek']}",
                   "komorki_bez_strefy": c["pokrycie"]["komorki_bez_strefy"],
                   "sciany_brzegowe_na_zewnatrz": f"{c['pokrycie']['sciany_brzegowe_na_zewnatrz']}/{c['pokrycie']['sciany_brzegowe']}",
                   "plat_zgodny_zwrot": f"{c['encje']['panel_x_max']['orientacja']['n_zgodnych']}/{c['encje']['panel_x_max']['n_scian']}",
                   "tagi_w_pliku": sorted(c["encje"])}}
    for kl in ("FEA_R", "FEA_B"):
        f = w["FEA"][kl]
        e = f["encje"]["panel_x_max"]
        out[kl] = {"mesh_id": f["mesh_id"], "tagi_w_pliku": sorted(f["encje"]), "elementy_w_zbiorze": f"{e['n_elementow']}",
                   "elementy_poza_zbiorami": f["pokrycie"]["elementy_poza_zbiorami"], "wezly_bez_elementu": f["pokrycie"]["wezly_bez_elementu"],
                   "nset_rowny_wezlom": e["nset_rowny_wezlom"], "zgodny_zwrot": f"{e['orientacja']['n_zgodnych']}/{e['n_elementow']}"}
    return out


# ======================= T18: siedem usterek (solver 0D) + U6 (para siatek) =======================
def t18(out: Path, reg: Path, w37: dict, k: dict) -> dict:
    base = k04_2.t18(out, reg)
    bid = "U6_tagi_siatek"
    d = out / "biegi" / bid
    inp = d / "wejscia"
    p1 = w37["pary_bledne"]["P1"]
    src = out.parent / "T37"
    inp.mkdir(parents=True)
    shutil.copyfile(src / "mapa_encji.json", inp / "mapa_encji_CFD.json")
    shutil.copyfile(src / p1["plik"], inp / "FEA.inp")
    shutil.copyfile(src / p1["mapa"], inp / "mapa_FEA.json")
    pub = d / "opublikowane"
    pub.mkdir()
    mc = json.loads((inp / "mapa_encji_CFD.json").read_text(encoding="utf-8"))["eksporty"]["CFD"]
    mf = json.loads((inp / "mapa_FEA.json").read_text(encoding="utf-8"))
    g37 = geometria37(k)
    dekl_f = [{"nazwa": n, "rodzaj": "ELSET+NSET", "wymagana": True, "normalna": g37["normalna"]} for n in mf["encje"]]
    of = encje.opisz_inp(inp / "FEA.inp", k["case_id"], k["siatka_FEA"]["id"], dekl_f)
    bl = encje.sprawdz_eksport(mf, of, dekl_f) + encje.sprawdz_pare(mc, mf, k["pary"][0])
    rec = {"bieg": bid, "usterka": "rozłączne tagi siatek: płat CFD 'panel_x_max' ↔ eksport FEA ze zbiorem 'panel'",
           "oczekiwany_kod": "E_TAGI_ROZLACZNE", "oczekiwany_status": "BLOCKED",
           "manifest": {"wejscia": {p.name: sha256_file(p) for p in sorted(inp.iterdir())},
                        "oryginaly": {"T37/mapa_encji.json": sha256_file(src / "mapa_encji.json"), f"T37/{p1['plik']}": sha256_file(src / p1["plik"])}},
           "kontrola": bl, "kody": sorted({x["kod"] for x in bl}), "etap": "przed_startem", "start_mapowania_M12": False}
    rec["status"] = "BLOCKED" if bl else "PASS"
    if not bl:
        _zapisz(pub / "para.json", {"CFD": mc["mesh_id"], "FEA": mf["mesh_id"]})
    rec["opublikowane"] = sorted(p.name for p in pub.iterdir())
    rec["zgodny"] = rec["status"] == "BLOCKED" and rec["kody"] == ["E_TAGI_ROZLACZNE"]
    _zapisz(d / "odrzucenie.json", rec)
    base["biegi"][bid] = rec
    base["niezbudowane"] = {}
    built = [x for x in base["biegi"] if x != "K0_kontrola"]
    ok = sum(base["biegi"][x]["zgodny"] and not base["biegi"][x]["opublikowane"] for x in built)
    s = base["podsumowanie"]
    s.update(wlasciwe_odrzucenia=ok, zbudowane=len(built), kontrola_dodatnia_pary=bool(w37["para"]["przyjeta"]) and w37["para"]["opublikowane"] == ["para.json"])
    s["ocena_T18"] = ("FAIL" if ok < len(built) or not s["kontrola_dodatnia"] or not s["kontrola_dodatnia_pary"]
                      else "PASS" if ok == s["wymagane"] else "BLOCKED")
    return base


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K05.3-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    k02, k37 = _karta(KARTA02_REL), _karta(KARTA37_REL)
    rb_rel = (ROOT / KARTA37_REL).parent.joinpath(k37["geometria_z"]).resolve().relative_to(ROOT).as_posix()
    import scipy
    res = {"run_id": run_id, "stage": "K05", "increment": "K05.3 T02 Geometria i grupy + T37 Mesh Manager (+ U6 w T18)", "rodzaj": "TECH",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions() | {"scipy": scipy.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in [KARTA02_REL, KARTA37_REL, rb_rel, cfd.SKRYPT_NAZWANE_REL] + k05_1.SZABLON_RELS},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k05_3"] + sys.argv[1:]), "T02": {}}
    for spec in k02["siatki"] + k02["przypadki_bledne"]:
        r = k05_1._probuj(lambda: galaz_t02(out, k02, spec))
        res["T02"][spec["id"]] = r["wynik"] if not r["odmowa"] else {"status": "ODMOWA", **r}
    ids = [s["id"] for s in k02["siatki"]]
    res["T02_zbieznosc"] = zbieznosc(res["T02"], ids)
    r = k05_1._probuj(lambda: galaz_t37(out, k37))
    res["T37"] = r["wynik"] if not r["odmowa"] else {"status": "ODMOWA", **r}
    reg = out / "regresja_fixture"
    reg.mkdir()
    (reg / "ok.txt").write_text("TECH fixture\n..........\n10 passed in 1.00s\n", encoding="utf-8")
    if res["T37"].get("status") == "OBLICZONE":
        res["T18"] = t18(out / "T18", reg / "ok.txt", res["T37"], k37)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".msh", ".json", ".csv", ".inp") or p.name in ("points", "faces", "owner", "neighbour", "boundary",
                                                                                            "cellZones", "V", "C") or p.name.startswith("log."))}
    try:
        _plot(out, res)
    except Exception as ex:  # wykres nie jest kryterium (lekcja K03.3)
        res["wykres_blad"] = repr(ex)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(k05_1._jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    plt.rcParams["axes.titlesize"] = 8
    fig, ax = plt.subplots(2, 3, figsize=(19, 11))
    # T02: przekrój siatki h025 (z = 0,25) i zbieżność V
    a = ax[0, 0]
    t = res["T02"].get("T02_h025", {})
    if t.get("status") == "OBLICZONE":
        pm = encje.czytaj_polymesh(out / t["case"])
        b = pm["boundary"]
        for n, col in (("dno", "C0"), ("pokrywa", "C1"), ("sciana_boczna", "0.6")):
            if n in b:
                fs = pm["faces"][b[n]["startFace"]:b[n]["startFace"] + b[n]["nFaces"]]
                if n == "sciana_boczna":
                    P = pm["points"]
                    sel = [f for f in fs if np.all(P[f, 1] <= 0.3 + 1e-9)]
                    a.add_collection(PolyCollection([P[f][:, [0, 2]] for f in sel], facecolor="none", edgecolor=col, lw=0.2))
        a.set(xlim=(0, 0.6), ylim=(-0.05, 0.55), aspect="equal", xlabel="x [m]", ylabel="z [m]",
              title=f"T02_h025: ściana boczna (połowa y ≤ 0,3 m), V = {t['V']['odczyty_m3']['suma_komorek']:.6f} m³\n"
                    f"πr²L = {t['V']['analityczny_m3']:.6f} m³, e = {t['V']['e_V']:.3%}; grupy {sorted(t['encje'])}")
    a = ax[0, 1]
    z = res["T02_zbieznosc"]
    hh = [res["T02"][i]["siatka"]["h_m"] for i in res["T02"] if res["T02"][i].get("status") == "OBLICZONE" and "V" in res["T02"][i]]
    ee = [res["T02"][i]["V"]["e_V"] for i in res["T02"] if res["T02"][i].get("status") == "OBLICZONE" and "V" in res["T02"][i]]
    a.loglog(hh, ee, "o", mfc="none", label="wszystkie siatki (w tym h 0,15 i bez pokrywy)")
    a.loglog(z["h_m"], z["e_V"], "s-", label=f"T02_h050/h035/h025, rząd {', '.join(f'{x:.2f}' for x in z['rzad_obserwowany'])}")
    a.axhline(LIMIT_V, color="r", ls="--", lw=0.8, label="limit 1%")
    a.set(xlabel="h [m]", ylabel="|V − πr²L| / πr²L", title="T02: zbieżność objętości")
    a.legend(fontsize=7)
    # T37: płat CFD i FEA w płaszczyźnie y–z
    t37 = res["T37"]
    if t37.get("status") == "OBLICZONE":
        a = ax[0, 2]
        pm = encje.czytaj_polymesh(out / t37["CFD"]["case"])
        b = pm["boundary"]["panel_x_max"]
        fs = pm["faces"][b["startFace"]:b["startFace"] + b["nFaces"]]
        a.add_collection(PolyCollection([pm["points"][f][:, [1, 2]] for f in fs], facecolor="none", edgecolor="C0", lw=0.7))
        fb = encje.czytaj_inp(out / t37["FEA"]["FEA_B"]["plik"])
        a.add_collection(PolyCollection([np.array([fb["wezly"][n] for n in e["wezly"]])[:, [1, 2]] for e in fb["elementy"].values()],
                                        facecolor="none", edgecolor="C3", lw=0.7, ls="--"))
        a.plot([], [], "C0-", label=f"CFD tet: {t37['CFD']['encje']['panel_x_max']['n_scian']} ścian, {t37['CFD']['encje']['panel_x_max']['n_wezlow']} węzłów")
        a.plot([], [], "C3--", label=f"FEA S4 (przenumerowana): {t37['FEA']['FEA_B']['encje']['panel_x_max']['n_elementow']} el., "
                                     f"{t37['FEA']['FEA_B']['encje']['panel_x_max']['n_wezlow']} węzłów")
        a.set(xlim=(-0.02, 0.52), ylim=(-0.02, 0.45), aspect="equal", xlabel="y [m]", ylabel="z [m]",
              title=f"T37: płat panel_x_max (x = 0,5 m, n = +x), dwie niezgodne siatki\n"
                    f"pole CFD {t37['pole']['CFD_parser_m2']:.6f}, FEA {t37['pole']['FEA_B_m2']:.6f} m²; "
                    f"węzły FEA wspólne z CFD {t37['niezgodnosc']['wezly_FEA_wspolne_z_CFD']}/{t37['niezgodnosc']['n_wezlow_FEA']}")
        a.legend(fontsize=7, loc="upper right")
        a = ax[1, 0]
        a.axis("off")
        lin = ["T37 eksporty (mesh_id):", f"  CFD   {t37['CFD']['mesh_id']}  przyjęty: {t37['CFD']['przyjety']}",
               f"  FEA_R {t37['FEA']['FEA_R']['mesh_id']}  przyjęty: {t37['FEA']['FEA_R']['przyjety']}",
               f"  FEA_B {t37['FEA']['FEA_B']['mesh_id']}  przyjęty: {t37['FEA']['FEA_B']['przyjety']}",
               f"  para panel_x_max CFD ↔ FEA_B: {'przyjęta, para.json' if t37['para']['przyjeta'] else t37['para']['bledy']}",
               f"  tożsamość R ↔ B: węzły {t37['tozsamosc']['te_same_wezly']}, elementy {t37['tozsamosc']['te_same_elementy']}, "
               f"zachowane numery {t37['tozsamosc']['zachowane_numery_wezlow']:.0%}/{t37['tozsamosc']['zachowane_numery_elementow']:.0%}", "",
               "Przypadki błędne (adapter):"]
        for kk, v in t37["bledne"].items():
            lin.append(f"  {kk}: {v.get('kody') or v.get('kod')}  — {v['opis'][:70]}")
        for kk, v in t37["pary_bledne"].items():
            lin.append(f"  {kk}: {v['kody']}  — {v['opis'][:70]}")
        a.text(0, 1, "\n".join(lin), va="top", family="monospace", fontsize=7)
    a = ax[1, 1]
    a.axis("off")
    lin = ["T02 (walec r 0,25 m, L 0,5 m):"]
    for i, t in res["T02"].items():
        if t.get("status") == "OBLICZONE":
            lin.append(f"  {i}: e_V {t['V']['e_V']:.3%} ({t['V']['ocena']}), kom. {t['zle_komorki']['n_komorek_checkMesh']}, "
                       f"Mesh OK {t['zle_komorki']['mesh_ok']}, kody {t['kody']}")
        else:
            lin.append(f"  {i}: {t.get('status')} {t.get('kod', '')}")
    if "T18" in res:
        s = res["T18"]["podsumowanie"]
        lin += ["", f"T18: {s['wlasciwe_odrzucenia']}/{s['wymagane']} właściwych odrzuceń, ocena {s['ocena_T18']}"]
        for kk, v in res["T18"]["biegi"].items():
            lin.append(f"  {kk}: {v['status']} {v['kody']}")
    a.text(0, 1, "\n".join(lin), va="top", family="monospace", fontsize=7)
    a = ax[1, 2]
    if t37.get("status") == "OBLICZONE":
        pm = encje.czytaj_polymesh(out / t37["CFD"]["case"])
        b = pm["boundary"]["panel_x_max"]
        fs = pm["faces"][b["startFace"]:b["startFace"] + b["nFaces"]]
        S, c = encje.geometria_scian(pm["points"], fs)
        a.quiver(c[:, 1], c[:, 2], S[:, 0] / np.abs(S[:, 0]).max(), np.zeros(len(S)), color="C0", scale=25, label="CFD: n_x (+ = w prawo)")
        a.set(xlim=(-0.02, 0.6), ylim=(-0.02, 0.45), aspect="equal", xlabel="y [m]", ylabel="z [m]",
              title=f"T37: zwrot normalnych płata CFD (+x): {t37['CFD']['encje']['panel_x_max']['orientacja']['n_zgodnych']}/"
                    f"{t37['CFD']['encje']['panel_x_max']['n_scian']}; FEA_B {t37['FEA']['FEA_B']['encje']['panel_x_max']['orientacja']['n_zgodnych']}/"
                    f"{t37['FEA']['FEA_B']['encje']['panel_x_max']['n_elementow']}")
        a.legend(fontsize=7)
    fig.suptitle(f"K05.3 / T02 + T37 — {out.name} (TECH; płat z karty REF-BOX, walec z karty TECH)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K05_3_przebieg.png", dpi=105)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""K09.2 — przypadek OpenFOAM dwóch komór z portem jako parą płatów (M10, F06/F07): blockMesh, pola początkowe, gaz,
controlDict z obiektami funkcyjnymi co krok. Pliki deterministyczne (test P porównuje bajtowo z zapisanym przebiegiem).

Karta TECH (inputs/fixture_TECH/K09_2/case_<Id>.json): karta gazu i stanu (REF-PAIR lub K09.1), komory (origin, wymiary,
gradacja w x), port (płaty, bok kwadratu, środek y-z), siatka (h, n_x), cfd (Δt, kroki odcinka, okno, zapis pól).
Kryteria: raporty/K09_2_specyfikacja.md.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import cfd
from . import port_cfd
from . import zerod
from .k00 import ROOT

SZABLON = cfd.SZABLON
POLA_PORTU = ("p", "T", "U")


def karta(path: Path) -> dict:
    """Karta TECH K09.2 + karta gazu (zerod.siec_z_karty_pary: te same kontrole co 0D)."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    gaz_path = ROOT / d["karta_gazu"]
    reg, porty, meta = zerod.siec_z_karty_pary(gaz_path)
    if [k["id"] for k in d["komory"]] != [r.id for r in reg]:
        raise port_cfd.PortCfdError("E_PARAMETR", f"komory karty TECH {[k['id'] for k in d['komory']]} ≠ regiony karty gazu {[r.id for r in reg]}")
    return {"tech": d, "gaz_path": gaz_path, "regiony": reg, "port": porty[0], "meta": meta,
            "gamma": reg[0].gamma, "R": reg[0].R_J_kgK, "V": {r.id: r.V_m3 for r in reg}}


def _podzial(a: float, b: float, h: float) -> int:
    return max(1, int(round((b - a) / h)))


def blockmesh_dict(k: dict) -> str:
    """Każda komora: 3 × 3 bloki w (y, z) z granicami na krawędziach portu; port = środkowy blok na ścianie od strony drugiej komory."""
    t = k["tech"]
    h, nx = float(t["siatka"]["h_m"]), int(t["siatka"]["n_x"])
    bok = float(t["port"]["bok_m"])
    yc, zc = (float(v) for v in t["port"]["srodek_yz_m"])
    kom = t["komory"]
    xs = [float(c["origin_m"][0]) for c in kom]
    V, B, P = [], [], {}
    for i, c in enumerate(kom):
        x0, y0, z0 = (float(v) for v in c["origin_m"])
        Lx, Ly, Lz = (float(v) for v in c["dims_m"])
        ys = [y0, yc - bok / 2, yc + bok / 2, y0 + Ly]
        zs = [z0, zc - bok / 2, zc + bok / 2, z0 + Lz]
        if not (ys[0] < ys[1] < ys[2] < ys[3] and zs[0] < zs[1] < zs[2] < zs[3]):
            raise port_cfd.PortCfdError("E_PARAMETR", f"{c['id']}: port {bok} m w ({yc}, {zc}) wykracza poza ścianę komory")
        strona = "xmax" if x0 < xs[1 - i] else "xmin"
        idx = {}
        for a, x in enumerate((x0, x0 + Lx)):
            for j, y in enumerate(ys):
                for l, z in enumerate(zs):
                    idx[(a, j, l)] = len(V)
                    V.append((x, y, z))
        for j in range(3):
            for l in range(3):
                v = [idx[(0, j, l)], idx[(1, j, l)], idx[(1, j + 1, l)], idx[(0, j + 1, l)],
                     idx[(0, j, l + 1)], idx[(1, j, l + 1)], idx[(1, j + 1, l + 1)], idx[(0, j + 1, l + 1)]]
                B.append(f"    hex ({' '.join(map(str, v))}) {c['id']} ({nx} {_podzial(ys[j], ys[j + 1], h)} {_podzial(zs[l], zs[l + 1], h)}) "
                         f"simpleGrading ({float(c['gradacja_x'])!r} 1 1)")
                if j == 1 and l == 1:
                    a = 1 if strona == "xmax" else 0
                    f = [idx[(a, j, l)], idx[(a, j + 1, l)], idx[(a, j + 1, l + 1)], idx[(a, j, l + 1)]]
                    if strona == "xmin":
                        f = f[::-1]
                    P[t["port"]["platy"][c["id"]]] = f
    txt = cfd._naglowek("dictionary", "blockMeshDict", "system") + "scale 1;\nvertices\n(\n"
    txt += "\n".join(f"    ({x!r} {y!r} {z!r})" for x, y, z in V) + "\n);\nblocks\n(\n" + "\n".join(B) + "\n);\nedges ();\nboundary\n(\n"
    for nazwa, f in P.items():
        txt += f"    {nazwa}\n    {{\n        type patch;\n        faces ( ({' '.join(map(str, f))}) );\n    }}\n"
    return txt + ");\ndefaultPatch { name sciany; type wall; }\nmergePatchPairs ();\n"


def _funkcje(k: dict) -> str:
    """Obiekty funkcyjne co krok: masa, ∫p, ∫ρK, średnia T każdej komory; Σφ oraz ΣφT, ΣφK każdego płatu portu."""
    s = "functions\n{\n"
    wsp = "libs (fieldFunctionObjects); writeControl timeStep; writeInterval 1; log false; writeFields false;"
    for c in k["tech"]["komory"]:
        z = c["id"]
        s += (f"    {z} {{ type volFieldValue; {wsp} regionType cellZone; name {z}; operation volIntegrate; fields (rho p); }}\n"
              f"    {z}_K {{ type volFieldValue; {wsp} regionType cellZone; name {z}; operation weightedVolIntegrate; weightField rho; fields (K); }}\n"
              f"    {z}_T {{ type volFieldValue; {wsp} regionType cellZone; name {z}; operation volAverage; fields (T); }}\n")
    for p in k["tech"]["port"]["platy"].values():
        s += (f"    {p} {{ type surfaceFieldValue; {wsp} regionType patch; name {p}; operation sum; fields (phi); }}\n"
              f"    {p}_h {{ type surfaceFieldValue; {wsp} regionType patch; name {p}; operation weightedSum; weightField phi; fields (T K); }}\n")
    return s + "}\n"


def control_dict(k: dict, t_konca: float, kroki: int | None = None) -> str:
    """kroki: liczba kroków solvera odcinka (K10.2: połowienia); domyślnie z karty. timePrecision z karty (`time_precision`, domyślnie 6)."""
    c = k["tech"]["cfd"]
    n = int(c["kroki_odcinka"]) if kroki is None else int(kroki)
    tp = int(c.get("time_precision", 6))
    return cfd._naglowek("dictionary", "controlDict", "system") + (
        "application     rhoPimpleFoam;\nstartFrom       latestTime;\nstartTime       0;\nstopAt          endTime;\n"
        f"endTime         {float(t_konca)!r};\ndeltaT          {float(c['dt_s'])!r};\nwriteControl    timeStep;\n"
        f"writeInterval   {n};\npurgeWrite      0;\nwriteFormat     ascii;\nwritePrecision  15;\n"
        f"writeCompression off;\ntimeFormat      general;\ntimePrecision   {tp};\nrunTimeModifiable false;\n") + _funkcje(k)


def fv_solution(k: dict) -> str:
    """Szablon K06 z nOuterCorrectors z karty (K09.2: iteracje zewnętrzne uzgadniają ρ płatu z prędkością warunku massFlowRate)."""
    s = (SZABLON / "system" / "fvSolution").read_text(encoding="utf-8")
    stary = "nOuterCorrectors 1;"
    if s.count(stary) != 1:
        raise port_cfd.PortCfdError("E_PARAMETR", "szablon fvSolution bez jednego wpisu nOuterCorrectors 1")
    return s.replace(stary, f"nOuterCorrectors {int(k['tech']['cfd']['n_outer'])};")


def zapisz_siatke(case: Path, k: dict) -> dict:
    """system/ (blockMeshDict, controlDict, fvSchemes, fvSolution) i constant/ (gaz, turbulencja) przed blockMesh."""
    case = Path(case)
    (case / "system").mkdir(parents=True, exist_ok=True)
    (case / "0").mkdir(parents=True, exist_ok=True)
    bm = blockmesh_dict(k)
    (case / "system" / "blockMeshDict").write_text(bm, encoding="utf-8", newline="\n")
    (case / "system" / "controlDict").write_text(control_dict(k, 0.0), encoding="utf-8", newline="\n")
    shutil.copyfile(SZABLON / "system/fvSchemes", case / "system/fvSchemes")
    (case / "system" / "fvSolution").write_text(fv_solution(k), encoding="utf-8", newline="\n")
    gaz = cfd.zapisz_gaz(case, {"case_id": k["tech"]["case_id"], "fluid": {"gamma": k["gamma"], "R_J_kgK": k["R"]}}, ru=cfd.RU_SOLVERA)
    return {"blockMeshDict": "system/blockMeshDict", "gaz": gaz}


def _pole(klasa: str, nazwa: str, wym: str, wart: np.ndarray | str, wpisy: dict) -> str:
    if isinstance(wart, str):
        inner = wart
    else:
        inner = f"nonuniform List<scalar> {wart.size}\n(\n" + "\n".join(repr(float(v)) for v in wart) + "\n)"
    bf = "".join(f"    {p}\n    {{\n        {w}\n    }}\n" for p, w in wpisy.items())
    return cfd._naglowek(klasa, nazwa, "0") + f"dimensions      {wym};\ninternalField   {inner};\nboundaryField\n{{\n{bf}}}\n"


def zapisz_pola(case: Path, k: dict, strefy: dict[str, np.ndarray], n_kom: int) -> dict:
    """0/p, 0/T (stan z karty gazu, per komora), 0/U = 0; płaty portu wg port_cfd.wpisy_brzegowe, ściany: zeroGradient/noSlip."""
    case = Path(case)
    platy = list(k["tech"]["port"]["platy"].values())
    T0 = {k["tech"]["port"]["platy"][r.id]: r.T0_K for r in k["regiony"]}
    w = port_cfd.wpisy_brzegowe(platy, k["port"].zamkniety, T0)
    p = np.full(n_kom, np.nan)
    T = np.full(n_kom, np.nan)
    for r in k["regiony"]:
        p[strefy[r.id]] = r.p0_abs_Pa
        T[strefy[r.id]] = r.T0_K
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(T))):
        raise port_cfd.PortCfdError("E_OBJETOSC", "komórki poza strefami komór — pole początkowe niepełne")
    pola = {
        "p": _pole("volScalarField", "p", "[1 -1 -2 0 0 0 0]", p, {**w["p"], "sciany": "type zeroGradient;"}),
        "T": _pole("volScalarField", "T", "[0 0 0 1 0 0 0]", T, {**w["T"], "sciany": "type zeroGradient;"}),
        "U": _pole("volVectorField", "U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {**w["U"], "sciany": "type noSlip;"}),
    }
    for nazwa, txt in pola.items():
        (case / "0" / nazwa).write_text(txt, encoding="utf-8", newline="\n")
    return {"pola": sorted(pola), "zamkniety": k["port"].zamkniety}
